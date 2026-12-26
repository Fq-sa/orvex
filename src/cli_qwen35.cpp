#include "output.hpp"
#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/qwen35.hpp"
#include "training.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace orvex;
using Clock = std::chrono::high_resolution_clock;

static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
}

struct TokenSample {
    int mask_prefix = 0;
    std::vector<int32_t> ids;
};

static std::vector<TokenSample> load_token_file(const std::string& path, int vocab, bool required) {
    std::vector<TokenSample> out;
    std::ifstream file(path);
    if (!file) {
        if (required) throw std::runtime_error("Missing dataset " + path);
        return out;
    }
    std::string line;
    int line_number = 0;
    while (std::getline(file, line)) {
        ++line_number;
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::istringstream row(line);
        TokenSample sample;
        std::string word;
        row >> word;
        sample.mask_prefix = training::integer(word);
        while (row >> word) {
            int id = training::integer(word);
            if (id < 0 || id >= vocab) throw std::runtime_error("Token outside vocabulary in " + path);
            sample.ids.push_back(id);
        }
        if (sample.ids.size() < 2 || sample.mask_prefix < 0 || static_cast<size_t>(sample.mask_prefix) >= sample.ids.size())
            throw std::runtime_error("Invalid prompt length or missing target at " + path + " line " + std::to_string(line_number));
        out.push_back(std::move(sample));
    }
    if (out.empty()) throw std::runtime_error("Empty dataset " + path);
    return out;
}

static float clip_grad_norm(std::vector<Tensor>& params, float max_norm) {
    double sq = 0.0;
    for (auto& p : params) {
        if (!p.impl()->grad.host_ptr) continue;
        const float* g = p.grad();
        for (size_t i = 0; i < p.numel(); ++i) sq += static_cast<double>(g[i]) * g[i];
    }
    float norm = static_cast<float>(std::sqrt(sq));
    if (!std::isfinite(norm)) throw std::runtime_error("Non-finite gradient norm");
    if (norm > max_norm) {
        float sc = max_norm / (norm + 1e-6f);
        for (auto& p : params) {
            if (!p.impl()->grad.host_ptr) continue;
            float* g = p.grad();
            for (size_t i = 0; i < p.numel(); ++i) g[i] *= sc;
        }
    }
    return norm;
}

static float avg_val_loss(qwen35::Qwen35LM& lm, const std::vector<TokenSample>& samples) {
    if (samples.empty()) throw std::invalid_argument("Empty validation set");
    double tot = 0.0;
    for (const auto& s : samples) tot += lm.eval_ce_loss(s.ids, s.mask_prefix);
    return static_cast<float>(tot / static_cast<double>(samples.size()));
}

int main(int argc, char** argv) try {
    std::string model_dir, data_dir, save_lora, resume_lora;
    int group_size = 4, rollout_length = 8;
    int rank = 16;
    int cp_steps = 20;
    int sft_steps = 25;
    int rl_steps = 10;
    float lr_cp = 5e-5f;
    float lr_sft = 3e-5f;
    float lr_rl = 1e-5f;
    float kl_coef = 0.10f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--save-lora" && i + 1 < argc) save_lora = argv[++i];
        else if (a == "--rank" && i + 1 < argc) rank = training::integer(argv[++i]);
        else if (a == "--cp-steps" && i + 1 < argc) cp_steps = training::integer(argv[++i]);
        else if (a == "--sft-steps" && i + 1 < argc) sft_steps = training::integer(argv[++i]);
        else if (a == "--rl-steps" && i + 1 < argc) rl_steps = training::integer(argv[++i]);
        else if (a == "--lr-cp" && i + 1 < argc) lr_cp = training::number(argv[++i]);
        else if (a == "--lr-sft" && i + 1 < argc) lr_sft = training::number(argv[++i]);
        else if (a == "--lr-rl" && i + 1 < argc) lr_rl = training::number(argv[++i]);
        else if (a == "--resume" && i + 1 < argc) resume_lora = argv[++i];
        else if (a == "--group-size" && i + 1 < argc) group_size = training::integer(argv[++i]);
        else if (a == "--rollout-length" && i + 1 < argc) rollout_length = training::integer(argv[++i]);
        else if (a == "--kl-coef" && i + 1 < argc) kl_coef = training::number(argv[++i]);
        else if (a == "--help") {
            std::cout << "orvex-qwen35 --model-dir DIR --data-dir DIR --save-lora FILE [--resume FILE] [--rank N]\n"
                         "  --cp-steps N --sft-steps N --rl-steps N (0 disables a stage)\n"
                         "  --lr-cp F --lr-sft F --lr-rl F --kl-coef F --group-size N --rollout-length N\n";
            return 0;
        } else throw std::invalid_argument("Unknown or incomplete option " + a);
    }
    if (model_dir.empty() || data_dir.empty() || save_lora.empty())
        throw std::invalid_argument("Specify --model-dir, --data-dir and --save-lora (see --help)");
    if (rank < 1 || cp_steps < 0 || sft_steps < 0 || rl_steps < 0 || !(cp_steps || sft_steps || rl_steps) ||
        lr_cp <= 0 || lr_sft <= 0 || lr_rl <= 0 || kl_coef < 0 || group_size < 2 || rollout_length < 1)
        throw std::invalid_argument("Invalid training settings (see --help)");
    for (const auto* base : {"manifest.json", "weights.orvxq4", "config.json", "tokenizer.json"})
        io::protect_input(save_lora, model_dir + "/" + base);
    qwen35::Qwen35LM lm;
    auto load = [&](const char* name, bool required = false) {
        auto path = data_dir + "/" + name + ".tok";
        io::protect_input(save_lora, path);
        return load_token_file(path, lm.config.vocab_size, required);
    };
    auto cp_train = cp_steps ? load("cp_train", true) : std::vector<TokenSample>{};
    auto sft_train = sft_steps ? load("sft_train", true) : std::vector<TokenSample>{};
    auto rl_prompts = rl_steps ? load("rl_train", true) : std::vector<TokenSample>{};
    auto val_ar = load("val_arabic"), val_en = load("val_english_replay"), gen_prompts = load("gen_prompts");
    for (const auto& s : rl_prompts)
        if (s.mask_prefix == 0) throw std::invalid_argument("RL requires a nonempty prompt and reference answer");

    RooflineRouter::set_policy(ORVX_BACKEND_AUTO);
    auto t0 = Clock::now();
    if (!lm.load_q4_dir(model_dir)) {
        std::cerr << "Failed to load Qwen3.5 Q4 model from " << model_dir << "\n";
        return 1;
    }
    double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "====================================================================\n";
    std::cout << "  ORVEX QWEN3.5-4B TEXT QLoRA\n";
    std::cout << "====================================================================\n";
    std::cout << "  Loaded Qwen3.5-4B Q4 (32L: 24 DeltaNet + 8 FullAttn) in "
              << std::fixed << std::setprecision(2) << load_s << "s | Peak RSS=" << peak_rss_mb() << " MiB\n";

    std::cout << "  Datasets: CP=" << cp_train.size() << " | SFT=" << sft_train.size()
              << " | RL=" << rl_prompts.size() << " | val_arabic=" << val_ar.size()
              << " | val_english_replay=" << val_en.size() << "\n";
    lm.inject_lora(rank, static_cast<float>(rank), 42);
    if (!resume_lora.empty() && !lm.load_lora(resume_lora))
        throw std::runtime_error("Invalid or incompatible adapter " + resume_lora);
    auto validate = [&](const char* stage) {
        if (val_ar.empty() && val_en.empty()) return;
        std::cout << "  [" << stage << "]" << std::setprecision(4);
        if (!val_ar.empty()) std::cout << " val_arabic_loss=" << avg_val_loss(lm, val_ar);
        if (!val_en.empty()) std::cout << " val_english_replay_loss=" << avg_val_loss(lm, val_en);
        std::cout << "\n";
    };
    validate("BASELINE");

    if (!gen_prompts.empty()) {
        std::ofstream gf(save_lora + ".before.tok");
        gf.exceptions(std::ios::badbit | std::ios::failbit);
        for (const auto& p : gen_prompts) {
            auto out = lm.generate(p.ids, 32, 0.0f);
            for (size_t i = 0; i < out.size(); ++i) gf << (i ? " " : "") << out[i];
            gf << "\n";
        }
    }

    auto params = lm.lora_parameters();
    size_t lparams = 0;
    for (const auto& p : params) lparams += p.numel();
    std::cout << "  Injected QLoRA (rank=" << rank << ", alpha=" << rank << ", " << params.size()
              << " tensors, " << (lparams / 1e6) << "M trainable params, base INT4 frozen)\n";

    FusedAdamW opt(params, lr_cp, 0.9f, 0.999f, 1e-8f, 0.01f);

    if (cp_steps > 0 && !cp_train.empty()) {
        std::cout << "\n--- STAGE 1: CONTINUED PRETRAINING ---\n";
        auto ts = Clock::now();
        size_t toks = 0;
        for (int s = 1; s <= cp_steps; ++s) {
            const auto& samp = cp_train[static_cast<size_t>((s - 1) % cp_train.size())];
            std::vector<int32_t> inp(samp.ids.begin(), samp.ids.end() - 1);
            std::vector<int32_t> tgt(samp.ids.begin() + 1, samp.ids.end());
            float warm = std::min(1.0f, static_cast<float>(s) / 4.0f);
            float cos_d = 0.2f + 0.8f * 0.5f * (1.0f + std::cos(3.14159265f * s / cp_steps));
            opt.set_lr(lr_cp * warm * cos_d);
            auto cp = scratch_arena().save();
            opt.zero_grad();
            float lv = 0.0f;
            Tensor logits = lm.forward_logits(inp);
            cross_entropy(logits, tgt, &lv).backward();
            if (!std::isfinite(lv)) throw std::runtime_error("Non-finite training loss");
            float gn = clip_grad_norm(params, 1.0f);
            opt.step();
            scratch_arena().restore(cp);
            toks += inp.size();
            if (s == 1 || s == cp_steps || s % 5 == 0) {
                double el = std::chrono::duration<double>(Clock::now() - ts).count();
                std::cout << "  [CP Step " << std::setw(2) << s << "/" << cp_steps << "]"
                          << " loss=" << std::setprecision(4) << lv
                          << " | gnorm=" << std::setprecision(2) << gn
                          << " | tok/s=" << std::setprecision(1) << (toks / std::max(1e-6, el))
                          << " | Peak RSS=" << peak_rss_mb() << " MiB\n";
            }
        }
        validate("AFTER CP");
    }

    if (sft_steps > 0 && !sft_train.empty()) {
        std::cout << "\n--- STAGE 2: SUPERVISED FINE-TUNING (PROMPT MASKED) ---\n";
        auto ts = Clock::now();
        size_t toks = 0;
        for (int s = 1; s <= sft_steps; ++s) {
            const auto& samp = sft_train[static_cast<size_t>((s - 1) % sft_train.size())];
            std::vector<int32_t> inp(samp.ids.begin(), samp.ids.end() - 1);
            std::vector<int32_t> tgt(samp.ids.begin() + 1, samp.ids.end());
            int S_len = static_cast<int>(inp.size());
            int start = std::max(0, samp.mask_prefix - 1);
            float warm = std::min(1.0f, static_cast<float>(s) / 4.0f);
            float cos_d = 0.2f + 0.8f * 0.5f * (1.0f + std::cos(3.14159265f * s / sft_steps));
            opt.set_lr(lr_sft * warm * cos_d);
            auto cp = scratch_arena().save();
            opt.zero_grad();
            Tensor logits = lm.forward_logits(inp);
            int valid_rows = S_len - start;
            float lv = 0;
            cross_entropy(training::response_rows(logits, samp.mask_prefix),
                          std::vector<int32_t>(tgt.begin() + start, tgt.end()), &lv).backward();
            if (!std::isfinite(lv)) throw std::runtime_error("Non-finite training loss");
            float gn = clip_grad_norm(params, 1.0f);
            opt.step();
            scratch_arena().restore(cp);
            toks += static_cast<size_t>(valid_rows);
            if (s == 1 || s == sft_steps || s % 5 == 0) {
                double el = std::chrono::duration<double>(Clock::now() - ts).count();
                std::cout << "  [SFT Step " << std::setw(2) << s << "/" << sft_steps << "]"
                          << " loss=" << std::setprecision(4) << lv
                          << " | gnorm=" << std::setprecision(2) << gn
                          << " | tok/s=" << std::setprecision(1) << (toks / std::max(1e-6, el))
                          << " | Peak RSS=" << peak_rss_mb() << " MiB\n";
            }
        }
        validate("AFTER SFT");
    }

    if (rl_steps > 0 && !rl_prompts.empty()) {
        std::cout << "\n--- STAGE 3: GRPO (matching generated tokens against reference answers) ---\n";
        training::Reference reference(params);
        training::Forward forward = [&](const training::Tokens& ids) { return lm.forward_logits(ids); };
        // Start a fresh optimizer so a zero RL gradient cannot apply stale SFT momentum.
        FusedAdamW rl_opt(params, lr_rl, 0.9f, 0.999f, 1e-8f, 0.0f);
        std::mt19937 rng(42);
        for (int s = 1; s <= rl_steps; ++s) {
            const auto& sample = rl_prompts[(s - 1) % rl_prompts.size()];
            training::Group group(forward, reference, sample.ids, sample.mask_prefix, rollout_length,
                                  group_size, rng, 248044, 248046);
            float step_loss = 0, step_kl = 0, gn = 0;
            int updates = 0;
            const int epochs = group.needs_update(reference, kl_coef) ? 2 : 0;
            for (int ep = 0; ep < epochs; ++ep) {
                training::ScratchScope scope;
                std::tie(step_loss, step_kl) = group.backward(forward, params, 0.2f, kl_coef);
                gn = clip_grad_norm(params, 0.5f);
                if (gn > 0) { rl_opt.step(); ++updates; }
            }
            if (s == 1 || s == rl_steps || s % 5 == 0) {
                std::cout << "  [GRPO Step " << std::setw(2) << s << "/" << rl_steps << "]"
                          << " reward=" << std::setprecision(4) << group.reward
                          << " | grpo_loss=" << std::defaultfloat << std::setprecision(6) << step_loss
                          << " | kl=" << step_kl << " | updates=" << updates
                          << " | gnorm=" << gn
                          << " | Peak RSS=" << std::fixed << std::setprecision(1) << peak_rss_mb() << " MiB\n";
            }
        }
        validate("AFTER RL");
    }

    if (!gen_prompts.empty()) {
        std::ofstream gf(save_lora + ".after.tok");
        gf.exceptions(std::ios::badbit | std::ios::failbit);
        for (const auto& p : gen_prompts) {
            auto out = lm.generate(p.ids, 32, 0.0f);
            for (size_t i = 0; i < out.size(); ++i) gf << (i ? " " : "") << out[i];
            gf << "\n";
        }
    }

    if (!lm.save_lora(save_lora)) throw std::runtime_error("Cannot save " + save_lora);
    std::cout << "  Saved LoRA adapter to " << save_lora << "\n";
    std::cout << "====================================================================\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "orvex-qwen35: " << e.what() << "\n";
    return 1;
}
