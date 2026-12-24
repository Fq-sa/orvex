#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/qwen35.hpp"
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

static std::vector<TokenSample> load_token_file(const std::string& path) {
    std::vector<TokenSample> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        TokenSample s;
        ss >> s.mask_prefix;
        int32_t id = 0;
        while (ss >> id) s.ids.push_back(id);
        if (s.ids.size() >= 4) out.push_back(std::move(s));
    }
    return out;
}

static std::vector<float> gather_lp(const float* logits, const std::vector<int32_t>& acts, int rows, int vocab) {
    std::vector<float> out(rows);
    for (int r = 0; r < rows; ++r) {
        const float* row = logits + static_cast<size_t>(r) * vocab;
        float mx = row[0];
        for (int v = 1; v < vocab; ++v) if (row[v] > mx) mx = row[v];
        double z = 0.0;
        for (int v = 0; v < vocab; ++v) z += std::exp(static_cast<double>(row[v] - mx));
        int a = std::max(0, std::min(vocab - 1, acts[static_cast<size_t>(r)]));
        out[r] = static_cast<float>(static_cast<double>(row[a]) - (static_cast<double>(mx) + std::log(z)));
    }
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
    if (norm > max_norm && std::isfinite(norm)) {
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
    if (samples.empty()) return 0.0f;
    double tot = 0.0;
    for (const auto& s : samples) tot += lm.eval_ce_loss(s.ids, s.mask_prefix);
    return static_cast<float>(tot / static_cast<double>(samples.size()));
}

int main(int argc, char** argv) {
    std::string model_dir = "/tmp/qwen35_4b_q4";
    std::string data_dir = "/tmp/arabic_qwen35_data";
    std::string save_lora = "/tmp/qwen35_4b_arabic_orvex_lora.safetensors";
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
        else if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
        else if (a == "--cp-steps" && i + 1 < argc) cp_steps = std::stoi(argv[++i]);
        else if (a == "--sft-steps" && i + 1 < argc) sft_steps = std::stoi(argv[++i]);
        else if (a == "--rl-steps" && i + 1 < argc) rl_steps = std::stoi(argv[++i]);
        else if (a == "--lr-cp" && i + 1 < argc) lr_cp = std::stof(argv[++i]);
        else if (a == "--lr-sft" && i + 1 < argc) lr_sft = std::stof(argv[++i]);
        else if (a == "--lr-rl" && i + 1 < argc) lr_rl = std::stof(argv[++i]);
    }

    metal::initialize();
    RooflineRouter::set_policy(ORVX_BACKEND_METAL);

    auto t0 = Clock::now();
    qwen35::Qwen35LM lm;
    if (!lm.load_q4_dir(model_dir)) {
        std::cerr << "Failed to load Qwen3.5 Q4 model from " << model_dir << "\n";
        return 1;
    }
    double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cout << "====================================================================\n";
    std::cout << "  ORVEX QWEN3.5-4B ARABIC PIPELINE (CP -> SFT -> GRPO + ANTI-FORGET)\n";
    std::cout << "====================================================================\n";
    std::cout << "  Loaded Qwen3.5-4B Q4 (32L: 24 DeltaNet + 8 FullAttn) in "
              << std::fixed << std::setprecision(2) << load_s << "s | RSS=" << peak_rss_mb() << " MB\n";

    auto cp_train = load_token_file(data_dir + "/cp_train.tok");
    auto sft_train = load_token_file(data_dir + "/sft_train.tok");
    auto rl_prompts = load_token_file(data_dir + "/rl_train.tok");
    auto val_ar = load_token_file(data_dir + "/val_arabic.tok");
    auto val_en = load_token_file(data_dir + "/val_english_replay.tok");
    auto gen_prompts = load_token_file(data_dir + "/gen_prompts.tok");

    std::cout << "  Datasets: CP=" << cp_train.size() << " | SFT=" << sft_train.size()
              << " | RL=" << rl_prompts.size() << " | Val_AR=" << val_ar.size()
              << " | Val_EN(AntiForget)=" << val_en.size() << "\n";

    float base_ar = avg_val_loss(lm, val_ar);
    float base_en = avg_val_loss(lm, val_en);
    std::cout << "  [BASELINE]   Arabic_Val_Loss=" << std::setprecision(4) << base_ar
              << " | English_Math_Val_Loss=" << base_en
              << " | RSS=" << std::setprecision(1) << peak_rss_mb() << " MB\n";

    if (!gen_prompts.empty()) {
        std::ofstream gf(data_dir + "/gen_before.tok");
        for (const auto& p : gen_prompts) {
            auto out = lm.generate(p.ids, 32, 0.0f);
            for (size_t i = 0; i < out.size(); ++i) gf << (i ? " " : "") << out[i];
            gf << "\n";
        }
    }

    lm.inject_lora(rank, static_cast<float>(rank), 42);
    auto params = lm.lora_parameters();
    size_t lparams = 0;
    for (const auto& p : params) lparams += p.numel();
    std::cout << "  Injected QLoRA (rank=" << rank << ", alpha=" << rank << ", " << params.size()
              << " tensors, " << (lparams / 1e6) << "M trainable params, base INT4 frozen)\n";

    if (cp_steps > 0 && !cp_train.empty()) {
        std::cout << "\n--- STAGE 1: CONTINUED PRETRAINING (CP + 20% Anti-Forgetting Replay) ---\n";
        FusedAdamW opt(params, lr_cp, 0.9f, 0.999f, 1e-8f, 0.01f);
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
                          << " | RSS=" << peak_rss_mb() << " MB\n";
            }
        }
        float cp_ar = avg_val_loss(lm, val_ar);
        float cp_en = avg_val_loss(lm, val_en);
        std::cout << "  [AFTER CP]   Arabic_Val_Loss=" << std::setprecision(4) << cp_ar
                  << " (delta=" << (cp_ar - base_ar) << ")"
                  << " | English_Math_Val_Loss=" << cp_en
                  << " (delta=" << (cp_en - base_en) << ")\n";
    }

    if (sft_steps > 0 && !sft_train.empty()) {
        std::cout << "\n--- STAGE 2: SUPERVISED FINE-TUNING (SFT CIDAR Arabic + Replay) ---\n";
        FusedAdamW opt(params, lr_sft, 0.9f, 0.999f, 1e-8f, 0.01f);
        auto ts = Clock::now();
        size_t toks = 0;
        for (int s = 1; s <= sft_steps; ++s) {
            const auto& samp = sft_train[static_cast<size_t>((s - 1) % sft_train.size())];
            std::vector<int32_t> inp(samp.ids.begin(), samp.ids.end() - 1);
            std::vector<int32_t> tgt(samp.ids.begin() + 1, samp.ids.end());
            float warm = std::min(1.0f, static_cast<float>(s) / 4.0f);
            float cos_d = 0.2f + 0.8f * 0.5f * (1.0f + std::cos(3.14159265f * s / sft_steps));
            opt.set_lr(lr_sft * warm * cos_d);
            auto cp = scratch_arena().save();
            opt.zero_grad();
            float lv = 0.0f;
            Tensor logits = lm.forward_logits(inp);
            cross_entropy(logits, tgt, &lv).backward();
            float gn = clip_grad_norm(params, 1.0f);
            opt.step();
            scratch_arena().restore(cp);
            toks += inp.size();
            if (s == 1 || s == sft_steps || s % 5 == 0) {
                double el = std::chrono::duration<double>(Clock::now() - ts).count();
                std::cout << "  [SFT Step " << std::setw(2) << s << "/" << sft_steps << "]"
                          << " loss=" << std::setprecision(4) << lv
                          << " | gnorm=" << std::setprecision(2) << gn
                          << " | tok/s=" << std::setprecision(1) << (toks / std::max(1e-6, el))
                          << " | RSS=" << peak_rss_mb() << " MB\n";
            }
        }
        float sft_ar = avg_val_loss(lm, val_ar);
        float sft_en = avg_val_loss(lm, val_en);
        std::cout << "  [AFTER SFT]  Arabic_Val_Loss=" << std::setprecision(4) << sft_ar
                  << " (delta=" << (sft_ar - base_ar) << ")"
                  << " | English_Math_Val_Loss=" << sft_en
                  << " (delta=" << (sft_en - base_en) << ")\n";
    }

    if (rl_steps > 0 && !rl_prompts.empty()) {
        std::cout << "\n--- STAGE 3: REINFORCEMENT LEARNING (GRPO + Schulman KL Anti-Forgetting) ---\n";
        std::vector<std::vector<float>> frozen_ref_logits;
        frozen_ref_logits.reserve(std::min<size_t>(rl_steps, rl_prompts.size()));
        {
            NoGradGuard ng;
            for (size_t i = 0; i < std::min<size_t>(rl_steps, rl_prompts.size()); ++i) {
                auto cp = scratch_arena().save();
                const auto& samp = rl_prompts[i];
                std::vector<int32_t> inp(samp.ids.begin(), samp.ids.end() - 1);
                Tensor rlog = lm.forward_logits(inp);
                frozen_ref_logits.emplace_back(rlog.data(), rlog.data() + rlog.numel());
                scratch_arena().restore(cp);
            }
        }
        FusedAdamW opt(params, lr_rl, 0.9f, 0.999f, 1e-8f, 0.01f);
        for (int s = 1; s <= rl_steps; ++s) {
            size_t idx = static_cast<size_t>((s - 1) % frozen_ref_logits.size());
            const auto& samp = rl_prompts[idx];
            std::vector<int32_t> inp(samp.ids.begin(), samp.ids.end() - 1);
            std::vector<int32_t> tgt(samp.ids.begin() + 1, samp.ids.end());
            int S = static_cast<int>(inp.size());

            std::vector<int32_t> neg_act(static_cast<size_t>(S));
            for (int t = 0; t < S; ++t) {
                const float* row = frozen_ref_logits[idx].data() + static_cast<size_t>(t) * lm.config.vocab_size;
                int best1 = 0, best2 = 1;
                for (int v = 0; v < lm.config.vocab_size; ++v) {
                    if (row[v] > row[best1]) { best2 = best1; best1 = v; }
                    else if (v != best1 && row[v] > row[best2]) { best2 = v; }
                }
                neg_act[static_cast<size_t>(t)] = (best1 == tgt[static_cast<size_t>(t)]) ? best2 : best1;
            }

            auto cp = scratch_arena().save();
            opt.zero_grad();
            Tensor pol = lm.forward_logits(inp);
            auto old_pos = gather_lp(pol.data(), tgt, S, lm.config.vocab_size);
            auto ref_pos = gather_lp(frozen_ref_logits[idx].data(), tgt, S, lm.config.vocab_size);
            auto old_neg = gather_lp(pol.data(), neg_act, S, lm.config.vocab_size);
            auto ref_neg = gather_lp(frozen_ref_logits[idx].data(), neg_act, S, lm.config.vocab_size);

            std::vector<float> adv_pos(static_cast<size_t>(S), 0.7f);
            std::vector<float> adv_neg(static_cast<size_t>(S), -0.7f);
            float gl1 = 0.0f, kl1 = 0.0f, gl2 = 0.0f, kl2 = 0.0f;
            grpo_loss(pol, old_pos, ref_pos, tgt, adv_pos, 0.2f, kl_coef, &gl1, &kl1).backward();
            grpo_loss(pol, old_neg, ref_neg, neg_act, adv_neg, 0.2f, kl_coef, &gl2, &kl2).backward();
            float gn = clip_grad_norm(params, 0.5f);
            opt.step();
            scratch_arena().restore(cp);

            if (s == 1 || s == rl_steps || s % 5 == 0) {
                std::cout << "  [GRPO Step " << std::setw(2) << s << "/" << rl_steps << "]"
                          << " grpo_loss=" << std::setprecision(4) << 0.5f * (gl1 + gl2)
                          << " | kl=" << 0.5f * (kl1 + kl2)
                          << " | gnorm=" << std::setprecision(2) << gn
                          << " | RSS=" << std::setprecision(1) << peak_rss_mb() << " MB\n";
            }
        }
        float rl_ar = avg_val_loss(lm, val_ar);
        float rl_en = avg_val_loss(lm, val_en);
        std::cout << "  [AFTER GRPO] Arabic_Val_Loss=" << std::setprecision(4) << rl_ar
                  << " (delta=" << (rl_ar - base_ar) << ")"
                  << " | English_Math_Val_Loss=" << rl_en
                  << " (delta=" << (rl_en - base_en) << ")\n";
    }

    if (!gen_prompts.empty()) {
        std::ofstream gf(data_dir + "/gen_after.tok");
        for (const auto& p : gen_prompts) {
            auto out = lm.generate(p.ids, 32, 0.0f);
            for (size_t i = 0; i < out.size(); ++i) gf << (i ? " " : "") << out[i];
            gf << "\n";
        }
    }

    if (lm.save_lora(save_lora)) {
        std::cout << "  Saved trained Arabic Qwen3.5-4B LoRA adapter to: " << save_lora << "\n";
    }
    std::cout << "====================================================================\n";
    return 0;
}
