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

    FusedAdamW opt(params, lr_cp, 0.9f, 0.999f, 1e-8f, 0.01f);

    if (cp_steps > 0 && !cp_train.empty()) {
        std::cout << "\n--- STAGE 1: CONTINUED PRETRAINING (CP + 20% Anti-Forgetting Replay) ---\n";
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
        std::cout << "\n--- STAGE 2: SUPERVISED FINE-TUNING (SFT CIDAR Arabic + Replay, Assistant-Only Masking) ---\n";
        auto ts = Clock::now();
        size_t toks = 0;
        for (int s = 1; s <= sft_steps; ++s) {
            const auto& samp = sft_train[static_cast<size_t>((s - 1) % sft_train.size())];
            std::vector<int32_t> inp(samp.ids.begin(), samp.ids.end() - 1);
            std::vector<int32_t> tgt(samp.ids.begin() + 1, samp.ids.end());
            int S_len = static_cast<int>(inp.size());
            int V = lm.config.vocab_size;
            int start = std::max(0, std::min(S_len - 1, samp.mask_prefix));
            float warm = std::min(1.0f, static_cast<float>(s) / 4.0f);
            float cos_d = 0.2f + 0.8f * 0.5f * (1.0f + std::cos(3.14159265f * s / sft_steps));
            opt.set_lr(lr_sft * warm * cos_d);
            auto cp = scratch_arena().save();
            opt.zero_grad();
            Tensor logits = lm.forward_logits(inp);
            logits.impl()->ensure_grad();
            std::memset(logits.grad(), 0, logits.numel() * sizeof(float));
            int valid_rows = std::max(1, S_len - start);
            double tot_l = 0.0;
            for (int r = start; r < S_len; ++r) {
                const float* row = logits.data() + static_cast<size_t>(r) * V;
                float* drow = logits.grad() + static_cast<size_t>(r) * V;
                float mx = row[0];
                for (int v = 1; v < V; ++v) if (row[v] > mx) mx = row[v];
                double sum_e = 0.0;
                for (int v = 0; v < V; ++v) sum_e += std::exp(static_cast<double>(row[v] - mx));
                int t = std::max(0, std::min(V - 1, tgt[static_cast<size_t>(r)]));
                tot_l += (static_cast<double>(mx) + std::log(sum_e)) - static_cast<double>(row[t]);
                double inv_s = 1.0 / sum_e;
                float inv_r = 1.0f / static_cast<float>(valid_rows);
                for (int v = 0; v < V; ++v) {
                    float pr = static_cast<float>(std::exp(static_cast<double>(row[v] - mx)) * inv_s);
                    drow[v] = (pr - (v == t ? 1.0f : 0.0f)) * inv_r;
                }
            }
            float lv = static_cast<float>(tot_l / static_cast<double>(valid_rows));
            logits.backward();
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
        std::cout << "\n--- STAGE 3: REINFORCEMENT LEARNING (Real Group-Rollout GRPO + Schulman KL) ---\n";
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
        opt.set_lr(lr_rl);
        std::mt19937 rng(42);
        constexpr int G = 4;
        constexpr int kInnerEpochs = 2;
        const int V = lm.config.vocab_size;

        for (int s = 1; s <= rl_steps; ++s) {
            size_t idx = static_cast<size_t>((s - 1) % frozen_ref_logits.size());
            const auto& samp = rl_prompts[idx];
            std::vector<int32_t> inp(samp.ids.begin(), samp.ids.end() - 1);
            std::vector<int32_t> tgt(samp.ids.begin() + 1, samp.ids.end());
            int S = static_cast<int>(inp.size());

            std::vector<std::vector<int32_t>> group_acts(G, std::vector<int32_t>(S));
            std::vector<std::vector<float>> group_old_lp(G);
            std::vector<std::vector<float>> group_ref_lp(G);
            std::vector<float> group_rewards(G, 0.0f);

            {
                NoGradGuard ng;
                auto cp = scratch_arena().save();
                Tensor base_log = lm.forward_logits(inp);
                for (int g = 0; g < G; ++g) {
                    int correct = 0;
                    for (int t = 0; t < S; ++t) {
                        const float* row = base_log.data() + static_cast<size_t>(t) * V;
                        std::vector<std::pair<float, int32_t>> top;
                        top.reserve(32);
                        for (int v = 0; v < V; ++v) {
                            if (top.size() < 32) {
                                top.push_back({row[v], v});
                                if (top.size() == 32) std::make_heap(top.begin(), top.end(), std::greater<>());
                            } else if (row[v] > top.front().first) {
                                std::pop_heap(top.begin(), top.end(), std::greater<>());
                                top.back() = {row[v], v};
                                std::push_heap(top.begin(), top.end(), std::greater<>());
                            }
                        }
                        float mx = top[0].first;
                        for (auto& kv : top) if (kv.first > mx) mx = kv.first;
                        std::vector<double> probs(top.size());
                        for (size_t k = 0; k < top.size(); ++k) probs[k] = std::exp(static_cast<double>(top[k].first - mx));
                        std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
                        int32_t act = top[dist(rng)].second;
                        group_acts[g][static_cast<size_t>(t)] = act;
                        if (act == tgt[static_cast<size_t>(t)]) ++correct;
                    }
                    group_rewards[g] = static_cast<float>(correct) / static_cast<float>(std::max(1, S));
                    group_old_lp[g] = gather_lp(base_log.data(), group_acts[g], S, V);
                    group_ref_lp[g] = gather_lp(frozen_ref_logits[idx].data(), group_acts[g], S, V);
                }
                scratch_arena().restore(cp);
            }

            float mean_r = 0.0f;
            for (float r : group_rewards) mean_r += r;
            mean_r /= static_cast<float>(G);
            float var_r = 0.0f;
            for (float r : group_rewards) var_r += (r - mean_r) * (r - mean_r);
            float std_r = std::sqrt(var_r / static_cast<float>(G)) + 1e-6f;

            float step_loss = 0.0f, step_kl = 0.0f, gn = 0.0f;
            for (int ep = 0; ep < kInnerEpochs; ++ep) {
                auto cp = scratch_arena().save();
                opt.zero_grad();
                step_loss = 0.0f;
                step_kl = 0.0f;
                for (int g = 0; g < G; ++g) {
                    float adv_val = (group_rewards[g] - mean_r) / std_r;
                    std::vector<float> adv(static_cast<size_t>(S), adv_val / static_cast<float>(G));
                    Tensor pol = lm.forward_logits(inp);
                    float gl = 0.0f, gkl = 0.0f;
                    grpo_loss(pol, group_old_lp[g], group_ref_lp[g], group_acts[g], adv, 0.2f, kl_coef, &gl, &gkl).backward();
                    step_loss += gl / static_cast<float>(G);
                    step_kl += gkl / static_cast<float>(G);
                }
                gn = clip_grad_norm(params, 0.5f);
                opt.step();
                scratch_arena().restore(cp);
            }

            if (s == 1 || s == rl_steps || s % 5 == 0) {
                std::cout << "  [GRPO Step " << std::setw(2) << s << "/" << rl_steps << "]"
                          << " reward=" << std::setprecision(4) << mean_r
                          << " | grpo_loss=" << step_loss
                          << " | kl=" << step_kl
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
