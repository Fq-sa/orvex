#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/hf_model.hpp"
#include "orvex/tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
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

static std::vector<float> gather_logprobs(const float* logits, const std::vector<int32_t>& actions, int rows, int vocab) {
    std::vector<float> out(rows);
    for (int r = 0; r < rows; ++r) {
        const float* row = logits + static_cast<size_t>(r) * vocab;
        float mx = row[0];
        for (int v = 1; v < vocab; ++v) if (row[v] > mx) mx = row[v];
        double s = 0.0;
        for (int v = 0; v < vocab; ++v) s += std::exp(static_cast<double>(row[v] - mx));
        out[r] = static_cast<float>(static_cast<double>(row[actions[r]]) - (static_cast<double>(mx) + std::log(s)));
    }
    return out;
}

struct TrainConfig {
    std::string mode = "finetune";
    std::string optimizer = "scno";
    int layers = 6;
    int d_model = 512;
    int num_heads = 8;
    int d_ff = 2048;
    int vocab = 256;
    int lora_rank = 16;
    int seq_len = 128;
    int steps = 200;
    int warmup = 15;
    int log_every = 25;
    int group_size = 4;
    float lr = 1e-3f;
    float clip_eps = 0.2f;
    float kl_coef = 0.04f;
    std::string data_path;
    std::string save_path;
    std::string resume_path;
    std::string hf_dir;
    std::string prompt = "Orvex";
    int max_new_tokens = 24;
    float temperature = 0.0f;
};

struct TransformerLayer {
    Tensor rms1, wq, wk, wv, wo;
    Tensor rms2, w_gate, w_up, w_down;
    Tensor aq, bq, av, bv, ag, bg, ad, bd;
};

static const char* kDefaultCorpus =
    "Orvex is a zero-copy unified-memory tensor compiler and causal transformer training runtime built in C++20 and Metal 4. "
    "Modern deep learning systems suffer from memory fragmentation, Python dispatch bottlenecks, and proprietary vendor lock-in. "
    "By fusing algebraic expressions via an equality-saturation E-graph in microseconds, Orvex eliminates redundant memory round-trips. "
    "Unified page-aligned memory arenas allow CPU vector engines and GPU compute shaders to share physical pointers with zero copies. "
    "Causal FlashAttention computes exact scaled dot-product attention using online softmax without materializing quadratic score matrices. "
    "Rotary positional embeddings inject relative token geometry directly into query and key projections before attention computation. "
    "Spectral-Cautious Dual-EMA Newton-Schulz optimization removes singular-value spectral bias while gating misaligned gradient updates. "
    "Group Relative Policy Optimization normalizes rewards across candidate rollouts and constrains policy drift with a KL divergence penalty. "
    "Register-level 4-bit group quantization compresses four-billion parameter models into two gigabytes of unified memory without expansion. "
    "Dynamic driver loading for CUDA NVRTC and ROCm HIPRTC extends universal kernel code generation across heterogeneous accelerators. "
    "Every kernel is audited against double-precision reference mathematics and finite-difference gradient checks prior to release. ";

int main(int argc, char** argv) {
    TrainConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) cfg.mode = argv[++i];
        else if (a == "--opt" && i + 1 < argc) cfg.optimizer = argv[++i];
        else if (a == "--layers" && i + 1 < argc) cfg.layers = std::stoi(argv[++i]);
        else if (a == "--d-model" && i + 1 < argc) cfg.d_model = std::stoi(argv[++i]);
        else if (a == "--heads" && i + 1 < argc) cfg.num_heads = std::stoi(argv[++i]);
        else if (a == "--d-ff" && i + 1 < argc) cfg.d_ff = std::stoi(argv[++i]);
        else if (a == "--vocab" && i + 1 < argc) cfg.vocab = std::stoi(argv[++i]);
        else if (a == "--rank" && i + 1 < argc) cfg.lora_rank = std::stoi(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) cfg.seq_len = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) cfg.steps = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) cfg.warmup = std::stoi(argv[++i]);
        else if (a == "--log-every" && i + 1 < argc) cfg.log_every = std::stoi(argv[++i]);
        else if (a == "--group-size" && i + 1 < argc) cfg.group_size = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) cfg.lr = std::stof(argv[++i]);
        else if (a == "--clip-eps" && i + 1 < argc) cfg.clip_eps = std::stof(argv[++i]);
        else if (a == "--kl-coef" && i + 1 < argc) cfg.kl_coef = std::stof(argv[++i]);
        else if (a == "--data" && i + 1 < argc) cfg.data_path = argv[++i];
        else if (a == "--save" && i + 1 < argc) cfg.save_path = argv[++i];
        else if (a == "--resume" && i + 1 < argc) cfg.resume_path = argv[++i];
        else if (a == "--hf-dir" && i + 1 < argc) cfg.hf_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) cfg.prompt = argv[++i];
        else if (a == "--max-new-tokens" && i + 1 < argc) cfg.max_new_tokens = std::stoi(argv[++i]);
        else if (a == "--temperature" && i + 1 < argc) cfg.temperature = std::stof(argv[++i]);
    }

    metal::initialize();
    RooflineRouter::set_policy(ORVX_BACKEND_METAL);

    if (!cfg.hf_dir.empty()) {
        auto t_load0 = Clock::now();
        hf::TransformerLM lm;
        if (!lm.load_from_hf_dir(cfg.hf_dir)) {
            std::cerr << "Failed to load Hugging Face model dir: " << cfg.hf_dir << "\n";
            return 1;
        }
        double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
        std::cout << "Loaded HF model: " << lm.config.model_type
                  << " | layers=" << lm.config.num_hidden_layers
                  << " | hidden=" << lm.config.hidden_size
                  << " | heads=" << lm.config.num_attention_heads << ":" << lm.config.num_key_value_heads
                  << " | vocab=" << lm.config.vocab_size
                  << " | load_time=" << std::fixed << std::setprecision(2) << load_s << "s"
                  << " | rss=" << peak_rss_mb() << " MB\n";

        ByteTokenizer bt;
        std::string train_text = cfg.prompt;
        if (!cfg.data_path.empty()) {
            std::ifstream df(cfg.data_path);
            if (df) {
                std::string all((std::istreambuf_iterator<char>(df)), std::istreambuf_iterator<char>());
                if (!all.empty()) train_text = all;
            }
        }
        std::vector<int32_t> prompt_ids = lm.has_bpe ? lm.tokenizer.encode(train_text) : bt.encode(train_text);
        for (auto& id : prompt_ids) id = std::max(0, id % lm.config.vocab_size);
        if (cfg.mode == "generate") {
            auto out_ids = lm.generate(prompt_ids, cfg.max_new_tokens, cfg.temperature);
            std::string txt = lm.has_bpe ? lm.tokenizer.decode(out_ids) : bt.decode(out_ids);
            std::cout << txt << "\n";
            return 0;
        }
        lm.inject_lora(cfg.lora_rank, static_cast<float>(cfg.lora_rank * 2));
        auto params = lm.lora_parameters();
        OrvexSCNO opt(params, cfg.lr);
        size_t max_toks = std::min(prompt_ids.size(), static_cast<size_t>(cfg.seq_len + 1));
        std::vector<int32_t> inp(prompt_ids.begin(), prompt_ids.begin() + static_cast<ptrdiff_t>(max_toks - 1));
        std::vector<int32_t> tgt(prompt_ids.begin() + 1, prompt_ids.begin() + static_cast<ptrdiff_t>(max_toks));
        if (inp.empty()) { inp = {0}; tgt = {1 % lm.config.vocab_size}; }

        auto t_tr0 = Clock::now();
        for (int s = 1; s <= cfg.steps; ++s) {
            auto cp = scratch_arena().save();
            opt.zero_grad();
            float loss_val = 0.0f;
            Tensor logits = lm.forward_logits(inp);
            Tensor loss = cross_entropy(logits, tgt, &loss_val);
            loss.backward();
            opt.step();
            scratch_arena().restore(cp);
            if (s == 1 || s == cfg.steps || (cfg.log_every > 0 && s % cfg.log_every == 0)) {
                double el = std::chrono::duration<double>(Clock::now() - t_tr0).count();
                double tps = (static_cast<double>(s) * inp.size()) / std::max(1e-6, el);
                std::cout << "hf_lora step=" << s
                          << " loss=" << std::setprecision(4) << loss_val
                          << " tok/s=" << std::setprecision(1) << tps
                          << " rss=" << std::setprecision(1) << peak_rss_mb() << " MB\n";
            }
        }
        if (!cfg.save_path.empty()) lm.save_lora(cfg.save_path);
        return 0;
    }

    bool is_cp = (cfg.mode == "cp");
    bool is_ft = (cfg.mode == "finetune");
    bool is_rl = (cfg.mode == "rl");

    std::vector<TransformerLayer> layers(cfg.layers);
    std::vector<Tensor> trainable;
    size_t total_params = 0;
    size_t trainable_params = 0;
    uint64_t seed = 100;

    for (int i = 0; i < cfg.layers; ++i) {
        auto& L = layers[i];
        L.rms1   = Tensor::ones({cfg.d_model}, is_cp, true);
        L.wq     = Tensor::randn({cfg.d_model, cfg.d_model}, seed++, 0.02f, is_cp, true);
        L.wk     = Tensor::randn({cfg.d_model, cfg.d_model}, seed++, 0.02f, is_cp, true);
        L.wv     = Tensor::randn({cfg.d_model, cfg.d_model}, seed++, 0.02f, is_cp, true);
        L.wo     = Tensor::randn({cfg.d_model, cfg.d_model}, seed++, 0.02f, is_cp, true);
        L.rms2   = Tensor::ones({cfg.d_model}, is_cp, true);
        L.w_gate = Tensor::randn({cfg.d_model, cfg.d_ff}, seed++, 0.02f, is_cp, true);
        L.w_up   = Tensor::randn({cfg.d_model, cfg.d_ff}, seed++, 0.02f, is_cp, true);
        L.w_down = Tensor::randn({cfg.d_ff, cfg.d_model}, seed++, 0.02f, is_cp, true);

        total_params += L.rms1.numel() + L.wq.numel() + L.wk.numel() + L.wv.numel() +
                        L.wo.numel() + L.rms2.numel() + L.w_gate.numel() + L.w_up.numel() + L.w_down.numel();

        if (is_cp) {
            trainable.insert(trainable.end(), {L.rms1, L.wq, L.wk, L.wv, L.wo, L.rms2, L.w_gate, L.w_up, L.w_down});
            trainable_params += L.rms1.numel() + L.wq.numel() + L.wk.numel() + L.wv.numel() +
                                L.wo.numel() + L.rms2.numel() + L.w_gate.numel() + L.w_up.numel() + L.w_down.numel();
        }
        if (is_ft || is_rl) {
            L.aq = Tensor::randn({cfg.d_model, cfg.lora_rank}, seed++, 0.02f, true, true);
            L.bq = Tensor::zeros({cfg.lora_rank, cfg.d_model}, true, true);
            L.av = Tensor::randn({cfg.d_model, cfg.lora_rank}, seed++, 0.02f, true, true);
            L.bv = Tensor::zeros({cfg.lora_rank, cfg.d_model}, true, true);
            L.ag = Tensor::randn({cfg.d_model, cfg.lora_rank}, seed++, 0.02f, true, true);
            L.bg = Tensor::zeros({cfg.lora_rank, cfg.d_ff}, true, true);
            L.ad = Tensor::randn({cfg.d_ff, cfg.lora_rank}, seed++, 0.02f, true, true);
            L.bd = Tensor::zeros({cfg.lora_rank, cfg.d_model}, true, true);
            trainable.insert(trainable.end(), {L.aq, L.bq, L.av, L.bv, L.ag, L.bg, L.ad, L.bd});
            trainable_params += L.aq.numel() + L.bq.numel() + L.av.numel() + L.bv.numel() +
                                L.ag.numel() + L.bg.numel() + L.ad.numel() + L.bd.numel();
        }
    }

    Tensor embed_w = Tensor::randn({cfg.vocab, cfg.d_model}, seed++, 0.05f, false, true);
    Tensor lm_head = Tensor::randn({cfg.d_model, cfg.vocab}, seed++, 0.02f, true, true);
    total_params += embed_w.numel() + lm_head.numel();
    trainable.push_back(lm_head);
    trainable_params += lm_head.numel();

    if (!cfg.resume_path.empty()) {
        std::ifstream ifs(cfg.resume_path, std::ios::binary);
        char magic[8]{};
        ifs.read(magic, 8);
        uint32_t count = 0;
        ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
        for (uint32_t i = 0; i < count && i < trainable.size(); ++i) {
            uint64_t n = 0;
            ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
            if (n == trainable[i].numel()) {
                ifs.read(reinterpret_cast<char*>(trainable[i].data()), n * sizeof(float));
            }
        }
    }

    ByteTokenizer tok;
    std::string text = kDefaultCorpus;
    if (!cfg.data_path.empty()) {
        std::ifstream ifs(cfg.data_path, std::ios::binary);
        std::string file_text((std::istreambuf_iterator<char>(ifs)), {});
        if (!file_text.empty()) text = std::move(file_text);
    }
    auto all_ids = tok.encode(text);
    while (static_cast<int>(all_ids.size()) < cfg.seq_len * 4) {
        auto copy = all_ids;
        all_ids.insert(all_ids.end(), copy.begin(), copy.end());
    }
    size_t split_idx = (all_ids.size() * 4) / 5;

    auto make_batch = [&](size_t start, Tensor& X_out, std::vector<int32_t>& tgt_out) {
        tgt_out.resize(cfg.seq_len);
        for (int t = 0; t < cfg.seq_len; ++t) {
            size_t pos = (start + t) % (all_ids.size() - 1);
            int32_t in_id = all_ids[pos] % cfg.vocab;
            tgt_out[t] = all_ids[pos + 1] % cfg.vocab;
            std::memcpy(X_out.data() + static_cast<size_t>(t) * cfg.d_model,
                        embed_w.data() + static_cast<size_t>(in_id) * cfg.d_model,
                        cfg.d_model * sizeof(float));
        }
    };

    Tensor X_train = Tensor::empty({cfg.seq_len, cfg.d_model}, false, true);
    Tensor X_val = Tensor::empty({cfg.seq_len, cfg.d_model}, false, true);
    std::vector<int32_t> tgt_train, tgt_val;
    make_batch(split_idx, X_val, tgt_val);

    bool use_scno = (cfg.optimizer == "scno");
    std::unique_ptr<FusedAdamW> opt_adamw;
    std::unique_ptr<OrvexSCNO> opt_scno;
    if (use_scno) opt_scno = std::make_unique<OrvexSCNO>(trainable, cfg.lr);
    else opt_adamw = std::make_unique<FusedAdamW>(trainable, cfg.lr);

    auto forward_logits = [&](const Tensor& X_in, bool use_lora) {
        Tensor h = X_in;
        for (int i = 0; i < cfg.layers; ++i) {
            const auto& L = layers[i];
            Tensor n1 = rms_norm(h, L.rms1);
            Tensor q = matmul(n1, L.wq);
            Tensor k = matmul(n1, L.wk);
            Tensor v = matmul(n1, L.wv);
            if (use_lora) {
                q = add(q, matmul(matmul(n1, L.aq), L.bq));
                v = add(v, matmul(matmul(n1, L.av), L.bv));
            }
            q = apply_rope(q, cfg.num_heads);
            k = apply_rope(k, cfg.num_heads);
            Tensor attn_out = causal_attention(q, k, v, cfg.num_heads);
            h = add(h, matmul(attn_out, L.wo));

            Tensor n2 = rms_norm(h, L.rms2);
            Tensor gate = matmul(n2, L.w_gate);
            Tensor up = matmul(n2, L.w_up);
            if (use_lora) gate = add(gate, matmul(matmul(n2, L.ag), L.bg));
            Tensor act = fused_swiglu(gate, up);
            Tensor down = matmul(act, L.w_down);
            if (use_lora) down = add(down, matmul(matmul(act, L.ad), L.bd));
            h = add(h, down);
        }
        return matmul(h, lm_head);
    };

    auto eval_ce = [&](const Tensor& X_in, const std::vector<int32_t>& tgt) {
        NoGradGuard ng;
        auto cp = scratch_arena().save();
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        Tensor logits = forward_logits(X_in, is_ft || is_rl);
        float lv = 0.0f;
        cpu::cross_entropy_f32(logits.data(), tgt.data(), &lv, nullptr, cfg.seq_len, cfg.vocab);
        RooflineRouter::set_policy(ORVX_BACKEND_METAL);
        scratch_arena().restore(cp);
        return lv;
    };

    auto schedule_lr = [&](int step) {
        if (step < cfg.warmup) {
            return cfg.lr * static_cast<float>(step + 1) / static_cast<float>(std::max(1, cfg.warmup));
        }
        float prog = static_cast<float>(step - cfg.warmup) / static_cast<float>(std::max(1, cfg.steps - cfg.warmup));
        float cosine = 0.5f * (1.0f + std::cos(3.14159265f * prog));
        return cfg.lr * (0.1f + 0.9f * cosine);
    };

    std::cout << "Orvex Trainer | Mode=" << cfg.mode << " | Opt=" << cfg.optimizer
              << " | Params=" << std::fixed << std::setprecision(2) << (total_params / 1e6) << "M"
              << " (Trainable=" << (trainable_params / 1e6) << "M)"
              << " | Seq=" << cfg.seq_len << " | Steps=" << cfg.steps << "\n";

    std::mt19937 rng(42);
    auto t0 = Clock::now();

    if (is_rl) {
        make_batch(0, X_train, tgt_train);
        std::vector<float> frozen_ref_logits(static_cast<size_t>(cfg.seq_len) * cfg.vocab);
        {
            NoGradGuard ng;
            auto cp = scratch_arena().save();
            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            Tensor ref_logits = forward_logits(X_train, false);
            std::memcpy(frozen_ref_logits.data(), ref_logits.data(), frozen_ref_logits.size() * sizeof(float));
            RooflineRouter::set_policy(ORVX_BACKEND_METAL);
            scratch_arena().restore(cp);
        }

        for (int s = 0; s < cfg.steps; ++s) {
            float cur_lr = schedule_lr(s);
            if (use_scno) opt_scno->set_lr(cur_lr);
            else opt_adamw->set_lr(cur_lr);

            std::vector<std::vector<int32_t>> group_actions(cfg.group_size, std::vector<int32_t>(cfg.seq_len));
            std::vector<float> group_rewards(cfg.group_size, 0.0f);
            std::vector<float> old_lp_base;

            {
                NoGradGuard ng;
                auto cp = scratch_arena().save();
                RooflineRouter::set_policy(ORVX_BACKEND_CPU);
                Tensor base_logits = forward_logits(X_train, true);
                for (int g = 0; g < cfg.group_size; ++g) {
                    int correct = 0;
                    for (int t = 0; t < cfg.seq_len; ++t) {
                        const float* row = base_logits.data() + static_cast<size_t>(t) * cfg.vocab;
                        float mx = row[0];
                        for (int v = 1; v < cfg.vocab; ++v) if (row[v] > mx) mx = row[v];
                        std::vector<double> probs(cfg.vocab);
                        double z = 0.0;
                        for (int v = 0; v < cfg.vocab; ++v) {
                            probs[v] = std::exp(static_cast<double>(row[v] - mx));
                            z += probs[v];
                        }
                        if (g == 0) {
                            group_actions[g][t] = tgt_train[t];
                        } else {
                            std::discrete_distribution<int> dist(probs.begin(), probs.end());
                            group_actions[g][t] = dist(rng);
                        }
                        if (group_actions[g][t] == tgt_train[t]) ++correct;
                    }
                    group_rewards[g] = static_cast<float>(correct) / static_cast<float>(cfg.seq_len);
                }
                scratch_arena().restore(cp);
            }

            float mean_r = 0.0f;
            for (float r : group_rewards) mean_r += r;
            mean_r /= static_cast<float>(cfg.group_size);
            float var_r = 0.0f;
            for (float r : group_rewards) var_r += (r - mean_r) * (r - mean_r);
            float std_r = std::sqrt(var_r / static_cast<float>(cfg.group_size)) + 1e-6f;

            auto cp = scratch_arena().save();
            if (use_scno) opt_scno->zero_grad();
            else opt_adamw->zero_grad();

            float step_loss = 0.0f, step_kl = 0.0f;
            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            for (int g = 0; g < cfg.group_size; ++g) {
                float adv_val = (group_rewards[g] - mean_r) / std_r;
                std::vector<float> adv(cfg.seq_len, adv_val);
                Tensor pol_logits = forward_logits(X_train, true);
                auto old_lp = gather_logprobs(pol_logits.data(), group_actions[g], cfg.seq_len, cfg.vocab);
                auto r_lp = gather_logprobs(frozen_ref_logits.data(), group_actions[g], cfg.seq_len, cfg.vocab);
                float gl = 0.0f, gkl = 0.0f;
                Tensor loss = grpo_loss(pol_logits, old_lp, r_lp, group_actions[g], adv,
                                        cfg.clip_eps, cfg.kl_coef, &gl, &gkl);
                loss.backward();
                step_loss += gl / cfg.group_size;
                step_kl += gkl / cfg.group_size;
            }
            if (use_scno) opt_scno->step();
            else opt_adamw->step();
            scratch_arena().restore(cp);

            if (s == 0 || (s + 1) % cfg.log_every == 0 || s + 1 == cfg.steps) {
                float val_ce = eval_ce(X_val, tgt_val);
                std::cout << "  [GRPO Step " << std::setw(3) << (s + 1) << "]"
                          << " reward=" << std::setprecision(4) << mean_r
                          << " | grpo_loss=" << step_loss
                          << " | kl=" << step_kl
                          << " | val_ce=" << val_ce << "\n";
            }
        }
    } else {
        float val0 = eval_ce(X_val, tgt_val);
        std::cout << "  [Step   0] val_loss=" << std::setprecision(4) << val0
                  << " (val_ppl=" << std::setprecision(2) << std::exp(val0) << ")\n";

        for (int s = 0; s < cfg.steps; ++s) {
            float cur_lr = schedule_lr(s);
            if (use_scno) opt_scno->set_lr(cur_lr);
            else opt_adamw->set_lr(cur_lr);

            size_t batch_start = (static_cast<size_t>(s) * 37) % std::max<size_t>(1, split_idx - cfg.seq_len);
            make_batch(batch_start, X_train, tgt_train);

            auto cp = scratch_arena().save();
            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            if (use_scno) opt_scno->zero_grad();
            else opt_adamw->zero_grad();

            float tr_loss = 0.0f;
            Tensor logits = forward_logits(X_train, is_ft);
            Tensor loss = cross_entropy(logits, tgt_train, &tr_loss);
            loss.backward();
            if (use_scno) opt_scno->step();
            else opt_adamw->step();
            scratch_arena().restore(cp);

            if ((s + 1) % cfg.log_every == 0 || s + 1 == cfg.steps) {
                float vl = eval_ce(X_val, tgt_val);
                std::cout << "  [Step " << std::setw(3) << (s + 1) << "]"
                          << " train_loss=" << std::setprecision(4) << tr_loss
                          << " | val_loss=" << vl
                          << " (val_ppl=" << std::setprecision(2) << std::exp(vl) << ")\n";
            }
        }
    }

    auto t1 = Clock::now();
    double ms_step = std::chrono::duration<double, std::milli>(t1 - t0).count() / cfg.steps;
    double rss = peak_rss_mb();
    std::cout << "  Summary: " << std::setprecision(1) << ms_step << " ms/step | Peak RAM: "
              << rss << " MB (" << std::setprecision(2) << (rss / 1024.0) << " GB)\n";

    if (!cfg.save_path.empty()) {
        std::ofstream ofs(cfg.save_path, std::ios::binary);
        const char magic[8] = {'O','R','V','E','X','0','0','1'};
        ofs.write(magic, 8);
        uint32_t count = static_cast<uint32_t>(trainable.size());
        ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (const auto& t : trainable) {
            uint64_t n = t.numel();
            ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
            ofs.write(reinterpret_cast<const char*>(t.data()), n * sizeof(float));
        }
    }
    return 0;
}
