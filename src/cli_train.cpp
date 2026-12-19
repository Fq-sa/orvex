#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/tensor.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace orvex;
using Clock = std::chrono::high_resolution_clock;

static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

struct TrainConfig {
    std::string mode = "finetune";
    std::string optimizer = "scno";
    int layers = 12;
    int d_model = 512;
    int num_heads = 8;
    int d_ff = 2048;
    int vocab = 256;
    int lora_rank = 16;
    int seq_len = 256;
    int steps = 15;
    float lr = 3e-4f;
    std::string data_path;
    std::string save_path;
};

struct TransformerLayer {
    Tensor rms1, wq, wk, wv, wo;
    Tensor rms2, w_gate, w_up, w_down;
    Tensor aq, bq, av, bv, ag, bg, ad, bd;
};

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
        else if (a == "--lr" && i + 1 < argc) cfg.lr = std::stof(argv[++i]);
        else if (a == "--data" && i + 1 < argc) cfg.data_path = argv[++i];
        else if (a == "--save" && i + 1 < argc) cfg.save_path = argv[++i];
    }

    metal::initialize();
    RooflineRouter::set_policy(ORVX_BACKEND_METAL);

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

    ByteTokenizer tok;
    std::string text = "Orvex is a zero-copy unified-memory tensor compiler and causal transformer training engine built in C++20 and Metal 4. ";
    if (!cfg.data_path.empty()) {
        std::ifstream ifs(cfg.data_path, std::ios::binary);
        std::string file_text((std::istreambuf_iterator<char>(ifs)), {});
        if (!file_text.empty()) text = std::move(file_text);
    }
    auto ids = tok.encode(text);

    Tensor X = Tensor::empty({cfg.seq_len, cfg.d_model}, false, true);
    std::vector<int32_t> targets(cfg.seq_len);
    for (int t = 0; t < cfg.seq_len; ++t) {
        int32_t in_id = ids[t % ids.size()] % cfg.vocab;
        int32_t tgt_id = ids[(t + 1) % ids.size()] % cfg.vocab;
        targets[t] = tgt_id;
        std::memcpy(X.data() + static_cast<size_t>(t) * cfg.d_model,
                    embed_w.data() + static_cast<size_t>(in_id) * cfg.d_model,
                    cfg.d_model * sizeof(float));
    }

    bool use_scno = (cfg.optimizer == "scno");
    std::unique_ptr<FusedAdamW> opt_adamw;
    std::unique_ptr<OrvexSCNO> opt_scno;
    if (use_scno) {
        opt_scno = std::make_unique<OrvexSCNO>(trainable, cfg.lr);
    } else {
        opt_adamw = std::make_unique<FusedAdamW>(trainable, cfg.lr);
    }

    auto forward_logits = [&](bool use_lora) {
        Tensor h = X;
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

    auto eval_ce = [&]() {
        NoGradGuard ng;
        auto cp = scratch_arena().save();
        metal::begin_graph();
        Tensor logits = forward_logits(is_ft || is_rl);
        metal::end_graph_and_sync();
        float loss_val = 0.0f;
        cpu::cross_entropy_f32(logits.data(), targets.data(), &loss_val, nullptr, cfg.seq_len, cfg.vocab);
        scratch_arena().restore(cp);
        return loss_val;
    };

    float loss_start = eval_ce();

    auto run_step = [&]() {
        auto cp = scratch_arena().save();
        metal::begin_graph();
        if (use_scno) opt_scno->zero_grad();
        else opt_adamw->zero_grad();
        Tensor logits = forward_logits(is_ft || is_rl);
        Tensor loss = cross_entropy(logits, targets);
        loss.backward();
        if (!use_scno) opt_adamw->step();
        metal::end_graph_and_sync();
        if (use_scno) opt_scno->step();
        scratch_arena().restore(cp);
    };

    auto t0 = Clock::now();
    for (int s = 0; s < cfg.steps; ++s) run_step();
    auto t1 = Clock::now();
    float loss_end = eval_ce();

    double ms_step = std::chrono::duration<double, std::milli>(t1 - t0).count() / cfg.steps;
    double tok_s = (cfg.seq_len * 1000.0) / ms_step;
    double rss = peak_rss_mb();

    std::cout << "Orvex Trainer | Mode=" << cfg.mode << " | Opt=" << cfg.optimizer
              << " | Params=" << std::fixed << std::setprecision(2) << (total_params / 1e6) << "M"
              << " (Trainable=" << (trainable_params / 1e6) << "M)"
              << " | Seq=" << cfg.seq_len << "\n";
    std::cout << "  Speed: " << ms_step << " ms/step (" << std::setprecision(1) << tok_s << " tok/s)"
              << " | Peak RAM: " << rss << " MB (" << std::setprecision(2) << (rss / 1024.0) << " GB)\n";
    std::cout << "  Cross-Entropy Loss: " << std::setprecision(4) << loss_start << " -> " << loss_end
              << " (decreased=" << (loss_end < loss_start ? "YES" : "NO") << ")\n";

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
