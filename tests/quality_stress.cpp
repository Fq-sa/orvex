#include "test_directory.hpp"
#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace orvex;

static bool all_finite(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

static double l2_norm(const float* p, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(p[i]) * p[i];
    return std::sqrt(s);
}

static float topk_accuracy(const float* logits, const std::vector<int32_t>& targets, int rows, int vocab, int k) {
    int hits = 0;
    for (int r = 0; r < rows; ++r) {
        const float* row = logits + static_cast<size_t>(r) * vocab;
        float tv = row[targets[r]];
        int greater = 0;
        for (int v = 0; v < vocab; ++v) {
            if (row[v] > tv) ++greater;
        }
        if (greater < k) ++hits;
    }
    return 100.0f * static_cast<float>(hits) / static_cast<float>(rows);
}

static std::vector<int32_t> load_large_corpus() {
    std::string combined;
    std::vector<std::string> files = {
        "README.md", "CMakeLists.txt", "include/orvex/abi.h",
        "include/orvex/arena.hpp", "include/orvex/graph.hpp",
        "include/orvex/backends.hpp", "include/orvex/tensor.hpp",
        "src/arena.cpp", "src/graph.cpp", "src/tensor.cpp"
    };
    for (const auto& f : files) {
        std::ifstream ifs(std::string(ORVEX_SOURCE_DIR) + "/" + f, std::ios::binary);
        if (!ifs) throw std::runtime_error("Missing audit corpus file " + f);
        {
            std::string s((std::istreambuf_iterator<char>(ifs)), {});
            combined += s + "\n";
        }
    }
    ByteTokenizer tok;
    return tok.encode(combined);
}

int main() try {
    TestDirectory tmp;
    metal::initialize();
    int passed = 0, failed = 0;
    auto report = [&](const char* name, bool ok, const std::string& detail) {
        if (ok) ++passed; else ++failed;
        std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << std::left << std::setw(44) << name << " | " << detail << "\n";
    };

    std::cout << "========================================================================\n";
    std::cout << "  ORVEX 1 — DEEP LONG-HORIZON QUALITY & NUMERICAL STABILITY AUDIT\n";
    std::cout << "========================================================================\n";

    {
        auto ids = load_large_corpus();
        size_t total_tok = ids.size();
        size_t split = (total_tok * 85) / 100;
        constexpr int kLayers = 4, kD = 256, kHeads = 4, kFF = 1024, kVocab = 256, kRank = 16, kSeq = 128;

        if (split <= kSeq + 1 || total_tok - split <= kSeq) {
            std::cerr << "Quality audit needs the source corpus in " << ORVEX_SOURCE_DIR << "\n";
            return 1;
        }
        struct L { Tensor r1, wq, wk, wv, wo, r2, wgu, wd, aq, bq, av, bv, agu, bgu, ad, bd; };
        std::vector<L> layers(kLayers);
        std::vector<Tensor> trainable;
        uint64_t seed = 1000;
        for (int i = 0; i < kLayers; ++i) {
            auto& l = layers[i];
            l.r1 = Tensor::ones({kD}, false, true);
            l.wq = Tensor::randn({kD, kD}, seed++, 0.02f, false, true);
            l.wk = Tensor::randn({kD, kD}, seed++, 0.02f, false, true);
            l.wv = Tensor::randn({kD, kD}, seed++, 0.02f, false, true);
            l.wo = Tensor::randn({kD, kD}, seed++, 0.02f, false, true);
            l.r2 = Tensor::ones({kD}, false, true);
            l.wgu = Tensor::randn({kD, kFF * 2}, seed++, 0.02f, false, true);
            l.wd = Tensor::randn({kFF, kD}, seed++, 0.02f, false, true);
            l.aq = Tensor::randn({kD, kRank}, seed++, 0.02f, true, true);
            l.bq = Tensor::zeros({kRank, kD}, true, true);
            l.av = Tensor::randn({kD, kRank}, seed++, 0.02f, true, true);
            l.bv = Tensor::zeros({kRank, kD}, true, true);
            l.agu = Tensor::randn({kD, kRank}, seed++, 0.02f, true, true);
            l.bgu = Tensor::zeros({kRank, kFF * 2}, true, true);
            l.ad = Tensor::randn({kFF, kRank}, seed++, 0.02f, true, true);
            l.bd = Tensor::zeros({kRank, kD}, true, true);
            trainable.insert(trainable.end(), {l.aq, l.bq, l.av, l.bv, l.agu, l.bgu, l.ad, l.bd});
        }
        Tensor emb = Tensor::randn({kVocab, kD}, seed++, 0.05f, false, true);
        Tensor head = Tensor::randn({kD, kVocab}, seed++, 0.02f, true, true);
        trainable.push_back(head);

        auto make_batch = [&](size_t offset, Tensor& X, std::vector<int32_t>& tgt) {
            tgt.resize(kSeq);
            for (int t = 0; t < kSeq; ++t) {
                size_t p = (offset + t) % (total_tok - 1);
                tgt[t] = ids[p + 1] % kVocab;
                std::memcpy(X.data() + static_cast<size_t>(t) * kD,
                            emb.data() + static_cast<size_t>(ids[p] % kVocab) * kD, kD * sizeof(float));
            }
        };

        auto forward = [&](const Tensor& X) {
            Tensor h = X;
            for (int i = 0; i < kLayers; ++i) {
                const auto& l = layers[i];
                Tensor n1 = rms_norm(h, l.r1);
                Tensor q = apply_rope(add(matmul(n1, l.wq), matmul(matmul(n1, l.aq), l.bq)), kHeads);
                Tensor k = apply_rope(matmul(n1, l.wk), kHeads);
                Tensor v = add(matmul(n1, l.wv), matmul(matmul(n1, l.av), l.bv));
                h = add(h, matmul(causal_attention(q, k, v, kHeads), l.wo));
                Tensor n2 = rms_norm(h, l.r2);
                Tensor gu = add(matmul(n2, l.wgu), matmul(matmul(n2, l.agu), l.bgu));
                Tensor act = fused_split_swiglu(gu);
                h = add(h, add(matmul(act, l.wd), matmul(matmul(act, l.ad), l.bd)));
            }
            return matmul(h, head);
        };

        Tensor Xtr = Tensor::empty({kSeq, kD}, false, true);
        Tensor Xval = Tensor::empty({kSeq, kD}, false, true);
        std::vector<int32_t> ytr, yval;
        make_batch(split, Xval, yval);

        auto eval_unseen = [&](float& out_loss, float& out_top1, float& out_top5) {
            NoGradGuard ng;
            auto cp = scratch_arena().save();
            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            Tensor logits = forward(Xval);
            cpu::cross_entropy_f32(logits.data(), yval.data(), &out_loss, nullptr, kSeq, kVocab);
            out_top1 = topk_accuracy(logits.data(), yval, kSeq, kVocab, 1);
            out_top5 = topk_accuracy(logits.data(), yval, kSeq, kVocab, 5);
            scratch_arena().restore(cp);
        };

        float val_loss_0 = 0, top1_0 = 0, top5_0 = 0;
        eval_unseen(val_loss_0, top1_0, top5_0);

        OrvexSCNO opt(trainable, 0.004f, 0.9f, 0.99f, 1.2f, 0.02f, 5);
        constexpr int kSteps = 500;
        bool nan_free = true;
        double max_wnorm = 0.0;
        float best_val_loss = val_loss_0;
        float best_top1 = top1_0, best_top5 = top5_0;

        for (int s = 0; s < kSteps; ++s) {
            float prog = static_cast<float>(s) / static_cast<float>(kSteps);
            float lr = (s < 30) ? (0.004f * (s + 1) / 30.0f) : (0.004f * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * prog))));
            opt.set_lr(lr);
            size_t off = (static_cast<size_t>(s) * 97) % (split - kSeq - 1);
            make_batch(off, Xtr, ytr);

            auto cp = scratch_arena().save();
            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            opt.zero_grad();
            float tl = 0.0f;
            Tensor logits = forward(Xtr);
            cross_entropy(logits, ytr, &tl).backward();
            opt.step();
            if (!std::isfinite(tl)) nan_free = false;
            scratch_arena().restore(cp);

            if ((s + 1) % 100 == 0) {
                float vl = 0, t1 = 0, t5 = 0;
                eval_unseen(vl, t1, t5);
                if (!std::isfinite(vl)) nan_free = false;
                if (vl < best_val_loss) { best_val_loss = vl; best_top1 = t1; best_top5 = t5; }
                for (const auto& p : trainable) {
                    if (!all_finite(p.data(), p.numel())) nan_free = false;
                    max_wnorm = std::max(max_wnorm, l2_norm(p.data(), p.numel()));
                }
                std::cout << "  [500-Step Real Corpus | Step " << std::setw(3) << (s + 1) << "]"
                          << " train_loss=" << std::fixed << std::setprecision(3) << tl
                          << " | UNSEEN_val_loss=" << vl
                          << " | Top1=" << std::setprecision(1) << t1 << "% | Top5=" << t5 << "%\n";
            }
        }

        report("500-Step Held-Out Byte Window",
               best_val_loss < val_loss_0 - 1.5f && best_top5 > top5_0 + 20.0f,
               "ValLoss " + std::to_string(val_loss_0).substr(0,4) + "->" + std::to_string(best_val_loss).substr(0,4) +
               " | Top1 " + std::to_string(top1_0).substr(0,4) + "%->" + std::to_string(best_top1).substr(0,4) +
               "% | Top5 " + std::to_string(top5_0).substr(0,4) + "%->" + std::to_string(best_top5).substr(0,4) + "%");
        report("500-Step Zero NaN/Inf & Weight Stability",
               nan_free && max_wnorm < 500.0,
               "all_finite=" + std::string(nan_free ? "YES" : "NO") + ", max_L2=" + std::to_string(max_wnorm).substr(0,5));

        std::string ckpt = tmp.path + "/orvex_test_ckpt.orvex";
        {
            std::ofstream ofs(ckpt, std::ios::binary);
            uint32_t cnt = static_cast<uint32_t>(trainable.size());
            ofs.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
            for (const auto& t : trainable) {
                uint64_t n = t.numel();
                ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
                ofs.write(reinterpret_cast<const char*>(t.data()), n * sizeof(float));
            }
        }
        float loss_before = 0, t1b = 0, t5b = 0;
        eval_unseen(loss_before, t1b, t5b);
        for (auto& t : trainable) std::memset(t.data(), 0, t.numel() * sizeof(float));
        {
            std::ifstream ifs(ckpt, std::ios::binary);
            uint32_t cnt = 0;
            ifs.read(reinterpret_cast<char*>(&cnt), sizeof(cnt));
            for (uint32_t i = 0; i < cnt; ++i) {
                uint64_t n = 0;
                ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
                ifs.read(reinterpret_cast<char*>(trainable[i].data()), n * sizeof(float));
            }
        }
        float loss_after = 0, t1a = 0, t5a = 0;
        eval_unseen(loss_after, t1a, t5a);
        report("Equal Loss After Weight Reload",
               std::fabs(loss_before - loss_after) == 0.0f,
               "diff=" + std::to_string(std::fabs(loss_before - loss_after)));
    }

    if (!metal::is_available()) std::cout << "  [SKIP] Metal accuracy and gradient parity (no device)\n";
#if defined(__APPLE__)
    if (metal::is_available()) {
        NoGradGuard ng;
        constexpr int M = 64, N = 256, K = 256;
        Tensor A = Tensor::randn({M, K}, 500, 0.1f);
        Tensor B = Tensor::randn({K, N}, 501, 0.1f);
        Tensor C32 = Tensor::empty({M, N});
        metal::matmul_f32(A.buffer(), B.buffer(), C32.buffer(), M, N, K);

        auto to_f16 = [](float f) -> uint16_t {
            __fp16 h = static_cast<__fp16>(f);
            uint16_t u;
            std::memcpy(&u, &h, 2);
            return u;
        };
        auto from_f16 = [](uint16_t u) -> float {
            __fp16 h;
            std::memcpy(&h, &u, 2);
            return static_cast<float>(h);
        };

        auto A16 = scratch_arena().allocate(M * K * 2);
        auto B16 = scratch_arena().allocate(K * N * 2);
        auto C16 = scratch_arena().allocate(M * N * 2);
        for (int i = 0; i < M * K; ++i) static_cast<uint16_t*>(A16.host_ptr)[i] = to_f16(A.data()[i]);
        for (int i = 0; i < K * N; ++i) static_cast<uint16_t*>(B16.host_ptr)[i] = to_f16(B.data()[i]);

        metal::matmul_f16_native(A16, B16, C16, M, N, K);
        double max_e = 0.0, mean_e = 0.0;
        for (int i = 0; i < M * N; ++i) {
            double e = std::fabs(static_cast<double>(C32.data()[i]) - from_f16(static_cast<uint16_t*>(C16.host_ptr)[i]));
            if (e > max_e) max_e = e;
            mean_e += e;
        }
        mean_e /= (M * N);
        report("Native FP16 GEMM Accuracy vs FP32",
               max_e < 2e-3 && mean_e < 3e-4,
               "max_err=" + std::to_string(max_e).substr(0,8) + ", mean_err=" + std::to_string(mean_e).substr(0,8));
    }

#endif
    if (metal::is_available()) {
        constexpr int kLayers = 8, kD = 64, kH = 4, kFF = 128, kS = 16, kV = 32;
        struct L { Tensor r1, wq, wk, wv, wo, r2, wgu, wd; };
        std::vector<L> Lc(kLayers), Lm(kLayers);
        uint64_t sd = 700;
        for (int i = 0; i < kLayers; ++i) {
            auto init_pair = [&](Tensor& a, Tensor& b, const std::vector<int64_t>& sh, float st) {
                a = Tensor::randn(sh, sd, st, true, true);
                b = Tensor::randn(sh, sd, st, true, true);
                ++sd;
            };
            Lc[i].r1 = Tensor::ones({kD}, true, true); Lm[i].r1 = Tensor::ones({kD}, true, true);
            Lc[i].r2 = Tensor::ones({kD}, true, true); Lm[i].r2 = Tensor::ones({kD}, true, true);
            init_pair(Lc[i].wq, Lm[i].wq, {kD, kD}, 0.05f);
            init_pair(Lc[i].wk, Lm[i].wk, {kD, kD}, 0.05f);
            init_pair(Lc[i].wv, Lm[i].wv, {kD, kD}, 0.05f);
            init_pair(Lc[i].wo, Lm[i].wo, {kD, kD}, 0.05f);
            init_pair(Lc[i].wgu, Lm[i].wgu, {kD, kFF * 2}, 0.05f);
            init_pair(Lc[i].wd, Lm[i].wd, {kFF, kD}, 0.05f);
        }
        Tensor X = Tensor::randn({kS, kD}, 900, 0.3f, false, true);
        Tensor Hc = Tensor::randn({kD, kV}, 901, 0.05f, true, true);
        Tensor Hm = Tensor::randn({kD, kV}, 901, 0.05f, true, true);
        std::vector<int32_t> tgt(kS);
        for (int i = 0; i < kS; ++i) tgt[i] = (i * 3 + 1) % kV;

        auto run_deep = [&](std::vector<L>& ls, Tensor& head, orvx_backend_t dev) {
            RooflineRouter::set_policy(dev);
            if (dev == ORVX_BACKEND_METAL) metal::begin_graph();
            Tensor h = X;
            for (int i = 0; i < kLayers; ++i) {
                Tensor n1 = rms_norm(h, ls[i].r1);
                Tensor q = apply_rope(matmul(n1, ls[i].wq), kH);
                Tensor k = apply_rope(matmul(n1, ls[i].wk), kH);
                Tensor v = matmul(n1, ls[i].wv);
                h = add(h, matmul(causal_attention(q, k, v, kH), ls[i].wo));
                Tensor n2 = rms_norm(h, ls[i].r2);
                Tensor act = fused_split_swiglu(matmul(n2, ls[i].wgu));
                h = add(h, matmul(act, ls[i].wd));
            }
            cross_entropy(matmul(h, head), tgt).backward();
            if (dev == ORVX_BACKEND_METAL) metal::end_graph_and_sync();
        };

        run_deep(Lc, Hc, ORVX_BACKEND_CPU);
        run_deep(Lm, Hm, ORVX_BACKEND_METAL);

        double max_grad_diff = 0.0;
        for (int i = 0; i < kLayers; ++i) {
            auto chk = [&](Tensor& a, Tensor& b) {
                for (size_t j = 0; j < a.numel(); ++j)
                    max_grad_diff = std::max(max_grad_diff, std::fabs(static_cast<double>(a.grad()[j]) - b.grad()[j]));
            };
            chk(Lc[i].wq, Lm[i].wq); chk(Lc[i].wk, Lm[i].wk); chk(Lc[i].wv, Lm[i].wv);
            chk(Lc[i].wo, Lm[i].wo); chk(Lc[i].wgu, Lm[i].wgu); chk(Lc[i].wd, Lm[i].wd);
            chk(Lc[i].r1, Lm[i].r1); chk(Lc[i].r2, Lm[i].r2);
        }
        report("8-Layer Full Transformer Grad (Metal vs CPU)",
               max_grad_diff < 1e-5,
               "max_err across all 64 tensors = " + std::to_string(max_grad_diff));
    }

    std::cout << "========================================================================\n";
    std::cout << "  DEEP QUALITY AUDIT SUMMARY: " << passed << " PASSED, " << failed << " FAILED\n";
    std::cout << "========================================================================\n";
    return failed == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
