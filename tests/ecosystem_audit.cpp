#include "test_directory.hpp"
#include "orvex/distributed.hpp"
#include "orvex/hf_loader.hpp"
#include "orvex/io.hpp"
#include "orvex/tensor.hpp"
#include "orvex/vision.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace orvex;

static int g_pass = 0, g_fail = 0;

static void check(const char* name, double err, double tol) {
    bool ok = std::isfinite(err) && err <= tol;
    if (ok) ++g_pass; else ++g_fail;
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ")
              << std::left << std::setw(46) << name
              << " err=" << std::scientific << std::setprecision(2) << err << "\n" << std::fixed;
}

static double sum_sq_loss(const Tensor& t) {
    double s = 0.0;
    for (size_t i = 0; i < t.numel(); ++i) {
        double v = t.data()[i];
        s += 0.5 * v * v;
    }
    return s;
}

static void seed_sum_sq_grad(Tensor& t) {
    t.impl()->ensure_grad();
    for (size_t i = 0; i < t.numel(); ++i) t.grad()[i] = t.data()[i];
}

int main() {
    TestDirectory tmp;
    RooflineRouter::set_policy(ORVX_BACKEND_CPU);
    std::cout << "=== ORVEX 1 — ECOSYSTEM, DISTRIBUTED & MULTIMODAL AUDIT ===\n";

    {
        Tensor w1 = Tensor::randn({32, 64}, 1, 0.5f, false, true);
        Tensor w2 = Tensor::randn({8, 4, 3, 3}, 2, 0.5f, false, true);
        std::unordered_map<std::string, Tensor> out_map = {{"layer.weight", w1}, {"conv.weight", w2}};
        std::string path = tmp.path + "/orvex_roundtrip.safetensors";
        bool saved = io::save_safetensors(path, out_map);

        io::SafetensorsFile sf;
        bool opened = saved && sf.open(path);
        Tensor r1 = opened ? sf.load_tensor("layer.weight") : Tensor::zeros({32, 64});
        Tensor r2 = opened ? sf.load_tensor("conv.weight") : Tensor::zeros({8, 4, 3, 3});

        double e1 = 0.0, e2 = 0.0;
        for (size_t i = 0; i < w1.numel(); ++i) e1 = std::max(e1, std::fabs(static_cast<double>(w1.data()[i]) - r1.data()[i]));
        for (size_t i = 0; i < w2.numel(); ++i) e2 = std::max(e2, std::fabs(static_cast<double>(w2.data()[i]) - r2.data()[i]));
        check("Safetensors Write & mmap Read (2D Tensor)", e1, 0.0);
        check("Safetensors Write & mmap Read (4D Conv)", e2, 0.0);
    }

    {
        constexpr int W = 4;
        constexpr size_t N = 16384;
        constexpr int base_port = 29640;
        std::vector<std::vector<float>> bufs(W, std::vector<float>(N));
        std::vector<float> expected(N, 0.0f);
        for (int r = 0; r < W; ++r) {
            for (size_t i = 0; i < N; ++i) {
                float v = static_cast<float>((r + 1) * 0.25 + (i % 97) * 0.01);
                bufs[r][i] = v;
                expected[i] += v / static_cast<float>(W);
            }
        }
        std::vector<std::thread> workers;
        std::vector<double> rank_errs(W, 1e9);
        for (int r = 0; r < W; ++r) {
            workers.emplace_back([&, r]() {
                dist::ProcessGroup pg;
                if (!pg.init(r, W, "127.0.0.1", base_port)) return;
                if (!pg.all_reduce_avg(bufs[r].data(), N)) return;
                if (!pg.barrier()) return;
                double mx = 0.0;
                for (size_t i = 0; i < N; ++i) {
                    mx = std::max(mx, std::fabs(static_cast<double>(bufs[r][i]) - expected[i]));
                }
                rank_errs[r] = mx;
                pg.shutdown();
            });
        }
        for (auto& th : workers) th.join();
        double max_all = 0.0;
        for (double e : rank_errs) max_all = std::max(max_all, e);
        check("4-Rank Live TCP Ring-AllReduce (16K floats)", max_all, 1e-5);
    }

    {
        Tensor X = Tensor::randn({2, 3, 6, 6}, 10, 0.5f, true);
        Tensor W = Tensor::randn({4, 3, 3, 3}, 11, 0.3f, true);
        Tensor B = Tensor::randn({4}, 12, 0.2f, true);
        Tensor Y = nn::conv2d(X, W, B, 1, 1);
        seed_sum_sq_grad(Y);
        Y.backward();

        auto eval = [&]() { NoGradGuard ng; return sum_sq_loss(nn::conv2d(X, W, B, 1, 1)); };
        double eps = 1e-3, ex = 0, ew = 0, eb = 0;
        for (int i = 0; i < 12; ++i) {
            float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
            ex = std::max(ex, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
            float ow = W.data()[i]; W.data()[i] = ow + eps; lp = eval(); W.data()[i] = ow - eps; lm = eval(); W.data()[i] = ow;
            ew = std::max(ew, std::fabs((lp - lm) / (2 * eps) - W.grad()[i]));
        }
        for (int i = 0; i < 4; ++i) {
            float ob = B.data()[i]; B.data()[i] = ob + eps; double lp = eval(); B.data()[i] = ob - eps; double lm = eval(); B.data()[i] = ob;
            eb = std::max(eb, std::fabs((lp - lm) / (2 * eps) - B.grad()[i]));
        }
        check("Conv2D dInput vs Finite-Diff (Truth)", ex, 2e-3);
        check("Conv2D dWeight vs Finite-Diff (Truth)", ew, 2e-3);
        check("Conv2D dBias vs Finite-Diff (Truth)", eb, 2e-3);
    }

    {
        Tensor X = Tensor::randn({2, 4, 12}, 20, 0.5f, true);
        Tensor W = Tensor::randn({6, 4, 3}, 21, 0.3f, true);
        Tensor B = Tensor::randn({6}, 22, 0.2f, true);
        Tensor Y = nn::conv1d(X, W, B, 1, 1);
        seed_sum_sq_grad(Y);
        Y.backward();

        auto eval = [&]() { NoGradGuard ng; return sum_sq_loss(nn::conv1d(X, W, B, 1, 1)); };
        double eps = 1e-3, ex = 0, ew = 0;
        for (int i = 0; i < 12; ++i) {
            float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
            ex = std::max(ex, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
            float ow = W.data()[i]; W.data()[i] = ow + eps; lp = eval(); W.data()[i] = ow - eps; lm = eval(); W.data()[i] = ow;
            ew = std::max(ew, std::fabs((lp - lm) / (2 * eps) - W.grad()[i]));
        }
        check("Conv1D (Audio/SSM) dInput vs Finite-Diff", ex, 2e-3);
        check("Conv1D (Audio/SSM) dWeight vs Finite-Diff", ew, 2e-3);
    }

    {
        Tensor X = Tensor::randn({4, 16}, 30, 0.6f, true);
        Tensor G = Tensor::randn({16}, 31, 0.5f, true);
        Tensor B = Tensor::randn({16}, 32, 0.5f, true);
        Tensor Y = nn::layer_norm(X, G, B);
        seed_sum_sq_grad(Y);
        Y.backward();
        auto eval = [&]() { NoGradGuard ng; return sum_sq_loss(nn::layer_norm(X, G, B)); };
        double eps = 1e-3, ex = 0, eg = 0;
        for (int i = 0; i < 12; ++i) {
            float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
            ex = std::max(ex, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
            float og = G.data()[i]; G.data()[i] = og + eps; lp = eval(); G.data()[i] = og - eps; lm = eval(); G.data()[i] = og;
            eg = std::max(eg, std::fabs((lp - lm) / (2 * eps) - G.grad()[i]));
        }
        check("LayerNorm dX vs Finite-Diff (Truth)", ex, 2e-3);
        check("LayerNorm dGamma vs Finite-Diff (Truth)", eg, 2e-3);
    }

    {
        Tensor X = Tensor::randn({2, 8, 4, 4}, 40, 0.6f, true);
        Tensor G = Tensor::randn({8}, 41, 0.5f, true);
        Tensor B = Tensor::randn({8}, 42, 0.5f, true);
        Tensor Y = nn::group_norm(X, G, B, 4);
        seed_sum_sq_grad(Y);
        Y.backward();
        auto eval = [&]() { NoGradGuard ng; return sum_sq_loss(nn::group_norm(X, G, B, 4)); };
        double eps = 1e-3, ex = 0;
        for (int i = 0; i < 12; ++i) {
            float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
            ex = std::max(ex, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
        }
        check("GroupNorm (Diffusion/UNet) dX vs Finite-Diff", ex, 2e-3);
    }

    {
        Tensor img = Tensor::randn({4, 3, 8, 8}, 50, 0.5f, false, true);
        Tensor conv_w = Tensor::randn({8, 3, 3, 3}, 51, 0.2f, true, true);
        Tensor conv_b = Tensor::zeros({8}, true, true);
        Tensor gn_g = Tensor::ones({8}, true, true);
        Tensor gn_b = Tensor::zeros({8}, true, true);
        Tensor fc_w = Tensor::randn({8 * 4 * 4, 10}, 52, 0.1f, true, true);
        std::vector<int32_t> labels = {2, 5, 7, 1};
        FusedAdamW opt({conv_w, conv_b, gn_g, gn_b, fc_w}, 5e-3f);

        auto fwd_ce = [&](float& lv) {
            Tensor h = nn::conv2d(img, conv_w, conv_b, 1, 1);
            h = nn::group_norm(h, gn_g, gn_b, 4);
            h = nn::gelu(h);
            h = nn::avg_pool2d(h, 2, 2);
            h.impl()->shape = {4, 8 * 4 * 4};
            Tensor logits = matmul(h, fc_w);
            return cross_entropy(logits, labels, &lv);
        };

        float loss0 = 0, loss1 = 0;
        for (int s = 0; s < 25; ++s) {
            auto cp = scratch_arena().save();
            opt.zero_grad();
            float lv = 0;
            fwd_ce(lv).backward();
            if (s == 0) loss0 = lv;
            loss1 = lv;
            opt.step();
            scratch_arena().restore(cp);
        }
        check("End-to-End Vision CNN Training (Loss Drop)", (loss1 < loss0 * 0.2f) ? 0.0 : 1.0, 0.0);
        std::cout << "  Vision CNN Loss: " << std::setprecision(4) << loss0 << " -> " << loss1 << "\n";
    }

    {
        std::string hf_dir = tmp.path + "/orvex_hf_test";
        std::filesystem::create_directories(hf_dir);
        {
            std::ofstream cf(hf_dir + "/config.json");
            cf << "{\"model_type\":\"qwen2\",\"hidden_size\":128,\"intermediate_size\":512,"
                  "\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,"
                  "\"vocab_size\":1024,\"rms_norm_eps\":1e-6,\"rope_theta\":100000.0}";
        }
        {
            std::ofstream tf(hf_dir + "/tokenizer.json");
            tf << "{\"model\":{\"vocab\":{\"o\":0,\"r\":1,\"v\":2,\"e\":3,\"x\":4,\"or\":5,\"ve\":6,\"orve\":7,\"orvex\":8},"
                  "\"merges\":[\"o r\",\"v e\",\"or ve\",\"orve x\"]}}";
        }
        Tensor tw = Tensor::randn({128, 128}, 88, 0.2f, false, true);
        io::save_safetensors(hf_dir + "/model.safetensors", {{"model.layers.0.self_attn.q_proj.weight", tw}});

        hf::LoadedModel lm;
        bool ok_load = hf::load_pretrained_dir(hf_dir, lm);
        hf::BPETokenizer bpe;
        bool ok_bpe = bpe.load(hf_dir + "/tokenizer.json");
        auto ids = bpe.encode("orvex");
        std::string dec = bpe.decode(ids);

        check("HF Pretrained Dir (config + safetensors)", (ok_load && lm.config.hidden_size == 128 && lm.config.num_key_value_heads == 2) ? 0.0 : 1.0, 0.0);
        check("HF BPE Tokenizer (merges encode/decode)", (ok_bpe && ids.size() == 1 && ids[0] == 8 && dec == "orvex") ? 0.0 : 1.0, 0.0);
    }

    if (metal::initialize()) {
        Tensor X = Tensor::randn({8, 64}, 77, 0.6f);
        Tensor G = Tensor::randn({64}, 78, 0.5f);
        Tensor B = Tensor::randn({64}, 79, 0.5f);

        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        Tensor ln_c = nn::layer_norm(X, G, B);
        Tensor ge_c = nn::gelu(X);

        RooflineRouter::set_policy(ORVX_BACKEND_METAL);
        Tensor ln_m = nn::layer_norm(X, G, B);
        Tensor ge_m = nn::gelu(X);

        double eln = 0.0, ege = 0.0;
        for (size_t i = 0; i < X.numel(); ++i) {
            eln = std::max(eln, std::fabs(static_cast<double>(ln_c.data()[i]) - ln_m.data()[i]));
            ege = std::max(ege, std::fabs(static_cast<double>(ge_c.data()[i]) - ge_m.data()[i]));
        }
        check("Metal GPU LayerNorm vs CPU", eln, 1e-5);
        check("Metal GPU GELU vs CPU", ege, 1e-5);
    }

    std::cout << "SUMMARY: " << g_pass << " PASSED, " << g_fail << " FAILED\n";
    return g_fail == 0 ? 0 : 1;
}
