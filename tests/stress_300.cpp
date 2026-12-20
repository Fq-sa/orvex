#include "orvex/abi.h"
#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/distributed.hpp"
#include "orvex/graph.hpp"
#include "orvex/hf_loader.hpp"
#include "orvex/io.hpp"
#include "orvex/tensor.hpp"
#include "orvex/vision.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" {
int orvex_init(void);
void orvex_device_name(char* out_buf, size_t max_len);
int orvex_matmul_f32(const float* A, const float* B, float* C, int M, int N, int K);
int orvex_fused_swiglu_f32(const float* gate, const float* up, float* out, size_t n);
int orvex_rms_norm_f32(const float* x, const float* weight, float* out, int rows, int cols, float eps);
int orvex_cross_entropy_f32(const float* logits, const int32_t* targets, float* loss_out, int rows, int vocab_size);
int orvex_emit_kernel(int target_backend, char* out_src, size_t max_len);
}

using namespace orvex;

static int g_pass = 0;
static int g_fail = 0;

static void expect(const std::string& name, bool cond) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cout << "  [FAIL] " << name << "\n";
    }
}

static bool all_finite(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}

static double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

int main() {
    bool has_metal = metal::initialize();
    std::cout << "=== ORVEX v0.1.2 — 330+ DIVERSE BUG-HUNTING & STRESS SUITE ===\n";

    {
        NoGradGuard ng;
        std::vector<std::tuple<int,int,int>> shapes = {
            {1,1,1}, {1,7,5}, {3,5,7}, {7,13,11}, {16,16,16}, {17,31,19},
            {32,64,48}, {64,32,17}, {13,128,33}, {64,64,64}, {9,15,27}, {5,1,33}
        };
        for (auto [M, N, K] : shapes) {
            auto cp = scratch_arena().save();
            Tensor A = Tensor::randn({M, K}, 100 + M * 7 + K, 0.3f);
            Tensor B = Tensor::randn({K, N}, 200 + N * 5 + K, 0.3f);
            Tensor C_cpu = Tensor::empty({M, N});
            Tensor C_mtl = Tensor::empty({M, N});
            std::vector<float> ref(M * N, 0.0f);
            for (int i = 0; i < M; ++i)
                for (int j = 0; j < N; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += static_cast<double>(A.data()[i * K + k]) * B.data()[k * N + j];
                    ref[i * N + j] = static_cast<float>(s);
                }
            cpu::matmul_f32(A.data(), B.data(), C_cpu.data(), M, N, K);
            expect("MatMul CPU [" + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K) + "]",
                   max_abs_diff(C_cpu.data(), ref.data(), M * N) < 1e-4);
            if (has_metal) {
                metal::matmul_f32(A.buffer(), B.buffer(), C_mtl.buffer(), M, N, K);
                expect("MatMul Metal [" + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K) + "]",
                       max_abs_diff(C_mtl.data(), ref.data(), M * N) < 1e-4);
            }
            scratch_arena().restore(cp);
        }
    }

    {
        NoGradGuard ng;
        std::vector<std::pair<int,int>> norm_shapes = {
            {1,4}, {1,7}, {3,15}, {4,33}, {8,64}, {16,128}, {5,257}, {12,512}
        };
        for (auto [R, C] : norm_shapes) {
            auto cp = scratch_arena().save();
            Tensor X = Tensor::randn({R, C}, 300 + R + C, 0.7f);
            Tensor W = Tensor::randn({C}, 350 + C, 0.5f);
            Tensor B = Tensor::randn({C}, 380 + C, 0.5f);

            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            Tensor r_c = rms_norm(X, W);
            Tensor l_c = nn::layer_norm(X, W, B);
            expect("RMSNorm CPU finite " + std::to_string(R) + "x" + std::to_string(C), all_finite(r_c.data(), R * C));
            expect("LayerNorm CPU finite " + std::to_string(R) + "x" + std::to_string(C), all_finite(l_c.data(), R * C));

            if (has_metal) {
                RooflineRouter::set_policy(ORVX_BACKEND_METAL);
                Tensor r_m = rms_norm(X, W);
                Tensor l_m = nn::layer_norm(X, W, B);
                expect("RMSNorm Metal==CPU " + std::to_string(R) + "x" + std::to_string(C),
                       max_abs_diff(r_c.data(), r_m.data(), R * C) < 1e-4);
                expect("LayerNorm Metal==CPU " + std::to_string(R) + "x" + std::to_string(C),
                       max_abs_diff(l_c.data(), l_m.data(), R * C) < 1e-4);
            }
            scratch_arena().restore(cp);
        }
        Tensor const_x = Tensor::ones({4, 32});
        Tensor g = Tensor::ones({32}), b = Tensor::zeros({32});
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        Tensor ln_const = nn::layer_norm(const_x, g, b);
        expect("LayerNorm constant input zero-var finite", all_finite(ln_const.data(), ln_const.numel()));
        Tensor gn_in = Tensor::ones({2, 8, 4, 4});
        Tensor gn_g = Tensor::ones({8}), gn_b = Tensor::zeros({8});
        Tensor gn_out = nn::group_norm(gn_in, gn_g, gn_b, 4);
        expect("GroupNorm constant input zero-var finite", all_finite(gn_out.data(), gn_out.numel()));
    }

    {
        std::vector<std::tuple<int,int,int>> attn_cfg = {
            {1, 1, 16}, {2, 2, 16}, {5, 2, 32}, {9, 4, 32},
            {16, 4, 64}, {17, 2, 64}, {8, 2, 128}, {6, 1, 256}
        };
        for (auto [S, H, D] : attn_cfg) {
            auto cp = scratch_arena().save();
            int DM = H * D;
            Tensor Q = Tensor::randn({S, DM}, 400 + S + D, 0.4f, true);
            Tensor K = Tensor::randn({S, DM}, 410 + S + D, 0.4f, true);
            Tensor V = Tensor::randn({S, DM}, 420 + S + D, 0.4f, true);
            Tensor W = Tensor::randn({DM, 8}, 430 + D, 0.2f, false);
            std::vector<int32_t> tgt(S, 1);

            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            Q.zero_grad(); K.zero_grad(); V.zero_grad();
            Tensor oc = causal_attention(Q, K, V, H);
            cross_entropy(matmul(oc, W), tgt).backward();
            std::vector<float> o_ref(oc.data(), oc.data() + S * DM);
            std::vector<float> dq_ref(Q.grad(), Q.grad() + S * DM);
            std::vector<float> dk_ref(K.grad(), K.grad() + S * DM);
            std::vector<float> dv_ref(V.grad(), V.grad() + S * DM);

            if (has_metal) {
                RooflineRouter::set_policy(ORVX_BACKEND_METAL);
                Q.zero_grad(); K.zero_grad(); V.zero_grad();
                metal::begin_graph();
                Tensor om = causal_attention(Q, K, V, H);
                cross_entropy(matmul(om, W), tgt).backward();
                metal::end_graph_and_sync();
                std::string tag = std::to_string(S) + "x" + std::to_string(H) + "x" + std::to_string(D);
                expect("FlashAttn Fwd " + tag, max_abs_diff(om.data(), o_ref.data(), S * DM) < 1e-4);
                expect("FlashAttn dQ " + tag, max_abs_diff(Q.grad(), dq_ref.data(), S * DM) < 5e-4);
                expect("FlashAttn dK " + tag, max_abs_diff(K.grad(), dk_ref.data(), S * DM) < 5e-4);
                expect("FlashAttn dV " + tag, max_abs_diff(V.grad(), dv_ref.data(), S * DM) < 5e-4);
            }
            scratch_arena().restore(cp);
        }
    }

    {
        NoGradGuard ng;
        std::vector<std::tuple<int,int,int>> rope_cfg = {
            {1,1,8}, {3,2,16}, {7,4,32}, {16,8,64}, {33,2,16}
        };
        for (auto [S, H, D] : rope_cfg) {
            auto cp = scratch_arena().save();
            int DM = H * D;
            Tensor X = Tensor::randn({S, DM}, 500 + S + D, 0.8f);
            double norm_before = 0.0;
            for (int i = 0; i < S * DM; ++i) norm_before += static_cast<double>(X.data()[i]) * X.data()[i];

            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            Tensor rc = apply_rope(X, H);
            double norm_after = 0.0;
            for (int i = 0; i < S * DM; ++i) norm_after += static_cast<double>(rc.data()[i]) * rc.data()[i];
            expect("RoPE norm preservation " + std::to_string(S) + "x" + std::to_string(D),
                   std::fabs(norm_before - norm_after) < 1e-3 * norm_before + 1e-4);

            std::vector<float> inv(rc.data(), rc.data() + S * DM);
            cpu::apply_rope_backward_f32(inv.data(), S, H, D);
            expect("RoPE inverse identity " + std::to_string(S) + "x" + std::to_string(D),
                   max_abs_diff(inv.data(), X.data(), S * DM) < 1e-4);

            if (has_metal && ((S * DM) & 3) == 0) {
                RooflineRouter::set_policy(ORVX_BACKEND_METAL);
                Tensor rm = apply_rope(X, H);
                expect("RoPE Metal==CPU " + std::to_string(S) + "x" + std::to_string(D),
                       max_abs_diff(rm.data(), rc.data(), S * DM) < 1e-4);
            }
            scratch_arena().restore(cp);
        }
    }

    {
        std::vector<float> scales = {0.0f, 1e-4f, 1.0f, 25.0f, 80.0f};
        for (float sc : scales) {
            for (int V : {4, 17, 64, 257}) {
                auto cp = scratch_arena().save();
                int R = 8;
                Tensor L = Tensor::randn({R, V}, 600 + V, sc == 0.0f ? 0.0f : sc, true);
                std::vector<int32_t> tgt(R);
                for (int r = 0; r < R; ++r) tgt[r] = r % V;
                RooflineRouter::set_policy(ORVX_BACKEND_CPU);
                float lc = 0.0f;
                L.zero_grad();
                cross_entropy(L, tgt, &lc).backward();
                expect("CE finite sc=" + std::to_string(static_cast<int>(sc)) + " V=" + std::to_string(V),
                       std::isfinite(lc) && lc >= 0.0f && all_finite(L.grad(), R * V));
                double sum_g = 0.0;
                for (int i = 0; i < R * V; ++i) sum_g += L.grad()[i];
                expect("CE grad sum==0 V=" + std::to_string(V), std::fabs(sum_g) < 1e-3);
                scratch_arena().restore(cp);
            }
        }
        std::vector<float> advs = {-10.0f, -1.0f, 0.0f, 1.0f, 10.0f};
        for (float a : advs) {
            auto cp = scratch_arena().save();
            Tensor L = Tensor::randn({6, 16}, 650, 2.0f, true);
            std::vector<int32_t> act = {0, 3, 7, 11, 15, 2};
            std::vector<float> old_lp(6, -3.0f), ref_lp(6, -2.5f), adv(6, a);
            float lv = 0, klv = 0;
            grpo_loss(L, old_lp, ref_lp, act, adv, 0.2f, 0.05f, &lv, &klv).backward();
            expect("GRPO finite adv=" + std::to_string(static_cast<int>(a)),
                   std::isfinite(lv) && std::isfinite(klv) && klv >= -1e-5f && all_finite(L.grad(), 96));
            scratch_arena().restore(cp);
        }
    }

    {
        NoGradGuard ng;
        std::vector<size_t> sizes = {1, 2, 3, 4, 5, 7, 17, 64, 127, 1001, 4096};
        for (size_t n : sizes) {
            auto cp = scratch_arena().save();
            Tensor g = Tensor::randn({static_cast<int64_t>(n)}, 700 + n, 2.0f);
            Tensor u = Tensor::randn({static_cast<int64_t>(n)}, 710 + n, 2.0f);
            Tensor oc = Tensor::empty({static_cast<int64_t>(n)});
            Tensor om = Tensor::empty({static_cast<int64_t>(n)});
            cpu::fused_swiglu_f32(g.data(), u.data(), oc.data(), n);
            if (has_metal) {
                metal::fused_swiglu_f32(g.buffer(), u.buffer(), om.buffer(), n);
                expect("SwiGLU odd/even size=" + std::to_string(n), max_abs_diff(oc.data(), om.data(), n) < 1e-4);
            }
            Tensor ac = Tensor::empty({static_cast<int64_t>(n)});
            Tensor am = Tensor::empty({static_cast<int64_t>(n)});
            cpu::add_f32(g.data(), u.data(), ac.data(), n);
            if (has_metal) {
                metal::add_f32(g.buffer(), u.buffer(), am.buffer(), n);
                expect("Add odd/even size=" + std::to_string(n), max_abs_diff(ac.data(), am.data(), n) < 1e-5);
            }
            Tensor gc = nn::gelu(g);
            expect("GELU finite size=" + std::to_string(n), all_finite(gc.data(), n));
            scratch_arena().restore(cp);
        }
    }

    {
        struct ConvCase { int N, Ci, H, W, Co, KH, KW, S, P; bool bias; };
        std::vector<ConvCase> cases = {
            {1, 1, 5, 5, 2, 3, 3, 1, 0, true},
            {2, 3, 7, 5, 4, 3, 3, 1, 1, true},
            {1, 2, 8, 6, 3, 3, 3, 2, 1, false},
            {2, 4, 9, 9, 2, 5, 5, 2, 2, true},
            {1, 3, 6, 6, 5, 1, 1, 1, 0, false},
            {2, 2, 5, 7, 3, 3, 1, 1, 0, true}
        };
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        for (size_t idx = 0; idx < cases.size(); ++idx) {
            auto c = cases[idx];
            auto cp = scratch_arena().save();
            Tensor X = Tensor::randn({c.N, c.Ci, c.H, c.W}, 800 + idx, 0.4f, true);
            Tensor W = Tensor::randn({c.Co, c.Ci, c.KH, c.KW}, 810 + idx, 0.3f, true);
            Tensor B = c.bias ? Tensor::randn({c.Co}, 820 + idx, 0.2f, true) : Tensor{};
            Tensor Y = nn::conv2d(X, W, B, c.S, c.P);
            Y.impl()->ensure_grad();
            for (size_t i = 0; i < Y.numel(); ++i) Y.grad()[i] = Y.data()[i];
            Y.backward();
            expect("Conv2D case " + std::to_string(idx) + " finite fwd+bwd",
                   all_finite(Y.data(), Y.numel()) && all_finite(X.grad(), X.numel()) && all_finite(W.grad(), W.numel()));

            auto eval = [&]() {
                NoGradGuard ng;
                Tensor o = nn::conv2d(X, W, B, c.S, c.P);
                double s = 0.0;
                for (size_t i = 0; i < o.numel(); ++i) s += 0.5 * o.data()[i] * o.data()[i];
                return s;
            };
            double eps = 1e-3, ex = 0.0, ew = 0.0;
            for (int i = 0; i < std::min<int>(8, static_cast<int>(X.numel())); ++i) {
                float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
                ex = std::max(ex, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
            }
            for (int i = 0; i < std::min<int>(8, static_cast<int>(W.numel())); ++i) {
                float ow = W.data()[i]; W.data()[i] = ow + eps; double lp = eval(); W.data()[i] = ow - eps; double lm = eval(); W.data()[i] = ow;
                ew = std::max(ew, std::fabs((lp - lm) / (2 * eps) - W.grad()[i]));
            }
            expect("Conv2D dX GradCheck case " + std::to_string(idx), ex < 2e-3);
            expect("Conv2D dW GradCheck case " + std::to_string(idx), ew < 2e-3);
            scratch_arena().restore(cp);
        }
    }

    {
        std::vector<std::vector<int64_t>> pshapes = {{64, 8}, {8, 64}, {16, 16}, {2, 2}, {32}, {7}};
        for (size_t idx = 0; idx < pshapes.size(); ++idx) {
            Tensor p1 = Tensor::randn(pshapes[idx], 900 + idx, 0.5f, true, true);
            Tensor p2 = Tensor::randn(pshapes[idx], 900 + idx, 0.5f, true, true);
            OrvexSCNO scno({p1}, 0.01f);
            FusedAdamW adam({p2}, 0.01f);
            for (int s = 0; s < 10; ++s) {
                p1.impl()->ensure_grad(); p2.impl()->ensure_grad();
                for (size_t i = 0; i < p1.numel(); ++i) {
                    float g = (s == 0) ? 0.0f : p1.data()[i];
                    p1.grad()[i] = g; p2.grad()[i] = g;
                }
                scno.step(); adam.step();
            }
            expect("OrvexSCNO stability shape " + std::to_string(idx), all_finite(p1.data(), p1.numel()));
            expect("FusedAdamW stability shape " + std::to_string(idx), all_finite(p2.data(), p2.numel()));
        }
    }

    {
        EGraphIR ir;
        auto a = ir.add_input({256}, "a");
        auto b = ir.add_input({256}, "b");
        auto c = ir.add_input({256}, "c");
        auto ab = ir.add_op(OpKind::Add, {a, b}, {256});
        auto ba = ir.add_op(OpKind::Add, {b, a}, {256});
        expect("EGraph commutative Add dedup", ab == ba);
        auto mab = ir.add_op(OpKind::Mul, {a, b}, {256});
        auto mba = ir.add_op(OpKind::Mul, {b, a}, {256});
        expect("EGraph commutative Mul dedup", mab == mba);

        auto root = ir.add_op(OpKind::Add, {ir.add_op(OpKind::Mul, {ir.add_op(OpKind::Silu, {a}, {256}), b}, {256}), c}, {256});
        RewriteStats st{};
        auto opt = ir.optimize(root, &st);
        expect("EGraph algebraic fusion count", st.algebraic_fusions >= 2);
        for (orvx_backend_t tgt : {ORVX_BACKEND_METAL, ORVX_BACKEND_CUDA, ORVX_BACKEND_HIP, ORVX_BACKEND_WGSL}) {
            auto k = KernelCodegen::emit_fused_elementwise(ir, opt, tgt);
            expect("Codegen target " + std::to_string(static_cast<int>(tgt)), k.source_code.size() > 100);
        }
    }

    {
        std::unordered_map<std::string, Tensor> m;
        for (int i = 0; i < 15; ++i) {
            m["w." + std::to_string(i)] = Tensor::randn({4, 8 + i}, 1100 + i, 0.5f, false, true);
        }
        std::string spath = "/tmp/orvex_15tensors.safetensors";
        expect("Safetensors save 15 tensors", io::save_safetensors(spath, m));
        io::SafetensorsFile sf;
        expect("Safetensors open 15 tensors", sf.open(spath) && sf.tensors.size() == 15);
        for (int i = 0; i < 15; ++i) {
            std::string k = "w." + std::to_string(i);
            Tensor loaded = sf.load_tensor(k);
            expect("Safetensors exact " + k, max_abs_diff(loaded.data(), m[k].data(), loaded.numel()) == 0.0);
        }
        bool threw = false;
        try { sf.load_tensor("nonexistent.key"); } catch (...) { threw = true; }
        expect("Safetensors missing key throws cleanly", threw);

        io::GgufFile gf;
        expect("GGUF rejects non-GGUF file", !gf.inspect(spath));
    }

    {
        auto cp0 = scratch_arena().save();
        size_t base_used = scratch_arena().bytes_used();
        for (int iter = 0; iter < 50; ++iter) {
            auto cp = scratch_arena().save();
            for (int k = 0; k < 4; ++k) {
                auto buf = scratch_arena().allocate(1024 + iter * 13 + k * 7);
                auto addr = reinterpret_cast<uintptr_t>(buf.host_ptr);
                if (iter < 10) expect("Arena 64B align " + std::to_string(iter) + "_" + std::to_string(k), (addr & 63) == 0);
            }
            scratch_arena().restore(cp);
        }
        expect("Arena zero leak after 200 allocs", scratch_arena().bytes_used() == base_used);
        scratch_arena().restore(cp0);
    }

    {
        std::vector<std::pair<int, size_t>> dcases = {{2, 1}, {2, 7}, {3, 1009}, {4, 4096}};
        int port_base = 29700;
        for (auto [W, N] : dcases) {
            std::vector<std::vector<float>> bufs(W, std::vector<float>(N));
            std::vector<float> exp_avg(N, 0.0f);
            for (int r = 0; r < W; ++r) {
                for (size_t i = 0; i < N; ++i) {
                    bufs[r][i] = static_cast<float>(r + 1) * 0.5f + static_cast<float>(i % 13) * 0.1f;
                    exp_avg[i] += bufs[r][i] / static_cast<float>(W);
                }
            }
            std::vector<std::thread> ths;
            std::vector<double> errs(W, 1e9);
            for (int r = 0; r < W; ++r) {
                ths.emplace_back([&, r]() {
                    dist::ProcessGroup pg;
                    if (!pg.init(r, W, "127.0.0.1", port_base)) return;
                    if (!pg.all_reduce_avg(bufs[r].data(), N)) return;
                    errs[r] = max_abs_diff(bufs[r].data(), exp_avg.data(), N);
                    pg.shutdown();
                });
            }
            for (auto& t : ths) t.join();
            double mx = 0.0;
            for (double e : errs) mx = std::max(mx, e);
            expect("Ring-AllReduce W=" + std::to_string(W) + " N=" + std::to_string(N), mx < 1e-4);
            port_base += W + 2;
        }
    }

    {
        struct Conv1Case { int N, Ci, L, Co, K, S, P; bool bias; };
        std::vector<Conv1Case> cases = {
            {1, 1, 7, 2, 3, 1, 0, true},
            {2, 3, 11, 4, 3, 1, 1, true},
            {1, 2, 10, 3, 3, 2, 1, false},
            {2, 4, 13, 2, 5, 2, 2, true},
            {1, 3, 9, 5, 1, 1, 0, false}
        };
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        for (size_t idx = 0; idx < cases.size(); ++idx) {
            auto c = cases[idx];
            auto cp = scratch_arena().save();
            Tensor X = Tensor::randn({c.N, c.Ci, c.L}, 1200 + idx, 0.4f, true);
            Tensor W = Tensor::randn({c.Co, c.Ci, c.K}, 1210 + idx, 0.3f, true);
            Tensor B = c.bias ? Tensor::randn({c.Co}, 1220 + idx, 0.2f, true) : Tensor{};
            Tensor Y = nn::conv1d(X, W, B, c.S, c.P);
            Y.impl()->ensure_grad();
            for (size_t i = 0; i < Y.numel(); ++i) Y.grad()[i] = Y.data()[i];
            Y.backward();
            expect("Conv1D case " + std::to_string(idx) + " finite",
                   all_finite(Y.data(), Y.numel()) && all_finite(X.grad(), X.numel()) && all_finite(W.grad(), W.numel()));
            auto eval = [&]() {
                NoGradGuard ng;
                Tensor o = nn::conv1d(X, W, B, c.S, c.P);
                double s = 0.0;
                for (size_t i = 0; i < o.numel(); ++i) s += 0.5 * o.data()[i] * o.data()[i];
                return s;
            };
            double eps = 1e-3, ex = 0.0, ew = 0.0;
            for (int i = 0; i < std::min<int>(8, static_cast<int>(X.numel())); ++i) {
                float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
                ex = std::max(ex, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
            }
            for (int i = 0; i < std::min<int>(8, static_cast<int>(W.numel())); ++i) {
                float ow = W.data()[i]; W.data()[i] = ow + eps; double lp = eval(); W.data()[i] = ow - eps; double lm = eval(); W.data()[i] = ow;
                ew = std::max(ew, std::fabs((lp - lm) / (2 * eps) - W.grad()[i]));
            }
            expect("Conv1D dX GradCheck " + std::to_string(idx), ex < 2e-3);
            expect("Conv1D dW GradCheck " + std::to_string(idx), ew < 2e-3);
            scratch_arena().restore(cp);
        }
    }

    {
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        std::vector<std::tuple<int,int,int,int,int,int>> pcases = {
            {1, 2, 4, 4, 2, 2}, {2, 3, 6, 6, 2, 2}, {1, 2, 5, 7, 3, 2}, {2, 1, 8, 8, 4, 4}
        };
        for (size_t idx = 0; idx < pcases.size(); ++idx) {
            auto [N, C, H, W, K, S] = pcases[idx];
            auto cp = scratch_arena().save();
            Tensor X = Tensor::randn({N, C, H, W}, 1300 + idx, 0.7f, true);
            Tensor Y = nn::avg_pool2d(X, K, S);
            Y.impl()->ensure_grad();
            for (size_t i = 0; i < Y.numel(); ++i) Y.grad()[i] = Y.data()[i];
            Y.backward();
            auto eval = [&]() {
                NoGradGuard ng;
                Tensor o = nn::avg_pool2d(X, K, S);
                double s = 0.0;
                for (size_t i = 0; i < o.numel(); ++i) s += 0.5 * o.data()[i] * o.data()[i];
                return s;
            };
            double eps = 1e-3, ex = 0.0;
            for (int i = 0; i < std::min<int>(12, static_cast<int>(X.numel())); ++i) {
                float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
                ex = std::max(ex, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
            }
            expect("AvgPool2D GradCheck " + std::to_string(idx), ex < 1e-3);
            scratch_arena().restore(cp);
        }
    }

    {
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        for (int n : {7, 16, 33, 64}) {
            auto cp = scratch_arena().save();
            Tensor X = Tensor::randn({n}, 1400 + n, 1.5f, true);
            Tensor R = nn::relu(X);
            R.impl()->ensure_grad();
            for (int i = 0; i < n; ++i) R.grad()[i] = R.data()[i];
            R.backward();
            double er = 0.0;
            for (int i = 0; i < n; ++i) {
                float expected = X.data()[i] > 0.0f ? X.data()[i] : 0.0f;
                er = std::max(er, static_cast<double>(std::fabs(X.grad()[i] - expected)));
            }
            expect("ReLU Bwd exact n=" + std::to_string(n), er < 1e-5);

            X.zero_grad();
            Tensor G = nn::gelu(X);
            G.impl()->ensure_grad();
            for (int i = 0; i < n; ++i) G.grad()[i] = G.data()[i];
            G.backward();
            auto eval = [&]() {
                NoGradGuard ng;
                Tensor o = nn::gelu(X);
                double s = 0.0;
                for (int i = 0; i < n; ++i) s += 0.5 * o.data()[i] * o.data()[i];
                return s;
            };
            double eps = 1e-3, eg = 0.0;
            for (int i = 0; i < std::min(10, n); ++i) {
                float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
                eg = std::max(eg, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
            }
            expect("GELU GradCheck n=" + std::to_string(n), eg < 2e-3);
            if (has_metal) {
                Tensor gm = Tensor::empty({n});
                metal::gelu_f32(X.buffer(), gm.buffer(), n);
                expect("GELU Metal==CPU n=" + std::to_string(n), max_abs_diff(G.data(), gm.data(), n) < 1e-4);
            }
            scratch_arena().restore(cp);
        }
    }

    if (has_metal) {
        NoGradGuard ng;
        for (int rows : {1, 3, 8, 17}) {
            for (int cols : {8, 32, 64, 128}) {
                auto cp = scratch_arena().save();
                Tensor X = Tensor::randn({rows, cols}, 1500 + rows + cols, 0.9f);
                Tensor G = Tensor::ones({cols});
                Tensor B = Tensor::zeros({cols});
                RooflineRouter::set_policy(ORVX_BACKEND_CPU);
                Tensor lc = nn::layer_norm(X, G, B);
                Tensor lm = Tensor::empty({rows, cols});
                metal::layer_norm_f32(X.buffer(), G.buffer(), B.buffer(), lm.buffer(), rows, cols, 1e-5f);
                expect("LayerNorm Metal==CPU " + std::to_string(rows) + "x" + std::to_string(cols),
                       max_abs_diff(lc.data(), lm.data(), rows * cols) < 2e-4);
                scratch_arena().restore(cp);
            }
        }
        for (int rows : {1, 5, 16}) {
            for (int hd : {16, 64, 128}) {
                auto cp = scratch_arena().save();
                Tensor gu = Tensor::randn({rows, 2 * hd}, 1600 + rows + hd, 0.8f);
                Tensor oc = Tensor::empty({rows, hd});
                Tensor om = Tensor::empty({rows, hd});
                for (int r = 0; r < rows; ++r) {
                    cpu::fused_swiglu_f32(gu.data() + r * 2 * hd, gu.data() + r * 2 * hd + hd, oc.data() + r * hd, hd);
                }
                metal::fused_split_swiglu_f32(gu.buffer(), om.buffer(), rows, hd);
                expect("SplitSwiGLU Fwd Metal==CPU " + std::to_string(rows) + "x" + std::to_string(hd),
                       max_abs_diff(oc.data(), om.data(), rows * hd) < 1e-4);

                Tensor dy = Tensor::randn({rows, hd}, 1650 + rows + hd, 0.5f);
                Tensor dgu_c = Tensor::zeros({rows, 2 * hd});
                Tensor dgu_m = Tensor::zeros({rows, 2 * hd});
                for (int r = 0; r < rows; ++r) {
                    cpu::fused_swiglu_backward_f32(gu.data() + r * 2 * hd, gu.data() + r * 2 * hd + hd,
                                                   dy.data() + r * hd,
                                                   dgu_c.data() + r * 2 * hd, dgu_c.data() + r * 2 * hd + hd, hd);
                }
                metal::fused_split_swiglu_backward_f32(gu.buffer(), dy.buffer(), dgu_m.buffer(), rows, hd);
                expect("SplitSwiGLU Bwd Metal==CPU " + std::to_string(rows) + "x" + std::to_string(hd),
                       max_abs_diff(dgu_c.data(), dgu_m.data(), rows * 2 * hd) < 2e-4);
                scratch_arena().restore(cp);
            }
        }
        for (auto [M, N, K] : std::vector<std::tuple<int,int,int>>{{8, 8, 8}, {16, 32, 16}, {32, 64, 32}}) {
            auto cp = scratch_arena().save();
            Tensor Af = Tensor::randn({M, K}, 1700 + M, 0.4f);
            Tensor Bf = Tensor::randn({K, N}, 1710 + N, 0.4f);
            Tensor Cf = Tensor::empty({M, N});
            cpu::matmul_f32(Af.data(), Bf.data(), Cf.data(), M, N, K);
            auto A16 = scratch_arena().allocate(M * K * sizeof(__fp16));
            auto B16 = scratch_arena().allocate(K * N * sizeof(__fp16));
            auto C16 = scratch_arena().allocate(M * N * sizeof(__fp16));
            auto* ap = static_cast<__fp16*>(A16.host_ptr);
            auto* bp = static_cast<__fp16*>(B16.host_ptr);
            auto* cp_h = static_cast<__fp16*>(C16.host_ptr);
            for (int i = 0; i < M * K; ++i) ap[i] = static_cast<__fp16>(Af.data()[i]);
            for (int i = 0; i < K * N; ++i) bp[i] = static_cast<__fp16>(Bf.data()[i]);
            metal::matmul_f16_native(A16, B16, C16, M, N, K);
            double mx = 0.0;
            for (int i = 0; i < M * N; ++i) mx = std::max(mx, std::fabs(static_cast<double>(cp_h[i]) - Cf.data()[i]));
            expect("Native FP16 MatMul " + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K), mx < 2e-2);
            scratch_arena().restore(cp);
        }
    }

    {
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        for (int D : {4, 16, 32}) {
            auto cp = scratch_arena().save();
            Tensor X = Tensor::randn({4, D}, 1800 + D, 0.5f, true);
            Tensor W1 = Tensor::randn({D, D}, 1810 + D, 0.3f, true);
            Tensor W2 = Tensor::randn({D, D}, 1820 + D, 0.3f, true);
            Tensor g = Tensor::ones({D}, true);
            Tensor y = add(matmul(X, W1), matmul(rms_norm(X, g), W2));
            y.impl()->ensure_grad();
            for (size_t i = 0; i < y.numel(); ++i) y.grad()[i] = y.data()[i];
            y.backward();
            auto eval = [&]() {
                NoGradGuard ng;
                Tensor o = add(matmul(X, W1), matmul(rms_norm(X, g), W2));
                double s = 0.0;
                for (size_t i = 0; i < o.numel(); ++i) s += 0.5 * o.data()[i] * o.data()[i];
                return s;
            };
            double eps = 2e-3, ex = 0.0;
            for (int i = 0; i < std::min<int>(10, static_cast<int>(X.numel())); ++i) {
                float ox = X.data()[i]; X.data()[i] = ox + eps; double lp = eval(); X.data()[i] = ox - eps; double lm = eval(); X.data()[i] = ox;
                double num = (lp - lm) / (2 * eps);
                double rel = std::fabs(num - X.grad()[i]) / std::max(1.0, std::fabs(num));
                ex = std::max(ex, rel);
            }
            expect("Autograd diamond fan-out GradCheck D=" + std::to_string(D), ex < 2e-3);
            scratch_arena().restore(cp);
        }
    }

    {
        ByteTokenizer bt;
        expect("ByteTokenizer empty", bt.encode("").empty() && bt.decode({}).empty());
        std::string all_bytes;
        for (int b = 0; b < 256; ++b) all_bytes.push_back(static_cast<char>(b));
        expect("ByteTokenizer 0x00..0xFF roundtrip", bt.decode(bt.encode(all_bytes)) == all_bytes);
        std::string ar = "اورفيكس مكدس ذكاء اصطناعي مفتوح المصدر";
        expect("ByteTokenizer Arabic UTF-8 roundtrip", bt.decode(bt.encode(ar)) == ar);

        hf::BPETokenizer bpe;
        bpe.init_from_vocab_and_merges(
            {{"a",0},{"b",1},{"c",2},{"ab",3},{"abc",4}},
            {{"a","b"},{"ab","c"}}
        );
        expect("BPETokenizer empty", bpe.encode("").empty());
        auto enc = bpe.encode("abcab");
        expect("BPETokenizer multi-merge", enc.size() == 2 && enc[0] == 4 && enc[1] == 3 && bpe.decode(enc) == "abcab");
    }

    {
        char dev[128] = {0};
        orvex_device_name(dev, sizeof(dev));
        expect("C ABI device name non-empty", std::strlen(dev) > 0);
        float a[16], b[16], c[16], w[4] = {1, 1, 1, 1};
        for (int i = 0; i < 16; ++i) { a[i] = 1.0f; b[i] = 2.0f; c[i] = 0.0f; }
        expect("C ABI matmul_f32", orvex_matmul_f32(a, b, c, 4, 4, 4) == ORVX_OK && std::fabs(c[0] - 8.0f) < 1e-4f);
        expect("C ABI matmul null rejects", orvex_matmul_f32(nullptr, b, c, 4, 4, 4) == ORVX_ERR_INVALID);
        expect("C ABI fused_swiglu_f32", orvex_fused_swiglu_f32(a, b, c, 16) == ORVX_OK && all_finite(c, 16));
        expect("C ABI rms_norm_f32", orvex_rms_norm_f32(a, w, c, 4, 4, 1e-6f) == ORVX_OK && all_finite(c, 16));
        int32_t tgts[4] = {0, 1, 2, 3};
        float loss = 0.0f;
        expect("C ABI cross_entropy_f32", orvex_cross_entropy_f32(c, tgts, &loss, 4, 4) == ORVX_OK && std::isfinite(loss));
        char ksrc[4096] = {0};
        expect("C ABI emit_kernel CUDA", orvex_emit_kernel(ORVX_BACKEND_CUDA, ksrc, sizeof(ksrc)) == ORVX_OK && std::strlen(ksrc) > 50);
    }

    std::cout << "====================================================================\n";
    std::cout << "  STRESS SUITE SUMMARY: " << g_pass << " PASSED, " << g_fail << " FAILED (Total=" << (g_pass + g_fail) << ")\n";
    std::cout << "====================================================================\n";
    return g_fail == 0 ? 0 : 1;
}
