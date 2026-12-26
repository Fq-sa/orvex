#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/graph.hpp"
#include "orvex/tensor.hpp"

#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace orvex;

static int g_passed = 0;
static int g_failed = 0;

static void check(const char* name, double max_err, double tol) {
    bool ok = std::isfinite(max_err) && (max_err <= tol);
    if (ok) ++g_passed;
    else ++g_failed;
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ")
              << std::left << std::setw(48) << name
              << " err=" << std::scientific << std::setprecision(2) << max_err
              << "\n" << std::fixed;
}

static double max_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (!std::isfinite(d)) return INFINITY;
        if (d > m) m = d;
    }
    return m;
}

int main() {
    const bool has_metal = metal::initialize();
    if (!has_metal) std::cout << "[SKIP] Metal comparisons and JIT (no device)\n";
    std::cout << "=== ORVEX NUMERICAL & GRADIENT AUDIT ===\n";

    {
        constexpr int S = 16, H = 4, D = 32, DM = H * D;
        Tensor Q = Tensor::randn({S, DM}, 1, 0.5f, true);
        Tensor K = Tensor::randn({S, DM}, 2, 0.5f, true);
        Tensor V = Tensor::randn({S, DM}, 3, 0.5f, true);
        Tensor W = Tensor::randn({DM, 16}, 4, 0.3f, false);
        std::vector<int32_t> tgt(S);
        for (int i = 0; i < S; ++i) tgt[i] = (i * 5 + 3) % 16;

        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        Q.zero_grad(); K.zero_grad(); V.zero_grad();
        Tensor o_c = causal_attention(Q, K, V, H);
        Tensor l_c = matmul(o_c, W);
        float ce_c = 0.0f;
        cross_entropy(l_c, tgt, &ce_c).backward();
        std::vector<float> o_ref(o_c.data(), o_c.data() + S * DM);
        std::vector<float> dq_ref(Q.grad(), Q.grad() + S * DM);
        std::vector<float> dk_ref(K.grad(), K.grad() + S * DM);
        std::vector<float> dv_ref(V.grad(), V.grad() + S * DM);

        if (has_metal) {
            RooflineRouter::set_policy(ORVX_BACKEND_METAL);
            Q.zero_grad(); K.zero_grad(); V.zero_grad();
            metal::begin_graph();
            Tensor o_m = causal_attention(Q, K, V, H);
            Tensor l_m = matmul(o_m, W);
            cross_entropy(l_m, tgt).backward();
            metal::end_graph_and_sync();

            check("Causal FlashAttention Forward (Metal vs CPU)", max_diff(o_m.data(), o_ref.data(), S * DM), 1e-5);
            check("Causal FlashAttention Backward dQ (Metal vs CPU)", max_diff(Q.grad(), dq_ref.data(), S * DM), 1e-4);
            check("Causal FlashAttention Backward dK (Metal vs CPU)", max_diff(K.grad(), dk_ref.data(), S * DM), 1e-4);
            check("Causal FlashAttention Backward dV (Metal vs CPU)", max_diff(V.grad(), dv_ref.data(), S * DM), 1e-4);

        }
        double eps = 1e-3, fd_q = 0.0, fd_k = 0.0, fd_v = 0.0;
        auto eval_ce = [&]() {
            NoGradGuard ng;
            RooflineRouter::set_policy(ORVX_BACKEND_CPU);
            Tensor o = causal_attention(Q, K, V, H);
            Tensor l = matmul(o, W);
            float lv = 0.0f;
            cpu::cross_entropy_f32(l.data(), tgt.data(), &lv, nullptr, S, 16);
            return static_cast<double>(lv);
        };
        for (int idx = 0; idx < 12; ++idx) {
            float oq = Q.data()[idx];
            Q.data()[idx] = oq + eps; double lp = eval_ce();
            Q.data()[idx] = oq - eps; double lm = eval_ce();
            Q.data()[idx] = oq;
            fd_q = std::max(fd_q, std::fabs((lp - lm) / (2 * eps) - Q.grad()[idx]));

            float ok = K.data()[idx];
            K.data()[idx] = ok + eps; lp = eval_ce();
            K.data()[idx] = ok - eps; lm = eval_ce();
            K.data()[idx] = ok;
            fd_k = std::max(fd_k, std::fabs((lp - lm) / (2 * eps) - K.grad()[idx]));

            float ov = V.data()[idx];
            V.data()[idx] = ov + eps; lp = eval_ce();
            V.data()[idx] = ov - eps; lm = eval_ce();
            V.data()[idx] = ov;
            fd_v = std::max(fd_v, std::fabs((lp - lm) / (2 * eps) - V.grad()[idx]));
        }
        check("Causal FlashAttention dQ vs Finite-Diff", fd_q, 1e-3);
        check("Causal FlashAttention dK vs Finite-Diff", fd_k, 1e-3);
        check("Causal FlashAttention dV vs Finite-Diff", fd_v, 1e-3);
    }

    if (has_metal) {
        constexpr int R = 16, V = 64;
        Tensor L = Tensor::randn({R, V}, 10, 1.0f, true);
        std::vector<int32_t> tgt(R);
        for (int i = 0; i < R; ++i) tgt[i] = (i * 7 + 1) % V;

        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        L.zero_grad();
        float lc = 0.0f;
        cross_entropy(L, tgt, &lc).backward();
        std::vector<float> dl_c(L.grad(), L.grad() + R * V);

        RooflineRouter::set_policy(ORVX_BACKEND_METAL);
        L.zero_grad();
        float lm = 0.0f;
        cross_entropy(L, tgt, &lm).backward();
        check("CrossEntropy Loss Scalar (Metal vs CPU)", std::fabs(lc - lm), 1e-5);
        check("CrossEntropy dLogits (Metal vs CPU)", max_diff(L.grad(), dl_c.data(), R * V), 1e-5);
    }

    if (has_metal) {
        constexpr int M = 8, N = 32, K = 64;
        NoGradGuard ng;
        Tensor X = Tensor::randn({M, K}, 60, 0.5f);
        Tensor dY = Tensor::randn({M, N}, 61, 0.5f);
        Tensor Y_q4 = Tensor::empty({M, N});
        Tensor dX_q4 = Tensor::zeros({M, K});

        auto q_buf = persistent_arena().allocate(N * (K / 2));
        auto s_buf = persistent_arena().allocate(N * (K / 64) * 2);
        uint8_t* qp = static_cast<uint8_t*>(q_buf.host_ptr);
        uint16_t* sp = static_cast<uint16_t*>(s_buf.host_ptr);
        for (int n = 0; n < N; ++n) {
            sp[n] = 0x3400;
            for (int b = 0; b < K / 2; ++b) {
                uint8_t lo = static_cast<uint8_t>((n + b * 3) % 15);
                uint8_t hi = static_cast<uint8_t>((n * 2 + b + 5) % 15);
                qp[n * (K / 2) + b] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        std::vector<double> W(N * K);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                uint8_t pk = qp[n * (K / 2) + (k / 2)];
                int qv = ((k & 1) == 0 ? (pk & 0x0F) : (pk >> 4)) - 8;
                W[n * K + k] = static_cast<double>(qv) * 0.25;
            }
        std::vector<float> ref_y(M * N, 0.0f), ref_dx(M * K, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += X.data()[m * K + k] * W[n * K + k];
                ref_y[m * N + n] = static_cast<float>(s);
            }
            for (int k = 0; k < K; ++k) {
                double s = 0.0;
                for (int n = 0; n < N; ++n) s += dY.data()[m * N + n] * W[n * K + k];
                ref_dx[m * K + k] = static_cast<float>(s);
            }
        }
        metal::matmul_q4_f32(X.buffer(), q_buf, s_buf, Y_q4.buffer(), M, N, K);
        metal::matmul_q4_backward_dx_f32(dY.buffer(), q_buf, s_buf, dX_q4.buffer(), M, N, K);
        check("SIMD INT4 Q4 Forward (Metal vs FP64)", max_diff(Y_q4.data(), ref_y.data(), M * N), 1e-4);
        check("SIMD INT4 Q4 Backward dX (Metal vs FP64)", max_diff(dX_q4.data(), ref_dx.data(), M * K), 1e-4);
    }

    if (has_metal) {
        constexpr int N = 1024;
        NoGradGuard ng;
        EGraphIR ir;
        auto g_in = ir.add_input({N}, "g");
        auto u_in = ir.add_input({N}, "u");
        auto r_in = ir.add_input({N}, "r");
        auto root = ir.add_op(OpKind::Add, {ir.add_op(OpKind::Mul, {ir.add_op(OpKind::Silu, {g_in}, {N}), u_in}, {N}), r_in}, {N});
        auto opt = ir.optimize(root);
        auto msl = KernelCodegen::emit_fused_elementwise(ir, opt, ORVX_BACKEND_METAL);
        Tensor g = Tensor::randn({N}, 50, 1.0f);
        Tensor u = Tensor::randn({N}, 51, 1.0f);
        Tensor r = Tensor::randn({N}, 52, 1.0f);
        Tensor out = Tensor::empty({N});
        if (!metal::compile_and_dispatch_jit(msl, {g.buffer(), u.buffer(), r.buffer()}, out.buffer(), N)) return 1;
        std::vector<float> ref(N);
        for (int i = 0; i < N; ++i) {
            double gv = g.data()[i], uv = u.data()[i], rv = r.data()[i];
            ref[i] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv + rv);
        }
        check("E-Graph Live JIT MSL vs FP64", max_diff(out.data(), ref.data(), N), 1e-5);
    }

    {
        constexpr int S = 8, H = 4, D = 16, DM = H * D;
        Tensor X = Tensor::randn({S, DM}, 70, 0.5f, true);
        Tensor W = Tensor::randn({DM, 8}, 71, 0.3f, false);
        std::vector<int32_t> tgt(S, 2);
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        X.zero_grad();
        Tensor rx = apply_rope(X, H);
        Tensor lg = matmul(rx, W);
        cross_entropy(lg, tgt).backward();

        double eps = 1e-3, fd_err = 0.0;
        auto eval = [&]() {
            NoGradGuard ng;
            Tensor r = apply_rope(X, H);
            Tensor l = matmul(r, W);
            float lv = 0.0f;
            cpu::cross_entropy_f32(l.data(), tgt.data(), &lv, nullptr, S, 8);
            return static_cast<double>(lv);
        };
        for (int i = 0; i < 16; ++i) {
            float orig = X.data()[i];
            X.data()[i] = orig + eps; double lp = eval();
            X.data()[i] = orig - eps; double lm = eval();
            X.data()[i] = orig;
            fd_err = std::max(fd_err, std::fabs((lp - lm) / (2 * eps) - X.grad()[i]));
        }
        check("RoPE Backward vs Finite-Diff (Truth)", fd_err, 5e-4);
    }

    {
        constexpr int R = 8, V = 16;
        Tensor L = Tensor::randn({R, V}, 80, 0.7f, true);
        std::vector<int32_t> act = {1, 3, 5, 7, 2, 4, 6, 8};
        std::vector<float> old_lp(R, -2.5f), ref_lp(R, -2.7f), adv = {1.0f, -1.0f, 0.5f, -0.5f, 1.2f, -0.8f, 0.3f, -0.2f};
        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        L.zero_grad();
        grpo_loss(L, old_lp, ref_lp, act, adv, 0.2f, 0.04f).backward();

        double eps = 1e-3, fd_err = 0.0;
        auto eval = [&]() {
            float lv = 0.0f, klv = 0.0f;
            cpu::grpo_loss_f32(L.data(), old_lp.data(), ref_lp.data(), act.data(), adv.data(),
                               nullptr, &lv, &klv, R, V, 0.2f, 0.04f);
            return static_cast<double>(lv);
        };
        for (int i = 0; i < 16; ++i) {
            float orig = L.data()[i];
            L.data()[i] = orig + eps; double lp = eval();
            L.data()[i] = orig - eps; double lm = eval();
            L.data()[i] = orig;
            fd_err = std::max(fd_err, std::fabs((lp - lm) / (2 * eps) - L.grad()[i]));
        }
        check("GRPO Clipped+KL Backward vs Finite-Diff", fd_err, 5e-4);
    }

    if (has_metal) {
        constexpr int S = 8, H = 4, D = 16, DM = H * D;
        Tensor X = Tensor::randn({S, DM}, 90, 0.5f, true);
        Tensor W = Tensor::randn({DM, 8}, 91, 0.3f, false);
        std::vector<int32_t> tgt(S, 3);

        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        X.zero_grad();
        Tensor rc = apply_rope(X, H);
        cross_entropy(matmul(rc, W), tgt).backward();
        std::vector<float> y_c(rc.data(), rc.data() + S * DM);
        std::vector<float> dx_c(X.grad(), X.grad() + S * DM);

        RooflineRouter::set_policy(ORVX_BACKEND_METAL);
        X.zero_grad();
        metal::begin_graph();
        Tensor rm = apply_rope(X, H);
        cross_entropy(matmul(rm, W), tgt).backward();
        metal::end_graph_and_sync();

        check("GPU RoPE Forward (Metal vs CPU)", max_diff(rm.data(), y_c.data(), S * DM), 1e-5);
        check("GPU RoPE Backward (Metal vs CPU)", max_diff(X.grad(), dx_c.data(), S * DM), 1e-5);
    }

    if (has_metal) {
        constexpr int R = 16, H = 64;
        Tensor GU = Tensor::randn({R, H * 2}, 95, 0.6f, true);
        Tensor W = Tensor::randn({H, 8}, 96, 0.2f, false);
        std::vector<int32_t> tgt(R, 1);

        RooflineRouter::set_policy(ORVX_BACKEND_CPU);
        GU.zero_grad();
        Tensor oc = fused_split_swiglu(GU);
        cross_entropy(matmul(oc, W), tgt).backward();
        std::vector<float> y_c(oc.data(), oc.data() + R * H);
        std::vector<float> dgu_c(GU.grad(), GU.grad() + R * H * 2);

        RooflineRouter::set_policy(ORVX_BACKEND_METAL);
        GU.zero_grad();
        metal::begin_graph();
        Tensor om = fused_split_swiglu(GU);
        cross_entropy(matmul(om, W), tgt).backward();
        metal::end_graph_and_sync();

        check("Fused Split-SwiGLU Forward (Metal vs CPU)", max_diff(om.data(), y_c.data(), R * H), 1e-5);
        check("Fused Split-SwiGLU Backward (Metal vs CPU)", max_diff(GU.grad(), dgu_c.data(), R * H * 2), 1e-5);
    }

    std::cout << "SUMMARY: " << g_passed << " PASSED, " << g_failed << " FAILED\n";
    return g_failed == 0 ? 0 : 1;
}
