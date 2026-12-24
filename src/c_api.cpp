#include "orvex/abi.h"
#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/graph.hpp"
#include "orvex/vision.hpp"
#include <cmath>
#include <cstring>
#include <vector>

extern "C" {

int orvex_init(void) {
    if (orvex::metal::initialize()) return 1;
    if (orvex::cuda::initialize()) return 1;
    if (orvex::hip::initialize()) return 1;
    return 0;
}

void orvex_device_name(char* out_buf, size_t max_len) {
    if (!out_buf || max_len == 0) return;
    orvx_device_info_t info{};
    if (orvex::metal::is_available()) info = orvex::metal::device_info();
    else if (orvex::cuda::is_available()) info = orvex::cuda::device_info();
    else if (orvex::hip::is_available()) info = orvex::hip::device_info();
    else info = orvex::cpu::device_info();
    std::strncpy(out_buf, info.name, max_len - 1);
    out_buf[max_len - 1] = '\0';
}

int orvex_matmul_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return ORVX_ERR_INVALID;
    size_t work = static_cast<size_t>(M) * N * K;
    if (orvex::metal::is_available() && work >= 32768 && M >= 8 && N >= 8 && K >= 8) {
        auto cp = orvex::scratch_arena().save();
        auto ba = orvex::scratch_arena().allocate(static_cast<size_t>(M) * K * sizeof(float));
        auto bb = orvex::scratch_arena().allocate(static_cast<size_t>(K) * N * sizeof(float));
        auto bc = orvex::scratch_arena().allocate(static_cast<size_t>(M) * N * sizeof(float));
        std::memcpy(ba.host_ptr, A, ba.size_bytes);
        std::memcpy(bb.host_ptr, B, bb.size_bytes);
        orvex::metal::matmul_f32(ba, bb, bc, M, N, K);
        std::memcpy(C, bc.host_ptr, bc.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    orvex::cpu::matmul_f32(A, B, C, M, N, K);
    return ORVX_OK;
}

int orvex_fused_swiglu_f32(const float* gate, const float* up, float* out, size_t n) {
    if (!gate || !up || !out) return ORVX_ERR_INVALID;
    if (orvex::metal::is_available() && n >= 4096 && (n & 3) == 0) {
        auto cp = orvex::scratch_arena().save();
        auto bg = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bu = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bg.host_ptr, gate, bg.size_bytes);
        std::memcpy(bu.host_ptr, up, bu.size_bytes);
        orvex::metal::fused_swiglu_f32(bg, bu, bo, n);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    orvex::cpu::fused_swiglu_f32(gate, up, out, n);
    return ORVX_OK;
}

int orvex_rms_norm_f32(const float* x, const float* weight, float* out,
                       int rows, int cols, float eps) {
    if (!x || !weight || !out) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(rows) * cols;
    if (orvex::metal::is_available() && n >= 4096) {
        auto cp = orvex::scratch_arena().save();
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bw = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        std::memcpy(bw.host_ptr, weight, bw.size_bytes);
        orvex::metal::rms_norm_f32(bx, bw, bo, rows, cols, eps);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    orvex::cpu::rms_norm_f32(x, weight, out, rows, cols, eps);
    return ORVX_OK;
}

int orvex_causal_attention_f32(const float* Q, const float* K, const float* V, float* O,
                               int seq_len, int num_heads, int head_dim) {
    if (!Q || !K || !V || !O) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(seq_len) * num_heads * head_dim;
    if (orvex::metal::is_available() && n >= 1024 && head_dim <= 1024) {
        auto cp = orvex::scratch_arena().save();
        auto bq = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bk = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bv = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bq.host_ptr, Q, bq.size_bytes);
        std::memcpy(bk.host_ptr, K, bk.size_bytes);
        std::memcpy(bv.host_ptr, V, bv.size_bytes);
        orvex::metal::causal_attention_f32(bq, bk, bv, bo, seq_len, num_heads, head_dim);
        std::memcpy(O, bo.host_ptr, bo.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    orvex::cpu::causal_attention_f32(Q, K, V, O, seq_len, num_heads, head_dim);
    return ORVX_OK;
}

int orvex_causal_attention_backward_f32(const float* Q, const float* K, const float* V,
                                        const float* dO, float* dQ, float* dK, float* dV,
                                        int seq_len, int num_heads, int head_dim) {
    if (!Q || !K || !V || !dO || !dQ || !dK || !dV) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(seq_len) * num_heads * head_dim;
    if (orvex::metal::is_available() && n >= 1024 && head_dim <= 1024) {
        auto cp = orvex::scratch_arena().save();
        auto bq = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bk = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bv = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdo = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdq = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdk = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdv = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bq.host_ptr, Q, bq.size_bytes);
        std::memcpy(bk.host_ptr, K, bk.size_bytes);
        std::memcpy(bv.host_ptr, V, bv.size_bytes);
        std::memcpy(bdo.host_ptr, dO, bdo.size_bytes);
        std::memcpy(bdq.host_ptr, dQ, bdq.size_bytes);
        std::memcpy(bdk.host_ptr, dK, bdk.size_bytes);
        std::memcpy(bdv.host_ptr, dV, bdv.size_bytes);
        orvex::metal::causal_attention_backward_f32(bq, bk, bv, bdo, bdq, bdk, bdv, seq_len, num_heads, head_dim);
        std::memcpy(dQ, bdq.host_ptr, bdq.size_bytes);
        std::memcpy(dK, bdk.host_ptr, bdk.size_bytes);
        std::memcpy(dV, bdv.host_ptr, bdv.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    orvex::cpu::causal_attention_backward_f32(Q, K, V, dO, dQ, dK, dV, seq_len, num_heads, head_dim);
    return ORVX_OK;
}

int orvex_apply_rope_f32(float* x, int seq_len, int num_heads, int head_dim, float theta) {
    if (!x || seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(seq_len) * num_heads * head_dim;
    if (orvex::metal::is_available() && n >= 4096 && (n & 3) == 0) {
        auto cp = orvex::scratch_arena().save();
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        orvex::metal::apply_rope_f32(bx, seq_len, num_heads, head_dim, theta);
        std::memcpy(x, bx.host_ptr, bx.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    orvex::cpu::apply_rope_f32(x, seq_len, num_heads, head_dim, theta);
    return ORVX_OK;
}

int orvex_apply_rope_backward_f32(float* dx, int seq_len, int num_heads, int head_dim, float theta) {
    if (!dx || seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(seq_len) * num_heads * head_dim;
    if (orvex::metal::is_available() && n >= 4096 && (n & 3) == 0) {
        auto cp = orvex::scratch_arena().save();
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, dx, bx.size_bytes);
        orvex::metal::apply_rope_backward_f32(bx, seq_len, num_heads, head_dim, theta);
        std::memcpy(dx, bx.host_ptr, bx.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    orvex::cpu::apply_rope_backward_f32(dx, seq_len, num_heads, head_dim, theta);
    return ORVX_OK;
}

int orvex_layer_norm_f32(const float* x, const float* gamma, const float* beta,
                         float* out, int rows, int cols, float eps) {
    if (!x || !gamma || !beta || !out || rows <= 0 || cols <= 0) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(rows) * cols;
    if (orvex::metal::is_available() && n >= 4096) {
        auto cp = orvex::scratch_arena().save();
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bg = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        auto bb = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        std::memcpy(bg.host_ptr, gamma, bg.size_bytes);
        std::memcpy(bb.host_ptr, beta, bb.size_bytes);
        orvex::metal::layer_norm_f32(bx, bg, bb, bo, rows, cols, eps);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        float* yr = out + static_cast<size_t>(r) * cols;
        float mean = 0.0f;
        for (int c = 0; c < cols; ++c) mean += xr[c];
        mean /= static_cast<float>(cols);
        float var = 0.0f;
        for (int c = 0; c < cols; ++c) { float d = xr[c] - mean; var += d * d; }
        float inv_std = 1.0f / std::sqrt(var / static_cast<float>(cols) + eps);
        for (int c = 0; c < cols; ++c) yr[c] = (xr[c] - mean) * inv_std * gamma[c] + beta[c];
    }
    return ORVX_OK;
}

int orvex_gelu_f32(const float* x, float* out, size_t n) {
    if (!x || !out) return ORVX_ERR_INVALID;
    if (orvex::metal::is_available() && n >= 4096) {
        auto cp = orvex::scratch_arena().save();
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        orvex::metal::gelu_f32(bx, bo, n);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
    }
    return ORVX_OK;
}

int orvex_conv2d_f32(const float* input, const float* weight, const float* bias, float* out,
                     int N, int C_in, int H, int W, int C_out, int KH, int KW, int stride, int padding) {
    if (!input || !weight || !out) return ORVX_ERR_INVALID;
    int OH = (H + 2 * padding - KH) / stride + 1;
    int OW = (W + 2 * padding - KW) / stride + 1;
    if (OH <= 0 || OW <= 0) return ORVX_ERR_INVALID;
    size_t out_n = static_cast<size_t>(N) * C_out * OH * OW;
    if (orvex::metal::is_available() && out_n >= 1024) {
        auto cp = orvex::scratch_arena().save();
        auto bi = orvex::scratch_arena().allocate(static_cast<size_t>(N) * C_in * H * W * sizeof(float));
        auto bw = orvex::scratch_arena().allocate(static_cast<size_t>(C_out) * C_in * KH * KW * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(out_n * sizeof(float));
        std::memcpy(bi.host_ptr, input, bi.size_bytes);
        std::memcpy(bw.host_ptr, weight, bw.size_bytes);
        orvx_buffer_t bb{};
        const orvx_buffer_t* b_ptr = nullptr;
        if (bias) {
            bb = orvex::scratch_arena().allocate(static_cast<size_t>(C_out) * sizeof(float));
            std::memcpy(bb.host_ptr, bias, bb.size_bytes);
            b_ptr = &bb;
        }
        orvex::metal::conv2d_f32(bi, bw, b_ptr, bo, N, C_in, H, W, C_out, KH, KW, stride, padding);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        orvex::scratch_arena().restore(cp);
        return ORVX_OK;
    }
    for (int n = 0; n < N; ++n) {
        for (int co = 0; co < C_out; ++co) {
            float bv = bias ? bias[co] : 0.0f;
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    float acc = bv;
                    for (int ci = 0; ci < C_in; ++ci) {
                        for (int kh = 0; kh < KH; ++kh) {
                            int ih = oh * stride - padding + kh;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < KW; ++kw) {
                                int iw = ow * stride - padding + kw;
                                if (iw < 0 || iw >= W) continue;
                                acc += input[((n * C_in + ci) * H + ih) * W + iw] *
                                       weight[((co * C_in + ci) * KH + kh) * KW + kw];
                            }
                        }
                    }
                    out[((n * C_out + co) * OH + oh) * OW + ow] = acc;
                }
            }
        }
    }
    return ORVX_OK;
}

int orvex_cross_entropy_f32(const float* logits, const int32_t* targets,
                            float* loss_out, int rows, int vocab_size) {
    if (!logits || !targets || !loss_out) return ORVX_ERR_INVALID;
    orvex::cpu::cross_entropy_f32(logits, targets, loss_out, nullptr, rows, vocab_size);
    return ORVX_OK;
}

int orvex_emit_kernel(int target_backend, char* out_src, size_t max_len) {
    if (!out_src || max_len == 0) return ORVX_ERR_INVALID;
    orvex::EGraphIR ir;
    auto g = ir.add_input({1024, 1024}, "gate");
    auto u = ir.add_input({1024, 1024}, "up");
    auto r = ir.add_input({1024, 1024}, "res");
    auto root = ir.add_op(orvex::OpKind::Add,
                          {ir.add_op(orvex::OpKind::Mul,
                                     {ir.add_op(orvex::OpKind::Silu, {g}, {1024, 1024}), u},
                                     {1024, 1024}),
                           r},
                          {1024, 1024});
    auto opt = ir.optimize(root);
    auto k = orvex::KernelCodegen::emit_fused_elementwise(
        ir, opt, static_cast<orvx_backend_t>(target_backend));
    std::strncpy(out_src, k.source_code.c_str(), max_len - 1);
    out_src[max_len - 1] = '\0';
    return ORVX_OK;
}

}
