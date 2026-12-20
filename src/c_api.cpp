#include "orvex/abi.h"
#include "orvex/backends.hpp"
#include "orvex/graph.hpp"
#include "orvex/vision.hpp"
#include <cmath>
#include <cstring>
#include <vector>

extern "C" {

int orvex_init(void) {
    return orvex::metal::initialize() ? 1 : 0;
}

void orvex_device_name(char* out_buf, size_t max_len) {
    if (!out_buf || max_len == 0) return;
    auto info = orvex::metal::is_available() ? orvex::metal::device_info()
                                             : orvex::cpu::device_info();
    std::strncpy(out_buf, info.name, max_len - 1);
    out_buf[max_len - 1] = '\0';
}

int orvex_matmul_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return ORVX_ERR_INVALID;
    orvex::cpu::matmul_f32(A, B, C, M, N, K);
    return ORVX_OK;
}

int orvex_fused_swiglu_f32(const float* gate, const float* up, float* out, size_t n) {
    if (!gate || !up || !out) return ORVX_ERR_INVALID;
    orvex::cpu::fused_swiglu_f32(gate, up, out, n);
    return ORVX_OK;
}

int orvex_rms_norm_f32(const float* x, const float* weight, float* out,
                       int rows, int cols, float eps) {
    if (!x || !weight || !out) return ORVX_ERR_INVALID;
    orvex::cpu::rms_norm_f32(x, weight, out, rows, cols, eps);
    return ORVX_OK;
}

int orvex_causal_attention_f32(const float* Q, const float* K, const float* V, float* O,
                               int seq_len, int num_heads, int head_dim) {
    if (!Q || !K || !V || !O) return ORVX_ERR_INVALID;
    orvex::cpu::causal_attention_f32(Q, K, V, O, seq_len, num_heads, head_dim);
    return ORVX_OK;
}

int orvex_causal_attention_backward_f32(const float* Q, const float* K, const float* V,
                                        const float* dO, float* dQ, float* dK, float* dV,
                                        int seq_len, int num_heads, int head_dim) {
    if (!Q || !K || !V || !dO || !dQ || !dK || !dV) return ORVX_ERR_INVALID;
    orvex::cpu::causal_attention_backward_f32(Q, K, V, dO, dQ, dK, dV, seq_len, num_heads, head_dim);
    return ORVX_OK;
}

int orvex_apply_rope_f32(float* x, int seq_len, int num_heads, int head_dim, float theta) {
    if (!x || seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return ORVX_ERR_INVALID;
    orvex::cpu::apply_rope_f32(x, seq_len, num_heads, head_dim, theta);
    return ORVX_OK;
}

int orvex_apply_rope_backward_f32(float* dx, int seq_len, int num_heads, int head_dim, float theta) {
    if (!dx || seq_len <= 0 || num_heads <= 0 || head_dim <= 0) return ORVX_ERR_INVALID;
    orvex::cpu::apply_rope_backward_f32(dx, seq_len, num_heads, head_dim, theta);
    return ORVX_OK;
}

int orvex_layer_norm_f32(const float* x, const float* gamma, const float* beta,
                         float* out, int rows, int cols, float eps) {
    if (!x || !gamma || !beta || !out || rows <= 0 || cols <= 0) return ORVX_ERR_INVALID;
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
