#include "orvex/abi.h"
#include "orvex/backends.hpp"
#include "orvex/graph.hpp"
#include <cstring>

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
