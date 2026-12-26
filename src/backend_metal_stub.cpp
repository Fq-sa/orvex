#include "orvex/backends.hpp"
#include <cstring>
#include <stdexcept>

namespace orvex {
namespace metal {

bool initialize() { return false; }
bool is_available() { return false; }
void* wrap_zero_copy_buffer(void*, size_t) { return nullptr; }
void release_metal_buffer(void*) {}
orvx_device_info_t device_info() {
    orvx_device_info_t info{};
    info.backend = ORVX_BACKEND_METAL;
    std::strncpy(info.name, "Metal unavailable", sizeof(info.name) - 1);
    return info;
}
void begin_graph() {}
void end_graph_and_sync() {}
bool in_graph() { return false; }
bool compile_and_dispatch_jit(const KernelCodegen::GeneratedKernel&, const std::vector<orvx_buffer_t>&, const orvx_buffer_t&, size_t) { return false; }
// A direct call to a missing kernel must never appear to have produced data.
[[noreturn]] static void unavailable() {
    throw std::runtime_error("Metal was disabled at build time");
}
void matmul_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int, bool, bool, float) { unavailable(); }
void matmul_f16_native(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int, bool, bool, float) { unavailable(); }
void fused_split_swiglu_f16(const orvx_buffer_t&, const orvx_buffer_t&, int, int) { unavailable(); }
void add_f16(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void gelu_f32(const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void gelu_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void relu_f32(const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void relu_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void scale_f32(const orvx_buffer_t&, const orvx_buffer_t&, float, size_t) { unavailable(); }
void scale_add_inplace_f32(const orvx_buffer_t&, const orvx_buffer_t&, float, size_t) { unavailable(); }
void sigmoid_mul_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void sigmoid_mul_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t*, const orvx_buffer_t*, size_t) { unavailable(); }
void layer_norm_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, float) { unavailable(); }
void layer_norm_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t*, const orvx_buffer_t*, const orvx_buffer_t*, int, int, float) { unavailable(); }
void grpo_loss_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t*, int, int, float, float) { unavailable(); }
void q4_embed_lookup_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int) { unavailable(); }
void deltanet_conv1d_silu_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int) { unavailable(); }
void deltanet_conv1d_silu_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int) { unavailable(); }
void head_rms_norm_partial_rope_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int, int, float, float) { unavailable(); }
void head_rms_norm_partial_rope_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int, int, float) { unavailable(); }
void gated_deltanet_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int, int, int, float) { unavailable(); }
void gated_deltanet_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t*, const orvx_buffer_t*, const orvx_buffer_t*, const orvx_buffer_t*, int, int, int, int, int, float) { unavailable(); }
void conv2d_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t*, const orvx_buffer_t&, int, int, int, int, int, int, int, int, int) { unavailable(); }
void conv2d_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t*, const orvx_buffer_t*, const orvx_buffer_t*, int, int, int, int, int, int, int, int, int) { unavailable(); }
void apply_rope_f32(const orvx_buffer_t&, int, int, int, float) { unavailable(); }
void apply_rope_backward_f32(const orvx_buffer_t&, int, int, int, float) { unavailable(); }
void fused_split_swiglu_f32(const orvx_buffer_t&, const orvx_buffer_t&, int, int) { unavailable(); }
void fused_split_swiglu_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int) { unavailable(); }
void matmul_q4_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int) { unavailable(); }
void matmul_q4_backward_dx_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int) { unavailable(); }
void rms_norm_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, float) { unavailable(); }
void rms_norm_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, float) { unavailable(); }
void fused_swiglu_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void fused_swiglu_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void causal_attention_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int) { unavailable(); }
void causal_attention_backward_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, int) { unavailable(); }
void cross_entropy_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, int, int, bool) { unavailable(); }
void add_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void add_inplace_f32(const orvx_buffer_t&, const orvx_buffer_t&, size_t) { unavailable(); }
void zero_f32(const orvx_buffer_t&, size_t) { unavailable(); }
void fused_adamw_f32(const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, const orvx_buffer_t&, size_t, float, float, float, float, float, int) { unavailable(); }
void sync() {}

}
}
