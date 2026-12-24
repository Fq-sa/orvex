#pragma once

#include "arena.hpp"
#include "graph.hpp"
#include "abi.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace orvex {

namespace cpu {

void matmul_f32(const float* A, const float* B, float* C,
                int M, int N, int K,
                bool transA = false, bool transB = false,
                float alpha = 1.0f, float beta = 0.0f);

void rms_norm_f32(const float* x, const float* weight, float* out,
                  int rows, int cols, float eps = 1e-6f);

void rms_norm_backward_f32(const float* x, const float* weight, const float* dy,
                           float* dx, float* dweight,
                           int rows, int cols, float eps = 1e-6f);

void fused_swiglu_f32(const float* gate, const float* up, float* out, size_t n);
void fused_swiglu_backward_f32(const float* gate, const float* up, const float* dy,
                               float* dgate, float* dup, size_t n);

void causal_attention_f32(const float* Q, const float* K, const float* V, float* O,
                          int seq_len, int num_heads, int head_dim);

void causal_attention_backward_f32(const float* Q, const float* K, const float* V,
                                   const float* dO, float* dQ, float* dK, float* dV,
                                   int seq_len, int num_heads, int head_dim);

void apply_rope_f32(float* x, int seq_len, int num_heads, int head_dim, float theta = 10000.0f);
void apply_rope_backward_f32(float* dx, int seq_len, int num_heads, int head_dim, float theta = 10000.0f);

void cross_entropy_f32(const float* logits, const int32_t* targets,
                       float* loss_out, float* dlogits,
                       int rows, int vocab_size);

void grpo_loss_f32(const float* policy_logits, const float* old_logprobs,
                   const float* ref_logprobs, const int32_t* actions,
                   const float* advantages, float* dlogits,
                   float* out_loss, float* out_kl,
                   int rows, int vocab_size, float clip_eps, float kl_coef);

void add_f32(const float* a, const float* b, float* out, size_t n);
void add_inplace_f32(float* dst, const float* src, size_t n);

void fused_adamw_f32(float* param, const float* grad, float* m, float* v,
                     size_t n, float lr, float beta1, float beta2,
                     float eps, float weight_decay, int step);

orvx_device_info_t device_info();

}

namespace metal {

bool initialize();
bool is_available();
orvx_device_info_t device_info();

void* wrap_zero_copy_buffer(void* page_aligned_ptr, size_t size_bytes);
void release_metal_buffer(void* metal_buf);

void begin_graph();
void end_graph_and_sync();
bool in_graph();

bool compile_and_dispatch_jit(const KernelCodegen::GeneratedKernel& kernel,
                              const std::vector<orvx_buffer_t>& inputs,
                              const orvx_buffer_t& output,
                              size_t num_elements);

void matmul_f32(const orvx_buffer_t& A, const orvx_buffer_t& B, const orvx_buffer_t& C,
                int M, int N, int K, bool transA = false, bool transB = false,
                float beta = 0.0f);

void matmul_f16_native(const orvx_buffer_t& A_f16, const orvx_buffer_t& B_f16, const orvx_buffer_t& C_f16,
                       int M, int N, int K, bool transA = false, bool transB = false,
                       float beta = 0.0f);

void fused_split_swiglu_f16(const orvx_buffer_t& gate_up_f16, const orvx_buffer_t& out_f16,
                            int rows, int hidden_dim);

void add_f16(const orvx_buffer_t& a_f16, const orvx_buffer_t& b_f16, const orvx_buffer_t& out_f16, size_t n);

void gelu_f32(const orvx_buffer_t& x, const orvx_buffer_t& out, size_t n);
void gelu_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& dy, const orvx_buffer_t& dx, size_t n);
void relu_f32(const orvx_buffer_t& x, const orvx_buffer_t& out, size_t n);
void relu_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& dy, const orvx_buffer_t& dx, size_t n);
void scale_f32(const orvx_buffer_t& x, const orvx_buffer_t& out, float scale, size_t n);
void scale_add_inplace_f32(const orvx_buffer_t& dy, const orvx_buffer_t& dx, float scale, size_t n);
void sigmoid_mul_f32(const orvx_buffer_t& a, const orvx_buffer_t& gate, const orvx_buffer_t& out, size_t n);
void sigmoid_mul_backward_f32(const orvx_buffer_t& a, const orvx_buffer_t& gate, const orvx_buffer_t& dy,
                              const orvx_buffer_t* da, const orvx_buffer_t* dgate, size_t n);
void layer_norm_f32(const orvx_buffer_t& x, const orvx_buffer_t& gamma, const orvx_buffer_t& beta,
                    const orvx_buffer_t& out, int rows, int cols, float eps = 1e-5f);
void layer_norm_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& gamma, const orvx_buffer_t& dy,
                             const orvx_buffer_t* dx, const orvx_buffer_t* dgamma, const orvx_buffer_t* dbeta,
                             int rows, int cols, float eps = 1e-5f);
void grpo_loss_f32(const orvx_buffer_t& policy_logits, const orvx_buffer_t& old_logprobs,
                   const orvx_buffer_t& ref_logprobs, const orvx_buffer_t& actions_i32,
                   const orvx_buffer_t& advantages, const orvx_buffer_t& row_losses,
                   const orvx_buffer_t& row_kls, const orvx_buffer_t* dlogits,
                   int rows, int vocab_size, float clip_eps, float kl_coef);
void q4_embed_lookup_f32(const orvx_buffer_t& packed, const orvx_buffer_t& scales,
                         const orvx_buffer_t& ids_i32, const orvx_buffer_t& out,
                         int seq_len, int vocab_size, int dim);
void deltanet_conv1d_silu_f32(const orvx_buffer_t& x, const orvx_buffer_t& w,
                              const orvx_buffer_t& pre_out, const orvx_buffer_t& out,
                              int seq_len, int channels, int kernel_size);
void deltanet_conv1d_silu_backward_f32(const orvx_buffer_t& pre, const orvx_buffer_t& w,
                                       const orvx_buffer_t& dy, const orvx_buffer_t& dx,
                                       int seq_len, int channels, int kernel_size);
void head_rms_norm_partial_rope_f32(const orvx_buffer_t& x, const orvx_buffer_t& w,
                                    const orvx_buffer_t& out, const orvx_buffer_t& inv_rms_out,
                                    int seq_len, int num_heads, int head_dim, int rotary_dim,
                                    float theta, float eps);
void head_rms_norm_partial_rope_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& w,
                                             const orvx_buffer_t& inv_rms, const orvx_buffer_t& dy,
                                             const orvx_buffer_t& dx,
                                             int seq_len, int num_heads, int head_dim, int rotary_dim,
                                             float theta);
void gated_deltanet_f32(const orvx_buffer_t& qkv_act, const orvx_buffer_t& z,
                        const orvx_buffer_t& a, const orvx_buffer_t& b,
                        const orvx_buffer_t& A_log, const orvx_buffer_t& dt_bias,
                        const orvx_buffer_t& norm_w, const orvx_buffer_t& raw_out,
                        const orvx_buffer_t& out, const orvx_buffer_t& state_scratch,
                        int seq_len, int n_kh, int kd, int n_vh, int vd, float eps);
void gated_deltanet_backward_f32(const orvx_buffer_t& qkv_act, const orvx_buffer_t& z,
                                 const orvx_buffer_t& a, const orvx_buffer_t& b,
                                 const orvx_buffer_t& A_log, const orvx_buffer_t& dt_bias,
                                 const orvx_buffer_t& norm_w, const orvx_buffer_t& raw_out,
                                 const orvx_buffer_t& dy,
                                 const orvx_buffer_t* dqkv, const orvx_buffer_t* dz,
                                 const orvx_buffer_t* da, const orvx_buffer_t* db,
                                 int seq_len, int n_kh, int kd, int n_vh, int vd, float eps);
void conv2d_f32(const orvx_buffer_t& input, const orvx_buffer_t& weight, const orvx_buffer_t* bias,
                const orvx_buffer_t& out, int N, int C_in, int H, int W,
                int C_out, int KH, int KW, int stride, int padding);
void conv2d_backward_f32(const orvx_buffer_t& input, const orvx_buffer_t& weight,
                         const orvx_buffer_t& dy, const orvx_buffer_t* dx,
                         const orvx_buffer_t* dw, const orvx_buffer_t* db,
                         int N, int C_in, int H, int W,
                         int C_out, int KH, int KW, int stride, int padding);

void apply_rope_f32(const orvx_buffer_t& x, int seq_len, int num_heads, int head_dim, float theta = 10000.0f);
void apply_rope_backward_f32(const orvx_buffer_t& dx, int seq_len, int num_heads, int head_dim, float theta = 10000.0f);

void fused_split_swiglu_f32(const orvx_buffer_t& gate_up, const orvx_buffer_t& out, int rows, int hidden_dim);
void fused_split_swiglu_backward_f32(const orvx_buffer_t& gate_up, const orvx_buffer_t& dy,
                                     const orvx_buffer_t& dgate_up, int rows, int hidden_dim);

void matmul_q4_f32(const orvx_buffer_t& A_f32, const orvx_buffer_t& B_q4_packed,
                   const orvx_buffer_t& B_scales_f16, const orvx_buffer_t& C_f32,
                   int M, int N, int K);

void matmul_q4_backward_dx_f32(const orvx_buffer_t& dY_f32, const orvx_buffer_t& W_q4_packed,
                               const orvx_buffer_t& W_scales_f16, const orvx_buffer_t& dX_f32,
                               int M, int N, int K);

void rms_norm_f32(const orvx_buffer_t& x, const orvx_buffer_t& weight,
                  const orvx_buffer_t& out, int rows, int cols, float eps = 1e-6f);

void rms_norm_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& weight,
                           const orvx_buffer_t& dy, const orvx_buffer_t& dx,
                           const orvx_buffer_t& dweight, int rows, int cols, float eps = 1e-6f);

void fused_swiglu_f32(const orvx_buffer_t& gate, const orvx_buffer_t& up,
                      const orvx_buffer_t& out, size_t n);

void fused_swiglu_backward_f32(const orvx_buffer_t& gate, const orvx_buffer_t& up,
                               const orvx_buffer_t& dy, const orvx_buffer_t& dgate,
                               const orvx_buffer_t& dup, size_t n);

void causal_attention_f32(const orvx_buffer_t& Q, const orvx_buffer_t& K,
                          const orvx_buffer_t& V, const orvx_buffer_t& O,
                          int seq_len, int num_heads, int head_dim);

void causal_attention_backward_f32(const orvx_buffer_t& Q, const orvx_buffer_t& K,
                                   const orvx_buffer_t& V, const orvx_buffer_t& dO,
                                   const orvx_buffer_t& dQ, const orvx_buffer_t& dK,
                                   const orvx_buffer_t& dV,
                                   int seq_len, int num_heads, int head_dim);

void cross_entropy_f32(const orvx_buffer_t& logits, const orvx_buffer_t& targets_i32,
                       const orvx_buffer_t& row_losses, const orvx_buffer_t& dlogits,
                       int rows, int vocab_size, bool compute_grad);

void add_f32(const orvx_buffer_t& a, const orvx_buffer_t& b, const orvx_buffer_t& out, size_t n);
void add_inplace_f32(const orvx_buffer_t& dst, const orvx_buffer_t& src, size_t n);
void zero_f32(const orvx_buffer_t& buf, size_t n);

void fused_adamw_f32(const orvx_buffer_t& param, const orvx_buffer_t& grad,
                     const orvx_buffer_t& m, const orvx_buffer_t& v,
                     size_t n, float lr, float beta1, float beta2,
                     float eps, float weight_decay, int step);

void sync();

}

namespace cuda {
bool initialize();
bool is_available();
orvx_device_info_t device_info();
void* alloc_device(size_t bytes);
void free_device(void* ptr);
bool copy_h2d(void* dst_dev, const void* src_host, size_t bytes);
bool copy_d2h(void* dst_host, const void* src_dev, size_t bytes);
bool compile_and_launch_jit(const KernelCodegen::GeneratedKernel& kernel,
                            const std::vector<void*>& dev_inputs,
                            void* dev_output, uint32_t num_elements);
bool matmul_f32(void* dA, void* dB, void* dC, int M, int N, int K, bool transA = false, bool transB = false, float beta = 0.0f);
bool fused_swiglu_f32(void* dGate, void* dUp, void* dOut, uint32_t n);
bool fused_swiglu_backward_f32(void* dGate, void* dUp, void* dY, void* dGateOut, void* dUpOut, uint32_t n);
bool rms_norm_f32(void* dX, void* dW, void* dOut, int rows, int cols, float eps = 1e-6f);
bool gelu_f32(void* dX, void* dOut, uint32_t n);
bool layer_norm_f32(void* dX, void* dG, void* dB, void* dOut, int rows, int cols, float eps = 1e-5f);
bool apply_rope_f32(void* dX, int seq_len, int num_heads, int head_dim, float theta = 10000.0f, bool backward = false);
bool causal_attention_f32(void* dQ, void* dK, void* dV, void* dO, int seq_len, int num_heads, int head_dim);
bool cross_entropy_f32(void* dLogits, void* dTargets, void* dLoss, void* dLogitsGrad, int rows, int vocab);
bool fused_adamw_f32(void* dP, void* dG, void* dM, void* dV, uint32_t n, float lr, float b1, float b2, float eps, float wd, int step);
void sync();
}

namespace hip {
bool initialize();
bool is_available();
orvx_device_info_t device_info();
void* alloc_device(size_t bytes);
void free_device(void* ptr);
bool copy_h2d(void* dst_dev, const void* src_host, size_t bytes);
bool copy_d2h(void* dst_host, const void* src_dev, size_t bytes);
bool compile_and_launch_jit(const KernelCodegen::GeneratedKernel& kernel,
                            const std::vector<void*>& dev_inputs,
                            void* dev_output, uint32_t num_elements);
bool matmul_f32(void* dA, void* dB, void* dC, int M, int N, int K, bool transA = false, bool transB = false, float beta = 0.0f);
bool fused_swiglu_f32(void* dGate, void* dUp, void* dOut, uint32_t n);
bool fused_swiglu_backward_f32(void* dGate, void* dUp, void* dY, void* dGateOut, void* dUpOut, uint32_t n);
bool rms_norm_f32(void* dX, void* dW, void* dOut, int rows, int cols, float eps = 1e-6f);
bool gelu_f32(void* dX, void* dOut, uint32_t n);
bool layer_norm_f32(void* dX, void* dG, void* dB, void* dOut, int rows, int cols, float eps = 1e-5f);
bool apply_rope_f32(void* dX, int seq_len, int num_heads, int head_dim, float theta = 10000.0f, bool backward = false);
bool causal_attention_f32(void* dQ, void* dK, void* dV, void* dO, int seq_len, int num_heads, int head_dim);
bool cross_entropy_f32(void* dLogits, void* dTargets, void* dLoss, void* dLogitsGrad, int rows, int vocab);
bool fused_adamw_f32(void* dP, void* dG, void* dM, void* dV, uint32_t n, float lr, float b1, float b2, float eps, float wd, int step);
void sync();
}

class RooflineRouter {
public:
    static void set_policy(orvx_backend_t policy);
    static orvx_backend_t get_policy();
    static orvx_backend_t choose_backend(double flops, double bytes, bool is_gemm);
};

}
