#ifndef ORVEX_ABI_H
#define ORVEX_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum orvx_status_t {
    ORVX_OK = 0,
    ORVX_ERR_INVALID = -1,
    ORVX_ERR_OOM = -2,
    ORVX_ERR_NO_DEVICE = -3,
    ORVX_ERR_COMPILE = -4,
    ORVX_ERR_EXEC = -5
} orvx_status_t;

typedef enum orvx_backend_t {
    ORVX_BACKEND_AUTO = 0,
    ORVX_BACKEND_CPU = 1,
    ORVX_BACKEND_METAL = 2,
    ORVX_BACKEND_CUDA = 3,
    ORVX_BACKEND_HIP = 4,
    ORVX_BACKEND_WGSL = 5
} orvx_backend_t;

typedef struct orvx_device_info_t {
    orvx_backend_t backend;
    char name[128];
    uint64_t memory_bytes;
    uint32_t compute_units;
    double peak_fp32_gflops;
    double bandwidth_gbps;
    int zero_copy;
} orvx_device_info_t;

typedef struct orvx_buffer_t {
    void* host_ptr;
    void* device_handle;
    size_t size_bytes;
    size_t capacity_bytes;
    uint32_t arena_id;
    int owns_memory;
} orvx_buffer_t;

/* Buffers are contiguous and row-major. Backward functions add to gradient
 * buffers, so initialize them to zero for a fresh gradient. orvex_init returns
 * 1 if a GPU is available and 0 for CPU. Numeric operations return orvx_status_t. */
int orvex_init(void);
void orvex_device_name(char* out_buf, size_t max_len);
int orvex_matmul_f32(const float* A, const float* B, float* C, int M, int N, int K);
int orvex_fused_swiglu_f32(const float* gate, const float* up, float* out, size_t n);
int orvex_fused_swiglu_backward_f32(const float* gate, const float* up, const float* dy,
                                    float* dgate, float* dup, size_t n);
int orvex_rms_norm_f32(const float* x, const float* weight, float* out,
                       int rows, int cols, float eps);
int orvex_rms_norm_backward_f32(const float* x, const float* weight, const float* dy,
                                float* dx, float* dweight, int rows, int cols, float eps);
int orvex_causal_attention_f32(const float* Q, const float* K, const float* V, float* O,
                               int seq_len, int num_heads, int head_dim);
int orvex_causal_attention_backward_f32(const float* Q, const float* K, const float* V,
                                        const float* dO, float* dQ, float* dK, float* dV,
                                        int seq_len, int num_heads, int head_dim);
int orvex_apply_rope_f32(float* x, int seq_len, int num_heads, int head_dim, float theta);
int orvex_apply_rope_backward_f32(float* dx, int seq_len, int num_heads, int head_dim, float theta);
int orvex_layer_norm_f32(const float* x, const float* gamma, const float* beta,
                         float* out, int rows, int cols, float eps);
int orvex_layer_norm_backward_f32(const float* x, const float* gamma, const float* dy,
                                  float* dx, float* dgamma, float* dbeta,
                                  int rows, int cols, float eps);
int orvex_gelu_f32(const float* x, float* out, size_t n);
int orvex_gelu_backward_f32(const float* x, const float* dy, float* dx, size_t n);
int orvex_conv2d_f32(const float* input, const float* weight, const float* bias, float* out,
                     int N, int C_in, int H, int W, int C_out, int KH, int KW, int stride, int padding);
int orvex_conv2d_backward_f32(const float* input, const float* weight, const float* dy,
                              float* dx, float* dw, float* db,
                              int N, int C_in, int H, int W, int C_out, int KH, int KW, int stride, int padding);
int orvex_cross_entropy_f32(const float* logits, const int32_t* targets,
                            float* loss_out, int rows, int vocab_size);
int orvex_cross_entropy_backward_f32(const float* logits, const int32_t* targets,
                                     float* loss_out, float* dlogits, int rows, int vocab_size);
int orvex_grpo_loss_f32(const float* policy_logits, const float* old_logprobs,
                        const float* ref_logprobs, const int32_t* actions,
                        const float* advantages, float* dlogits,
                        float* out_loss, float* out_kl,
                        int rows, int vocab_size, float clip_eps, float kl_coef);
int orvex_fused_adamw_f32(float* param, const float* grad, float* m, float* v,
                          size_t n, float lr, float beta1, float beta2,
                          float eps, float weight_decay, int step);
int orvex_emit_kernel(int target_backend, char* out_src, size_t max_len);

#ifdef __cplusplus
}
#endif

#endif
