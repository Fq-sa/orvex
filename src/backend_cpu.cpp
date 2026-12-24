#include "orvex/backends.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace orvex {
namespace cpu {

orvx_device_info_t device_info() {
    orvx_device_info_t info{};
    info.backend = ORVX_BACKEND_CPU;
#if defined(__APPLE__) && defined(__aarch64__)
    char brand[128]{};
    size_t blen = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0) == 0 && brand[0]) {
        std::snprintf(info.name, sizeof(info.name), "%s (NEON + AMX)", brand);
    } else {
        std::snprintf(info.name, sizeof(info.name), "Apple Silicon NEON + AMX");
    }
    uint64_t mem = 0;
    size_t mlen = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &mlen, nullptr, 0) == 0) info.memory_bytes = mem;
    uint32_t ncpu = 0;
    size_t clen = sizeof(ncpu);
    if (sysctlbyname("hw.logicalcpu", &ncpu, &clen, nullptr, 0) == 0) info.compute_units = static_cast<int>(ncpu);
#elif defined(__aarch64__)
    std::snprintf(info.name, sizeof(info.name), "ARM64 NEON CPU");
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) info.memory_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0) info.compute_units = static_cast<int>(ncpu);
#elif defined(__x86_64__) || defined(_M_X64)
    std::snprintf(info.name, sizeof(info.name), "x86_64 SIMD CPU");
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) info.memory_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0) info.compute_units = static_cast<int>(ncpu);
#else
    std::snprintf(info.name, sizeof(info.name), "Orvex Portable CPU");
#endif
    info.zero_copy = 1;
    return info;
}

#if defined(__aarch64__)
static inline float32x4_t fast_exp_neon(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.3762626647949f)), vdupq_n_f32(88.3762626647949f));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vmlsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    r = vmlsq_f32(r, fx, vdupq_n_f32(-2.12194440e-4f));

    float32x4_t y = vmlaq_f32(vdupq_n_f32(1.3981999507E-3f), vdupq_n_f32(1.9875691500E-4f), r);
    y = vmlaq_f32(vdupq_n_f32(8.3334519073E-3f), y, r);
    y = vmlaq_f32(vdupq_n_f32(4.1665795894E-2f), y, r);
    y = vmlaq_f32(vdupq_n_f32(1.6666665459E-1f), y, r);
    y = vmlaq_f32(vdupq_n_f32(5.0000001201E-1f), y, r);
    y = vaddq_f32(vmlaq_f32(r, y, vmulq_f32(r, r)), vdupq_n_f32(1.0f));

    int32x4_t n = vcvtq_s32_f32(fx);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(pow2n));
}
#endif

void matmul_f32(const float* A, const float* B, float* C,
                int M, int N, int K,
                bool transA, bool transB,
                float alpha, float beta) {
#if defined(__APPLE__)
    cblas_sgemm(
        CblasRowMajor,
        transA ? CblasTrans : CblasNoTrans,
        transB ? CblasTrans : CblasNoTrans,
        M, N, K, alpha,
        A, transA ? M : K,
        B, transB ? K : N,
        beta, C, N
    );
#else
    using SgemmFn = void (*)(int, int, int, int, int, int, float,
                             const float*, int, const float*, int, float, float*, int);
    static SgemmFn dyn_sgemm = []() -> SgemmFn {
        const char* libs[] = {"libopenblas.so.0", "libopenblas.so", "libblas.so.3", "libblas.so", nullptr};
        for (int i = 0; libs[i]; ++i) {
            void* h = dlopen(libs[i], RTLD_NOW | RTLD_LOCAL);
            if (h) {
                void* sym = dlsym(h, "cblas_sgemm");
                if (sym) return reinterpret_cast<SgemmFn>(sym);
            }
        }
        return nullptr;
    }();
    if (dyn_sgemm) {
        dyn_sgemm(101, transA ? 112 : 111, transB ? 112 : 111,
                  M, N, K, alpha,
                  A, transA ? M : K,
                  B, transB ? K : N,
                  beta, C, N);
        return;
    }
    if (beta == 0.0f) {
        std::memset(C, 0, static_cast<size_t>(M) * N * sizeof(float));
    } else if (beta != 1.0f) {
        for (size_t idx = 0; idx < static_cast<size_t>(M) * N; ++idx) C[idx] *= beta;
    }
    if (!transA && !transB) {
        constexpr int BS = 64;
        for (int ii = 0; ii < M; ii += BS) {
            int imax = std::min(ii + BS, M);
            for (int kk = 0; kk < K; kk += BS) {
                int kmax = std::min(kk + BS, K);
                for (int jj = 0; jj < N; jj += BS) {
                    int jmax = std::min(jj + BS, N);
                    for (int i = ii; i < imax; ++i) {
                        float* ci = C + static_cast<size_t>(i) * N;
                        for (int k = kk; k < kmax; ++k) {
                            float aik = alpha * A[static_cast<size_t>(i) * K + k];
                            const float* bk = B + static_cast<size_t>(k) * N;
                            for (int j = jj; j < jmax; ++j) ci[j] += aik * bk[j];
                        }
                    }
                }
            }
        }
    } else {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float a = transA ? A[static_cast<size_t>(k) * M + i] : A[static_cast<size_t>(i) * K + k];
                    float b = transB ? B[static_cast<size_t>(j) * K + k] : B[static_cast<size_t>(k) * N + j];
                    acc += a * b;
                }
                C[static_cast<size_t>(i) * N + j] += alpha * acc;
            }
        }
    }
#endif
}

void rms_norm_f32(const float* x, const float* weight, float* out,
                  int rows, int cols, float eps) {
    auto worker = [&](int r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        float* yr = out + static_cast<size_t>(r) * cols;
        float sum_sq = 0.0f;
        int c = 0;
#if defined(__aarch64__)
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (; c + 8 <= cols; c += 8) {
            float32x4_t v0 = vld1q_f32(xr + c), v1 = vld1q_f32(xr + c + 4);
            acc0 = vmlaq_f32(acc0, v0, v0);
            acc1 = vmlaq_f32(acc1, v1, v1);
        }
        sum_sq = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
        for (; c < cols; ++c) sum_sq += xr[c] * xr[c];
        float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(cols) + eps);
        c = 0;
#if defined(__aarch64__)
        float32x4_t vinv = vdupq_n_f32(inv_rms);
        for (; c + 8 <= cols; c += 8) {
            vst1q_f32(yr + c, vmulq_f32(vmulq_f32(vld1q_f32(xr + c), vinv), vld1q_f32(weight + c)));
            vst1q_f32(yr + c + 4, vmulq_f32(vmulq_f32(vld1q_f32(xr + c + 4), vinv), vld1q_f32(weight + c + 4)));
        }
#endif
        for (; c < cols; ++c) yr[c] = xr[c] * inv_rms * weight[c];
    };
#if defined(__APPLE__)
    if (rows >= 64) {
        dispatch_apply(static_cast<size_t>(rows),
                       dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t r) { worker(static_cast<int>(r)); });
        return;
    }
#endif
    for (int r = 0; r < rows; ++r) worker(r);
}

void rms_norm_backward_f32(const float* x, const float* weight, const float* dy,
                           float* dx, float* dweight,
                           int rows, int cols, float eps) {
    std::memset(dweight, 0, static_cast<size_t>(cols) * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        const float* dyr = dy + static_cast<size_t>(r) * cols;
        float* dxr = dx + static_cast<size_t>(r) * cols;
        float sum_sq = 0.0f, dot_dywx = 0.0f;
        for (int c = 0; c < cols; ++c) {
            sum_sq += xr[c] * xr[c];
            dot_dywx += dyr[c] * weight[c] * xr[c];
        }
        float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(cols) + eps);
        float coeff = (dot_dywx * inv_rms * inv_rms * inv_rms) / static_cast<float>(cols);
        for (int c = 0; c < cols; ++c) {
            dweight[c] += dyr[c] * xr[c] * inv_rms;
            dxr[c] = dyr[c] * weight[c] * inv_rms - xr[c] * coeff;
        }
    }
}

void fused_swiglu_f32(const float* gate, const float* up, float* out, size_t n) {
    auto worker = [&](size_t s, size_t e) {
        size_t i = s;
#if defined(__aarch64__)
        const float32x4_t one = vdupq_n_f32(1.0f);
        for (; i + 4 <= e; i += 4) {
            float32x4_t g = vld1q_f32(gate + i);
            float32x4_t u = vld1q_f32(up + i);
            float32x4_t sig = vdivq_f32(one, vaddq_f32(one, fast_exp_neon(vnegq_f32(g))));
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(g, sig), u));
        }
#endif
        for (; i < e; ++i) {
            float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
    };
#if defined(__APPLE__)
    constexpr size_t kChunk = 32768;
    if (n >= kChunk * 2) {
        size_t chunks = (n + kChunk - 1) / kChunk;
        dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t c) { worker(c * kChunk, std::min((c + 1) * kChunk, n)); });
        return;
    }
#endif
    worker(0, n);
}

void fused_swiglu_backward_f32(const float* gate, const float* up, const float* dy,
                               float* dgate, float* dup, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        dup[i] = dy[i] * silu;
        dgate[i] = dy[i] * up[i] * dsilu;
    }
}

void causal_attention_f32(const float* Q, const float* K, const float* V, float* O,
                          int seq_len, int num_heads, int head_dim) {
    const int d_model = num_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    auto worker = [&](int h) {
        std::vector<float> scores(seq_len);
        for (int i = 0; i < seq_len; ++i) {
            const float* qi = Q + static_cast<size_t>(i) * d_model + h * head_dim;
            float max_s = -1e30f;
            for (int j = 0; j <= i; ++j) {
                const float* kj = K + static_cast<size_t>(j) * d_model + h * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                scores[j] = dot * scale;
                if (scores[j] > max_s) max_s = scores[j];
            }
            float sum_exp = 0.0f;
            for (int j = 0; j <= i; ++j) {
                scores[j] = std::exp(scores[j] - max_s);
                sum_exp += scores[j];
            }
            float inv_sum = 1.0f / sum_exp;
            float* oi = O + static_cast<size_t>(i) * d_model + h * head_dim;
            for (int d = 0; d < head_dim; ++d) oi[d] = 0.0f;
            for (int j = 0; j <= i; ++j) {
                float p = scores[j] * inv_sum;
                const float* vj = V + static_cast<size_t>(j) * d_model + h * head_dim;
                for (int d = 0; d < head_dim; ++d) oi[d] += p * vj[d];
            }
        }
    };
#if defined(__APPLE__)
    dispatch_apply(static_cast<size_t>(num_heads),
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t h) { worker(static_cast<int>(h)); });
#else
    for (int h = 0; h < num_heads; ++h) worker(h);
#endif
}

void causal_attention_backward_f32(const float* Q, const float* K, const float* V,
                                   const float* dO, float* dQ, float* dK, float* dV,
                                   int seq_len, int num_heads, int head_dim) {
    const int d_model = num_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    auto worker = [&](int h) {
        std::vector<float> probs(seq_len);
        std::vector<float> dp(seq_len);
        for (int i = 0; i < seq_len; ++i) {
            const float* qi = Q + static_cast<size_t>(i) * d_model + h * head_dim;
            const float* doi = dO + static_cast<size_t>(i) * d_model + h * head_dim;
            float* dqi = dQ + static_cast<size_t>(i) * d_model + h * head_dim;

            float max_s = -1e30f;
            for (int j = 0; j <= i; ++j) {
                const float* kj = K + static_cast<size_t>(j) * d_model + h * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                probs[j] = dot * scale;
                if (probs[j] > max_s) max_s = probs[j];
            }
            float sum_exp = 0.0f;
            for (int j = 0; j <= i; ++j) {
                probs[j] = std::exp(probs[j] - max_s);
                sum_exp += probs[j];
            }
            float inv_sum = 1.0f / sum_exp;
            float dot_p_dp = 0.0f;
            for (int j = 0; j <= i; ++j) {
                probs[j] *= inv_sum;
                const float* vj = V + static_cast<size_t>(j) * d_model + h * head_dim;
                float d_val = 0.0f;
                for (int d = 0; d < head_dim; ++d) d_val += doi[d] * vj[d];
                dp[j] = d_val;
                dot_p_dp += probs[j] * d_val;
            }
            for (int j = 0; j <= i; ++j) {
                float ds = probs[j] * (dp[j] - dot_p_dp) * scale;
                const float* kj = K + static_cast<size_t>(j) * d_model + h * head_dim;
                float* dkj = dK + static_cast<size_t>(j) * d_model + h * head_dim;
                float* dvj = dV + static_cast<size_t>(j) * d_model + h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    dqi[d] += ds * kj[d];
                    dkj[d] += ds * qi[d];
                    dvj[d] += probs[j] * doi[d];
                }
            }
        }
    };
#if defined(__APPLE__)
    dispatch_apply(static_cast<size_t>(num_heads),
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t h) { worker(static_cast<int>(h)); });
#else
    for (int h = 0; h < num_heads; ++h) worker(h);
#endif
}

void cross_entropy_f32(const float* logits, const int32_t* targets,
                       float* loss_out, float* dlogits,
                       int rows, int vocab_size) {
    double total_loss = 0.0;
    const float inv_rows = 1.0f / static_cast<float>(rows);
    for (int r = 0; r < rows; ++r) {
        const float* row = logits + static_cast<size_t>(r) * vocab_size;
        float max_v = row[0];
        for (int v = 1; v < vocab_size; ++v) {
            if (row[v] > max_v) max_v = row[v];
        }
        double sum_exp = 0.0;
        for (int v = 0; v < vocab_size; ++v) {
            sum_exp += std::exp(static_cast<double>(row[v] - max_v));
        }
        double log_sum = static_cast<double>(max_v) + std::log(sum_exp);
        int t = targets[r];
        total_loss += (log_sum - static_cast<double>(row[t]));
        if (dlogits) {
            float* drow = dlogits + static_cast<size_t>(r) * vocab_size;
            double inv_sum = 1.0 / sum_exp;
            for (int v = 0; v < vocab_size; ++v) {
                float p = static_cast<float>(std::exp(static_cast<double>(row[v] - max_v)) * inv_sum);
                drow[v] += (p - (v == t ? 1.0f : 0.0f)) * inv_rows;
            }
        }
    }
    if (loss_out) *loss_out = static_cast<float>(total_loss / static_cast<double>(rows));
}

void apply_rope_f32(float* x, int seq_len, int num_heads, int head_dim, float theta) {
    const int d_model = num_heads * head_dim;
    const int half = head_dim / 2;
    for (int pos = 0; pos < seq_len; ++pos) {
        for (int h = 0; h < num_heads; ++h) {
            float* ptr = x + static_cast<size_t>(pos) * d_model + h * head_dim;
            for (int i = 0; i < half; ++i) {
                float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
                float angle = static_cast<float>(pos) * freq;
                float cs = std::cos(angle);
                float sn = std::sin(angle);
                float x0 = ptr[i];
                float x1 = ptr[i + half];
                ptr[i]        = x0 * cs - x1 * sn;
                ptr[i + half] = x0 * sn + x1 * cs;
            }
        }
    }
}

void apply_rope_backward_f32(float* dx, int seq_len, int num_heads, int head_dim, float theta) {
    const int d_model = num_heads * head_dim;
    const int half = head_dim / 2;
    for (int pos = 0; pos < seq_len; ++pos) {
        for (int h = 0; h < num_heads; ++h) {
            float* ptr = dx + static_cast<size_t>(pos) * d_model + h * head_dim;
            for (int i = 0; i < half; ++i) {
                float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
                float angle = static_cast<float>(pos) * freq;
                float cs = std::cos(angle);
                float sn = std::sin(angle);
                float g0 = ptr[i];
                float g1 = ptr[i + half];
                ptr[i]        =  g0 * cs + g1 * sn;
                ptr[i + half] = -g0 * sn + g1 * cs;
            }
        }
    }
}

void grpo_loss_f32(const float* policy_logits, const float* old_logprobs,
                   const float* ref_logprobs, const int32_t* actions,
                   const float* advantages, float* dlogits,
                   float* out_loss, float* out_kl,
                   int rows, int vocab_size, float clip_eps, float kl_coef) {
    double tot_loss = 0.0;
    double tot_kl = 0.0;
    const double inv_rows = 1.0 / static_cast<double>(rows);

    for (int r = 0; r < rows; ++r) {
        const float* row = policy_logits + static_cast<size_t>(r) * vocab_size;
        float max_v = row[0];
        for (int v = 1; v < vocab_size; ++v) {
            if (row[v] > max_v) max_v = row[v];
        }
        double sum_exp = 0.0;
        for (int v = 0; v < vocab_size; ++v) {
            sum_exp += std::exp(static_cast<double>(row[v] - max_v));
        }
        double log_z = static_cast<double>(max_v) + std::log(sum_exp);
        int a = actions[r];
        double logp = static_cast<double>(row[a]) - log_z;
        double old_lp = static_cast<double>(old_logprobs[r]);
        double ref_lp = static_cast<double>(ref_logprobs[r]);
        double adv = static_cast<double>(advantages[r]);

        double raw_ratio_exp = logp - old_lp;
        bool ratio_clamped = (raw_ratio_exp < -10.0 || raw_ratio_exp > 10.0);
        double ratio = std::exp(std::clamp(raw_ratio_exp, -10.0, 10.0));
        double clipped = std::clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps);
        double surr1 = ratio * adv;
        double surr2 = clipped * adv;
        bool use_unclipped = (surr1 <= surr2);
        double pg_loss = -(use_unclipped ? surr1 : surr2);

        double raw_delta_ref = ref_lp - logp;
        bool kl_clamped = (raw_delta_ref < -10.0 || raw_delta_ref > 10.0);
        double delta_ref = std::clamp(raw_delta_ref, -10.0, 10.0);
        double exp_delta = std::exp(delta_ref);
        double kl = exp_delta - delta_ref - 1.0;

        tot_loss += pg_loss + kl_coef * kl;
        tot_kl += kl;

        if (dlogits) {
            double d_loss_d_logp = 0.0;
            if (use_unclipped && !ratio_clamped) {
                d_loss_d_logp += -ratio * adv;
            }
            if (!kl_clamped) {
                d_loss_d_logp += kl_coef * (1.0 - exp_delta);
            }
            double coeff = d_loss_d_logp * inv_rows;
            double inv_sum = 1.0 / sum_exp;
            float* drow = dlogits + static_cast<size_t>(r) * vocab_size;
            for (int v = 0; v < vocab_size; ++v) {
                double p = std::exp(static_cast<double>(row[v] - max_v)) * inv_sum;
                double d_logp_d_z = (v == a ? 1.0 : 0.0) - p;
                drow[v] += static_cast<float>(coeff * d_logp_d_z);
            }
        }
    }
    if (out_loss) *out_loss = static_cast<float>(tot_loss * inv_rows);
    if (out_kl) *out_kl = static_cast<float>(tot_kl * inv_rows);
}

void add_f32(const float* a, const float* b, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

void add_inplace_f32(float* dst, const float* src, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
}

void fused_adamw_f32(float* param, const float* grad, float* m, float* v,
                     size_t n, float lr, float beta1, float beta2,
                     float eps, float weight_decay, int step) {
    float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    float step_size = lr / bc1;
    float inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);
    float decay = 1.0f - lr * weight_decay;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    for (size_t i = 0; i < n; ++i) {
        float g = grad[i];
        float mv = beta1 * m[i] + one_m_b1 * g;
        float vv = beta2 * v[i] + one_m_b2 * g * g;
        m[i] = mv;
        v[i] = vv;
        param[i] = param[i] * decay - step_size * mv / (std::sqrt(vv) * inv_sqrt_bc2 + eps);
    }
}

}
}
