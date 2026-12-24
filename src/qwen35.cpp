#include "orvex/qwen35.hpp"
#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/io.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_map>

namespace orvex {
namespace qwen35 {

static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            exp++; mant &= ~0x0400u;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static void q4_matmul_cpu(const float* A, const Q4Weight& w, float* C, int M) {
    const int N = w.N;
    const int K = w.K;
    const int G = K / 64;
    const uint8_t* bp = static_cast<const uint8_t*>(w.packed.host_ptr);
    const uint16_t* sp = static_cast<const uint16_t*>(w.scales.host_ptr);
    for (int m = 0; m < M; ++m) {
        const float* ar = A + static_cast<size_t>(m) * K;
        float* cr = C + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* br = bp + static_cast<size_t>(n) * (K / 2);
            const uint16_t* sr = sp + static_cast<size_t>(n) * G;
            float acc = 0.0f;
            for (int g = 0; g < G; ++g) {
                float sc = f16_bits_to_f32(sr[g]);
                float gacc = 0.0f;
                const uint8_t* bg = br + g * 32;
                const float* ag = ar + g * 64;
                for (int t = 0; t < 32; ++t) {
                    uint8_t pk = bg[t];
                    float w0 = static_cast<float>(static_cast<int>(pk & 0x0F) - 8);
                    float w1 = static_cast<float>(static_cast<int>(pk >> 4) - 8);
                    gacc += ag[2 * t] * w0 + ag[2 * t + 1] * w1;
                }
                acc += gacc * sc;
            }
            cr[n] = acc;
        }
    }
}

static void q4_bwd_dx_cpu(const float* dY, const Q4Weight& w, float* dX, int M) {
    const int N = w.N;
    const int K = w.K;
    const int G = K / 64;
    const uint8_t* bp = static_cast<const uint8_t*>(w.packed.host_ptr);
    const uint16_t* sp = static_cast<const uint16_t*>(w.scales.host_ptr);
    for (int m = 0; m < M; ++m) {
        const float* dyr = dY + static_cast<size_t>(m) * N;
        float* dxr = dX + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            float dyv = dyr[n];
            if (dyv == 0.0f) continue;
            const uint8_t* br = bp + static_cast<size_t>(n) * (K / 2);
            const uint16_t* sr = sp + static_cast<size_t>(n) * G;
            for (int g = 0; g < G; ++g) {
                float sc = f16_bits_to_f32(sr[g]) * dyv;
                const uint8_t* bg = br + g * 32;
                float* dxg = dxr + g * 64;
                for (int t = 0; t < 32; ++t) {
                    uint8_t pk = bg[t];
                    dxg[2 * t] += sc * static_cast<float>(static_cast<int>(pk & 0x0F) - 8);
                    dxg[2 * t + 1] += sc * static_cast<float>(static_cast<int>(pk >> 4) - 8);
                }
            }
        }
    }
}

Tensor q4_linear(const Tensor& x, const Q4Weight& w, const hf::LoRAAdapter* lora) {
    const int M = static_cast<int>(x.shape()[0]);
    const int N = w.N;
    const int K = w.K;
    bool req_x = is_grad_enabled() && x.requires_grad();
    Tensor base = Tensor::empty({M, N}, req_x, false);

    if (metal::is_available()) {
        metal::matmul_q4_f32(x.buffer(), w.packed, w.scales, base.buffer(), M, N, K);
    } else {
        q4_matmul_cpu(x.data(), w, base.data(), M);
    }

    if (req_x) {
        auto x_impl = x.impl();
        auto b_impl = base.impl();
        b_impl->parents = {x_impl};
        b_impl->backward_fn = [x_impl, b_impl, w, M, N, K]() {
            x_impl->ensure_grad();
            if (metal::is_available()) {
                metal::matmul_q4_backward_dx_f32(b_impl->grad, w.packed, w.scales, x_impl->grad, M, N, K);
            } else {
                q4_bwd_dx_cpu(b_impl->grad_ptr(), w, x_impl->grad_ptr(), M);
            }
        };
    }

    if (!lora || !lora->active) return base;

    Tensor h = matmul(x, lora->A);
    Tensor delta = matmul(h, lora->B);
    Tensor scaled = Tensor::empty(delta.shape(), delta.requires_grad(), false);
    const float sc = lora->scale;
    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu) {
        metal::scale_f32(delta.buffer(), scaled.buffer(), sc, delta.numel());
    } else {
        for (size_t i = 0; i < delta.numel(); ++i) scaled.data()[i] = delta.data()[i] * sc;
    }
    if (delta.requires_grad()) {
        auto d_impl = delta.impl();
        auto s_impl = scaled.impl();
        s_impl->parents = {d_impl};
        s_impl->backward_fn = [d_impl, s_impl, sc]() {
            d_impl->ensure_grad();
            bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu) {
                metal::scale_add_inplace_f32(s_impl->grad, d_impl->grad, sc, d_impl->numel);
            } else {
                const float* g = s_impl->grad_ptr();
                float* dg = d_impl->grad_ptr();
                for (size_t i = 0; i < d_impl->numel; ++i) dg[i] += g[i] * sc;
            }
        };
    }
    return add(base, scaled);
}

static Tensor q4_embed_lookup(const Q4Weight& emb, const std::vector<int32_t>& ids) {
    const int S = static_cast<int>(ids.size());
    const int D = emb.K;
    Tensor out = Tensor::empty({S, D}, false, false);
    if (metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL)) {
        auto ids_buf = scratch_arena().allocate(static_cast<size_t>(S) * sizeof(int32_t));
        std::memcpy(ids_buf.host_ptr, ids.data(), static_cast<size_t>(S) * sizeof(int32_t));
        metal::q4_embed_lookup_f32(emb.packed, emb.scales, ids_buf, out.buffer(), S, emb.N, D);
        return out;
    }
    const int G = D / 64;
    const uint8_t* bp = static_cast<const uint8_t*>(emb.packed.host_ptr);
    const uint16_t* sp = static_cast<const uint16_t*>(emb.scales.host_ptr);
    for (int s = 0; s < S; ++s) {
        int id = std::max(0, std::min(emb.N - 1, ids[static_cast<size_t>(s)]));
        const uint8_t* br = bp + static_cast<size_t>(id) * (D / 2);
        const uint16_t* sr = sp + static_cast<size_t>(id) * G;
        float* dst = out.data() + static_cast<size_t>(s) * D;
        for (int g = 0; g < G; ++g) {
            float sc = f16_bits_to_f32(sr[g]);
            const uint8_t* bg = br + g * 32;
            float* dg = dst + g * 64;
            for (int t = 0; t < 32; ++t) {
                uint8_t pk = bg[t];
                dg[2 * t] = static_cast<float>(static_cast<int>(pk & 0x0F) - 8) * sc;
                dg[2 * t + 1] = static_cast<float>(static_cast<int>(pk >> 4) - 8) * sc;
            }
        }
    }
    return out;
}

static Tensor depthwise_causal_conv1d_silu(const Tensor& x, const Tensor& w, int K) {
    const int S = static_cast<int>(x.shape()[0]);
    const int C = static_cast<int>(x.shape()[1]);
    bool req = is_grad_enabled() && x.requires_grad();
    Tensor out = Tensor::empty({S, C}, req, false);
    orvx_buffer_t pre_buf = scratch_arena().allocate(static_cast<size_t>(S) * C * sizeof(float));

    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu) {
        metal::deltanet_conv1d_silu_f32(x.buffer(), w.buffer(), pre_buf, out.buffer(), S, C, K);
    } else {
        const float* xp = x.data();
        const float* wp = w.data();
        float* op = out.data();
        float* pre = static_cast<float*>(pre_buf.host_ptr);
        for (int t = 0; t < S; ++t) {
            float* pr = pre + static_cast<size_t>(t) * C;
            float* orow = op + static_cast<size_t>(t) * C;
            for (int c = 0; c < C; ++c) {
                float acc = 0.0f;
                const float* wc = wp + static_cast<size_t>(c) * K;
                for (int k = 0; k < K; ++k) {
                    int src_t = t - (K - 1 - k);
                    if (src_t >= 0) acc += xp[static_cast<size_t>(src_t) * C + c] * wc[k];
                }
                pr[c] = acc;
                float sig = 1.0f / (1.0f + std::exp(-std::clamp(acc, -40.0f, 40.0f)));
                orow[c] = acc * sig;
            }
        }
    }

    if (req) {
        auto x_impl = x.impl();
        auto w_impl = w.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl};
        o_impl->backward_fn = [x_impl, w_impl, o_impl, pre_buf, S, C, K]() {
            x_impl->ensure_grad();
            bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu) {
                metal::deltanet_conv1d_silu_backward_f32(pre_buf, w_impl->data, o_impl->grad, x_impl->grad, S, C, K);
                return;
            }
            const float* wp_b = w_impl->ptr();
            const float* dy = o_impl->grad_ptr();
            const float* pre = static_cast<const float*>(pre_buf.host_ptr);
            float* dx = x_impl->grad_ptr();
            for (int t = 0; t < S; ++t) {
                const float* pr = pre + static_cast<size_t>(t) * C;
                const float* dyr = dy + static_cast<size_t>(t) * C;
                for (int c = 0; c < C; ++c) {
                    float v = pr[c];
                    float sig = 1.0f / (1.0f + std::exp(-std::clamp(v, -40.0f, 40.0f)));
                    float dpre = dyr[c] * sig * (1.0f + v * (1.0f - sig));
                    const float* wc = wp_b + static_cast<size_t>(c) * K;
                    for (int k = 0; k < K; ++k) {
                        int src_t = t - (K - 1 - k);
                        if (src_t >= 0) dx[static_cast<size_t>(src_t) * C + c] += dpre * wc[k];
                    }
                }
            }
        };
    }
    return out;
}

static Tensor gated_deltanet_op(const Tensor& qkv_act, const Tensor& z,
                                const Tensor& a, const Tensor& b,
                                const Tensor& A_log, const Tensor& dt_bias,
                                const Tensor& norm_w,
                                int n_kh, int kd, int n_vh, int vd, float eps) {
    const int S = static_cast<int>(qkv_act.shape()[0]);
    const int q_dim = n_kh * kd;
    const int k_dim = n_kh * kd;
    const int v_dim = n_vh * vd;
    const int total_qkv = q_dim + k_dim + v_dim;
    const int ratio = n_vh / n_kh;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(kd));

    bool req = is_grad_enabled() && (qkv_act.requires_grad() || z.requires_grad() || a.requires_grad() || b.requires_grad());
    Tensor out = Tensor::empty({S, v_dim}, req, false);
    orvx_buffer_t raw_out_buf = scratch_arena().allocate(static_cast<size_t>(S) * v_dim * sizeof(float));

    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu && kd <= 256 && vd <= 256) {
        orvx_buffer_t state_buf = scratch_arena().allocate(static_cast<size_t>(n_vh) * kd * vd * sizeof(float));
        metal::gated_deltanet_f32(qkv_act.buffer(), z.buffer(), a.buffer(), b.buffer(),
                                  A_log.buffer(), dt_bias.buffer(), norm_w.buffer(),
                                  raw_out_buf, out.buffer(), state_buf,
                                  S, n_kh, kd, n_vh, vd, eps);
    } else {
        const float* qkvp = qkv_act.data();
        const float* zp = z.data();
        const float* ap = a.data();
        const float* bp = b.data();
        const float* alogp = A_log.data();
        const float* dtbp = dt_bias.data();
        const float* nwp = norm_w.data();
        float* op = out.data();
        float* raw_out = static_cast<float*>(raw_out_buf.host_ptr);
        std::memset(raw_out, 0, static_cast<size_t>(S) * v_dim * sizeof(float));

        for (int h = 0; h < n_vh; ++h) {
            int kh = h / ratio;
            float neg_A = -std::exp(alogp[h]);
            float dtb = dtbp[h];
            std::vector<float> state(static_cast<size_t>(kd) * vd, 0.0f);
            std::vector<float> qn(kd), kn(kd), vpred(vd);

            for (int t = 0; t < S; ++t) {
                const float* row = qkvp + static_cast<size_t>(t) * total_qkv;
                const float* qt = row + kh * kd;
                const float* kt = row + q_dim + kh * kd;
                const float* vt = row + q_dim + k_dim + h * vd;

                float qsq = 1e-12f, ksq = 1e-12f;
                for (int d = 0; d < kd; ++d) { qsq += qt[d] * qt[d]; ksq += kt[d] * kt[d]; }
                float iq = q_scale / std::sqrt(qsq);
                float ik = 1.0f / std::sqrt(ksq);
                for (int d = 0; d < kd; ++d) { qn[d] = qt[d] * iq; kn[d] = kt[d] * ik; }

                float av = ap[static_cast<size_t>(t) * n_vh + h] + dtb;
                float sp_a = (av > 20.0f) ? av : std::log1p(std::exp(std::max(av, -40.0f)));
                float dec = std::exp(std::clamp(neg_A * sp_a, -30.0f, 0.0f));
                float bv = bp[static_cast<size_t>(t) * n_vh + h];
                float beta = 1.0f / (1.0f + std::exp(-std::clamp(bv, -40.0f, 40.0f)));

                for (size_t i = 0; i < state.size(); ++i) state[i] *= dec;
                std::fill(vpred.begin(), vpred.end(), 0.0f);
                for (int i = 0; i < kd; ++i) {
                    float ki = kn[i];
                    const float* si = state.data() + static_cast<size_t>(i) * vd;
                    for (int j = 0; j < vd; ++j) vpred[j] += si[j] * ki;
                }
                for (int i = 0; i < kd; ++i) {
                    float bk = beta * kn[i];
                    float* si = state.data() + static_cast<size_t>(i) * vd;
                    for (int j = 0; j < vd; ++j) si[j] += bk * (vt[j] - vpred[j]);
                }

                float* ro = raw_out + static_cast<size_t>(t) * v_dim + h * vd;
                for (int i = 0; i < kd; ++i) {
                    float qi = qn[i];
                    const float* si = state.data() + static_cast<size_t>(i) * vd;
                    for (int j = 0; j < vd; ++j) ro[j] += si[j] * qi;
                }

                float osq = 0.0f;
                for (int j = 0; j < vd; ++j) osq += ro[j] * ro[j];
                float inv_r = 1.0f / std::sqrt(osq / static_cast<float>(vd) + eps);
                const float* zt = zp + static_cast<size_t>(t) * v_dim + h * vd;
                float* ot = op + static_cast<size_t>(t) * v_dim + h * vd;
                for (int j = 0; j < vd; ++j) {
                    float zv = zt[j];
                    float silu_z = zv / (1.0f + std::exp(-std::clamp(zv, -40.0f, 40.0f)));
                    ot[j] = ro[j] * inv_r * nwp[j] * silu_z;
                }
            }
        }
    }

    if (req) {
        auto qkv_impl = qkv_act.impl();
        auto z_impl = z.impl();
        auto a_impl = a.impl();
        auto b_impl = b.impl();
        auto al_impl = A_log.impl();
        auto dt_impl = dt_bias.impl();
        auto nw_impl = norm_w.impl();
        auto o_impl = out.impl();
        o_impl->parents = {qkv_impl, z_impl, a_impl, b_impl};
        o_impl->backward_fn = [qkv_impl, z_impl, a_impl, b_impl, al_impl, dt_impl, nw_impl, o_impl, raw_out_buf,
                               S, n_kh, kd, n_vh, vd, q_dim, k_dim, v_dim, total_qkv, ratio, q_scale, eps]() {
            if (qkv_impl->requires_grad) qkv_impl->ensure_grad();
            if (z_impl->requires_grad) z_impl->ensure_grad();
            if (a_impl->requires_grad) a_impl->ensure_grad();
            if (b_impl->requires_grad) b_impl->ensure_grad();

            bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu && kd <= 256 && vd <= 256) {
                metal::gated_deltanet_backward_f32(
                    qkv_impl->data, z_impl->data, a_impl->data, b_impl->data,
                    al_impl->data, dt_impl->data, nw_impl->data, raw_out_buf, o_impl->grad,
                    qkv_impl->requires_grad ? &qkv_impl->grad : nullptr,
                    z_impl->requires_grad ? &z_impl->grad : nullptr,
                    a_impl->requires_grad ? &a_impl->grad : nullptr,
                    b_impl->requires_grad ? &b_impl->grad : nullptr,
                    S, n_kh, kd, n_vh, vd, eps);
                return;
            }

            const float* qkvp_b = qkv_impl->ptr();
            const float* zp_b = z_impl->ptr();
            const float* ap_b = a_impl->ptr();
            const float* bp_b = b_impl->ptr();
            const float* alogp_b = al_impl->ptr();
            const float* dtbp_b = dt_impl->ptr();
            const float* nwp_b = nw_impl->ptr();
            const float* raw_out = static_cast<const float*>(raw_out_buf.host_ptr);
            const float* dy = o_impl->grad_ptr();

            std::vector<float> dro(static_cast<size_t>(S) * v_dim, 0.0f);
            for (int t = 0; t < S; ++t) {
                for (int h = 0; h < n_vh; ++h) {
                    const float* ro = raw_out + static_cast<size_t>(t) * v_dim + h * vd;
                    const float* zt = zp_b + static_cast<size_t>(t) * v_dim + h * vd;
                    const float* dyt = dy + static_cast<size_t>(t) * v_dim + h * vd;
                    float* drot = dro.data() + static_cast<size_t>(t) * v_dim + h * vd;
                    float osq = 0.0f;
                    for (int j = 0; j < vd; ++j) osq += ro[j] * ro[j];
                    float inv_r = 1.0f / std::sqrt(osq / static_cast<float>(vd) + eps);
                    float dot_g = 0.0f;
                    for (int j = 0; j < vd; ++j) {
                        float zv = zt[j];
                        float sig = 1.0f / (1.0f + std::exp(-std::clamp(zv, -40.0f, 40.0f)));
                        float silu_z = zv * sig;
                        if (z_impl->requires_grad) {
                            float dsilu = sig * (1.0f + zv * (1.0f - sig));
                            z_impl->grad_ptr()[static_cast<size_t>(t) * v_dim + h * vd + j] += dyt[j] * ro[j] * inv_r * nwp_b[j] * dsilu;
                        }
                        dot_g += (dyt[j] * silu_z * nwp_b[j]) * ro[j];
                    }
                    float coeff = (dot_g * inv_r * inv_r * inv_r) / static_cast<float>(vd);
                    for (int j = 0; j < vd; ++j) {
                        float zv = zt[j];
                        float silu_z = zv / (1.0f + std::exp(-std::clamp(zv, -40.0f, 40.0f)));
                        drot[j] = dyt[j] * silu_z * nwp_b[j] * inv_r - ro[j] * coeff;
                    }
                }
            }

            if (!qkv_impl->requires_grad && !a_impl->requires_grad && !b_impl->requires_grad) return;
            float* dqkv = qkv_impl->requires_grad ? qkv_impl->grad_ptr() : nullptr;
            float* da_p = a_impl->requires_grad ? a_impl->grad_ptr() : nullptr;
            float* db_p = b_impl->requires_grad ? b_impl->grad_ptr() : nullptr;

            for (int h = 0; h < n_vh; ++h) {
                int kh = h / ratio;
                float neg_A = -std::exp(alogp_b[h]);
                float dtb = dtbp_b[h];
                std::vector<std::vector<float>> states(static_cast<size_t>(S), std::vector<float>(static_cast<size_t>(kd) * vd, 0.0f));
                std::vector<float> cur(static_cast<size_t>(kd) * vd, 0.0f);
                std::vector<std::vector<float>> qns(static_cast<size_t>(S), std::vector<float>(kd));
                std::vector<std::vector<float>> kns(static_cast<size_t>(S), std::vector<float>(kd));
                std::vector<float> q_invs(static_cast<size_t>(S)), k_invs(static_cast<size_t>(S));

                for (int t = 0; t < S; ++t) {
                    const float* row = qkvp_b + static_cast<size_t>(t) * total_qkv;
                    const float* qt = row + kh * kd;
                    const float* kt = row + q_dim + kh * kd;
                    const float* vt = row + q_dim + k_dim + h * vd;
                    float qsq = 1e-12f, ksq = 1e-12f;
                    for (int d = 0; d < kd; ++d) { qsq += qt[d] * qt[d]; ksq += kt[d] * kt[d]; }
                    q_invs[t] = q_scale / std::sqrt(qsq);
                    k_invs[t] = 1.0f / std::sqrt(ksq);
                    for (int d = 0; d < kd; ++d) { qns[t][d] = qt[d] * q_invs[t]; kns[t][d] = kt[d] * k_invs[t]; }

                    float av = ap_b[static_cast<size_t>(t) * n_vh + h] + dtb;
                    float sp_a = (av > 20.0f) ? av : std::log1p(std::exp(std::max(av, -40.0f)));
                    float dec = std::exp(std::clamp(neg_A * sp_a, -30.0f, 0.0f));
                    float bv = bp_b[static_cast<size_t>(t) * n_vh + h];
                    float beta = 1.0f / (1.0f + std::exp(-std::clamp(bv, -40.0f, 40.0f)));
                    for (size_t i = 0; i < cur.size(); ++i) cur[i] *= dec;
                    std::vector<float> vp(vd, 0.0f);
                    for (int i = 0; i < kd; ++i)
                        for (int j = 0; j < vd; ++j) vp[j] += cur[static_cast<size_t>(i) * vd + j] * kns[t][i];
                    for (int i = 0; i < kd; ++i) {
                        float bk = beta * kns[t][i];
                        for (int j = 0; j < vd; ++j) cur[static_cast<size_t>(i) * vd + j] += bk * (vt[j] - vp[j]);
                    }
                    states[t] = cur;
                }

                std::vector<float> dS(static_cast<size_t>(kd) * vd, 0.0f);
                for (int t = S - 1; t >= 0; --t) {
                    const float* drot = dro.data() + static_cast<size_t>(t) * v_dim + h * vd;
                    const float* row = qkvp_b + static_cast<size_t>(t) * total_qkv;
                    const float* vt = row + q_dim + k_dim + h * vd;

                    std::vector<float> dqn(kd, 0.0f);
                    for (int i = 0; i < kd; ++i) {
                        float acc = 0.0f;
                        const float* si = states[t].data() + static_cast<size_t>(i) * vd;
                        float* dsi = dS.data() + static_cast<size_t>(i) * vd;
                        float qi = qns[t][i];
                        for (int j = 0; j < vd; ++j) {
                            acc += si[j] * drot[j];
                            dsi[j] += qi * drot[j];
                        }
                        dqn[i] = acc;
                    }
                    if (dqkv) {
                        float* drow = dqkv + static_cast<size_t>(t) * total_qkv;
                        float dot_q = 0.0f;
                        for (int d = 0; d < kd; ++d) dot_q += dqn[d] * qns[t][d];
                        for (int d = 0; d < kd; ++d) {
                            drow[kh * kd + d] += q_invs[t] * (dqn[d] - (dot_q / (q_scale * q_scale)) * qns[t][d]);
                        }
                    }

                    float av = ap_b[static_cast<size_t>(t) * n_vh + h] + dtb;
                    float sp_a = (av > 20.0f) ? av : std::log1p(std::exp(std::max(av, -40.0f)));
                    float dsp_da = (av > 20.0f) ? 1.0f : ((av < -40.0f) ? 0.0f : (1.0f / (1.0f + std::exp(-av))));
                    float raw_g = neg_A * sp_a;
                    bool g_clamped = (raw_g < -30.0f || raw_g > 0.0f);
                    float dec = std::exp(std::clamp(raw_g, -30.0f, 0.0f));
                    float bv = bp_b[static_cast<size_t>(t) * n_vh + h];
                    bool b_clamped = (bv < -40.0f || bv > 40.0f);
                    float beta = 1.0f / (1.0f + std::exp(-std::clamp(bv, -40.0f, 40.0f)));

                    const float* S_prev = (t > 0) ? states[t - 1].data() : nullptr;
                    std::vector<float> u(vd, 0.0f), dv(vd, 0.0f), err(vd, 0.0f);
                    for (int j = 0; j < vd; ++j) {
                        float uj = 0.0f, vpj = 0.0f;
                        for (int i = 0; i < kd; ++i) {
                            uj += kns[t][i] * dS[static_cast<size_t>(i) * vd + j];
                            float sprev = (S_prev ? S_prev[static_cast<size_t>(i) * vd + j] : 0.0f) * dec;
                            vpj += sprev * kns[t][i];
                        }
                        u[j] = uj;
                        dv[j] = beta * uj;
                        err[j] = vt[j] - vpj;
                    }
                    if (dqkv) {
                        float* drow = dqkv + static_cast<size_t>(t) * total_qkv;
                        float* dvt = drow + q_dim + k_dim + h * vd;
                        for (int j = 0; j < vd; ++j) dvt[j] += dv[j];

                        std::vector<float> dkn(kd, 0.0f);
                        for (int i = 0; i < kd; ++i) {
                            float acc = 0.0f;
                            for (int j = 0; j < vd; ++j) {
                                float sprev = (S_prev ? S_prev[static_cast<size_t>(i) * vd + j] : 0.0f) * dec;
                                acc += beta * dS[static_cast<size_t>(i) * vd + j] * err[j] - sprev * dv[j];
                            }
                            dkn[i] = acc;
                        }
                        float dot_k = 0.0f;
                        for (int d = 0; d < kd; ++d) dot_k += dkn[d] * kns[t][d];
                        for (int d = 0; d < kd; ++d) {
                            drow[q_dim + kh * kd + d] += k_invs[t] * (dkn[d] - dot_k * kns[t][d]);
                        }
                    }
                    if (db_p && !b_clamped) {
                        float dbeta = 0.0f;
                        for (int j = 0; j < vd; ++j) dbeta += u[j] * err[j];
                        db_p[static_cast<size_t>(t) * n_vh + h] += dbeta * beta * (1.0f - beta);
                    }
                    float ddec = 0.0f;
                    for (int i = 0; i < kd; ++i) {
                        float ki = kns[t][i];
                        float* dsi = dS.data() + static_cast<size_t>(i) * vd;
                        for (int j = 0; j < vd; ++j) {
                            float ds_dec = dsi[j] - ki * dv[j];
                            if (S_prev) ddec += ds_dec * S_prev[static_cast<size_t>(i) * vd + j];
                            dsi[j] = ds_dec * dec;
                        }
                    }
                    if (da_p && !g_clamped) {
                        da_p[static_cast<size_t>(t) * n_vh + h] += ddec * dec * neg_A * dsp_da;
                    }
                }
            }
        };
    }
    return out;
}

static Tensor head_rms_norm_partial_rope(const Tensor& x, const Tensor& w,
                                         int num_heads, int head_dim, int rotary_dim,
                                         float theta, float eps) {
    const int S = static_cast<int>(x.shape()[0]);
    const int D = num_heads * head_dim;
    bool req = is_grad_enabled() && x.requires_grad();
    Tensor out = Tensor::empty({S, D}, req, false);
    orvx_buffer_t inv_buf = scratch_arena().allocate(static_cast<size_t>(S) * num_heads * sizeof(float));

    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu && head_dim <= 512) {
        metal::head_rms_norm_partial_rope_f32(x.buffer(), w.buffer(), out.buffer(), inv_buf,
                                              S, num_heads, head_dim, rotary_dim, theta, eps);
    } else {
        const float* xp = x.data();
        const float* wp = w.data();
        float* op = out.data();
        float* inv_rms_cache = static_cast<float*>(inv_buf.host_ptr);
        for (int t = 0; t < S; ++t) {
            for (int h = 0; h < num_heads; ++h) {
                const float* xh = xp + static_cast<size_t>(t) * D + h * head_dim;
                float* oh = op + static_cast<size_t>(t) * D + h * head_dim;
                float sq = 0.0f;
                for (int d = 0; d < head_dim; ++d) sq += xh[d] * xh[d];
                float inv = 1.0f / std::sqrt(sq / static_cast<float>(head_dim) + eps);
                inv_rms_cache[static_cast<size_t>(t) * num_heads + h] = inv;
                for (int d = 0; d < head_dim; ++d) oh[d] = xh[d] * inv * wp[d];

                int half = rotary_dim / 2;
                for (int j = 0; j < half; ++j) {
                    float freq = std::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(rotary_dim));
                    float ang = static_cast<float>(t) * freq;
                    float c = std::cos(ang), s = std::sin(ang);
                    float x0 = oh[j], x1 = oh[j + half];
                    oh[j] = x0 * c - x1 * s;
                    oh[j + half] = x0 * s + x1 * c;
                }
            }
        }
    }

    if (req) {
        auto x_impl = x.impl();
        auto w_impl = w.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl};
        o_impl->backward_fn = [x_impl, w_impl, o_impl, inv_buf, S, num_heads, head_dim, rotary_dim, theta, D]() {
            x_impl->ensure_grad();
            bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu && head_dim <= 512) {
                metal::head_rms_norm_partial_rope_backward_f32(x_impl->data, w_impl->data, inv_buf,
                                                               o_impl->grad, x_impl->grad,
                                                               S, num_heads, head_dim, rotary_dim, theta);
                return;
            }
            const float* xp_b = x_impl->ptr();
            const float* wp_b = w_impl->ptr();
            const float* dy = o_impl->grad_ptr();
            const float* inv_rms = static_cast<const float*>(inv_buf.host_ptr);
            float* dx = x_impl->grad_ptr();
            int half = rotary_dim / 2;
            std::vector<float> tmp(head_dim);
            for (int t = 0; t < S; ++t) {
                for (int h = 0; h < num_heads; ++h) {
                    const float* dyh = dy + static_cast<size_t>(t) * D + h * head_dim;
                    std::memcpy(tmp.data(), dyh, static_cast<size_t>(head_dim) * sizeof(float));
                    for (int j = 0; j < half; ++j) {
                        float freq = std::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(rotary_dim));
                        float ang = static_cast<float>(t) * freq;
                        float c = std::cos(ang), s = std::sin(ang);
                        float g0 = tmp[j], g1 = tmp[j + half];
                        tmp[j] = g0 * c + g1 * s;
                        tmp[j + half] = -g0 * s + g1 * c;
                    }
                    const float* xh = xp_b + static_cast<size_t>(t) * D + h * head_dim;
                    float* dxh = dx + static_cast<size_t>(t) * D + h * head_dim;
                    float inv = inv_rms[static_cast<size_t>(t) * num_heads + h];
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) dot += tmp[d] * wp_b[d] * xh[d];
                    float coeff = (dot * inv * inv * inv) / static_cast<float>(head_dim);
                    for (int d = 0; d < head_dim; ++d) {
                        dxh[d] += tmp[d] * wp_b[d] * inv - xh[d] * coeff;
                    }
                }
            }
        };
    }
    return out;
}

static Tensor expand_kv_gqa(const Tensor& kv, int seq_len, int n_kvh, int n_h, int hd) {
    if (n_kvh == n_h) return kv;
    int rep = n_h / n_kvh;
    int dm = n_h * hd;
    int kvd = n_kvh * hd;
    Tensor out = Tensor::empty({seq_len, dm}, kv.requires_grad(), false);
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < n_h; ++h) {
            int kvh = h / rep;
            std::memcpy(out.data() + (s * dm + h * hd),
                        kv.data() + (s * kvd + kvh * hd),
                        static_cast<size_t>(hd) * sizeof(float));
        }
    }
    if (kv.requires_grad()) {
        auto k_impl = kv.impl();
        auto o_impl = out.impl();
        o_impl->parents = {k_impl};
        o_impl->backward_fn = [k_impl, o_impl, seq_len, n_h, hd, rep, dm, kvd]() {
            k_impl->ensure_grad();
            for (int s = 0; s < seq_len; ++s) {
                for (int h = 0; h < n_h; ++h) {
                    int kvh = h / rep;
                    const float* g = o_impl->grad_ptr() + (s * dm + h * hd);
                    float* dk = k_impl->grad_ptr() + (s * kvd + kvh * hd);
                    for (int d = 0; d < hd; ++d) dk[d] += g[d];
                }
            }
        };
    }
    return out;
}

static void adjust_norm_plus_one(Tensor& t) {
    double sum = 0.0;
    for (size_t i = 0; i < t.numel(); ++i) sum += t.data()[i];
    double mean = sum / std::max<size_t>(1, t.numel());
    if (std::fabs(mean) < 0.45) {
        for (size_t i = 0; i < t.numel(); ++i) t.data()[i] += 1.0f;
    }
}

struct ManifestEntry {
    std::string kind;
    std::vector<int64_t> shape;
    size_t packed_offset = 0, packed_bytes = 0;
    size_t scales_offset = 0, scales_bytes = 0;
    size_t offset = 0, bytes = 0;
};

static std::unordered_map<std::string, ManifestEntry> parse_manifest(const std::string& path) {
    std::unordered_map<std::string, ManifestEntry> out;
    std::ifstream f(path);
    if (!f) return out;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while (true) {
        size_t q1 = s.find("\"model.language_model.", pos);
        if (q1 == std::string::npos) break;
        size_t q2 = s.find('"', q1 + 1);
        std::string key = s.substr(q1 + 1, q2 - q1 - 1);
        size_t b1 = s.find('{', q2);
        size_t b2 = s.find('}', b1);
        std::string obj = s.substr(b1, b2 - b1 + 1);
        pos = b2 + 1;

        ManifestEntry e;
        auto get_num = [&](const std::string& k) -> size_t {
            size_t p = obj.find("\"" + k + "\"");
            if (p == std::string::npos) return 0;
            size_t c = obj.find(':', p);
            return static_cast<size_t>(std::stoull(obj.substr(c + 1)));
        };
        if (obj.find("\"q4\"") != std::string::npos) e.kind = "q4";
        else e.kind = "f32";
        size_t sp = obj.find("\"shape\"");
        if (sp != std::string::npos) {
            size_t lb = obj.find('[', sp);
            size_t rb = obj.find(']', lb);
            std::string arr = obj.substr(lb + 1, rb - lb - 1);
            std::stringstream ss(arr);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) e.shape.push_back(std::stoll(item));
            }
        }
        e.packed_offset = get_num("packed_offset");
        e.packed_bytes = get_num("packed_bytes");
        e.scales_offset = get_num("scales_offset");
        e.scales_bytes = get_num("scales_bytes");
        e.offset = get_num("offset");
        e.bytes = get_num("bytes");
        out[key] = std::move(e);
    }
    return out;
}

bool Qwen35LM::load_q4_dir(const std::string& dir_path) {
    auto man = parse_manifest(dir_path + "/manifest.json");
    if (man.empty()) return false;
    std::ifstream bin(dir_path + "/weights.orvxq4", std::ios::binary);
    if (!bin) return false;

    auto load_q4 = [&](const std::string& key, Q4Weight& dst) -> bool {
        auto it = man.find(key);
        if (it == man.end() || it->second.kind != "q4") return false;
        const auto& e = it->second;
        dst.N = static_cast<int>(e.shape[0]);
        dst.K = static_cast<int>(e.shape[1]);
        dst.packed = persistent_arena().allocate(e.packed_bytes);
        dst.scales = persistent_arena().allocate(e.scales_bytes);
        bin.seekg(static_cast<std::streamoff>(e.packed_offset));
        bin.read(static_cast<char*>(dst.packed.host_ptr), static_cast<std::streamsize>(e.packed_bytes));
        bin.seekg(static_cast<std::streamoff>(e.scales_offset));
        bin.read(static_cast<char*>(dst.scales.host_ptr), static_cast<std::streamsize>(e.scales_bytes));
        return true;
    };

    auto load_f32 = [&](const std::string& key, Tensor& dst) -> bool {
        auto it = man.find(key);
        if (it == man.end() || it->second.kind != "f32") return false;
        const auto& e = it->second;
        dst = Tensor::empty(e.shape, false, true);
        bin.seekg(static_cast<std::streamoff>(e.offset));
        bin.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(e.bytes));
        return true;
    };

    if (!load_q4("model.language_model.embed_tokens.weight", embed_tokens)) return false;
    if (!load_f32("model.language_model.norm.weight", final_norm)) return false;
    adjust_norm_plus_one(final_norm);

    layers.clear();
    layers.resize(static_cast<size_t>(config.num_hidden_layers));
    for (int l = 0; l < config.num_hidden_layers; ++l) {
        std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        auto& ly = layers[static_cast<size_t>(l)];
        ly.is_full_attn = (((l + 1) % config.full_attention_interval) == 0);
        if (!load_f32(p + "input_layernorm.weight", ly.input_norm)) return false;
        if (!load_f32(p + "post_attention_layernorm.weight", ly.post_attn_norm)) return false;
        adjust_norm_plus_one(ly.input_norm);
        adjust_norm_plus_one(ly.post_attn_norm);

        if (ly.is_full_attn) {
            if (!load_q4(p + "self_attn.q_proj.weight", ly.q_proj)) return false;
            if (!load_q4(p + "self_attn.k_proj.weight", ly.k_proj)) return false;
            if (!load_q4(p + "self_attn.v_proj.weight", ly.v_proj)) return false;
            if (!load_q4(p + "self_attn.o_proj.weight", ly.o_proj)) return false;
            if (!load_f32(p + "self_attn.q_norm.weight", ly.q_norm)) return false;
            if (!load_f32(p + "self_attn.k_norm.weight", ly.k_norm)) return false;
            adjust_norm_plus_one(ly.q_norm);
            adjust_norm_plus_one(ly.k_norm);
        } else {
            if (!load_q4(p + "linear_attn.in_proj_qkv.weight", ly.in_proj_qkv)) return false;
            if (!load_q4(p + "linear_attn.in_proj_z.weight", ly.in_proj_z)) return false;
            if (!load_q4(p + "linear_attn.in_proj_a.weight", ly.in_proj_a)) return false;
            if (!load_q4(p + "linear_attn.in_proj_b.weight", ly.in_proj_b)) return false;
            if (!load_q4(p + "linear_attn.out_proj.weight", ly.out_proj)) return false;
            if (!load_f32(p + "linear_attn.conv1d.weight", ly.conv1d_w)) return false;
            if (!load_f32(p + "linear_attn.A_log", ly.A_log)) return false;
            if (!load_f32(p + "linear_attn.dt_bias", ly.dt_bias)) return false;
            if (!load_f32(p + "linear_attn.norm.weight", ly.lin_norm)) return false;
        }
        if (!load_q4(p + "mlp.gate_proj.weight", ly.gate_proj)) return false;
        if (!load_q4(p + "mlp.up_proj.weight", ly.up_proj)) return false;
        if (!load_q4(p + "mlp.down_proj.weight", ly.down_proj)) return false;
    }
    return true;
}

void Qwen35LM::inject_lora(int rank, float alpha, uint64_t seed) {
    float sc = alpha / static_cast<float>(rank);
    auto make_ad = [&](int in_d, int out_d, uint64_t s) {
        hf::LoRAAdapter ad;
        ad.A = Tensor::randn({in_d, rank}, s, 1.0f / std::sqrt(static_cast<float>(in_d)), true, true);
        ad.B = Tensor::zeros({rank, out_d}, true, true);
        ad.scale = sc;
        ad.active = true;
        return ad;
    };
    for (size_t l = 0; l < layers.size(); ++l) {
        auto& ly = layers[l];
        if (ly.is_full_attn) {
            ly.lora_attn_in = make_ad(ly.q_proj.K, ly.q_proj.N, seed + l * 10 + 1);
            ly.lora_attn_out = make_ad(ly.o_proj.K, ly.o_proj.N, seed + l * 10 + 2);
        } else {
            ly.lora_attn_in = make_ad(ly.in_proj_qkv.K, ly.in_proj_qkv.N, seed + l * 10 + 1);
            ly.lora_attn_out = make_ad(ly.out_proj.K, ly.out_proj.N, seed + l * 10 + 2);
        }
        ly.lora_mlp_down = make_ad(ly.down_proj.K, ly.down_proj.N, seed + l * 10 + 3);
    }
}

std::vector<Tensor> Qwen35LM::lora_parameters() {
    std::vector<Tensor> ps;
    for (auto& ly : layers) {
        if (ly.lora_attn_in.active) { ps.push_back(ly.lora_attn_in.A); ps.push_back(ly.lora_attn_in.B); }
        if (ly.lora_attn_out.active) { ps.push_back(ly.lora_attn_out.A); ps.push_back(ly.lora_attn_out.B); }
        if (ly.lora_mlp_down.active) { ps.push_back(ly.lora_mlp_down.A); ps.push_back(ly.lora_mlp_down.B); }
    }
    return ps;
}

bool Qwen35LM::save_lora(const std::string& path) const {
    std::unordered_map<std::string, Tensor> out;
    for (size_t l = 0; l < layers.size(); ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        const auto& ly = layers[l];
        if (ly.lora_attn_in.active) { out[p + "attn_in.A"] = ly.lora_attn_in.A; out[p + "attn_in.B"] = ly.lora_attn_in.B; }
        if (ly.lora_attn_out.active) { out[p + "attn_out.A"] = ly.lora_attn_out.A; out[p + "attn_out.B"] = ly.lora_attn_out.B; }
        if (ly.lora_mlp_down.active) { out[p + "mlp_down.A"] = ly.lora_mlp_down.A; out[p + "mlp_down.B"] = ly.lora_mlp_down.B; }
    }
    return io::save_safetensors(path, out);
}

bool Qwen35LM::load_lora(const std::string& path) {
    io::SafetensorsFile sf;
    if (!sf.open(path)) return false;
    for (size_t l = 0; l < layers.size(); ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& ly = layers[l];
        auto cp = [&](const std::string& k, Tensor& dst) {
            if (!sf.tensors.count(k)) return;
            Tensor src = sf.load_tensor(k, false, false);
            if (src.numel() == dst.numel()) std::memcpy(dst.data(), src.data(), dst.numel() * sizeof(float));
        };
        if (ly.lora_attn_in.active) { cp(p + "attn_in.A", ly.lora_attn_in.A); cp(p + "attn_in.B", ly.lora_attn_in.B); }
        if (ly.lora_attn_out.active) { cp(p + "attn_out.A", ly.lora_attn_out.A); cp(p + "attn_out.B", ly.lora_attn_out.B); }
        if (ly.lora_mlp_down.active) { cp(p + "mlp_down.A", ly.lora_mlp_down.A); cp(p + "mlp_down.B", ly.lora_mlp_down.B); }
    }
    return true;
}

Tensor Qwen35LM::forward_logits(const std::vector<int32_t>& token_ids) {
    const int S = static_cast<int>(token_ids.size());
    Tensor h = q4_embed_lookup(embed_tokens, token_ids);

    for (auto& ly : layers) {
        Tensor hn = rms_norm(h, ly.input_norm, config.rms_norm_eps);
        Tensor attn_out;

        if (ly.is_full_attn) {
            Tensor qg = q4_linear(hn, ly.q_proj, &ly.lora_attn_in);
            const int H = config.num_attention_heads;
            const int HD = config.head_dim;
            const int QDM = H * HD;
            bool req_q = qg.requires_grad();
            Tensor q_raw = Tensor::empty({S, QDM}, req_q, false);
            Tensor gate = Tensor::empty({S, QDM}, req_q, false);
            for (int t = 0; t < S; ++t) {
                for (int hd_i = 0; hd_i < H; ++hd_i) {
                    const float* src = qg.data() + static_cast<size_t>(t) * (2 * QDM) + hd_i * (2 * HD);
                    std::memcpy(q_raw.data() + static_cast<size_t>(t) * QDM + hd_i * HD, src, static_cast<size_t>(HD) * sizeof(float));
                    std::memcpy(gate.data() + static_cast<size_t>(t) * QDM + hd_i * HD, src + HD, static_cast<size_t>(HD) * sizeof(float));
                }
            }
            if (req_q) {
                auto qg_i = qg.impl(), qr_i = q_raw.impl(), gt_i = gate.impl();
                qr_i->parents = {qg_i};
                qr_i->backward_fn = [qg_i, qr_i, S, H, HD, QDM]() {
                    qg_i->ensure_grad();
                    for (int t = 0; t < S; ++t)
                        for (int hi = 0; hi < H; ++hi) {
                            const float* g = qr_i->grad_ptr() + static_cast<size_t>(t) * QDM + hi * HD;
                            float* d = qg_i->grad_ptr() + static_cast<size_t>(t) * (2 * QDM) + hi * (2 * HD);
                            for (int j = 0; j < HD; ++j) d[j] += g[j];
                        }
                };
                gt_i->parents = {qg_i};
                gt_i->backward_fn = [qg_i, gt_i, S, H, HD, QDM]() {
                    qg_i->ensure_grad();
                    for (int t = 0; t < S; ++t)
                        for (int hi = 0; hi < H; ++hi) {
                            const float* g = gt_i->grad_ptr() + static_cast<size_t>(t) * QDM + hi * HD;
                            float* d = qg_i->grad_ptr() + static_cast<size_t>(t) * (2 * QDM) + hi * (2 * HD) + HD;
                            for (int j = 0; j < HD; ++j) d[j] += g[j];
                        }
                };
            }
            Tensor k_raw = q4_linear(hn, ly.k_proj);
            Tensor v_raw = q4_linear(hn, ly.v_proj);

            Tensor q = head_rms_norm_partial_rope(q_raw, ly.q_norm, H, HD, config.rotary_dim, config.rope_theta, config.rms_norm_eps);
            Tensor k = head_rms_norm_partial_rope(k_raw, ly.k_norm, config.num_key_value_heads, HD, config.rotary_dim, config.rope_theta, config.rms_norm_eps);
            Tensor k_exp = expand_kv_gqa(k, S, config.num_key_value_heads, H, HD);
            Tensor v_exp = expand_kv_gqa(v_raw, S, config.num_key_value_heads, H, HD);

            Tensor ao = causal_attention(q, k_exp, v_exp, H);
            bool req_g = ao.requires_grad() || gate.requires_grad();
            Tensor gated = Tensor::empty({S, QDM}, req_g, false);
            bool use_gpu_g = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (use_gpu_g) {
                metal::sigmoid_mul_f32(ao.buffer(), gate.buffer(), gated.buffer(), ao.numel());
            } else {
                for (size_t i = 0; i < ao.numel(); ++i) {
                    float gv = gate.data()[i];
                    float sig = 1.0f / (1.0f + std::exp(-std::clamp(gv, -40.0f, 40.0f)));
                    gated.data()[i] = ao.data()[i] * sig;
                }
            }
            if (req_g) {
                auto a_i = ao.impl(), g_i = gate.impl(), o_i = gated.impl();
                o_i->parents = {a_i, g_i};
                o_i->backward_fn = [a_i, g_i, o_i]() {
                    if (a_i->requires_grad) a_i->ensure_grad();
                    if (g_i->requires_grad) g_i->ensure_grad();
                    bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
                    if (gpu) {
                        metal::sigmoid_mul_backward_f32(
                            a_i->data, g_i->data, o_i->grad,
                            a_i->requires_grad ? &a_i->grad : nullptr,
                            g_i->requires_grad ? &g_i->grad : nullptr,
                            o_i->numel);
                        return;
                    }
                    for (size_t i = 0; i < o_i->numel; ++i) {
                        float gv = g_i->ptr()[i];
                        float sig = 1.0f / (1.0f + std::exp(-std::clamp(gv, -40.0f, 40.0f)));
                        float dy = o_i->grad_ptr()[i];
                        if (a_i->requires_grad) a_i->grad_ptr()[i] += dy * sig;
                        if (g_i->requires_grad) g_i->grad_ptr()[i] += dy * a_i->ptr()[i] * sig * (1.0f - sig);
                    }
                };
            }
            attn_out = q4_linear(gated, ly.o_proj, &ly.lora_attn_out);
        } else {
            Tensor qkv = q4_linear(hn, ly.in_proj_qkv, &ly.lora_attn_in);
            Tensor qkv_act = depthwise_causal_conv1d_silu(qkv, ly.conv1d_w, config.linear_conv_kernel);
            Tensor z = q4_linear(hn, ly.in_proj_z);
            Tensor a = q4_linear(hn, ly.in_proj_a);
            Tensor b = q4_linear(hn, ly.in_proj_b);
            Tensor dn = gated_deltanet_op(qkv_act, z, a, b, ly.A_log, ly.dt_bias, ly.lin_norm,
                                          config.linear_num_key_heads, config.linear_key_head_dim,
                                          config.linear_num_value_heads, config.linear_value_head_dim,
                                          config.rms_norm_eps);
            attn_out = q4_linear(dn, ly.out_proj, &ly.lora_attn_out);
        }

        h = add(h, attn_out);

        Tensor fn = rms_norm(h, ly.post_attn_norm, config.rms_norm_eps);
        Tensor g_mlp = q4_linear(fn, ly.gate_proj);
        Tensor u_mlp = q4_linear(fn, ly.up_proj);
        Tensor act = fused_swiglu(g_mlp, u_mlp);
        Tensor down = q4_linear(act, ly.down_proj, &ly.lora_mlp_down);
        h = add(h, down);
    }

    Tensor hf = rms_norm(h, final_norm, config.rms_norm_eps);
    return q4_linear(hf, embed_tokens);
}

float Qwen35LM::eval_ce_loss(const std::vector<int32_t>& token_ids, int mask_prefix) {
    if (token_ids.size() < 2) return 0.0f;
    NoGradGuard ng;
    auto cp = scratch_arena().save();
    std::vector<int32_t> inp(token_ids.begin(), token_ids.end() - 1);
    std::vector<int32_t> tgt(token_ids.begin() + 1, token_ids.end());
    Tensor logits = forward_logits(inp);
    const int S = static_cast<int>(inp.size());
    const int V = config.vocab_size;
    int start = std::max(0, std::min(S - 1, mask_prefix));
    double tot = 0.0;
    int cnt = 0;
    for (int r = start; r < S; ++r) {
        const float* row = logits.data() + static_cast<size_t>(r) * V;
        float mx = row[0];
        for (int v = 1; v < V; ++v) if (row[v] > mx) mx = row[v];
        double s = 0.0;
        for (int v = 0; v < V; ++v) s += std::exp(static_cast<double>(row[v] - mx));
        int t = std::max(0, std::min(V - 1, tgt[static_cast<size_t>(r)]));
        tot += (static_cast<double>(mx) + std::log(s)) - static_cast<double>(row[t]);
        ++cnt;
    }
    scratch_arena().restore(cp);
    return static_cast<float>(tot / std::max(1, cnt));
}

std::vector<int32_t> Qwen35LM::generate(const std::vector<int32_t>& prompt_ids,
                                        int max_new_tokens, float temperature,
                                        int top_k, uint64_t seed) {
    NoGradGuard ng;
    std::vector<int32_t> seq = prompt_ids;
    if (seq.empty()) seq.push_back(0);
    std::mt19937 rng(static_cast<uint32_t>(seed));
    const int V = config.vocab_size;
    for (int step = 0; step < max_new_tokens; ++step) {
        auto cp = scratch_arena().save();
        Tensor logits = forward_logits(seq);
        const float* last = logits.data() + (seq.size() - 1) * static_cast<size_t>(V);
        int32_t next_id = 0;
        if (temperature <= 1e-5f) {
            float best = last[0];
            for (int v = 1; v < V; ++v) if (last[v] > best) { best = last[v]; next_id = v; }
        } else {
            std::vector<std::pair<float, int32_t>> cand(static_cast<size_t>(V));
            for (int v = 0; v < V; ++v) cand[static_cast<size_t>(v)] = {last[v] / temperature, v};
            int k = std::max(1, std::min(top_k, V));
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            float mx = cand[0].first;
            std::vector<double> probs(static_cast<size_t>(k));
            for (int i = 0; i < k; ++i) probs[static_cast<size_t>(i)] = std::exp(cand[static_cast<size_t>(i)].first - mx);
            std::discrete_distribution<int> dist(probs.begin(), probs.end());
            next_id = cand[static_cast<size_t>(dist(rng))].second;
        }
        scratch_arena().restore(cp);
        seq.push_back(next_id);
        if (next_id == 248044 || next_id == 248046) break;
    }
    return seq;
}

}
}
