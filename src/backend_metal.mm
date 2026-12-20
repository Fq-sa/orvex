#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "orvex/backends.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace orvex {
namespace metal {

namespace {

static const char* kBuiltinMetalSource = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct RmsParams {
    uint rows;
    uint cols;
    float eps;
};

kernel void orvex_rms_norm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= p.rows) return;
    device const float* xr = x + row * p.cols;
    device float* yr = out + row * p.cols;

    float partial = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        float v = xr[c];
        partial += v * v;
    }
    partial = simd_sum(partial);
    threadgroup float shared[32];
    if ((tid & 31) == 0) shared[tid >> 5] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < ((tg_size + 31) >> 5)) ? shared[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0) shared[0] = rsqrt(total / float(p.cols) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared[0];
    for (uint c = tid; c < p.cols; c += tg_size) {
        yr[c] = xr[c] * inv_rms * w[c];
    }
}

kernel void orvex_rms_norm_bwd_dx(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dx [[buffer(3)]],
    device float* inv_rms_out [[buffer(4)]],
    constant RmsParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= p.rows) return;
    device const float* xr = x + row * p.cols;
    device const float* dyr = dy + row * p.cols;
    device float* dxr = dx + row * p.cols;

    float sum_sq = 0.0f;
    float dot_dywx = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        float xv = xr[c];
        sum_sq += xv * xv;
        dot_dywx += dyr[c] * w[c] * xv;
    }
    sum_sq = simd_sum(sum_sq);
    dot_dywx = simd_sum(dot_dywx);

    threadgroup float sh_sq[32];
    threadgroup float sh_dot[32];
    if ((tid & 31) == 0) {
        sh_sq[tid >> 5] = sum_sq;
        sh_dot[tid >> 5] = dot_dywx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nsimds = (tg_size + 31) >> 5;
    float tot_sq = (tid < nsimds) ? sh_sq[tid] : 0.0f;
    float tot_dot = (tid < nsimds) ? sh_dot[tid] : 0.0f;
    tot_sq = simd_sum(tot_sq);
    tot_dot = simd_sum(tot_dot);
    if (tid == 0) {
        float inv_rms = rsqrt(tot_sq / float(p.cols) + p.eps);
        sh_sq[0] = inv_rms;
        sh_dot[0] = (tot_dot * inv_rms * inv_rms * inv_rms) / float(p.cols);
        inv_rms_out[row] = inv_rms;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sh_sq[0];
    float coeff = sh_dot[0];
    for (uint c = tid; c < p.cols; c += tg_size) {
        dxr[c] += dyr[c] * w[c] * inv_rms - xr[c] * coeff;
    }
}

kernel void orvex_rms_norm_bwd_dw(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* inv_rms [[buffer(2)]],
    device float* dw [[buffer(3)]],
    constant RmsParams& p [[buffer(4)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= p.cols) return;
    float acc = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        acc += dy[r * p.cols + col] * x[r * p.cols + col] * inv_rms[r];
    }
    dw[col] += acc;
}

kernel void orvex_fused_swiglu_vec4(
    device const float4* gate [[buffer(0)]],
    device const float4* up [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant uint& n4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n4) return;
    float4 g = gate[gid];
    float4 u = up[gid];
    out[gid] = (g / (1.0f + exp(-g))) * u;
}

kernel void orvex_fused_swiglu_bwd_vec4(
    device const float4* gate [[buffer(0)]],
    device const float4* up [[buffer(1)]],
    device const float4* dy [[buffer(2)]],
    device float4* dgate [[buffer(3)]],
    device float4* dup [[buffer(4)]],
    constant uint& n4 [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n4) return;
    float4 g = gate[gid];
    float4 u = up[gid];
    float4 d = dy[gid];
    float4 sig = 1.0f / (1.0f + exp(-g));
    float4 silu = g * sig;
    float4 dsilu = sig * (1.0f + g * (1.0f - sig));
    dup[gid] += d * silu;
    dgate[gid] += d * u * dsilu;
}

struct AttnParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    float scale;
};

kernel void orvex_causal_flash_attn_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.y;
    uint i = tgid.x;
    if (h >= p.num_heads || i >= p.seq_len) return;

    uint d_model = p.num_heads * p.head_dim;
    device const float* qi = Q + i * d_model + h * p.head_dim;
    device float* oi = O + i * d_model + h * p.head_dim;

    float q_val = (tid < p.head_dim) ? qi[tid] : 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;
    threadgroup float sh[32];
    threadgroup float sh_res;
    uint nsimds = (p.head_dim + 31) >> 5;

    for (uint j = 0; j <= i; ++j) {
        device const float* kj = K + j * d_model + h * p.head_dim;
        device const float* vj = V + j * d_model + h * p.head_dim;

        float prod = (tid < p.head_dim) ? (q_val * kj[tid]) : 0.0f;
        float dot = simd_sum(prod);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31) == 0) sh[tid >> 5] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (tid < nsimds) ? sh[tid] : 0.0f;
        score = simd_sum(score);
        if (tid == 0) sh_res = score * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s_ij = sh_res;

        float m_new = max(m_i, s_ij);
        float alpha = exp(m_i - m_new);
        float beta = exp(s_ij - m_new);
        l_i = l_i * alpha + beta;
        float v_val = (tid < p.head_dim) ? vj[tid] : 0.0f;
        acc = acc * alpha + beta * v_val;
        m_i = m_new;
    }

    if (tid < p.head_dim) {
        oi[tid] = acc / l_i;
    }
}

kernel void orvex_causal_flash_attn_bwd_dq_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* dO [[buffer(3)]],
    device float* dQ [[buffer(4)]],
    constant AttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.y;
    uint i = tgid.x;
    if (h >= p.num_heads || i >= p.seq_len) return;

    uint d_model = p.num_heads * p.head_dim;
    device const float* qi = Q + i * d_model + h * p.head_dim;
    device const float* doi = dO + i * d_model + h * p.head_dim;
    device float* dqi = dQ + i * d_model + h * p.head_dim;

    float q_val = (tid < p.head_dim) ? qi[tid] : 0.0f;
    float do_val = (tid < p.head_dim) ? doi[tid] : 0.0f;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_val = 0.0f;
    threadgroup float sh[32];
    threadgroup float sh_res;
    uint nsimds = (p.head_dim + 31) >> 5;

    for (uint j = 0; j <= i; ++j) {
        device const float* kj = K + j * d_model + h * p.head_dim;
        device const float* vj = V + j * d_model + h * p.head_dim;
        float dot = simd_sum((tid < p.head_dim) ? (q_val * kj[tid]) : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31) == 0) sh[tid >> 5] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
        if (tid == 0) sh_res = sc * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s_ij = sh_res;

        float m_new = max(m_i, s_ij);
        float alpha = exp(m_i - m_new);
        float beta = exp(s_ij - m_new);
        l_i = l_i * alpha + beta;
        o_val = o_val * alpha + beta * ((tid < p.head_dim) ? vj[tid] : 0.0f);
        m_i = m_new;
    }
    o_val /= l_i;

    float D_part = simd_sum((tid < p.head_dim) ? (do_val * o_val) : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) sh[tid >> 5] = D_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float D_tot = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
    if (tid == 0) sh_res = D_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float D_i = sh_res;

    float dq_acc = 0.0f;
    for (uint j = 0; j <= i; ++j) {
        device const float* kj = K + j * d_model + h * p.head_dim;
        device const float* vj = V + j * d_model + h * p.head_dim;
        float k_val = (tid < p.head_dim) ? kj[tid] : 0.0f;
        float v_val = (tid < p.head_dim) ? vj[tid] : 0.0f;

        float dot_qk = simd_sum(q_val * k_val);
        float dot_dov = simd_sum(do_val * v_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31) == 0) sh[tid >> 5] = dot_qk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s_tot = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
        if (tid == 0) sh_res = s_tot * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p_ij = exp(sh_res - m_i) / l_i;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31) == 0) sh[tid >> 5] = dot_dov;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dp_tot = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
        if (tid == 0) sh_res = dp_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ds_ij = p_ij * (sh_res - D_i) * p.scale;

        dq_acc = fma(ds_ij, k_val, dq_acc);
    }
    if (tid < p.head_dim) {
        dqi[tid] += dq_acc;
    }
}

kernel void orvex_causal_flash_attn_bwd_dkv_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* dO [[buffer(3)]],
    device float* dK [[buffer(4)]],
    device float* dV [[buffer(5)]],
    constant AttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.y;
    uint j = tgid.x;
    if (h >= p.num_heads || j >= p.seq_len) return;

    uint d_model = p.num_heads * p.head_dim;
    device const float* kj = K + j * d_model + h * p.head_dim;
    device const float* vj = V + j * d_model + h * p.head_dim;
    device float* dkj = dK + j * d_model + h * p.head_dim;
    device float* dvj = dV + j * d_model + h * p.head_dim;

    float k_val = (tid < p.head_dim) ? kj[tid] : 0.0f;
    float v_val = (tid < p.head_dim) ? vj[tid] : 0.0f;
    float dk_acc = 0.0f;
    float dv_acc = 0.0f;
    threadgroup float sh[32];
    threadgroup float sh_res;
    uint nsimds = (p.head_dim + 31) >> 5;

    for (uint i = j; i < p.seq_len; ++i) {
        device const float* qi = Q + i * d_model + h * p.head_dim;
        device const float* doi = dO + i * d_model + h * p.head_dim;
        float q_val = (tid < p.head_dim) ? qi[tid] : 0.0f;
        float do_val = (tid < p.head_dim) ? doi[tid] : 0.0f;

        float m_i = -1e30f;
        float l_i = 0.0f;
        float o_val = 0.0f;
        float s_ij_target = 0.0f;
        for (uint t = 0; t <= i; ++t) {
            device const float* kt = K + t * d_model + h * p.head_dim;
            device const float* vt = V + t * d_model + h * p.head_dim;
            float dot = simd_sum((tid < p.head_dim) ? (q_val * kt[tid]) : 0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 31) == 0) sh[tid >> 5] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
            if (tid == 0) sh_res = sc * p.scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s_it = sh_res;
            if (t == j) s_ij_target = s_it;

            float m_new = max(m_i, s_it);
            float alpha = exp(m_i - m_new);
            float beta = exp(s_it - m_new);
            l_i = l_i * alpha + beta;
            o_val = o_val * alpha + beta * ((tid < p.head_dim) ? vt[tid] : 0.0f);
            m_i = m_new;
        }
        o_val /= l_i;

        float p_ij = exp(s_ij_target - m_i) / l_i;

        float D_part = simd_sum((tid < p.head_dim) ? (do_val * o_val) : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31) == 0) sh[tid >> 5] = D_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float D_tot = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
        if (tid == 0) sh_res = D_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float D_i = sh_res;

        float dp_part = simd_sum(do_val * v_val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31) == 0) sh[tid >> 5] = dp_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dp_tot = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
        if (tid == 0) sh_res = dp_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ds_ij = p_ij * (sh_res - D_i) * p.scale;
        dk_acc = fma(ds_ij, q_val, dk_acc);
        dv_acc = fma(p_ij, do_val, dv_acc);
    }

    if (tid < p.head_dim) {
        dkj[tid] += dk_acc;
        dvj[tid] += dv_acc;
    }
}

struct CeParams {
    uint rows;
    uint vocab;
    uint compute_grad;
};

kernel void orvex_cross_entropy_f32(
    device const float* logits [[buffer(0)]],
    device const int* targets [[buffer(1)]],
    device float* row_losses [[buffer(2)]],
    device float* dlogits [[buffer(3)]],
    constant CeParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= p.rows) return;
    device const float* x = logits + row * p.vocab;
    device float* dx = dlogits + row * p.vocab;
    int tgt = targets[row];

    float local_max = -1e30f;
    for (uint v = tid; v < p.vocab; v += tg_size) {
        local_max = max(local_max, x[v]);
    }
    local_max = simd_max(local_max);
    threadgroup float sh[32];
    if ((tid & 31) == 0) sh[tid >> 5] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsimds = (tg_size + 31) >> 5;
    float mx = (tid < nsimds) ? sh[tid] : -1e30f;
    mx = simd_max(mx);
    if (tid == 0) sh[0] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = sh[0];

    float local_sum = 0.0f;
    for (uint v = tid; v < p.vocab; v += tg_size) {
        local_sum += exp(x[v] - row_max);
    }
    local_sum = simd_sum(local_sum);
    if ((tid & 31) == 0) sh[tid >> 5] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sm = (tid < nsimds) ? sh[tid] : 0.0f;
    sm = simd_sum(sm);
    if (tid == 0) {
        sh[0] = sm;
        row_losses[row] = (row_max + log(sm)) - x[tgt];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.compute_grad) {
        float inv_sum = 1.0f / sh[0];
        float inv_rows = 1.0f / float(p.rows);
        for (uint v = tid; v < p.vocab; v += tg_size) {
            float prob = exp(x[v] - row_max) * inv_sum;
            float g = (prob - (int(v) == tgt ? 1.0f : 0.0f)) * inv_rows;
            dx[v] += g;
        }
    }
}

kernel void orvex_add_vec4(
    device const float4* a [[buffer(0)]],
    device const float4* b [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant uint& n4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n4) return;
    out[gid] = a[gid] + b[gid];
}

kernel void orvex_add_inplace_vec4(
    device float4* dst [[buffer(0)]],
    device const float4* src [[buffer(1)]],
    constant uint& n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n4) return;
    dst[gid] += src[gid];
}

kernel void orvex_zero_vec4(
    device float4* buf [[buffer(0)]],
    constant uint& n4 [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n4) return;
    buf[gid] = float4(0.0f);
}

struct AdamWParams {
    uint n4;
    float beta1;
    float one_m_b1;
    float beta2;
    float one_m_b2;
    float step_size;
    float inv_sqrt_bc2;
    float eps;
    float decay;
};

kernel void orvex_fused_adamw_vec4(
    device float4* param [[buffer(0)]],
    device const float4* grad [[buffer(1)]],
    device float4* m [[buffer(2)]],
    device float4* v [[buffer(3)]],
    constant AdamWParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n4) return;
    float4 g = grad[gid];
    float4 mv = fma(float4(p.one_m_b1), g, float4(p.beta1) * m[gid]);
    float4 vv = fma(float4(p.one_m_b2), g * g, float4(p.beta2) * v[gid]);
    m[gid] = mv;
    v[gid] = vv;
    float4 denom = sqrt(vv) * p.inv_sqrt_bc2 + p.eps;
    param[gid] = param[gid] * p.decay - (p.step_size * mv) / denom;
}

struct Q4GemmParams {
    uint M;
    uint N;
    uint K;
};

kernel void orvex_q4_gemm_simd_f32(
    device const float* A [[buffer(0)]],
    device const uchar* B_q4 [[buffer(1)]],
    device const half* B_scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant Q4GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint col = tgid.x;
    uint row = tgid.y;
    if (row >= p.M || col >= p.N) return;

    device const float* a_row = A + row * p.K;
    device const uchar* b_row = B_q4 + col * (p.K >> 1);
    device const half* s_row  = B_scales + col * (p.K >> 6);

    float acc = 0.0f;
    uint num_groups = p.K >> 6;
    for (uint g = 0; g < num_groups; ++g) {
        float sc = float(s_row[g]);
        uchar packed = b_row[(g << 5) + tid];
        float w0 = float(int(packed & 0x0F) - 8);
        float w1 = float(int(packed >> 4) - 8);
        uint k_idx = (g << 6) + (tid << 1);
        float prod = fma(a_row[k_idx], w0, a_row[k_idx + 1] * w1);
        acc = fma(prod, sc, acc);
    }
    acc = simd_sum(acc);
    if (tid == 0) {
        C[row * p.N + col] = acc;
    }
}

kernel void orvex_q4_gemm_bwd_dx_f32(
    device const float* dY [[buffer(0)]],
    device const uchar* W_q4 [[buffer(1)]],
    device const half* W_scales [[buffer(2)]],
    device float* dX [[buffer(3)]],
    constant Q4GemmParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint k = gid.x;
    uint row = gid.y;
    if (row >= p.M || k >= p.K) return;

    device const float* dy_row = dY + row * p.N;
    uint byte_idx = k >> 1;
    uint shift = (k & 1) << 2;
    uint grp_idx = k >> 6;
    uint row_bytes = p.K >> 1;
    uint row_groups = p.K >> 6;

    float acc = 0.0f;
    for (uint n = 0; n < p.N; ++n) {
        uchar packed = W_q4[n * row_bytes + byte_idx];
        float w = float(int((packed >> shift) & 0x0F) - 8) * float(W_scales[n * row_groups + grp_idx]);
        acc = fma(dy_row[n], w, acc);
    }
    dX[row * p.K + k] += acc;
}

kernel void orvex_f32_to_f16_vec4(
    device const float4* src [[buffer(0)]],
    device half4* dst [[buffer(1)]],
    constant uint& n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n4) return;
    dst[gid] = half4(src[gid]);
}

kernel void orvex_f16_to_f32_vec4(
    device const half4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint& n4 [[buffer(2)]],
    constant float& beta [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n4) return;
    float4 v = float4(src[gid]);
    if (beta != 0.0f) dst[gid] = fma(float4(beta), dst[gid], v);
    else dst[gid] = v;
}

struct RopeParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    float theta;
    uint inverse;
};

kernel void orvex_rope_f32(
    device float* x [[buffer(0)]],
    constant RopeParams& p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint half_d = p.head_dim >> 1;
    uint i = gid.x;
    uint h = gid.y;
    uint pos = gid.z;
    if (i >= half_d || h >= p.num_heads || pos >= p.seq_len) return;

    uint d_model = p.num_heads * p.head_dim;
    device float* ptr = x + pos * d_model + h * p.head_dim;
    float freq = pow(p.theta, -2.0f * float(i) / float(p.head_dim));
    float angle = float(pos) * freq;
    float cs = cos(angle);
    float sn = sin(angle);
    float x0 = ptr[i];
    float x1 = ptr[i + half_d];
    if (p.inverse) {
        ptr[i]          =  x0 * cs + x1 * sn;
        ptr[i + half_d] = -x0 * sn + x1 * cs;
    } else {
        ptr[i]          = x0 * cs - x1 * sn;
        ptr[i + half_d] = x0 * sn + x1 * cs;
    }
}

struct SplitSwigluParams {
    uint rows;
    uint hidden;
};

kernel void orvex_split_swiglu_f32(
    device const float* gate_up [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant SplitSwigluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint r = gid.y;
    if (r >= p.rows || c >= p.hidden) return;
    device const float* row = gate_up + r * (p.hidden << 1);
    float g = row[c];
    float u = row[c + p.hidden];
    out[r * p.hidden + c] = (g / (1.0f + exp(-g))) * u;
}

kernel void orvex_split_swiglu_bwd_f32(
    device const float* gate_up [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dgate_up [[buffer(2)]],
    constant SplitSwigluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint r = gid.y;
    if (r >= p.rows || c >= p.hidden) return;
    uint stride = p.hidden << 1;
    device const float* row = gate_up + r * stride;
    device float* drow = dgate_up + r * stride;
    float g = row[c];
    float u = row[c + p.hidden];
    float d = dy[r * p.hidden + c];
    float sig = 1.0f / (1.0f + exp(-g));
    float silu = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    drow[c]            += d * u * dsilu;
    drow[c + p.hidden] += d * silu;
}
kernel void orvex_split_swiglu_f16(
    device const half* gate_up [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant SplitSwigluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint r = gid.y;
    if (r >= p.rows || c >= p.hidden) return;
    device const half* row = gate_up + r * (p.hidden << 1);
    float g = float(row[c]);
    float u = float(row[c + p.hidden]);
    out[r * p.hidden + c] = half((g / (1.0f + exp(-g))) * u);
}

kernel void orvex_add_f16_vec4(
    device const half4* a [[buffer(0)]],
    device const half4* b [[buffer(1)]],
    device half4* out [[buffer(2)]],
    constant uint& n4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n4) return;
    out[gid] = a[gid] + b[gid];
}

kernel void orvex_gelu_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float v = x[gid];
    out[gid] = 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
}

kernel void orvex_layer_norm_f32(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RmsParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= p.rows) return;
    device const float* xr = x + row * p.cols;
    device float* yr = out + row * p.cols;
    threadgroup float sh[32];
    uint nsimds = (tg_size + 31) >> 5;

    float s = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) s += xr[c];
    s = simd_sum(s);
    if ((tid & 31) == 0) sh[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
    if (tid == 0) sh[0] = tot / float(p.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sh[0];

    float vs = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) {
        float d = xr[c] - mean;
        vs += d * d;
    }
    vs = simd_sum(vs);
    if ((tid & 31) == 0) sh[tid >> 5] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vtot = simd_sum((tid < nsimds) ? sh[tid] : 0.0f);
    if (tid == 0) sh[0] = rsqrt(vtot / float(p.cols) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = sh[0];

    for (uint c = tid; c < p.cols; c += tg_size) {
        yr[c] = (xr[c] - mean) * inv_std * gamma[c] + beta[c];
    }
}

struct Conv2dParams {
    int N, C_in, H, W, C_out, KH, KW, OH, OW, stride, padding, has_bias;
};

kernel void orvex_conv2d_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Conv2dParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = uint(p.N * p.C_out * p.OH * p.OW);
    if (gid >= total) return;
    int ow = int(gid % uint(p.OW));
    int tmp = int(gid / uint(p.OW));
    int oh = tmp % p.OH;
    tmp /= p.OH;
    int co = tmp % p.C_out;
    int n = tmp / p.C_out;

    float acc = p.has_bias ? bias[co] : 0.0f;
    for (int ci = 0; ci < p.C_in; ++ci) {
        for (int kh = 0; kh < p.KH; ++kh) {
            int ih = oh * p.stride - p.padding + kh;
            if (ih < 0 || ih >= p.H) continue;
            for (int kw = 0; kw < p.KW; ++kw) {
                int iw = ow * p.stride - p.padding + kw;
                if (iw < 0 || iw >= p.W) continue;
                float xv = input[((n * p.C_in + ci) * p.H + ih) * p.W + iw];
                float wv = weight[((co * p.C_in + ci) * p.KH + kh) * p.KW + kw];
                acc = fma(xv, wv, acc);
            }
        }
    }
    out[gid] = acc;
}

kernel void orvex_conv2d_bwd_dx_f32(
    device const float* weight [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant Conv2dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = uint(p.N * p.C_in * p.H * p.W);
    if (gid >= total) return;
    int iw = int(gid % uint(p.W));
    int tmp = int(gid / uint(p.W));
    int ih = tmp % p.H;
    tmp /= p.H;
    int ci = tmp % p.C_in;
    int n = tmp / p.C_in;

    float acc = 0.0f;
    for (int co = 0; co < p.C_out; ++co) {
        for (int kh = 0; kh < p.KH; ++kh) {
            int h_num = ih + p.padding - kh;
            if (h_num < 0 || (h_num % p.stride) != 0) continue;
            int oh = h_num / p.stride;
            if (oh >= p.OH) continue;
            for (int kw = 0; kw < p.KW; ++kw) {
                int w_num = iw + p.padding - kw;
                if (w_num < 0 || (w_num % p.stride) != 0) continue;
                int ow = w_num / p.stride;
                if (ow >= p.OW) continue;
                float dv = dy[((n * p.C_out + co) * p.OH + oh) * p.OW + ow];
                float wv = weight[((co * p.C_in + ci) * p.KH + kh) * p.KW + kw];
                acc = fma(dv, wv, acc);
            }
        }
    }
    dx[gid] += acc;
}

kernel void orvex_conv2d_bwd_dw_f32(
    device const float* input [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dw [[buffer(2)]],
    constant Conv2dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = uint(p.C_out * p.C_in * p.KH * p.KW);
    if (gid >= total) return;
    int kw = int(gid % uint(p.KW));
    int tmp = int(gid / uint(p.KW));
    int kh = tmp % p.KH;
    tmp /= p.KH;
    int ci = tmp % p.C_in;
    int co = tmp / p.C_in;

    float acc = 0.0f;
    for (int n = 0; n < p.N; ++n) {
        for (int oh = 0; oh < p.OH; ++oh) {
            int ih = oh * p.stride - p.padding + kh;
            if (ih < 0 || ih >= p.H) continue;
            for (int ow = 0; ow < p.OW; ++ow) {
                int iw = ow * p.stride - p.padding + kw;
                if (iw < 0 || iw >= p.W) continue;
                float xv = input[((n * p.C_in + ci) * p.H + ih) * p.W + iw];
                float dv = dy[((n * p.C_out + co) * p.OH + oh) * p.OW + ow];
                acc = fma(xv, dv, acc);
            }
        }
    }
    dw[gid] += acc;
}

kernel void orvex_conv2d_bwd_db_f32(
    device const float* dy [[buffer(0)]],
    device float* db [[buffer(1)]],
    constant Conv2dParams& p [[buffer(2)]],
    uint co [[thread_position_in_grid]])
{
    if (int(co) >= p.C_out) return;
    float acc = 0.0f;
    int spatial = p.OH * p.OW;
    for (int n = 0; n < p.N; ++n) {
        device const float* dptr = dy + (n * p.C_out + int(co)) * spatial;
        for (int s = 0; s < spatial; ++s) acc += dptr[s];
    }
    db[co] += acc;
}
)";

struct MetalState {
    bool initialized = false;
    bool available = false;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> builtin_lib = nil;

    id<MTLComputePipelineState> pso_rms = nil;
    id<MTLComputePipelineState> pso_rms_bwd_dx = nil;
    id<MTLComputePipelineState> pso_rms_bwd_dw = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_swiglu_bwd = nil;
    id<MTLComputePipelineState> pso_attn_fwd = nil;
    id<MTLComputePipelineState> pso_attn_bwd_dq = nil;
    id<MTLComputePipelineState> pso_attn_bwd_dkv = nil;
    id<MTLComputePipelineState> pso_ce = nil;
    id<MTLComputePipelineState> pso_add = nil;
    id<MTLComputePipelineState> pso_add_inplace = nil;
    id<MTLComputePipelineState> pso_zero = nil;
    id<MTLComputePipelineState> pso_adamw = nil;
    id<MTLComputePipelineState> pso_q4_gemm = nil;
    id<MTLComputePipelineState> pso_q4_bwd_dx = nil;
    id<MTLComputePipelineState> pso_f32_to_f16 = nil;
    id<MTLComputePipelineState> pso_f16_to_f32 = nil;
    id<MTLComputePipelineState> pso_rope = nil;
    id<MTLComputePipelineState> pso_split_swiglu = nil;
    id<MTLComputePipelineState> pso_split_swiglu_bwd = nil;
    id<MTLComputePipelineState> pso_split_swiglu_f16 = nil;
    id<MTLComputePipelineState> pso_add_f16 = nil;
    id<MTLComputePipelineState> pso_gelu = nil;
    id<MTLComputePipelineState> pso_layer_norm = nil;
    id<MTLComputePipelineState> pso_conv2d = nil;
    id<MTLComputePipelineState> pso_conv2d_bwd_dx = nil;
    id<MTLComputePipelineState> pso_conv2d_bwd_dw = nil;
    id<MTLComputePipelineState> pso_conv2d_bwd_db = nil;

    std::unordered_map<uint64_t, void*> jit_cache;

    bool graph_active = false;
    id<MTLCommandBuffer> graph_cb = nil;
    id<MTLComputeCommandEncoder> graph_enc = nil;
};

MetalState& state() {
    static MetalState s;
    return s;
}

id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, NSString* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    id<MTLComputePipelineState> pso = [state().device newComputePipelineStateWithFunction:fn error:&err];
    if (err || !pso) {
        std::fprintf(stderr, "Metal PSO error %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    return pso;
}

void resolve_mtl(const orvx_buffer_t& buf, id<MTLBuffer> __strong& out_buf, NSUInteger& out_off) {
    auto b1 = persistent_arena().resolve_binding(buf);
    if (b1.found && b1.metal_buffer) {
        out_buf = (__bridge id<MTLBuffer>)b1.metal_buffer;
        out_off = static_cast<NSUInteger>(b1.offset);
        return;
    }
    auto b2 = scratch_arena().resolve_binding(buf);
    if (b2.found && b2.metal_buffer) {
        out_buf = (__bridge id<MTLBuffer>)b2.metal_buffer;
        out_off = static_cast<NSUInteger>(b2.offset);
        return;
    }
    out_buf = (__bridge id<MTLBuffer>)buf.device_handle;
    out_off = 0;
}

struct EncoderScope {
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    bool owned = false;

    EncoderScope() {
        auto& st = state();
        if (st.graph_active) {
            if (!st.graph_enc) st.graph_enc = [st.graph_cb computeCommandEncoder];
            enc = st.graph_enc;
            owned = false;
        } else {
            cb = [st.queue commandBuffer];
            enc = [cb computeCommandEncoder];
            owned = true;
        }
    }

    ~EncoderScope() {
        if (owned) {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        } else {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
};

}

bool initialize() {
    auto& st = state();
    if (st.initialized) return st.available;
    st.initialized = true;

    @autoreleasepool {
        st.device = MTLCreateSystemDefaultDevice();
        if (!st.device) {
            st.available = false;
            return false;
        }
        st.queue = [st.device newCommandQueue];
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kBuiltinMetalSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        st.builtin_lib = [st.device newLibraryWithSource:src options:opts error:&err];
        if (err || !st.builtin_lib) {
            std::fprintf(stderr, "Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
            st.available = false;
            return false;
        }
        st.pso_rms = make_pso(st.builtin_lib, @"orvex_rms_norm_f32");
        st.pso_rms_bwd_dx = make_pso(st.builtin_lib, @"orvex_rms_norm_bwd_dx");
        st.pso_rms_bwd_dw = make_pso(st.builtin_lib, @"orvex_rms_norm_bwd_dw");
        st.pso_swiglu = make_pso(st.builtin_lib, @"orvex_fused_swiglu_vec4");
        st.pso_swiglu_bwd = make_pso(st.builtin_lib, @"orvex_fused_swiglu_bwd_vec4");
        st.pso_attn_fwd = make_pso(st.builtin_lib, @"orvex_causal_flash_attn_f32");
        st.pso_attn_bwd_dq = make_pso(st.builtin_lib, @"orvex_causal_flash_attn_bwd_dq_f32");
        st.pso_attn_bwd_dkv = make_pso(st.builtin_lib, @"orvex_causal_flash_attn_bwd_dkv_f32");
        st.pso_ce = make_pso(st.builtin_lib, @"orvex_cross_entropy_f32");
        st.pso_add = make_pso(st.builtin_lib, @"orvex_add_vec4");
        st.pso_add_inplace = make_pso(st.builtin_lib, @"orvex_add_inplace_vec4");
        st.pso_zero = make_pso(st.builtin_lib, @"orvex_zero_vec4");
        st.pso_adamw = make_pso(st.builtin_lib, @"orvex_fused_adamw_vec4");
        st.pso_q4_gemm = make_pso(st.builtin_lib, @"orvex_q4_gemm_simd_f32");
        st.pso_q4_bwd_dx = make_pso(st.builtin_lib, @"orvex_q4_gemm_bwd_dx_f32");
        st.pso_f32_to_f16 = make_pso(st.builtin_lib, @"orvex_f32_to_f16_vec4");
        st.pso_f16_to_f32 = make_pso(st.builtin_lib, @"orvex_f16_to_f32_vec4");
        st.pso_rope = make_pso(st.builtin_lib, @"orvex_rope_f32");
        st.pso_split_swiglu = make_pso(st.builtin_lib, @"orvex_split_swiglu_f32");
        st.pso_split_swiglu_bwd = make_pso(st.builtin_lib, @"orvex_split_swiglu_bwd_f32");
        st.pso_split_swiglu_f16 = make_pso(st.builtin_lib, @"orvex_split_swiglu_f16");
        st.pso_add_f16 = make_pso(st.builtin_lib, @"orvex_add_f16_vec4");
        st.pso_gelu = make_pso(st.builtin_lib, @"orvex_gelu_f32");
        st.pso_layer_norm = make_pso(st.builtin_lib, @"orvex_layer_norm_f32");
        st.pso_conv2d = make_pso(st.builtin_lib, @"orvex_conv2d_f32");
        st.pso_conv2d_bwd_dx = make_pso(st.builtin_lib, @"orvex_conv2d_bwd_dx_f32");
        st.pso_conv2d_bwd_dw = make_pso(st.builtin_lib, @"orvex_conv2d_bwd_dw_f32");
        st.pso_conv2d_bwd_db = make_pso(st.builtin_lib, @"orvex_conv2d_bwd_db_f32");

        st.available = (st.pso_rms != nil && st.pso_attn_fwd != nil && st.pso_ce != nil && st.pso_q4_gemm != nil);
    }
    return st.available;
}

bool is_available() {
    if (!state().initialized) initialize();
    return state().available;
}

orvx_device_info_t device_info() {
    orvx_device_info_t info{};
    info.backend = ORVX_BACKEND_METAL;
    if (!is_available()) return info;
    @autoreleasepool {
        NSString* name = [state().device name];
        std::snprintf(info.name, sizeof(info.name), "%s (Metal 4 Unified)", [name UTF8String]);
        info.memory_bytes = [state().device recommendedMaxWorkingSetSize];
        info.compute_units = 8;
        info.peak_fp32_gflops = 3500.0;
        info.bandwidth_gbps = 120.0;
        info.zero_copy = 1;
    }
    return info;
}

void* wrap_zero_copy_buffer(void* page_aligned_ptr, size_t size_bytes) {
    if (!is_available()) return nullptr;
    id<MTLBuffer> buf = [state().device newBufferWithBytesNoCopy:page_aligned_ptr
                                                          length:size_bytes
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
    return (__bridge_retained void*)buf;
}

void release_metal_buffer(void* metal_buf) {
    if (!metal_buf) return;
    id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)metal_buf;
    (void)buf;
}

void begin_graph() {
    auto& st = state();
    if (!st.available || st.graph_active) return;
    st.graph_cb = [st.queue commandBuffer];
    st.graph_enc = [st.graph_cb computeCommandEncoder];
    st.graph_active = true;
}

void end_graph_and_sync() {
    auto& st = state();
    if (!st.graph_active) return;
    if (st.graph_enc) {
        [st.graph_enc endEncoding];
        st.graph_enc = nil;
    }
    [st.graph_cb commit];
    [st.graph_cb waitUntilCompleted];
    st.graph_cb = nil;
    st.graph_active = false;
}

bool in_graph() { return state().graph_active; }

bool compile_and_dispatch_jit(const KernelCodegen::GeneratedKernel& kernel,
                              const std::vector<orvx_buffer_t>& inputs,
                              const orvx_buffer_t& output,
                              size_t num_elements) {
    if (!is_available()) return false;
    auto& st = state();
    id<MTLComputePipelineState> pso = nil;

    auto it = st.jit_cache.find(kernel.cache_key);
    if (it != st.jit_cache.end()) {
        pso = (__bridge id<MTLComputePipelineState>)it->second;
    } else {
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kernel.source_code.c_str()];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = MTLMathModeFast;
            id<MTLLibrary> lib = [st.device newLibraryWithSource:src options:opts error:&err];
            if (err || !lib) return false;
            NSString* fn_name = [NSString stringWithUTF8String:kernel.kernel_name.c_str()];
            pso = make_pso(lib, fn_name);
            if (!pso) return false;
            st.jit_cache[kernel.cache_key] = (__bridge_retained void*)pso;
        }
    }

    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:pso];
        for (size_t i = 0; i < inputs.size(); ++i) {
            id<MTLBuffer> mb = nil;
            NSUInteger off = 0;
            resolve_mtl(inputs[i], mb, off);
            [scope.enc setBuffer:mb offset:off atIndex:i];
        }
        id<MTLBuffer> ob = nil;
        NSUInteger ooff = 0;
        resolve_mtl(output, ob, ooff);
        [scope.enc setBuffer:ob offset:ooff atIndex:inputs.size()];
        uint32_t N = static_cast<uint32_t>(num_elements);
        [scope.enc setBytes:&N length:sizeof(N) atIndex:inputs.size() + 1];
        [scope.enc dispatchThreads:MTLSizeMake(num_elements, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return true;
}

void matmul_f32(const orvx_buffer_t& A, const orvx_buffer_t& B, const orvx_buffer_t& C,
                int M, int N, int K, bool transA, bool transB, float beta) {
    if (!is_available()) return;
    auto& st = state();
    NSUInteger rowsA = transA ? K : M, colsA = transA ? M : K;
    NSUInteger rowsB = transB ? N : K, colsB = transB ? K : N;

    @autoreleasepool {
        id<MTLBuffer> bA = nil, bB = nil, bC = nil;
        NSUInteger oA = 0, oB = 0, oC = 0;
        resolve_mtl(A, bA, oA);
        resolve_mtl(B, bB, oB);
        resolve_mtl(C, bC, oC);

        MPSMatrixDescriptor* descA = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsA columns:colsA rowBytes:colsA * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* descB = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsB columns:colsB rowBytes:colsB * sizeof(float) dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* descC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(float) dataType:MPSDataTypeFloat32];

        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA offset:oA descriptor:descA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB offset:oB descriptor:descB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC offset:oC descriptor:descC];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:st.device
             transposeLeft:transA ? YES : NO
            transposeRight:transB ? YES : NO
                resultRows:M
             resultColumns:N
           interiorColumns:K
                     alpha:1.0
                      beta:static_cast<double>(beta)];

        if (st.graph_active) {
            if (st.graph_enc) {
                [st.graph_enc endEncoding];
                st.graph_enc = nil;
            }
            [mm encodeToCommandBuffer:st.graph_cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        } else {
            id<MTLCommandBuffer> cb = [st.queue commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
}

void matmul_f16_native(const orvx_buffer_t& A_f16, const orvx_buffer_t& B_f16, const orvx_buffer_t& C_f16,
                       int M, int N, int K, bool transA, bool transB, float beta) {
    if (!is_available()) return;
    auto& st = state();
    NSUInteger rowsA = transA ? K : M, colsA = transA ? M : K;
    NSUInteger rowsB = transB ? N : K, colsB = transB ? K : N;

    @autoreleasepool {
        id<MTLBuffer> bA = nil, bB = nil, bC = nil;
        NSUInteger oA = 0, oB = 0, oC = 0;
        resolve_mtl(A_f16, bA, oA);
        resolve_mtl(B_f16, bB, oB);
        resolve_mtl(C_f16, bC, oC);

        MPSMatrixDescriptor* descA = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsA columns:colsA rowBytes:colsA * 2 dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* descB = [MPSMatrixDescriptor matrixDescriptorWithRows:rowsB columns:colsB rowBytes:colsB * 2 dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* descC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * 2 dataType:MPSDataTypeFloat16];

        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA offset:oA descriptor:descA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB offset:oB descriptor:descB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC offset:oC descriptor:descC];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:st.device
             transposeLeft:transA ? YES : NO
            transposeRight:transB ? YES : NO
                resultRows:M
             resultColumns:N
           interiorColumns:K
                     alpha:1.0
                      beta:static_cast<double>(beta)];

        if (st.graph_active) {
            if (st.graph_enc) {
                [st.graph_enc endEncoding];
                st.graph_enc = nil;
            }
            [mm encodeToCommandBuffer:st.graph_cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        } else {
            id<MTLCommandBuffer> cb = [st.queue commandBuffer];
            [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
}

void fused_split_swiglu_f16(const orvx_buffer_t& gate_up_f16, const orvx_buffer_t& out_f16,
                            int rows, int hidden_dim) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_split_swiglu_f16];
        id<MTLBuffer> bg = nil, bo = nil; NSUInteger og = 0, oo = 0;
        resolve_mtl(gate_up_f16, bg, og); resolve_mtl(out_f16, bo, oo);
        struct { uint32_t rows, hidden; } p = { static_cast<uint32_t>(rows), static_cast<uint32_t>(hidden_dim) };
        [scope.enc setBuffer:bg offset:og atIndex:0];
        [scope.enc setBuffer:bo offset:oo atIndex:1];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:2];
        [scope.enc dispatchThreads:MTLSizeMake(hidden_dim, rows, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
}

void add_f16(const orvx_buffer_t& a_f16, const orvx_buffer_t& b_f16, const orvx_buffer_t& out_f16, size_t n) {
    if (!is_available() || (n & 3) != 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_add_f16];
        id<MTLBuffer> ba = nil, bb = nil, bo = nil; NSUInteger oa = 0, ob = 0, oo = 0;
        resolve_mtl(a_f16, ba, oa); resolve_mtl(b_f16, bb, ob); resolve_mtl(out_f16, bo, oo);
        uint32_t n4 = static_cast<uint32_t>(n / 4);
        [scope.enc setBuffer:ba offset:oa atIndex:0];
        [scope.enc setBuffer:bb offset:ob atIndex:1];
        [scope.enc setBuffer:bo offset:oo atIndex:2];
        [scope.enc setBytes:&n4 length:sizeof(n4) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void apply_rope_f32(const orvx_buffer_t& x, int seq_len, int num_heads, int head_dim, float theta) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_rope];
        id<MTLBuffer> bx = nil; NSUInteger ox = 0;
        resolve_mtl(x, bx, ox);
        struct { uint32_t seq_len, num_heads, head_dim; float theta; uint32_t inverse; } p = {
            static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads),
            static_cast<uint32_t>(head_dim), theta, 0u
        };
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:1];
        uint32_t half_d = static_cast<uint32_t>(head_dim / 2);
        [scope.enc dispatchThreads:MTLSizeMake(half_d, num_heads, seq_len)
             threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(half_d, 32), 1, 1)];
    }
}

void apply_rope_backward_f32(const orvx_buffer_t& dx, int seq_len, int num_heads, int head_dim, float theta) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_rope];
        id<MTLBuffer> bx = nil; NSUInteger ox = 0;
        resolve_mtl(dx, bx, ox);
        struct { uint32_t seq_len, num_heads, head_dim; float theta; uint32_t inverse; } p = {
            static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads),
            static_cast<uint32_t>(head_dim), theta, 1u
        };
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:1];
        uint32_t half_d = static_cast<uint32_t>(head_dim / 2);
        [scope.enc dispatchThreads:MTLSizeMake(half_d, num_heads, seq_len)
             threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(half_d, 32), 1, 1)];
    }
}

void fused_split_swiglu_f32(const orvx_buffer_t& gate_up, const orvx_buffer_t& out, int rows, int hidden_dim) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_split_swiglu];
        id<MTLBuffer> bg = nil, bo = nil; NSUInteger og = 0, oo = 0;
        resolve_mtl(gate_up, bg, og); resolve_mtl(out, bo, oo);
        struct { uint32_t rows, hidden; } p = { static_cast<uint32_t>(rows), static_cast<uint32_t>(hidden_dim) };
        [scope.enc setBuffer:bg offset:og atIndex:0];
        [scope.enc setBuffer:bo offset:oo atIndex:1];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:2];
        [scope.enc dispatchThreads:MTLSizeMake(hidden_dim, rows, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
}

void fused_split_swiglu_backward_f32(const orvx_buffer_t& gate_up, const orvx_buffer_t& dy,
                                     const orvx_buffer_t& dgate_up, int rows, int hidden_dim) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_split_swiglu_bwd];
        id<MTLBuffer> bg = nil, bdy = nil, bdg = nil; NSUInteger og = 0, ody = 0, odg = 0;
        resolve_mtl(gate_up, bg, og); resolve_mtl(dy, bdy, ody); resolve_mtl(dgate_up, bdg, odg);
        struct { uint32_t rows, hidden; } p = { static_cast<uint32_t>(rows), static_cast<uint32_t>(hidden_dim) };
        [scope.enc setBuffer:bg offset:og atIndex:0];
        [scope.enc setBuffer:bdy offset:ody atIndex:1];
        [scope.enc setBuffer:bdg offset:odg atIndex:2];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(hidden_dim, rows, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
}

void matmul_q4_f32(const orvx_buffer_t& A_f32, const orvx_buffer_t& B_q4_packed,
                   const orvx_buffer_t& B_scales_f16, const orvx_buffer_t& C_f32,
                   int M, int N, int K) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_q4_gemm];
        id<MTLBuffer> bA = nil, bQ = nil, bS = nil, bC = nil;
        NSUInteger oA = 0, oQ = 0, oS = 0, oC = 0;
        resolve_mtl(A_f32, bA, oA);
        resolve_mtl(B_q4_packed, bQ, oQ);
        resolve_mtl(B_scales_f16, bS, oS);
        resolve_mtl(C_f32, bC, oC);

        struct { uint32_t M, N, K; } params = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K)
        };
        [scope.enc setBuffer:bA offset:oA atIndex:0];
        [scope.enc setBuffer:bQ offset:oQ atIndex:1];
        [scope.enc setBuffer:bS offset:oS atIndex:2];
        [scope.enc setBuffer:bC offset:oC atIndex:3];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:4];

        [scope.enc dispatchThreadgroups:MTLSizeMake(N, M, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

void matmul_q4_backward_dx_f32(const orvx_buffer_t& dY_f32, const orvx_buffer_t& W_q4_packed,
                               const orvx_buffer_t& W_scales_f16, const orvx_buffer_t& dX_f32,
                               int M, int N, int K) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_q4_bwd_dx];
        id<MTLBuffer> bDY = nil, bQ = nil, bS = nil, bDX = nil;
        NSUInteger oDY = 0, oQ = 0, oS = 0, oDX = 0;
        resolve_mtl(dY_f32, bDY, oDY);
        resolve_mtl(W_q4_packed, bQ, oQ);
        resolve_mtl(W_scales_f16, bS, oS);
        resolve_mtl(dX_f32, bDX, oDX);

        struct { uint32_t M, N, K; } params = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K)
        };
        [scope.enc setBuffer:bDY offset:oDY atIndex:0];
        [scope.enc setBuffer:bQ offset:oQ atIndex:1];
        [scope.enc setBuffer:bS offset:oS atIndex:2];
        [scope.enc setBuffer:bDX offset:oDX atIndex:3];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:4];

        [scope.enc dispatchThreads:MTLSizeMake(K, M, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
}

void rms_norm_f32(const orvx_buffer_t& x, const orvx_buffer_t& weight,
                  const orvx_buffer_t& out, int rows, int cols, float eps) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_rms];
        id<MTLBuffer> bx = nil, bw = nil, bo = nil;
        NSUInteger ox = 0, ow = 0, oo = 0;
        resolve_mtl(x, bx, ox);
        resolve_mtl(weight, bw, ow);
        resolve_mtl(out, bo, oo);

        struct { uint32_t rows, cols; float eps; } params = {
            static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), eps
        };
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bw offset:ow atIndex:1];
        [scope.enc setBuffer:bo offset:oo atIndex:2];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:3];

        NSUInteger tg = (cols >= 1024) ? 256 : 128;
        [scope.enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void rms_norm_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& weight,
                           const orvx_buffer_t& dy, const orvx_buffer_t& dx,
                           const orvx_buffer_t& dweight, int rows, int cols, float eps) {
    if (!is_available()) return;
    orvx_buffer_t inv_rms_buf = scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
    struct { uint32_t rows, cols; float eps; } params = {
        static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), eps
    };

    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_rms_bwd_dx];
        id<MTLBuffer> bx = nil, bw = nil, bdy = nil, bdx = nil, bir = nil;
        NSUInteger ox = 0, ow = 0, ody = 0, odx = 0, oir = 0;
        resolve_mtl(x, bx, ox);
        resolve_mtl(weight, bw, ow);
        resolve_mtl(dy, bdy, ody);
        resolve_mtl(dx, bdx, odx);
        resolve_mtl(inv_rms_buf, bir, oir);

        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bw offset:ow atIndex:1];
        [scope.enc setBuffer:bdy offset:ody atIndex:2];
        [scope.enc setBuffer:bdx offset:odx atIndex:3];
        [scope.enc setBuffer:bir offset:oir atIndex:4];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:5];

        NSUInteger tg = (cols >= 1024) ? 256 : 128;
        [scope.enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_rms_bwd_dw];
        id<MTLBuffer> bx = nil, bdy = nil, bir = nil, bdw = nil;
        NSUInteger ox = 0, ody = 0, oir = 0, odw = 0;
        resolve_mtl(x, bx, ox);
        resolve_mtl(dy, bdy, ody);
        resolve_mtl(inv_rms_buf, bir, oir);
        resolve_mtl(dweight, bdw, odw);

        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bdy offset:ody atIndex:1];
        [scope.enc setBuffer:bir offset:oir atIndex:2];
        [scope.enc setBuffer:bdw offset:odw atIndex:3];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:4];

        [scope.enc dispatchThreads:MTLSizeMake(cols, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void fused_swiglu_f32(const orvx_buffer_t& gate, const orvx_buffer_t& up,
                      const orvx_buffer_t& out, size_t n) {
    if (!is_available() || (n & 3) != 0) {
        if (!state().graph_active) {
            cpu::fused_swiglu_f32(static_cast<const float*>(gate.host_ptr),
                                  static_cast<const float*>(up.host_ptr),
                                  static_cast<float*>(out.host_ptr), n);
        }
        return;
    }
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_swiglu];
        id<MTLBuffer> bg = nil, bu = nil, bo = nil;
        NSUInteger og = 0, ou = 0, oo = 0;
        resolve_mtl(gate, bg, og);
        resolve_mtl(up, bu, ou);
        resolve_mtl(out, bo, oo);
        uint32_t n4 = static_cast<uint32_t>(n / 4);
        [scope.enc setBuffer:bg offset:og atIndex:0];
        [scope.enc setBuffer:bu offset:ou atIndex:1];
        [scope.enc setBuffer:bo offset:oo atIndex:2];
        [scope.enc setBytes:&n4 length:sizeof(n4) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void fused_swiglu_backward_f32(const orvx_buffer_t& gate, const orvx_buffer_t& up,
                               const orvx_buffer_t& dy, const orvx_buffer_t& dgate,
                               const orvx_buffer_t& dup, size_t n) {
    if (!is_available() || (n & 3) != 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_swiglu_bwd];
        id<MTLBuffer> bg = nil, bu = nil, bdy = nil, bdg = nil, bdu = nil;
        NSUInteger og = 0, ou = 0, ody = 0, odg = 0, odu = 0;
        resolve_mtl(gate, bg, og);
        resolve_mtl(up, bu, ou);
        resolve_mtl(dy, bdy, ody);
        resolve_mtl(dgate, bdg, odg);
        resolve_mtl(dup, bdu, odu);
        uint32_t n4 = static_cast<uint32_t>(n / 4);
        [scope.enc setBuffer:bg offset:og atIndex:0];
        [scope.enc setBuffer:bu offset:ou atIndex:1];
        [scope.enc setBuffer:bdy offset:ody atIndex:2];
        [scope.enc setBuffer:bdg offset:odg atIndex:3];
        [scope.enc setBuffer:bdu offset:odu atIndex:4];
        [scope.enc setBytes:&n4 length:sizeof(n4) atIndex:5];
        [scope.enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void causal_attention_f32(const orvx_buffer_t& Q, const orvx_buffer_t& K,
                          const orvx_buffer_t& V, const orvx_buffer_t& O,
                          int seq_len, int num_heads, int head_dim) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_attn_fwd];
        id<MTLBuffer> bQ = nil, bK = nil, bV = nil, bO = nil;
        NSUInteger oQ = 0, oK = 0, oV = 0, oO = 0;
        resolve_mtl(Q, bQ, oQ);
        resolve_mtl(K, bK, oK);
        resolve_mtl(V, bV, oV);
        resolve_mtl(O, bO, oO);

        struct { uint32_t seq_len, num_heads, head_dim; float scale; } params = {
            static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads),
            static_cast<uint32_t>(head_dim), 1.0f / std::sqrt(static_cast<float>(head_dim))
        };
        [scope.enc setBuffer:bQ offset:oQ atIndex:0];
        [scope.enc setBuffer:bK offset:oK atIndex:1];
        [scope.enc setBuffer:bV offset:oV atIndex:2];
        [scope.enc setBuffer:bO offset:oO atIndex:3];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:4];

        NSUInteger tg = ((head_dim + 31) / 32) * 32;
        [scope.enc dispatchThreadgroups:MTLSizeMake(seq_len, num_heads, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void causal_attention_backward_f32(const orvx_buffer_t& Q, const orvx_buffer_t& K,
                                   const orvx_buffer_t& V, const orvx_buffer_t& dO,
                                   const orvx_buffer_t& dQ, const orvx_buffer_t& dK,
                                   const orvx_buffer_t& dV,
                                   int seq_len, int num_heads, int head_dim) {
    if (!is_available()) return;
    struct { uint32_t seq_len, num_heads, head_dim; float scale; } params = {
        static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads),
        static_cast<uint32_t>(head_dim), 1.0f / std::sqrt(static_cast<float>(head_dim))
    };
    NSUInteger tg = ((head_dim + 31) / 32) * 32;

    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_attn_bwd_dq];
        id<MTLBuffer> bQ = nil, bK = nil, bV = nil, bdO = nil, bdQ = nil;
        NSUInteger oQ = 0, oK = 0, oV = 0, odO = 0, odQ = 0;
        resolve_mtl(Q, bQ, oQ); resolve_mtl(K, bK, oK); resolve_mtl(V, bV, oV);
        resolve_mtl(dO, bdO, odO); resolve_mtl(dQ, bdQ, odQ);
        [scope.enc setBuffer:bQ offset:oQ atIndex:0];
        [scope.enc setBuffer:bK offset:oK atIndex:1];
        [scope.enc setBuffer:bV offset:oV atIndex:2];
        [scope.enc setBuffer:bdO offset:odO atIndex:3];
        [scope.enc setBuffer:bdQ offset:odQ atIndex:4];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:5];
        [scope.enc dispatchThreadgroups:MTLSizeMake(seq_len, num_heads, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_attn_bwd_dkv];
        id<MTLBuffer> bQ = nil, bK = nil, bV = nil, bdO = nil, bdK = nil, bdV = nil;
        NSUInteger oQ = 0, oK = 0, oV = 0, odO = 0, odK = 0, odV = 0;
        resolve_mtl(Q, bQ, oQ); resolve_mtl(K, bK, oK); resolve_mtl(V, bV, oV);
        resolve_mtl(dO, bdO, odO); resolve_mtl(dK, bdK, odK); resolve_mtl(dV, bdV, odV);
        [scope.enc setBuffer:bQ offset:oQ atIndex:0];
        [scope.enc setBuffer:bK offset:oK atIndex:1];
        [scope.enc setBuffer:bV offset:oV atIndex:2];
        [scope.enc setBuffer:bdO offset:odO atIndex:3];
        [scope.enc setBuffer:bdK offset:odK atIndex:4];
        [scope.enc setBuffer:bdV offset:odV atIndex:5];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:6];
        [scope.enc dispatchThreadgroups:MTLSizeMake(seq_len, num_heads, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void cross_entropy_f32(const orvx_buffer_t& logits, const orvx_buffer_t& targets_i32,
                       const orvx_buffer_t& row_losses, const orvx_buffer_t& dlogits,
                       int rows, int vocab_size, bool compute_grad) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_ce];
        id<MTLBuffer> bl = nil, bt = nil, br = nil, bd = nil;
        NSUInteger ol = 0, ot = 0, or_ = 0, od = 0;
        resolve_mtl(logits, bl, ol);
        resolve_mtl(targets_i32, bt, ot);
        resolve_mtl(row_losses, br, or_);
        resolve_mtl(dlogits, bd, od);

        struct { uint32_t rows, vocab, compute_grad; } params = {
            static_cast<uint32_t>(rows), static_cast<uint32_t>(vocab_size), compute_grad ? 1u : 0u
        };
        [scope.enc setBuffer:bl offset:ol atIndex:0];
        [scope.enc setBuffer:bt offset:ot atIndex:1];
        [scope.enc setBuffer:br offset:or_ atIndex:2];
        [scope.enc setBuffer:bd offset:od atIndex:3];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:4];

        NSUInteger tg = (vocab_size >= 256) ? 256 : 64;
        [scope.enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void add_f32(const orvx_buffer_t& a, const orvx_buffer_t& b, const orvx_buffer_t& out, size_t n) {
    if (!is_available() || (n & 3) != 0) {
        if (!state().graph_active) {
            cpu::add_f32(static_cast<const float*>(a.host_ptr),
                         static_cast<const float*>(b.host_ptr),
                         static_cast<float*>(out.host_ptr), n);
        }
        return;
    }
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_add];
        id<MTLBuffer> ba = nil, bb = nil, bo = nil;
        NSUInteger oa = 0, ob = 0, oo = 0;
        resolve_mtl(a, ba, oa); resolve_mtl(b, bb, ob); resolve_mtl(out, bo, oo);
        uint32_t n4 = static_cast<uint32_t>(n / 4);
        [scope.enc setBuffer:ba offset:oa atIndex:0];
        [scope.enc setBuffer:bb offset:ob atIndex:1];
        [scope.enc setBuffer:bo offset:oo atIndex:2];
        [scope.enc setBytes:&n4 length:sizeof(n4) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void add_inplace_f32(const orvx_buffer_t& dst, const orvx_buffer_t& src, size_t n) {
    if (!is_available() || (n & 3) != 0) {
        if (!state().graph_active) {
            cpu::add_inplace_f32(static_cast<float*>(dst.host_ptr),
                                 static_cast<const float*>(src.host_ptr), n);
        }
        return;
    }
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_add_inplace];
        id<MTLBuffer> bd = nil, bs = nil;
        NSUInteger od = 0, os = 0;
        resolve_mtl(dst, bd, od); resolve_mtl(src, bs, os);
        uint32_t n4 = static_cast<uint32_t>(n / 4);
        [scope.enc setBuffer:bd offset:od atIndex:0];
        [scope.enc setBuffer:bs offset:os atIndex:1];
        [scope.enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        [scope.enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void zero_f32(const orvx_buffer_t& buf, size_t n) {
    if (!is_available() || (n & 3) != 0) {
        if (!state().graph_active) std::memset(buf.host_ptr, 0, n * sizeof(float));
        return;
    }
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_zero];
        id<MTLBuffer> b = nil;
        NSUInteger o = 0;
        resolve_mtl(buf, b, o);
        uint32_t n4 = static_cast<uint32_t>(n / 4);
        [scope.enc setBuffer:b offset:o atIndex:0];
        [scope.enc setBytes:&n4 length:sizeof(n4) atIndex:1];
        [scope.enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void fused_adamw_f32(const orvx_buffer_t& param, const orvx_buffer_t& grad,
                     const orvx_buffer_t& m, const orvx_buffer_t& v,
                     size_t n, float lr, float beta1, float beta2,
                     float eps, float weight_decay, int step) {
    if (!is_available() || (n & 3) != 0) {
        if (!state().graph_active) {
            cpu::fused_adamw_f32(static_cast<float*>(param.host_ptr),
                                 static_cast<const float*>(grad.host_ptr),
                                 static_cast<float*>(m.host_ptr),
                                 static_cast<float*>(v.host_ptr),
                                 n, lr, beta1, beta2, eps, weight_decay, step);
        }
        return;
    }
    float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    struct {
        uint32_t n4;
        float beta1, one_m_b1, beta2, one_m_b2, step_size, inv_sqrt_bc2, eps, decay;
    } params = {
        static_cast<uint32_t>(n / 4),
        beta1, 1.0f - beta1,
        beta2, 1.0f - beta2,
        lr / bc1, 1.0f / std::sqrt(bc2),
        eps, 1.0f - lr * weight_decay
    };
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_adamw];
        id<MTLBuffer> bp = nil, bg = nil, bm = nil, bv = nil;
        NSUInteger op = 0, og = 0, om = 0, ov = 0;
        resolve_mtl(param, bp, op); resolve_mtl(grad, bg, og);
        resolve_mtl(m, bm, om); resolve_mtl(v, bv, ov);
        [scope.enc setBuffer:bp offset:op atIndex:0];
        [scope.enc setBuffer:bg offset:og atIndex:1];
        [scope.enc setBuffer:bm offset:om atIndex:2];
        [scope.enc setBuffer:bv offset:ov atIndex:3];
        [scope.enc setBytes:&params length:sizeof(params) atIndex:4];
        [scope.enc dispatchThreads:MTLSizeMake(params.n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void gelu_f32(const orvx_buffer_t& x, const orvx_buffer_t& out, size_t n) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_gelu];
        id<MTLBuffer> bx = nil, bo = nil; NSUInteger ox = 0, oo = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(out, bo, oo);
        uint32_t N = static_cast<uint32_t>(n);
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bo offset:oo atIndex:1];
        [scope.enc setBytes:&N length:sizeof(N) atIndex:2];
        [scope.enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void layer_norm_f32(const orvx_buffer_t& x, const orvx_buffer_t& gamma, const orvx_buffer_t& beta,
                    const orvx_buffer_t& out, int rows, int cols, float eps) {
    if (!is_available()) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_layer_norm];
        id<MTLBuffer> bx = nil, bg = nil, bb = nil, bo = nil; NSUInteger ox = 0, og = 0, ob = 0, oo = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(gamma, bg, og); resolve_mtl(beta, bb, ob); resolve_mtl(out, bo, oo);
        struct { uint32_t rows, cols; float eps; } p = { static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), eps };
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bg offset:og atIndex:1];
        [scope.enc setBuffer:bb offset:ob atIndex:2];
        [scope.enc setBuffer:bo offset:oo atIndex:3];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:4];
        NSUInteger tg = (cols >= 256) ? 256 : 64;
        [scope.enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void conv2d_f32(const orvx_buffer_t& input, const orvx_buffer_t& weight, const orvx_buffer_t* bias,
                const orvx_buffer_t& out, int N, int C_in, int H, int W,
                int C_out, int KH, int KW, int stride, int padding) {
    if (!is_available()) return;
    int OH = (H + 2 * padding - KH) / stride + 1;
    int OW = (W + 2 * padding - KW) / stride + 1;
    uint32_t total = static_cast<uint32_t>(N * C_out * OH * OW);
    struct { int N, C_in, H, W, C_out, KH, KW, OH, OW, stride, padding, has_bias; } p = {
        N, C_in, H, W, C_out, KH, KW, OH, OW, stride, padding, (bias != nullptr) ? 1 : 0
    };
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_conv2d];
        id<MTLBuffer> bi = nil, bw = nil, bb = nil, bo = nil;
        NSUInteger oi = 0, ow_off = 0, ob = 0, oo = 0;
        resolve_mtl(input, bi, oi); resolve_mtl(weight, bw, ow_off); resolve_mtl(out, bo, oo);
        if (bias) resolve_mtl(*bias, bb, ob); else { bb = bw; ob = ow_off; }
        [scope.enc setBuffer:bi offset:oi atIndex:0];
        [scope.enc setBuffer:bw offset:ow_off atIndex:1];
        [scope.enc setBuffer:bb offset:ob atIndex:2];
        [scope.enc setBuffer:bo offset:oo atIndex:3];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:4];
        [scope.enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void conv2d_backward_f32(const orvx_buffer_t& input, const orvx_buffer_t& weight,
                         const orvx_buffer_t& dy, const orvx_buffer_t* dx,
                         const orvx_buffer_t* dw, const orvx_buffer_t* db,
                         int N, int C_in, int H, int W,
                         int C_out, int KH, int KW, int stride, int padding) {
    if (!is_available()) return;
    int OH = (H + 2 * padding - KH) / stride + 1;
    int OW = (W + 2 * padding - KW) / stride + 1;
    struct { int N, C_in, H, W, C_out, KH, KW, OH, OW, stride, padding, has_bias; } p = {
        N, C_in, H, W, C_out, KH, KW, OH, OW, stride, padding, (db != nullptr) ? 1 : 0
    };
    @autoreleasepool {
        EncoderScope scope;
        id<MTLBuffer> bi = nil, bw = nil, bdy = nil;
        NSUInteger oi = 0, ow_off = 0, ody = 0;
        resolve_mtl(input, bi, oi); resolve_mtl(weight, bw, ow_off); resolve_mtl(dy, bdy, ody);
        if (dx) {
            id<MTLBuffer> bdx = nil; NSUInteger odx = 0;
            resolve_mtl(*dx, bdx, odx);
            [scope.enc setComputePipelineState:state().pso_conv2d_bwd_dx];
            [scope.enc setBuffer:bw offset:ow_off atIndex:0];
            [scope.enc setBuffer:bdy offset:ody atIndex:1];
            [scope.enc setBuffer:bdx offset:odx atIndex:2];
            [scope.enc setBytes:&p length:sizeof(p) atIndex:3];
            uint32_t tot = static_cast<uint32_t>(N * C_in * H * W);
            [scope.enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (dw) {
            id<MTLBuffer> bdw = nil; NSUInteger odw = 0;
            resolve_mtl(*dw, bdw, odw);
            [scope.enc setComputePipelineState:state().pso_conv2d_bwd_dw];
            [scope.enc setBuffer:bi offset:oi atIndex:0];
            [scope.enc setBuffer:bdy offset:ody atIndex:1];
            [scope.enc setBuffer:bdw offset:odw atIndex:2];
            [scope.enc setBytes:&p length:sizeof(p) atIndex:3];
            uint32_t tot = static_cast<uint32_t>(C_out * C_in * KH * KW);
            [scope.enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (db) {
            id<MTLBuffer> bdb = nil; NSUInteger odb = 0;
            resolve_mtl(*db, bdb, odb);
            [scope.enc setComputePipelineState:state().pso_conv2d_bwd_db];
            [scope.enc setBuffer:bdy offset:ody atIndex:0];
            [scope.enc setBuffer:bdb offset:odb atIndex:1];
            [scope.enc setBytes:&p length:sizeof(p) atIndex:2];
            [scope.enc dispatchThreads:MTLSizeMake(static_cast<uint32_t>(C_out), 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(std::min(C_out, 64), 1, 1)];
        }
    }
}

void sync() {
    if (state().graph_active) end_graph_and_sync();
}

}
}
