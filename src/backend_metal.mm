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

// Optional 64-wide attention. Each 32-lane SIMD group handles eight rows.
// Keep this library separate so devices without matrix support retain the
// generic path. Each row spans lanes connected by XOR 1 and XOR 8.
static const char* kTileSource = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
typedef simdgroup_float8x8 Tile;
struct AttnParams {uint seq_len,num_heads,head_dim; float scale;};
kernel void tile_layout(device float* result[[buffer(0)]],uint lane[[thread_index_in_threadgroup]]){
    Tile t;
    uint row=(lane>>1 & 3)+(lane>>4)*4, col=(lane&1)*2+(lane&8)/2;
    t.thread_elements()[0]=float(8*row+col);
    t.thread_elements()[1]=float(8*row+col+1);
    simdgroup_store(t,result,8);
}
inline Tile zeros(){return make_filled_simdgroup_matrix<float,8,8>(0);}
inline float row_sum(float x){
    x+=simd_shuffle_xor(x,1);
    return x+simd_shuffle_xor(x,8);
}
inline float row_max(float x){
    x=max(x,simd_shuffle_xor(x,1));
    return max(x,simd_shuffle_xor(x,8));
}
template<bool grad>
inline void row_tile(device const float* Q,device const float* K,device const float* V,
                     device const float* dO,device float* out,device float4* stats,
                     constant AttnParams& p,uint2 g,uint lane){
    uint stride=p.num_heads*64, base=g.x*8*stride+g.y*64;
    uint row=(lane>>1 & 3)+(lane>>4)*4, col=(lane&1)*2+(lane&8)/2;
    Tile q[8],dy[8],acc[8],aux[8];
    for(uint t=0;t<8;t++){
        simdgroup_load(q[t],Q+base+8*t,stride);
        if(grad)simdgroup_load(dy[t],dO+base+8*t,stride);
        acc[t]=zeros();
        if(grad)aux[t]=zeros();
    }
    float mx=-INFINITY,den=0,mean=0;
    for(uint j=0;j<=g.x;j++){
        uint start=j*8*stride+g.y*64;
        Tile score=zeros(),dp=zeros(),tval;
        for(uint t=0;t<8;t++){
            simdgroup_load(tval,K+start+8*t,stride,ulong2(0),true);
            simdgroup_multiply_accumulate(score,q[t],tval,score);
            if(grad){
                simdgroup_load(tval,V+start+8*t,stride,ulong2(0),true);
                simdgroup_multiply_accumulate(dp,dy[t],tval,dp);
            }
        }
        float2 s=float2(score.thread_elements()[0],score.thread_elements()[1])*p.scale;
        if(j==g.x){
            if(col>row)s.x=-INFINITY;
            if(col+1>row)s.y=-INFINITY;
        }
        float top=max(mx,row_max(max(s.x,s.y)));
        float alpha=exp(mx-top);
        float2 wt=exp(s-top);
        den=fma(den,alpha,row_sum(wt.x+wt.y));
        mx=top;
        score.thread_elements()[0]=wt.x;score.thread_elements()[1]=wt.y;
        if(grad){
            dp.thread_elements()[0]*=wt.x;dp.thread_elements()[1]*=wt.y;
            mean=fma(mean,alpha,row_sum(dp.thread_elements()[0]+dp.thread_elements()[1]));
        }
        for(uint t=0;t<8;t++){
            if(grad)simdgroup_load(tval,K+start+8*t,stride);
            else simdgroup_load(tval,V+start+8*t,stride);
            for(uint u=0;u<2;u++){
                acc[t].thread_elements()[u]*=alpha;
                if(grad)aux[t].thread_elements()[u]*=alpha;
            }
            simdgroup_multiply_accumulate(acc[t],score,tval,acc[t]);
            if(grad)simdgroup_multiply_accumulate(aux[t],dp,tval,aux[t]);
        }
    }
    float inv=1.0f/den;
    if(grad && col==0)stats[(g.x*8+row)*p.num_heads+g.y]=float4(mx,inv,mean*inv,0);
    for(uint t=0;t<8;t++){
        for(uint u=0;u<2;u++){
            uint i=base+row*stride+t*8+col+u;
            float val=acc[t].thread_elements()[u]*inv;
            if(grad)out[i]+=(aux[t].thread_elements()[u]-mean*val)*inv*p.scale;
            else out[i]=val;
        }
    }
}
kernel void tile_forward(device const float* q[[buffer(0)]], device const float* k[[buffer(1)]],
 device const float* v[[buffer(2)]],device float* o[[buffer(3)]],constant AttnParams& p[[buffer(4)]],
 uint2 g[[threadgroup_position_in_grid]],uint lane[[thread_index_in_threadgroup]]){
    row_tile<false>(q,k,v,nullptr,o,nullptr,p,g,lane);
}
kernel void tile_query(device const float* q[[buffer(0)]], device const float* k[[buffer(1)]],
 device const float* v[[buffer(2)]],device const float* dy[[buffer(3)]],device float* dq[[buffer(4)]],
 constant AttnParams& p[[buffer(5)]],device float4* stats[[buffer(6)]],
 uint2 g[[threadgroup_position_in_grid]],uint lane[[thread_index_in_threadgroup]]){
    row_tile<true>(q,k,v,dy,dq,stats,p,g,lane);
}
kernel void tile_kv(device const float* Q[[buffer(0)]], device const float* K[[buffer(1)]],
 device const float* V[[buffer(2)]],device const float* dO[[buffer(3)]],device float* dK[[buffer(4)]],
 device float* dV[[buffer(5)]],constant AttnParams& p[[buffer(6)]],device const float4* stats[[buffer(7)]],
 uint2 g[[threadgroup_position_in_grid]],uint lane[[thread_index_in_threadgroup]]){
    uint stride=p.num_heads*64, base=g.x*8*stride+g.y*64;
    uint row=(lane>>1 & 3)+(lane>>4)*4, col=(lane&1)*2+(lane&8)/2;
    Tile k[8],v[8],dk[8],dv[8];
    for(uint t=0;t<8;t++){
        simdgroup_load(k[t],K+base+8*t,stride);
        simdgroup_load(v[t],V+base+8*t,stride);
        dk[t]=zeros();dv[t]=zeros();
    }
    // Work in transposed score space to give each key row a single writer.
    for(uint i=g.x;i<p.seq_len/8;i++){
        uint start=i*8*stride+g.y*64;
        Tile score=zeros(),dp=zeros(),tmp;
        for(uint t=0;t<8;t++){
            simdgroup_load(tmp,Q+start+t*8,stride,ulong2(0),true);
            simdgroup_multiply_accumulate(score,k[t],tmp,score);
            simdgroup_load(tmp,dO+start+t*8,stride,ulong2(0),true);
            simdgroup_multiply_accumulate(dp,v[t],tmp,dp);
        }
        for(uint u=0;u<2;u++){
            float4 st=stats[(i*8+col+u)*p.num_heads+g.y];
            float prob=(i==g.x && col+u<row)?0:exp(score.thread_elements()[u]*p.scale-st.x)*st.y;
            score.thread_elements()[u]=prob;
            dp.thread_elements()[u]=(dp.thread_elements()[u]-st.z)*prob*p.scale;
        }
        for(uint t=0;t<8;t++){
            simdgroup_load(tmp,Q+start+t*8,stride);
            simdgroup_multiply_accumulate(dk[t],dp,tmp,dk[t]);
            simdgroup_load(tmp,dO+start+t*8,stride);
            simdgroup_multiply_accumulate(dv[t],score,tmp,dv[t]);
        }
    }
    for(uint t=0;t<8;t++)for(uint u=0;u<2;u++){
        uint idx=base+row*stride+t*8+col+u;
        dK[idx]+=dk[t].thread_elements()[u];
        dV[idx]+=dv[t].thread_elements()[u];
    }
}
)";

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

// A SIMD group owns one head row. The forward and dQ sweeps use the same
// running maximum. For dQ, keep E[K], E[dP] and E[K*dP] instead of scores.
template<uint W, bool grad>
inline void attention_row(device const float* Q, device const float* K, device const float* V,
                          device const float* dO, device float* out, device float4* stats,
                          constant AttnParams& p, uint2 pos, uint lane) {
    uint width = p.num_heads * p.head_dim;
    uint base = pos.x * width + pos.y * p.head_dim;
    float q[W], dy[W], acc[W], weighted[W];
    for (uint a=0; a<W; ++a) {
        uint d = lane + 32*a;
        q[a] = d < p.head_dim ? Q[base+d] : 0;
        dy[a] = grad && d < p.head_dim ? dO[base+d] : 0;
        acc[a] = weighted[a] = 0;
    }
    float mx = -INFINITY, denom = 0, mean = 0;
    for (uint j=0; j<=pos.x; ++j) {
        uint start = j*width + pos.y*p.head_dim;
        float k[W], v[W], score=0, dp=0;
        for (uint a=0; a<W; ++a) {
            uint d = lane + 32*a;
            k[a] = d < p.head_dim ? K[start+d] : 0;
            v[a] = d < p.head_dim ? V[start+d] : 0;
            score = fma(q[a],k[a],score);
            if (grad) dp = fma(dy[a],v[a],dp);
        }
        score = simd_sum(score)*p.scale;
        if (grad) dp = simd_sum(dp);
        float top=max(mx,score), alpha=exp(mx-top), beta=exp(score-top);
        denom = fma(denom,alpha,beta);
        mx = top;
        if (grad) mean = fma(mean,alpha,beta*dp);
        for (uint a=0; a<W; ++a) {
            acc[a] = fma(acc[a],alpha,beta*(grad ? k[a] : v[a]));
            if (grad) weighted[a] = fma(weighted[a],alpha,beta*dp*k[a]);
        }
    }
    float inv = 1.0f/denom;
    if (grad && lane==0) stats[pos.x*p.num_heads+pos.y] = float4(mx,inv,mean*inv,0);
    for (uint a=0; a<W; ++a) {
        uint d=lane+32*a;
        if (d>=p.head_dim) break;
        if (grad) out[base+d] += (weighted[a]-mean*inv*acc[a])*inv*p.scale;
        else out[base+d] = acc[a]*inv;
    }
}

template<uint W>
inline void attention_kv(device const float* Q, device const float* K, device const float* V,
                         device const float* dO, device float* dK, device float* dV,
                         device const float4* stats, constant AttnParams& p, uint2 pos, uint lane) {
    uint width = p.num_heads*p.head_dim;
    uint base = pos.x*width + pos.y*p.head_dim;
    float k[W], v[W], dk[W], dv[W];
    for (uint a=0; a<W; ++a) {
        uint d = lane+32*a;
        k[a] = d < p.head_dim ? K[base+d] : 0;
        v[a] = d < p.head_dim ? V[base+d] : 0;
        dk[a] = dv[a] = 0;
    }
    // Reuse each row's normalization and softmax derivative in O(S^2).
    for (uint i=pos.x; i<p.seq_len; ++i) {
        uint start=i*width + pos.y*p.head_dim;
        float4 st = stats[i*p.num_heads+pos.y];
        float q[W],dy[W],score=0,dp=0;
        for (uint a=0; a<W; ++a) {
            uint d=lane+32*a;
            q[a]=d<p.head_dim?Q[start+d]:0;
            dy[a]=d<p.head_dim?dO[start+d]:0;
            score=fma(k[a],q[a],score);
            dp=fma(v[a],dy[a],dp);
        }
        float prob=exp(simd_sum(score)*p.scale-st.x)*st.y;
        float ds=prob*(simd_sum(dp)-st.z)*p.scale;
        for (uint a=0; a<W; ++a) {
            dk[a]=fma(ds,q[a],dk[a]);
            dv[a]=fma(prob,dy[a],dv[a]);
        }
    }
    for (uint a=0; a<W; ++a) {
        uint d=lane+32*a;
        if (d>=p.head_dim) break;
        dK[base+d]+=dk[a];
        dV[base+d]+=dv[a];
    }
}

kernel void orvex_causal_flash_attn_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.head_dim <= 64) attention_row<2, false>(Q,K,V,nullptr,O,nullptr,p,tgid,tid);
    else if (p.head_dim <= 128) attention_row<4, false>(Q,K,V,nullptr,O,nullptr,p,tgid,tid);
    else if (p.head_dim <= 256) attention_row<8, false>(Q,K,V,nullptr,O,nullptr,p,tgid,tid);
    else attention_row<32, false>(Q,K,V,nullptr,O,nullptr,p,tgid,tid);
}

kernel void orvex_causal_flash_attn_bwd_dq_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* dO [[buffer(3)]],
    device float* dQ [[buffer(4)]],
    constant AttnParams& p [[buffer(5)]],
    device float4* stats [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.head_dim <= 64) attention_row<2, true>(Q,K,V,dO,dQ,stats,p,tgid,tid);
    else if (p.head_dim <= 128) attention_row<4, true>(Q,K,V,dO,dQ,stats,p,tgid,tid);
    else if (p.head_dim <= 256) attention_row<8, true>(Q,K,V,dO,dQ,stats,p,tgid,tid);
    else attention_row<32, true>(Q,K,V,dO,dQ,stats,p,tgid,tid);
}

kernel void orvex_causal_flash_attn_bwd_dkv_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* dO [[buffer(3)]],
    device float* dK [[buffer(4)]],
    device float* dV [[buffer(5)]],
    constant AttnParams& p [[buffer(6)]],
    device const float4* stats [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (p.head_dim <= 64) attention_kv<2>(Q,K,V,dO,dK,dV,stats,p,tgid,tid);
    else if (p.head_dim <= 128) attention_kv<4>(Q,K,V,dO,dK,dV,stats,p,tgid,tid);
    else if (p.head_dim <= 256) attention_kv<8>(Q,K,V,dO,dK,dV,stats,p,tgid,tid);
    else attention_kv<32>(Q,K,V,dO,dK,dV,stats,p,tgid,tid);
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

    float local_max = -INFINITY;
    for (uint v = tid; v < p.vocab; v += tg_size) {
        local_max = max(local_max, x[v]);
    }
    local_max = simd_max(local_max);
    threadgroup float sh[32];
    if ((tid & 31) == 0) sh[tid >> 5] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsimds = (tg_size + 31) >> 5;
    float mx = (tid < nsimds) ? sh[tid] : -INFINITY;
    mx = simd_max(mx);
    if (tid == 0) sh[0] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
        row_losses[row] = (row_max - x[tgt]) + log(sm);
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
    // All SIMD groups must read the mean before group zero reuses sh[0].
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

kernel void orvex_gelu_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float v = x[gid];
    float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    // Avoid cancellation in 1-tanh(x)^2 near saturation.
    float e = exp(-2.0f * abs(inner));
    float inv = 1.0f / (1.0f + e);
    float t = copysign((1.0f - e) * inv, inner);
    float sech2 = 4.0f * e * inv * inv;
    float d_inner = 0.7978845608f * (1.0f + 3.0f * 0.044715f * v * v);
    float dg = 0.5f * (1.0f + t) + 0.5f * v * sech2 * d_inner;
    dx[gid] += dy[gid] * dg;
}

kernel void orvex_relu_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    out[gid] = max(x[gid], 0.0f);
}

kernel void orvex_relu_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    if (x[gid] > 0.0f) dx[gid] += dy[gid];
}

kernel void orvex_scale_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant float& sc [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    out[gid] = x[gid] * sc;
}

kernel void orvex_scale_add_inplace_f32(
    device const float* dy [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant float& sc [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    dx[gid] += dy[gid] * sc;
}

kernel void orvex_sigmoid_mul_f32(
    device const float* a [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float gv = clamp(gate[gid], -40.0f, 40.0f);
    float sig = 1.0f / (1.0f + exp(-gv));
    out[gid] = a[gid] * sig;
}

kernel void orvex_sigmoid_mul_bwd_f32(
    device const float* a [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* da [[buffer(3)]],
    device float* dgate [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& flags [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float gv = clamp(gate[gid], -40.0f, 40.0f);
    float sig = 1.0f / (1.0f + exp(-gv));
    float d = dy[gid];
    if (flags & 1u) da[gid] += d * sig;
    if (flags & 2u) dgate[gid] += d * a[gid] * sig * (1.0f - sig);
}

struct LNParams {
    uint rows;
    uint cols;
    float eps;
};

kernel void orvex_layer_norm_bwd_dx_f32(
    device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant LNParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (row >= p.rows) return;
    device const float* xr = x + row * p.cols;
    device const float* dyr = dy + row * p.cols;
    device float* dxr = dx + row * p.cols;
    threadgroup float sh0[256];
    threadgroup float sh1[256];

    float s = 0.0f;
    for (uint c = tid; c < p.cols; c += tpg) s += xr[c];
    sh0[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tpg >> 1; st > 0; st >>= 1) {
        if (tid < st) sh0[tid] += sh0[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sh0[0] / float(p.cols);

    float v = 0.0f;
    for (uint c = tid; c < p.cols; c += tpg) {
        float d = xr[c] - mean;
        v += d * d;
    }
    sh0[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tpg >> 1; st > 0; st >>= 1) {
        if (tid < st) sh0[tid] += sh0[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(sh0[0] / float(p.cols) + p.eps);

    float s1 = 0.0f, s2 = 0.0f;
    for (uint c = tid; c < p.cols; c += tpg) {
        float xn = (xr[c] - mean) * inv_std;
        float dyg = dyr[c] * gamma[c];
        s1 += dyg;
        s2 += dyg * xn;
    }
    sh0[tid] = s1;
    sh1[tid] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tpg >> 1; st > 0; st >>= 1) {
        if (tid < st) { sh0[tid] += sh0[tid + st]; sh1[tid] += sh1[tid + st]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_dyg = sh0[0];
    float sum_dyg_xn = sh1[0];
    float inv_cols = 1.0f / float(p.cols);

    for (uint c = tid; c < p.cols; c += tpg) {
        float xn = (xr[c] - mean) * inv_std;
        float dyg = dyr[c] * gamma[c];
        dxr[c] += (dyg - (sum_dyg + xn * sum_dyg_xn) * inv_cols) * inv_std;
    }
}

kernel void orvex_layer_norm_bwd_dgdb_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dgamma [[buffer(2)]],
    device float* dbeta [[buffer(3)]],
    constant LNParams& p [[buffer(4)]],
    constant uint& flags [[buffer(5)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= p.cols) return;
    float sg = 0.0f, sb = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        device const float* xr = x + r * p.cols;
        float mean = 0.0f;
        for (uint c = 0; c < p.cols; ++c) mean += xr[c];
        mean /= float(p.cols);
        float var = 0.0f;
        for (uint c = 0; c < p.cols; ++c) { float d = xr[c] - mean; var += d * d; }
        float inv_std = rsqrt(var / float(p.cols) + p.eps);
        float dyv = dy[r * p.cols + col];
        sg += dyv * (xr[col] - mean) * inv_std;
        sb += dyv;
    }
    if (flags & 1u) dgamma[col] += sg;
    if (flags & 2u) dbeta[col] += sb;
}

struct GrpoParams {
    uint rows;
    uint vocab;
    float clip_eps;
    float kl_coef;
    uint compute_grad;
};

kernel void orvex_grpo_loss_f32(
    device const float* logits [[buffer(0)]],
    device const float* old_lp [[buffer(1)]],
    device const float* ref_lp [[buffer(2)]],
    device const int* actions [[buffer(3)]],
    device const float* advs [[buffer(4)]],
    device float* row_losses [[buffer(5)]],
    device float* row_kls [[buffer(6)]],
    device float* dlogits [[buffer(7)]],
    constant GrpoParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (row >= p.rows) return;
    device const float* xr = logits + row * p.vocab;
    threadgroup float sh[256];

    float lmax = -INFINITY;
    for (uint v = tid; v < p.vocab; v += tpg) lmax = max(lmax, xr[v]);
    sh[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tpg >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] = max(sh[tid], sh[tid + st]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = sh[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lsum = 0.0f;
    for (uint v = tid; v < p.vocab; v += tpg) lsum += exp(xr[v] - mx);
    sh[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tpg >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_exp = sh[0];
    float log_z = log(sum_exp);
    int a = actions[row];
    float logp = (xr[a] - mx) - log_z;
    float raw_ratio_exp = logp - old_lp[row];
    bool ratio_clamped = (raw_ratio_exp < -10.0f || raw_ratio_exp > 10.0f);
    float ratio = exp(clamp(raw_ratio_exp, -10.0f, 10.0f));
    float clipped = clamp(ratio, 1.0f - p.clip_eps, 1.0f + p.clip_eps);
    float adv = advs[row];
    float surr1 = ratio * adv;
    float surr2 = clipped * adv;
    bool use_unclipped = (surr1 <= surr2);
    float pg_loss = -(use_unclipped ? surr1 : surr2);

    float raw_delta = ref_lp[row] - logp;
    bool kl_clamped = (raw_delta < -10.0f || raw_delta > 10.0f);
    float delta = clamp(raw_delta, -10.0f, 10.0f);
    float exp_delta = exp(delta);
    float kl = exp_delta - delta - 1.0f;

    if (tid == 0) {
        row_losses[row] = pg_loss + p.kl_coef * kl;
        row_kls[row] = kl;
    }
    if (p.compute_grad) {
        float d_loss_d_logp = 0.0f;
        if (use_unclipped && !ratio_clamped) d_loss_d_logp += -ratio * adv;
        if (!kl_clamped) d_loss_d_logp += p.kl_coef * (1.0f - exp_delta);
        float coeff = d_loss_d_logp / float(p.rows);
        float inv_sum = 1.0f / sum_exp;
        device float* dr = dlogits + row * p.vocab;
        for (uint v = tid; v < p.vocab; v += tpg) {
            float pr = exp(xr[v] - mx) * inv_sum;
            float dlogp_dz = ((int(v) == a) ? 1.0f : 0.0f) - pr;
            dr[v] += coeff * dlogp_dz;
        }
    }
}

kernel void orvex_q4_embed_lookup_f32(
    device const uchar* packed [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& S [[buffer(4)]],
    constant int& V [[buffer(5)]],
    constant int& D [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x);
    int s = int(gid.y);
    if (s >= S || d >= D) return;
    int id = clamp(ids[s], 0, V - 1);
    int g = d >> 6;
    int in_g = d & 63;
    int G = D >> 6;
    float sc = float(scales[id * G + g]);
    uchar pk = packed[id * (D >> 1) + (d >> 1)];
    int q = ((in_g & 1) == 0) ? int(pk & 0x0Fu) : int(pk >> 4);
    out[s * D + d] = float(q - 8) * sc;
}

kernel void orvex_deltanet_conv1d_silu_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* pre_out [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& S [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& K [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int t = int(gid.y);
    if (t >= S || c >= C) return;
    float acc = 0.0f;
    device const float* wc = w + c * K;
    for (int k = 0; k < K; ++k) {
        int src_t = t - (K - 1 - k);
        if (src_t >= 0) acc += x[src_t * C + c] * wc[k];
    }
    pre_out[t * C + c] = acc;
    float sig = 1.0f / (1.0f + exp(-clamp(acc, -40.0f, 40.0f)));
    out[t * C + c] = acc * sig;
}

kernel void orvex_deltanet_conv1d_silu_bwd_f32(
    device const float* pre [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant int& S [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& K [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int src_t = int(gid.y);
    if (src_t >= S || c >= C) return;
    float acc = 0.0f;
    device const float* wc = w + c * K;
    for (int k = 0; k < K; ++k) {
        int t = src_t + (K - 1 - k);
        if (t >= 0 && t < S) {
            float v = pre[t * C + c];
            float sig = 1.0f / (1.0f + exp(-clamp(v, -40.0f, 40.0f)));
            float dpre = dy[t * C + c] * sig * (1.0f + v * (1.0f - sig));
            acc += dpre * wc[k];
        }
    }
    dx[src_t * C + c] += acc;
}

struct PartialRopeParams {
    int S;
    int num_heads;
    int head_dim;
    int rotary_dim;
    float theta;
    float eps;
};

kernel void orvex_head_rms_partial_rope_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    device float* inv_rms_out [[buffer(3)]],
    constant PartialRopeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]])
{
    uint tpg = tpg_v.x;
    int t = int(tgid.x);
    int h = int(tgid.y);
    if (t >= p.S || h >= p.num_heads) return;
    int D = p.num_heads * p.head_dim;
    device const float* xh = x + t * D + h * p.head_dim;
    device float* oh = out + t * D + h * p.head_dim;
    threadgroup float sh[256];
    float sq = 0.0f;
    for (int d = int(tid); d < p.head_dim; d += int(tpg)) sq += xh[d] * xh[d];
    sh[tid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tpg >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sh[0] / float(p.head_dim) + p.eps);
    if (tid == 0) inv_rms_out[t * p.num_heads + h] = inv;
    for (int d = int(tid); d < p.head_dim; d += int(tpg)) {
        oh[d] = xh[d] * inv * w[d];
    }
    threadgroup_barrier(mem_flags::mem_device);
    int half_r = p.rotary_dim >> 1;
    for (int j = int(tid); j < half_r; j += int(tpg)) {
        float freq = pow(p.theta, -2.0f * float(j) / float(p.rotary_dim));
        float ang = float(t) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = oh[j], x1 = oh[j + half_r];
        oh[j] = x0 * cs - x1 * sn;
        oh[j + half_r] = x0 * sn + x1 * cs;
    }
}

kernel void orvex_head_rms_partial_rope_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* inv_rms [[buffer(2)]],
    device const float* dy [[buffer(3)]],
    device float* dx [[buffer(4)]],
    constant PartialRopeParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]])
{
    uint tpg = tpg_v.x;
    int t = int(tgid.x);
    int h = int(tgid.y);
    if (t >= p.S || h >= p.num_heads) return;
    int D = p.num_heads * p.head_dim;
    device const float* xh = x + t * D + h * p.head_dim;
    device const float* dyh = dy + t * D + h * p.head_dim;
    device float* dxh = dx + t * D + h * p.head_dim;
    threadgroup float tmp[512];
    threadgroup float sh[256];
    for (int d = int(tid); d < p.head_dim; d += int(tpg)) tmp[d] = dyh[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int half_r = p.rotary_dim >> 1;
    for (int j = int(tid); j < half_r; j += int(tpg)) {
        float freq = pow(p.theta, -2.0f * float(j) / float(p.rotary_dim));
        float ang = float(t) * freq;
        float cs = cos(ang), sn = sin(ang);
        float g0 = tmp[j], g1 = tmp[j + half_r];
        tmp[j] = g0 * cs + g1 * sn;
        tmp[j + half_r] = -g0 * sn + g1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot = 0.0f;
    for (int d = int(tid); d < p.head_dim; d += int(tpg)) dot += tmp[d] * w[d] * xh[d];
    sh[tid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tpg >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = inv_rms[t * p.num_heads + h];
    float coeff = (sh[0] * inv * inv * inv) / float(p.head_dim);
    for (int d = int(tid); d < p.head_dim; d += int(tpg)) {
        dxh[d] += tmp[d] * w[d] * inv - xh[d] * coeff;
    }
}

struct DeltaNetParams {
    int S;
    int n_kh;
    int kd;
    int n_vh;
    int vd;
    float eps;
    int head_offset;
    int flags;
};

kernel void orvex_gated_deltanet_fwd_f32(
    device const float* qkv [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* a [[buffer(2)]],
    device const float* b [[buffer(3)]],
    device const float* A_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* raw_out [[buffer(7)]],
    device float* out [[buffer(8)]],
    device float* state_buf [[buffer(9)]],
    constant DeltaNetParams& p [[buffer(10)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int h = int(h_u);
    if (h >= p.n_vh) return;
    int ratio = p.n_vh / p.n_kh;
    int kh = h / ratio;
    int q_dim = p.n_kh * p.kd;
    int k_dim = q_dim;
    int v_dim = p.n_vh * p.vd;
    int total_qkv = q_dim + k_dim + v_dim;
    float q_scale = rsqrt(float(p.kd));
    float neg_A = -exp(A_log[h]);
    float dtb = dt_bias[h];

    device float* S_mat = state_buf + h * (p.kd * p.vd);
    for (int i = int(tid); i < p.kd * p.vd; i += int(tpg)) S_mat[i] = 0.0f;
    threadgroup float qn[256];
    threadgroup float kn[256];
    threadgroup float sh0[256];
    threadgroup float sh1[256];
    threadgroup_barrier(mem_flags::mem_device);

    for (int t = 0; t < p.S; ++t) {
        device const float* row = qkv + t * total_qkv;
        device const float* qt = row + kh * p.kd;
        device const float* kt = row + q_dim + kh * p.kd;
        device const float* vt = row + q_dim + k_dim + h * p.vd;

        float qsq = 0.0f, ksq = 0.0f;
        for (int d = int(tid); d < p.kd; d += int(tpg)) {
            qsq += qt[d] * qt[d];
            ksq += kt[d] * kt[d];
        }
        sh0[tid] = qsq;
        sh1[tid] = ksq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) { sh0[tid] += sh0[tid + st]; sh1[tid] += sh1[tid + st]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float iq = q_scale * rsqrt(sh0[0] + 1e-12f);
        float ik = rsqrt(sh1[0] + 1e-12f);
        for (int d = int(tid); d < p.kd; d += int(tpg)) {
            qn[d] = qt[d] * iq;
            kn[d] = kt[d] * ik;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float av = a[t * p.n_vh + h] + dtb;
        float sp_a = (av > 20.0f) ? av : log(1.0f + exp(max(av, -40.0f)));
        float dec = exp(clamp(neg_A * sp_a, -30.0f, 0.0f));
        float bv = b[t * p.n_vh + h];
        float beta = 1.0f / (1.0f + exp(-clamp(bv, -40.0f, 40.0f)));

        float ro_j = 0.0f;
        if (int(tid) < p.vd) {
            int j = int(tid);
            float vpred = 0.0f;
            for (int i = 0; i < p.kd; ++i) {
                float sv = S_mat[i * p.vd + j] * dec;
                S_mat[i * p.vd + j] = sv;
                vpred = fma(sv, kn[i], vpred);
            }
            float err = vt[j] - vpred;
            for (int i = 0; i < p.kd; ++i) {
                float sv = fma(beta * kn[i], err, S_mat[i * p.vd + j]);
                S_mat[i * p.vd + j] = sv;
                ro_j = fma(sv, qn[i], ro_j);
            }
            raw_out[t * v_dim + h * p.vd + j] = ro_j;
        }
        sh0[tid] = (int(tid) < p.vd) ? (ro_j * ro_j) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) sh0[tid] += sh0[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(tid) < p.vd) {
            int j = int(tid);
            float inv_r = rsqrt(sh0[0] / float(p.vd) + p.eps);
            float zv = z[t * v_dim + h * p.vd + j];
            float silu_z = zv / (1.0f + exp(-clamp(zv, -40.0f, 40.0f)));
            out[t * v_dim + h * p.vd + j] = ro_j * inv_r * norm_w[j] * silu_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void orvex_gated_deltanet_bwd_chunk_f32(
    device const float* qkv [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* a [[buffer(2)]],
    device const float* b [[buffer(3)]],
    device const float* A_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device const float* raw_out [[buffer(7)]],
    device const float* dy [[buffer(8)]],
    device float* states_hist [[buffer(9)]],
    device float* dS_buf [[buffer(10)]],
    device float* dq_vh [[buffer(11)]],
    device float* dk_vh [[buffer(12)]],
    device float* dqkv [[buffer(13)]],
    device float* dz [[buffer(14)]],
    device float* da [[buffer(15)]],
    device float* db [[buffer(16)]],
    constant DeltaNetParams& p [[buffer(17)]],
    uint local_h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int local_h = int(local_h_u);
    int h = p.head_offset + local_h;
    if (h >= p.n_vh) return;
    int ratio = p.n_vh / p.n_kh;
    int kh = h / ratio;
    int q_dim = p.n_kh * p.kd;
    int k_dim = q_dim;
    int v_dim = p.n_vh * p.vd;
    int total_qkv = q_dim + k_dim + v_dim;
    float q_scale = rsqrt(float(p.kd));
    float neg_A = -exp(A_log[h]);
    float dtb = dt_bias[h];

    size_t mat_sz = size_t(p.kd) * size_t(p.vd);
    device float* S_hist = states_hist + size_t(local_h) * size_t(p.S) * mat_sz;
    device float* dS = dS_buf + size_t(local_h) * mat_sz;

    threadgroup float qn[256];
    threadgroup float kn[256];
    threadgroup float dro[256];
    threadgroup float dv_sh[256];
    threadgroup float err_sh[256];
    threadgroup float dqn_sh[256];
    threadgroup float dkn_sh[256];
    threadgroup float sh0[256];
    threadgroup float sh1[256];

    for (size_t i = tid; i < mat_sz; i += tpg) dS[i] = 0.0f;

    for (int t = 0; t < p.S; ++t) {
        device const float* row = qkv + t * total_qkv;
        device const float* qt = row + kh * p.kd;
        device const float* kt = row + q_dim + kh * p.kd;
        device const float* vt = row + q_dim + k_dim + h * p.vd;

        float qsq = 0.0f, ksq = 0.0f;
        for (int d = int(tid); d < p.kd; d += int(tpg)) {
            qsq += qt[d] * qt[d];
            ksq += kt[d] * kt[d];
        }
        sh0[tid] = qsq;
        sh1[tid] = ksq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) { sh0[tid] += sh0[tid + st]; sh1[tid] += sh1[tid + st]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ik = rsqrt(sh1[0] + 1e-12f);
        for (int d = int(tid); d < p.kd; d += int(tpg)) kn[d] = kt[d] * ik;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float av = a[t * p.n_vh + h] + dtb;
        float sp_a = (av > 20.0f) ? av : log(1.0f + exp(max(av, -40.0f)));
        float dec = exp(clamp(neg_A * sp_a, -30.0f, 0.0f));
        float bv = b[t * p.n_vh + h];
        float beta = 1.0f / (1.0f + exp(-clamp(bv, -40.0f, 40.0f)));

        device float* S_cur = S_hist + size_t(t) * mat_sz;
        device const float* S_prev = (t > 0) ? (S_hist + size_t(t - 1) * mat_sz) : nullptr;
        if (int(tid) < p.vd) {
            int j = int(tid);
            float vpred = 0.0f;
            for (int i = 0; i < p.kd; ++i) {
                float sv = (t > 0 ? S_prev[i * p.vd + j] : 0.0f) * dec;
                S_cur[i * p.vd + j] = sv;
                vpred = fma(sv, kn[i], vpred);
            }
            float err = vt[j] - vpred;
            for (int i = 0; i < p.kd; ++i) {
                S_cur[i * p.vd + j] = fma(beta * kn[i], err, S_cur[i * p.vd + j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    for (int t = p.S - 1; t >= 0; --t) {
        device const float* ro = raw_out + t * v_dim + h * p.vd;
        device const float* zt = z + t * v_dim + h * p.vd;
        device const float* dyt = dy + t * v_dim + h * p.vd;

        float osq = 0.0f;
        if (int(tid) < p.vd) osq = ro[tid] * ro[tid];
        sh0[tid] = osq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) sh0[tid] += sh0[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_r = rsqrt(sh0[0] / float(p.vd) + p.eps);

        float dot_g = 0.0f;
        if (int(tid) < p.vd) {
            int j = int(tid);
            float zv = zt[j];
            float sig = 1.0f / (1.0f + exp(-clamp(zv, -40.0f, 40.0f)));
            float silu_z = zv * sig;
            if (p.flags & 2) {
                float dsilu = sig * (1.0f + zv * (1.0f - sig));
                dz[t * v_dim + h * p.vd + j] += dyt[j] * ro[j] * inv_r * norm_w[j] * dsilu;
            }
            dot_g = (dyt[j] * silu_z * norm_w[j]) * ro[j];
        }
        sh0[tid] = dot_g;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) sh0[tid] += sh0[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float coeff = (sh0[0] * inv_r * inv_r * inv_r) / float(p.vd);
        if (int(tid) < p.vd) {
            int j = int(tid);
            float zv = zt[j];
            float silu_z = zv / (1.0f + exp(-clamp(zv, -40.0f, 40.0f)));
            dro[j] = dyt[j] * silu_z * norm_w[j] * inv_r - ro[j] * coeff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((p.flags & (1 | 4 | 8)) == 0) continue;

        device const float* row = qkv + t * total_qkv;
        device const float* qt = row + kh * p.kd;
        device const float* kt = row + q_dim + kh * p.kd;
        device const float* vt = row + q_dim + k_dim + h * p.vd;

        float qsq = 0.0f, ksq = 0.0f;
        for (int d = int(tid); d < p.kd; d += int(tpg)) {
            qsq += qt[d] * qt[d];
            ksq += kt[d] * kt[d];
        }
        sh0[tid] = qsq;
        sh1[tid] = ksq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) { sh0[tid] += sh0[tid + st]; sh1[tid] += sh1[tid + st]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float iq = q_scale * rsqrt(sh0[0] + 1e-12f);
        float ik = rsqrt(sh1[0] + 1e-12f);
        for (int d = int(tid); d < p.kd; d += int(tpg)) {
            qn[d] = qt[d] * iq;
            kn[d] = kt[d] * ik;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float av = a[t * p.n_vh + h] + dtb;
        float sp_a = (av > 20.0f) ? av : log(1.0f + exp(max(av, -40.0f)));
        float dsp_da = (av > 20.0f) ? 1.0f : ((av < -40.0f) ? 0.0f : (1.0f / (1.0f + exp(-av))));
        float raw_g = neg_A * sp_a;
        bool g_clamped = (raw_g < -30.0f || raw_g > 0.0f);
        float dec = exp(clamp(raw_g, -30.0f, 0.0f));
        float bv = b[t * p.n_vh + h];
        bool b_clamped = (bv < -40.0f || bv > 40.0f);
        float beta = 1.0f / (1.0f + exp(-clamp(bv, -40.0f, 40.0f)));

        device const float* S_t = S_hist + size_t(t) * mat_sz;
        device const float* S_prev = (t > 0) ? (S_hist + size_t(t - 1) * mat_sz) : nullptr;

        if (int(tid) < p.kd) {
            int i = int(tid);
            float acc = 0.0f;
            for (int j = 0; j < p.vd; ++j) acc = fma(S_t[i * p.vd + j], dro[j], acc);
            dqn_sh[i] = acc;
        }
        if (int(tid) < p.vd) {
            int j = int(tid);
            float u_j = 0.0f;
            float vpred = 0.0f;
            for (int i = 0; i < p.kd; ++i) {
                float dsv = fma(qn[i], dro[j], dS[i * p.vd + j]);
                dS[i * p.vd + j] = dsv;
                u_j = fma(kn[i], dsv, u_j);
                float sprev = (t > 0 ? S_prev[i * p.vd + j] : 0.0f) * dec;
                vpred = fma(sprev, kn[i], vpred);
            }
            float dv_j = beta * u_j;
            dv_sh[j] = dv_j;
            err_sh[j] = vt[j] - vpred;
            if (p.flags & 1) dqkv[t * total_qkv + q_dim + k_dim + h * p.vd + j] += dv_j;
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_q = 0.0f;
        if (int(tid) < p.kd) dot_q = dqn_sh[tid] * qn[tid];
        sh0[tid] = dot_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) sh0[tid] += sh0[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if ((p.flags & 1) && int(tid) < p.kd) {
            int d = int(tid);
            dq_vh[(t * p.n_vh + h) * p.kd + d] = iq * (dqn_sh[d] - (sh0[0] / (q_scale * q_scale)) * qn[d]);
        }

        if (int(tid) < p.kd) {
            int i = int(tid);
            float dkn_v = 0.0f;
            for (int j = 0; j < p.vd; ++j) {
                float dsv = dS[i * p.vd + j];
                float sprev = (t > 0 ? S_prev[i * p.vd + j] : 0.0f) * dec;
                dkn_v += beta * dsv * err_sh[j] - sprev * dv_sh[j];
            }
            dkn_sh[i] = dkn_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot_k = 0.0f;
        if (int(tid) < p.kd) dot_k = dkn_sh[tid] * kn[tid];
        sh0[tid] = dot_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) sh0[tid] += sh0[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if ((p.flags & 1) && int(tid) < p.kd) {
            int d = int(tid);
            dk_vh[(t * p.n_vh + h) * p.kd + d] = ik * (dkn_sh[d] - sh0[0] * kn[d]);
        }

        float dbeta_local = 0.0f;
        float ddec_local = 0.0f;
        if (int(tid) < p.vd) {
            int j = int(tid);
            dbeta_local = (dv_sh[j] / max(beta, 1e-12f)) * err_sh[j];
            for (int i = 0; i < p.kd; ++i) {
                float ds_dec = dS[i * p.vd + j] - kn[i] * dv_sh[j];
                if (t > 0) ddec_local = fma(ds_dec, S_prev[i * p.vd + j], ddec_local);
                dS[i * p.vd + j] = ds_dec * dec;
            }
        }
        sh0[tid] = dbeta_local;
        sh1[tid] = ddec_local;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tpg >> 1; st > 0; st >>= 1) {
            if (tid < st) { sh0[tid] += sh0[tid + st]; sh1[tid] += sh1[tid + st]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            if ((p.flags & 8) && !b_clamped) db[t * p.n_vh + h] += sh0[0] * beta * (1.0f - beta);
            if ((p.flags & 4) && !g_clamped) da[t * p.n_vh + h] += sh1[0] * dec * neg_A * dsp_da;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

kernel void orvex_deltanet_reduce_qk_f32(
    device const float* dq_vh [[buffer(0)]],
    device const float* dk_vh [[buffer(1)]],
    device float* dqkv [[buffer(2)]],
    constant DeltaNetParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int idx = int(gid.x);
    int t = int(gid.y);
    int q_dim = p.n_kh * p.kd;
    if (t >= p.S || idx >= q_dim) return;
    int kh = idx / p.kd;
    int d = idx % p.kd;
    int ratio = p.n_vh / p.n_kh;
    int total_qkv = q_dim + q_dim + p.n_vh * p.vd;
    float sq = 0.0f, sk = 0.0f;
    for (int r = 0; r < ratio; ++r) {
        int h = kh * ratio + r;
        sq += dq_vh[(t * p.n_vh + h) * p.kd + d];
        sk += dk_vh[(t * p.n_vh + h) * p.kd + d];
    }
    dqkv[t * total_qkv + idx] += sq;
    dqkv[t * total_qkv + q_dim + idx] += sk;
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
    id<MTLComputePipelineState> tile_fwd = nil, tile_dq = nil, tile_kv = nil;
    bool tiled = false;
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
    id<MTLComputePipelineState> pso_gelu_bwd = nil;
    id<MTLComputePipelineState> pso_relu = nil;
    id<MTLComputePipelineState> pso_relu_bwd = nil;
    id<MTLComputePipelineState> pso_scale = nil;
    id<MTLComputePipelineState> pso_scale_add = nil;
    id<MTLComputePipelineState> pso_sigmoid_mul = nil;
    id<MTLComputePipelineState> pso_sigmoid_mul_bwd = nil;
    id<MTLComputePipelineState> pso_layer_norm = nil;
    id<MTLComputePipelineState> pso_layer_norm_bwd_dx = nil;
    id<MTLComputePipelineState> pso_layer_norm_bwd_dgdb = nil;
    id<MTLComputePipelineState> pso_grpo = nil;
    id<MTLComputePipelineState> pso_q4_embed = nil;
    id<MTLComputePipelineState> pso_dn_conv = nil;
    id<MTLComputePipelineState> pso_dn_conv_bwd = nil;
    id<MTLComputePipelineState> pso_head_rms_rope = nil;
    id<MTLComputePipelineState> pso_head_rms_rope_bwd = nil;
    id<MTLComputePipelineState> pso_dn_fwd = nil;
    id<MTLComputePipelineState> pso_dn_bwd = nil;
    id<MTLComputePipelineState> pso_dn_reduce_qk = nil;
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

// Reassociation can turn (maximum - target) + log(sum) into zero for
// perfectly valid, large logits. Preserve the subtraction order in shaders.
void configure_math(MTLCompileOptions* opts) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        return;
    }
#endif
#if __MAC_OS_X_VERSION_MIN_REQUIRED < 150000
    opts.fastMathEnabled = NO;
#endif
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

// Matrix fragment layout is hardware-specific. Verify the lane mapping
// once on the actual device before using the tiled softmax and mask.
bool compatible_layout(id<MTLLibrary> lib) {
    auto op = make_pso(lib, @"tile_layout");
    if (!op || op.threadExecutionWidth != 32) return false;
    auto buf = [state().device newBufferWithLength:64*sizeof(float) options:MTLResourceStorageModeShared];
    if (!buf) return false;
    auto cmd = [state().queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:op];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    for (int i=0; i<64; ++i)
        if (static_cast<float*>(buf.contents)[i] != float(i)) return false;
    return true;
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
        configure_math(opts);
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
        if ([st.device supportsFamily:MTLGPUFamilyApple7]) {
            NSError* tile_error = nil;
            auto lib = [st.device newLibraryWithSource:[NSString stringWithUTF8String:kTileSource]
                                               options:opts error:&tile_error];
            if (lib) {
                st.tile_fwd = make_pso(lib, @"tile_forward");
                st.tile_dq = make_pso(lib, @"tile_query");
                st.tile_kv = make_pso(lib, @"tile_kv");
                st.tiled = st.tile_fwd.threadExecutionWidth == 32 &&
                           st.tile_dq.threadExecutionWidth == 32 && st.tile_kv.threadExecutionWidth == 32 &&
                           compatible_layout(lib);
            } else {
                NSLog(@"Using generic Orvex attention: %@", tile_error);
            }
        }
#ifdef ORVEX_GPU_AUDIT
        std::fprintf(stderr, "Metal 64-wide tiled attention enabled=%d\n", int(st.tiled));
#endif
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
        st.pso_gelu_bwd = make_pso(st.builtin_lib, @"orvex_gelu_bwd_f32");
        st.pso_relu = make_pso(st.builtin_lib, @"orvex_relu_f32");
        st.pso_relu_bwd = make_pso(st.builtin_lib, @"orvex_relu_bwd_f32");
        st.pso_scale = make_pso(st.builtin_lib, @"orvex_scale_f32");
        st.pso_scale_add = make_pso(st.builtin_lib, @"orvex_scale_add_inplace_f32");
        st.pso_sigmoid_mul = make_pso(st.builtin_lib, @"orvex_sigmoid_mul_f32");
        st.pso_sigmoid_mul_bwd = make_pso(st.builtin_lib, @"orvex_sigmoid_mul_bwd_f32");
        st.pso_layer_norm = make_pso(st.builtin_lib, @"orvex_layer_norm_f32");
        st.pso_layer_norm_bwd_dx = make_pso(st.builtin_lib, @"orvex_layer_norm_bwd_dx_f32");
        st.pso_layer_norm_bwd_dgdb = make_pso(st.builtin_lib, @"orvex_layer_norm_bwd_dgdb_f32");
        st.pso_grpo = make_pso(st.builtin_lib, @"orvex_grpo_loss_f32");
        st.pso_q4_embed = make_pso(st.builtin_lib, @"orvex_q4_embed_lookup_f32");
        st.pso_dn_conv = make_pso(st.builtin_lib, @"orvex_deltanet_conv1d_silu_f32");
        st.pso_dn_conv_bwd = make_pso(st.builtin_lib, @"orvex_deltanet_conv1d_silu_bwd_f32");
        st.pso_head_rms_rope = make_pso(st.builtin_lib, @"orvex_head_rms_partial_rope_f32");
        st.pso_head_rms_rope_bwd = make_pso(st.builtin_lib, @"orvex_head_rms_partial_rope_bwd_f32");
        st.pso_dn_fwd = make_pso(st.builtin_lib, @"orvex_gated_deltanet_fwd_f32");
        st.pso_dn_bwd = make_pso(st.builtin_lib, @"orvex_gated_deltanet_bwd_chunk_f32");
        st.pso_dn_reduce_qk = make_pso(st.builtin_lib, @"orvex_deltanet_reduce_qk_f32");
        st.pso_conv2d = make_pso(st.builtin_lib, @"orvex_conv2d_f32");
        st.pso_conv2d_bwd_dx = make_pso(st.builtin_lib, @"orvex_conv2d_bwd_dx_f32");
        st.pso_conv2d_bwd_dw = make_pso(st.builtin_lib, @"orvex_conv2d_bwd_dw_f32");
        st.pso_conv2d_bwd_db = make_pso(st.builtin_lib, @"orvex_conv2d_bwd_db_f32");

        st.available = st.queue &&
            st.pso_rms && st.pso_rms_bwd_dx && st.pso_rms_bwd_dw && st.pso_swiglu &&
            st.pso_swiglu_bwd && st.pso_attn_fwd && st.pso_attn_bwd_dq && st.pso_attn_bwd_dkv &&
            st.pso_ce && st.pso_add && st.pso_add_inplace && st.pso_zero &&
            st.pso_adamw && st.pso_q4_gemm && st.pso_q4_bwd_dx && st.pso_f32_to_f16 &&
            st.pso_f16_to_f32 && st.pso_rope && st.pso_split_swiglu && st.pso_split_swiglu_bwd &&
            st.pso_split_swiglu_f16 && st.pso_add_f16 && st.pso_gelu && st.pso_gelu_bwd &&
            st.pso_relu && st.pso_relu_bwd && st.pso_scale && st.pso_scale_add &&
            st.pso_sigmoid_mul && st.pso_sigmoid_mul_bwd && st.pso_layer_norm && st.pso_layer_norm_bwd_dx &&
            st.pso_layer_norm_bwd_dgdb && st.pso_grpo && st.pso_q4_embed && st.pso_dn_conv &&
            st.pso_dn_conv_bwd && st.pso_head_rms_rope && st.pso_head_rms_rope_bwd && st.pso_dn_fwd &&
            st.pso_dn_bwd && st.pso_dn_reduce_qk && st.pso_conv2d && st.pso_conv2d_bwd_dx &&
            st.pso_conv2d_bwd_dw && st.pso_conv2d_bwd_db;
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
        std::snprintf(info.name, sizeof(info.name), "%s (Metal)", [name UTF8String]);
        info.memory_bytes = [state().device recommendedMaxWorkingSetSize];
        info.zero_copy = [state().device hasUnifiedMemory] ? 1 : 0;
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

#ifdef ORVEX_GPU_AUDIT
thread_local double audit_ms = 0;
thread_local uint64_t audit_serial = 0, audit_bytes = 0;
#endif

void end_graph_and_sync() {
    auto& st = state();
    if (!st.graph_active) return;
    if (st.graph_enc) {
        [st.graph_enc endEncoding];
        st.graph_enc = nil;
    }
    [st.graph_cb commit];
    [st.graph_cb waitUntilCompleted];
#ifdef ORVEX_GPU_AUDIT
    if (st.graph_cb.status != MTLCommandBufferStatusCompleted) {
        NSLog(@"Metal command failed %@", st.graph_cb.error);
        std::abort();
    }
    audit_ms = 1000.0 * (st.graph_cb.GPUEndTime - st.graph_cb.GPUStartTime);
    audit_bytes = st.device.currentAllocatedSize;
    ++audit_serial;
#endif
    st.graph_cb = nil;
    st.graph_active = false;
}

bool in_graph() { return state().graph_active; }

bool compile_and_dispatch_jit(const KernelCodegen::GeneratedKernel& kernel,
                              const std::vector<orvx_buffer_t>& inputs,
                              const orvx_buffer_t& output,
                              size_t num_elements) {
    if (kernel.target != ORVX_BACKEND_METAL || kernel.num_inputs != inputs.size() ||
        !num_elements || num_elements > UINT32_MAX || output.size_bytes < num_elements * sizeof(float)) return false;
    for (const auto& input : inputs)
        if (input.size_bytes < num_elements * sizeof(float)) return false;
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
            configure_math(opts);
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

// Reuse the immutable MPS operation across repeated shapes. Bound memory
// per calling thread and keep input/output matrix bindings per dispatch.
static MPSMatrixMultiplication* matrix_kernel(int m, int n, int k, bool ta, bool tb, float beta, bool half) {
    struct Slot {
        int m,n,k;
        bool ta,tb,half;
        float beta;
        MPSMatrixMultiplication* op;
    };
    static thread_local Slot cache[16]{};
    static thread_local unsigned next = 0;
    for (const auto& s : cache)
        if (s.op && s.m==m && s.n==n && s.k==k && s.ta==ta && s.tb==tb && s.half==half && s.beta==beta)
            return s.op;
    auto& slot = cache[next++ % 16];
    slot = {m,n,k,ta,tb,half,beta,[[MPSMatrixMultiplication alloc]
        initWithDevice:state().device transposeLeft:ta transposeRight:tb
        resultRows:m resultColumns:n interiorColumns:k alpha:1.0 beta:beta]};
    return slot.op;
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

        auto mm = matrix_kernel(M, N, K, transA, transB, beta, false);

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

        auto mm = matrix_kernel(M, N, K, transA, transB, beta, true);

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
    const bool tiled = state().tiled && head_dim == 64 && seq_len % 8 == 0;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:(tiled ? state().tile_fwd : state().pso_attn_fwd)];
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

        NSUInteger tg = 32;
        [scope.enc dispatchThreadgroups:MTLSizeMake(tiled ? seq_len / 8 : seq_len, num_heads, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void causal_attention_backward_f32(const orvx_buffer_t& Q, const orvx_buffer_t& K,
                                   const orvx_buffer_t& V, const orvx_buffer_t& dO,
                                   const orvx_buffer_t& dQ, const orvx_buffer_t& dK,
                                   const orvx_buffer_t& dV,
                                   int seq_len, int num_heads, int head_dim) {
    if (!is_available()) return;
    const bool tiled = state().tiled && head_dim == 64 && seq_len % 8 == 0;
    struct { uint32_t seq_len, num_heads, head_dim; float scale; } params = {
        static_cast<uint32_t>(seq_len), static_cast<uint32_t>(num_heads),
        static_cast<uint32_t>(head_dim), 1.0f / std::sqrt(static_cast<float>(head_dim))
    };
    NSUInteger tg = 32;

    id<MTLBuffer> stats = [state().device newBufferWithLength:size_t(seq_len)*num_heads*16
                                                     options:MTLResourceStorageModePrivate];
    if (!stats) throw std::bad_alloc();

    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:(tiled ? state().tile_dq : state().pso_attn_bwd_dq)];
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
        [scope.enc setBuffer:stats offset:0 atIndex:6];
        [scope.enc dispatchThreadgroups:MTLSizeMake(tiled ? seq_len / 8 : seq_len, num_heads, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:(tiled ? state().tile_kv : state().pso_attn_bwd_dkv)];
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
        [scope.enc setBuffer:stats offset:0 atIndex:7];
        [scope.enc dispatchThreadgroups:MTLSizeMake(tiled ? seq_len / 8 : seq_len, num_heads, 1)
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

void gelu_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& dy, const orvx_buffer_t& dx, size_t n) {
    if (!is_available() || n == 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_gelu_bwd];
        id<MTLBuffer> bx = nil, bdy = nil, bdx = nil; NSUInteger ox = 0, ody = 0, odx = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(dy, bdy, ody); resolve_mtl(dx, bdx, odx);
        uint32_t N = static_cast<uint32_t>(n);
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bdy offset:ody atIndex:1];
        [scope.enc setBuffer:bdx offset:odx atIndex:2];
        [scope.enc setBytes:&N length:sizeof(N) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void relu_f32(const orvx_buffer_t& x, const orvx_buffer_t& out, size_t n) {
    if (!is_available() || n == 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_relu];
        id<MTLBuffer> bx = nil, bo = nil; NSUInteger ox = 0, oo = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(out, bo, oo);
        uint32_t N = static_cast<uint32_t>(n);
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bo offset:oo atIndex:1];
        [scope.enc setBytes:&N length:sizeof(N) atIndex:2];
        [scope.enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void relu_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& dy, const orvx_buffer_t& dx, size_t n) {
    if (!is_available() || n == 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_relu_bwd];
        id<MTLBuffer> bx = nil, bdy = nil, bdx = nil; NSUInteger ox = 0, ody = 0, odx = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(dy, bdy, ody); resolve_mtl(dx, bdx, odx);
        uint32_t N = static_cast<uint32_t>(n);
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bdy offset:ody atIndex:1];
        [scope.enc setBuffer:bdx offset:odx atIndex:2];
        [scope.enc setBytes:&N length:sizeof(N) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void scale_f32(const orvx_buffer_t& x, const orvx_buffer_t& out, float scale, size_t n) {
    if (!is_available() || n == 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_scale];
        id<MTLBuffer> bx = nil, bo = nil; NSUInteger ox = 0, oo = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(out, bo, oo);
        uint32_t N = static_cast<uint32_t>(n);
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bo offset:oo atIndex:1];
        [scope.enc setBytes:&scale length:sizeof(scale) atIndex:2];
        [scope.enc setBytes:&N length:sizeof(N) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void scale_add_inplace_f32(const orvx_buffer_t& dy, const orvx_buffer_t& dx, float scale, size_t n) {
    if (!is_available() || n == 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_scale_add];
        id<MTLBuffer> bdy = nil, bdx = nil; NSUInteger ody = 0, odx = 0;
        resolve_mtl(dy, bdy, ody); resolve_mtl(dx, bdx, odx);
        uint32_t N = static_cast<uint32_t>(n);
        [scope.enc setBuffer:bdy offset:ody atIndex:0];
        [scope.enc setBuffer:bdx offset:odx atIndex:1];
        [scope.enc setBytes:&scale length:sizeof(scale) atIndex:2];
        [scope.enc setBytes:&N length:sizeof(N) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void sigmoid_mul_f32(const orvx_buffer_t& a, const orvx_buffer_t& gate, const orvx_buffer_t& out, size_t n) {
    if (!is_available() || n == 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_sigmoid_mul];
        id<MTLBuffer> ba = nil, bg = nil, bo = nil; NSUInteger oa = 0, og = 0, oo = 0;
        resolve_mtl(a, ba, oa); resolve_mtl(gate, bg, og); resolve_mtl(out, bo, oo);
        uint32_t N = static_cast<uint32_t>(n);
        [scope.enc setBuffer:ba offset:oa atIndex:0];
        [scope.enc setBuffer:bg offset:og atIndex:1];
        [scope.enc setBuffer:bo offset:oo atIndex:2];
        [scope.enc setBytes:&N length:sizeof(N) atIndex:3];
        [scope.enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void sigmoid_mul_backward_f32(const orvx_buffer_t& a, const orvx_buffer_t& gate, const orvx_buffer_t& dy,
                              const orvx_buffer_t* da, const orvx_buffer_t* dgate, size_t n) {
    if (!is_available() || n == 0) return;
    uint32_t flags = (da ? 1u : 0u) | (dgate ? 2u : 0u);
    if (flags == 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_sigmoid_mul_bwd];
        id<MTLBuffer> ba = nil, bg = nil, bdy = nil, bda = nil, bdg = nil;
        NSUInteger oa = 0, og = 0, ody = 0, oda = 0, odg = 0;
        resolve_mtl(a, ba, oa); resolve_mtl(gate, bg, og); resolve_mtl(dy, bdy, ody);
        if (da) resolve_mtl(*da, bda, oda); else { bda = ba; oda = oa; }
        if (dgate) resolve_mtl(*dgate, bdg, odg); else { bdg = bg; odg = og; }
        uint32_t N = static_cast<uint32_t>(n);
        [scope.enc setBuffer:ba offset:oa atIndex:0];
        [scope.enc setBuffer:bg offset:og atIndex:1];
        [scope.enc setBuffer:bdy offset:ody atIndex:2];
        [scope.enc setBuffer:bda offset:oda atIndex:3];
        [scope.enc setBuffer:bdg offset:odg atIndex:4];
        [scope.enc setBytes:&N length:sizeof(N) atIndex:5];
        [scope.enc setBytes:&flags length:sizeof(flags) atIndex:6];
        [scope.enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void layer_norm_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& gamma, const orvx_buffer_t& dy,
                             const orvx_buffer_t* dx, const orvx_buffer_t* dgamma, const orvx_buffer_t* dbeta,
                             int rows, int cols, float eps) {
    if (!is_available() || rows <= 0 || cols <= 0) return;
    struct { uint32_t rows, cols; float eps; } p = { static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), eps };
    @autoreleasepool {
        EncoderScope scope;
        id<MTLBuffer> bx = nil, bg = nil, bdy = nil;
        NSUInteger ox = 0, og = 0, ody = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(gamma, bg, og); resolve_mtl(dy, bdy, ody);
        if (dx) {
            id<MTLBuffer> bdx = nil; NSUInteger odx = 0;
            resolve_mtl(*dx, bdx, odx);
            [scope.enc setComputePipelineState:state().pso_layer_norm_bwd_dx];
            [scope.enc setBuffer:bx offset:ox atIndex:0];
            [scope.enc setBuffer:bg offset:og atIndex:1];
            [scope.enc setBuffer:bdy offset:ody atIndex:2];
            [scope.enc setBuffer:bdx offset:odx atIndex:3];
            [scope.enc setBytes:&p length:sizeof(p) atIndex:4];
            NSUInteger tg = (cols >= 256) ? 256 : 64;
            [scope.enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        uint32_t flags = (dgamma ? 1u : 0u) | (dbeta ? 2u : 0u);
        if (flags) {
            id<MTLBuffer> bdg = nil, bdb = nil; NSUInteger odg = 0, odb = 0;
            if (dgamma) resolve_mtl(*dgamma, bdg, odg); else { bdg = bg; odg = og; }
            if (dbeta) resolve_mtl(*dbeta, bdb, odb); else { bdb = bg; odb = og; }
            [scope.enc setComputePipelineState:state().pso_layer_norm_bwd_dgdb];
            [scope.enc setBuffer:bx offset:ox atIndex:0];
            [scope.enc setBuffer:bdy offset:ody atIndex:1];
            [scope.enc setBuffer:bdg offset:odg atIndex:2];
            [scope.enc setBuffer:bdb offset:odb atIndex:3];
            [scope.enc setBytes:&p length:sizeof(p) atIndex:4];
            [scope.enc setBytes:&flags length:sizeof(flags) atIndex:5];
            [scope.enc dispatchThreads:MTLSizeMake(static_cast<uint32_t>(cols), 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(std::min(cols, 256), 1, 1)];
        }
    }
}

void grpo_loss_f32(const orvx_buffer_t& policy_logits, const orvx_buffer_t& old_logprobs,
                   const orvx_buffer_t& ref_logprobs, const orvx_buffer_t& actions_i32,
                   const orvx_buffer_t& advantages, const orvx_buffer_t& row_losses,
                   const orvx_buffer_t& row_kls, const orvx_buffer_t* dlogits,
                   int rows, int vocab_size, float clip_eps, float kl_coef) {
    if (!is_available() || rows <= 0 || vocab_size <= 0) return;
    struct { uint32_t rows, vocab; float clip_eps, kl_coef; uint32_t compute_grad; } p = {
        static_cast<uint32_t>(rows), static_cast<uint32_t>(vocab_size),
        clip_eps, kl_coef, dlogits ? 1u : 0u
    };
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_grpo];
        id<MTLBuffer> bl = nil, bo = nil, br = nil, ba = nil, badv = nil, brl = nil, brk = nil, bdl = nil;
        NSUInteger ol = 0, oo = 0, orf = 0, oa = 0, oadv = 0, orl = 0, ork = 0, odl = 0;
        resolve_mtl(policy_logits, bl, ol); resolve_mtl(old_logprobs, bo, oo);
        resolve_mtl(ref_logprobs, br, orf); resolve_mtl(actions_i32, ba, oa);
        resolve_mtl(advantages, badv, oadv); resolve_mtl(row_losses, brl, orl);
        resolve_mtl(row_kls, brk, ork);
        if (dlogits) resolve_mtl(*dlogits, bdl, odl); else { bdl = bl; odl = ol; }
        [scope.enc setBuffer:bl offset:ol atIndex:0];
        [scope.enc setBuffer:bo offset:oo atIndex:1];
        [scope.enc setBuffer:br offset:orf atIndex:2];
        [scope.enc setBuffer:ba offset:oa atIndex:3];
        [scope.enc setBuffer:badv offset:oadv atIndex:4];
        [scope.enc setBuffer:brl offset:orl atIndex:5];
        [scope.enc setBuffer:brk offset:ork atIndex:6];
        [scope.enc setBuffer:bdl offset:odl atIndex:7];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:8];
        NSUInteger tg = (vocab_size >= 256) ? 256 : 64;
        [scope.enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void q4_embed_lookup_f32(const orvx_buffer_t& packed, const orvx_buffer_t& scales,
                         const orvx_buffer_t& ids_i32, const orvx_buffer_t& out,
                         int seq_len, int vocab_size, int dim) {
    if (!is_available() || seq_len <= 0 || dim <= 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_q4_embed];
        id<MTLBuffer> bp = nil, bs = nil, bi = nil, bo = nil;
        NSUInteger op = 0, os = 0, oi = 0, oo = 0;
        resolve_mtl(packed, bp, op); resolve_mtl(scales, bs, os);
        resolve_mtl(ids_i32, bi, oi); resolve_mtl(out, bo, oo);
        [scope.enc setBuffer:bp offset:op atIndex:0];
        [scope.enc setBuffer:bs offset:os atIndex:1];
        [scope.enc setBuffer:bi offset:oi atIndex:2];
        [scope.enc setBuffer:bo offset:oo atIndex:3];
        [scope.enc setBytes:&seq_len length:sizeof(seq_len) atIndex:4];
        [scope.enc setBytes:&vocab_size length:sizeof(vocab_size) atIndex:5];
        [scope.enc setBytes:&dim length:sizeof(dim) atIndex:6];
        [scope.enc dispatchThreads:MTLSizeMake(dim, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
}

void deltanet_conv1d_silu_f32(const orvx_buffer_t& x, const orvx_buffer_t& w,
                              const orvx_buffer_t& pre_out, const orvx_buffer_t& out,
                              int seq_len, int channels, int kernel_size) {
    if (!is_available() || seq_len <= 0 || channels <= 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_dn_conv];
        id<MTLBuffer> bx = nil, bw = nil, bpre = nil, bo = nil;
        NSUInteger ox = 0, ow = 0, opre = 0, oo = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(w, bw, ow);
        resolve_mtl(pre_out, bpre, opre); resolve_mtl(out, bo, oo);
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bw offset:ow atIndex:1];
        [scope.enc setBuffer:bpre offset:opre atIndex:2];
        [scope.enc setBuffer:bo offset:oo atIndex:3];
        [scope.enc setBytes:&seq_len length:sizeof(seq_len) atIndex:4];
        [scope.enc setBytes:&channels length:sizeof(channels) atIndex:5];
        [scope.enc setBytes:&kernel_size length:sizeof(kernel_size) atIndex:6];
        [scope.enc dispatchThreads:MTLSizeMake(channels, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
}

void deltanet_conv1d_silu_backward_f32(const orvx_buffer_t& pre, const orvx_buffer_t& w,
                                       const orvx_buffer_t& dy, const orvx_buffer_t& dx,
                                       int seq_len, int channels, int kernel_size) {
    if (!is_available() || seq_len <= 0 || channels <= 0) return;
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_dn_conv_bwd];
        id<MTLBuffer> bpre = nil, bw = nil, bdy = nil, bdx = nil;
        NSUInteger opre = 0, ow = 0, ody = 0, odx = 0;
        resolve_mtl(pre, bpre, opre); resolve_mtl(w, bw, ow);
        resolve_mtl(dy, bdy, ody); resolve_mtl(dx, bdx, odx);
        [scope.enc setBuffer:bpre offset:opre atIndex:0];
        [scope.enc setBuffer:bw offset:ow atIndex:1];
        [scope.enc setBuffer:bdy offset:ody atIndex:2];
        [scope.enc setBuffer:bdx offset:odx atIndex:3];
        [scope.enc setBytes:&seq_len length:sizeof(seq_len) atIndex:4];
        [scope.enc setBytes:&channels length:sizeof(channels) atIndex:5];
        [scope.enc setBytes:&kernel_size length:sizeof(kernel_size) atIndex:6];
        [scope.enc dispatchThreads:MTLSizeMake(channels, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    }
}

void head_rms_norm_partial_rope_f32(const orvx_buffer_t& x, const orvx_buffer_t& w,
                                    const orvx_buffer_t& out, const orvx_buffer_t& inv_rms_out,
                                    int seq_len, int num_heads, int head_dim, int rotary_dim,
                                    float theta, float eps) {
    if (!is_available() || seq_len <= 0 || num_heads <= 0) return;
    struct { int S, num_heads, head_dim, rotary_dim; float theta, eps; } p = {
        seq_len, num_heads, head_dim, rotary_dim, theta, eps
    };
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_head_rms_rope];
        id<MTLBuffer> bx = nil, bw = nil, bo = nil, binv = nil;
        NSUInteger ox = 0, ow = 0, oo = 0, oinv = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(w, bw, ow);
        resolve_mtl(out, bo, oo); resolve_mtl(inv_rms_out, binv, oinv);
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bw offset:ow atIndex:1];
        [scope.enc setBuffer:bo offset:oo atIndex:2];
        [scope.enc setBuffer:binv offset:oinv atIndex:3];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:4];
        NSUInteger tg = (head_dim >= 256) ? 256 : 64;
        [scope.enc dispatchThreadgroups:MTLSizeMake(seq_len, num_heads, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void head_rms_norm_partial_rope_backward_f32(const orvx_buffer_t& x, const orvx_buffer_t& w,
                                             const orvx_buffer_t& inv_rms, const orvx_buffer_t& dy,
                                             const orvx_buffer_t& dx,
                                             int seq_len, int num_heads, int head_dim, int rotary_dim,
                                             float theta) {
    if (!is_available() || seq_len <= 0 || num_heads <= 0) return;
    struct { int S, num_heads, head_dim, rotary_dim; float theta, eps; } p = {
        seq_len, num_heads, head_dim, rotary_dim, theta, 0.0f
    };
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_head_rms_rope_bwd];
        id<MTLBuffer> bx = nil, bw = nil, binv = nil, bdy = nil, bdx = nil;
        NSUInteger ox = 0, ow = 0, oinv = 0, ody = 0, odx = 0;
        resolve_mtl(x, bx, ox); resolve_mtl(w, bw, ow); resolve_mtl(inv_rms, binv, oinv);
        resolve_mtl(dy, bdy, ody); resolve_mtl(dx, bdx, odx);
        [scope.enc setBuffer:bx offset:ox atIndex:0];
        [scope.enc setBuffer:bw offset:ow atIndex:1];
        [scope.enc setBuffer:binv offset:oinv atIndex:2];
        [scope.enc setBuffer:bdy offset:ody atIndex:3];
        [scope.enc setBuffer:bdx offset:odx atIndex:4];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:5];
        NSUInteger tg = (head_dim >= 256) ? 256 : 64;
        [scope.enc dispatchThreadgroups:MTLSizeMake(seq_len, num_heads, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void gated_deltanet_f32(const orvx_buffer_t& qkv_act, const orvx_buffer_t& z,
                        const orvx_buffer_t& a, const orvx_buffer_t& b,
                        const orvx_buffer_t& A_log, const orvx_buffer_t& dt_bias,
                        const orvx_buffer_t& norm_w, const orvx_buffer_t& raw_out,
                        const orvx_buffer_t& out, const orvx_buffer_t& state_scratch,
                        int seq_len, int n_kh, int kd, int n_vh, int vd, float eps) {
    if (!is_available() || seq_len <= 0 || n_vh <= 0) return;
    struct { int S, n_kh, kd, n_vh, vd; float eps; int head_offset, flags; } p = {
        seq_len, n_kh, kd, n_vh, vd, eps, 0, 0
    };
    @autoreleasepool {
        EncoderScope scope;
        [scope.enc setComputePipelineState:state().pso_dn_fwd];
        id<MTLBuffer> bq = nil, bz = nil, ba = nil, bb = nil, bal = nil, bdt = nil, bnw = nil, bro = nil, bo = nil, bst = nil;
        NSUInteger oq = 0, oz = 0, oa = 0, ob = 0, oal = 0, odt = 0, onw = 0, oro = 0, oo = 0, ost = 0;
        resolve_mtl(qkv_act, bq, oq); resolve_mtl(z, bz, oz); resolve_mtl(a, ba, oa); resolve_mtl(b, bb, ob);
        resolve_mtl(A_log, bal, oal); resolve_mtl(dt_bias, bdt, odt); resolve_mtl(norm_w, bnw, onw);
        resolve_mtl(raw_out, bro, oro); resolve_mtl(out, bo, oo); resolve_mtl(state_scratch, bst, ost);
        [scope.enc setBuffer:bq offset:oq atIndex:0];
        [scope.enc setBuffer:bz offset:oz atIndex:1];
        [scope.enc setBuffer:ba offset:oa atIndex:2];
        [scope.enc setBuffer:bb offset:ob atIndex:3];
        [scope.enc setBuffer:bal offset:oal atIndex:4];
        [scope.enc setBuffer:bdt offset:odt atIndex:5];
        [scope.enc setBuffer:bnw offset:onw atIndex:6];
        [scope.enc setBuffer:bro offset:oro atIndex:7];
        [scope.enc setBuffer:bo offset:oo atIndex:8];
        [scope.enc setBuffer:bst offset:ost atIndex:9];
        [scope.enc setBytes:&p length:sizeof(p) atIndex:10];
        NSUInteger tg = 1;
        int max_d = std::max(kd, vd);
        while (tg < static_cast<NSUInteger>(max_d) && tg < 256) tg <<= 1;
        if (tg < 32) tg = 32;
        [scope.enc dispatchThreadgroups:MTLSizeMake(n_vh, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void gated_deltanet_backward_f32(const orvx_buffer_t& qkv_act, const orvx_buffer_t& z,
                                 const orvx_buffer_t& a, const orvx_buffer_t& b,
                                 const orvx_buffer_t& A_log, const orvx_buffer_t& dt_bias,
                                 const orvx_buffer_t& norm_w, const orvx_buffer_t& raw_out,
                                 const orvx_buffer_t& dy,
                                 const orvx_buffer_t* dqkv, const orvx_buffer_t* dz,
                                 const orvx_buffer_t* da, const orvx_buffer_t* db,
                                 int seq_len, int n_kh, int kd, int n_vh, int vd, float eps) {
    if (!is_available() || seq_len <= 0 || n_vh <= 0) return;
    int flags = (dqkv ? 1 : 0) | (dz ? 2 : 0) | (da ? 4 : 0) | (db ? 8 : 0);
    if (flags == 0) return;

    size_t per_head_hist = static_cast<size_t>(seq_len) * static_cast<size_t>(kd) * static_cast<size_t>(vd) * sizeof(float);
    int chunk_heads = static_cast<int>(std::max<size_t>(1, (64ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, per_head_hist)));
    chunk_heads = std::min(chunk_heads, n_vh);

    auto cp = scratch_arena().save();
    orvx_buffer_t states_hist = scratch_arena().allocate(static_cast<size_t>(chunk_heads) * per_head_hist);
    orvx_buffer_t dS_buf = scratch_arena().allocate(static_cast<size_t>(chunk_heads) * static_cast<size_t>(kd) * static_cast<size_t>(vd) * sizeof(float));
    orvx_buffer_t dq_vh = scratch_arena().allocate(static_cast<size_t>(seq_len) * static_cast<size_t>(n_vh) * static_cast<size_t>(kd) * sizeof(float));
    orvx_buffer_t dk_vh = scratch_arena().allocate(static_cast<size_t>(seq_len) * static_cast<size_t>(n_vh) * static_cast<size_t>(kd) * sizeof(float));

    @autoreleasepool {
        id<MTLBuffer> bq = nil, bz = nil, ba = nil, bb = nil, bal = nil, bdt = nil, bnw = nil, bro = nil, bdy = nil;
        id<MTLBuffer> bsh = nil, bds = nil, bdqv = nil, bdkv = nil, bdqkv = nil, bdz = nil, bda = nil, bdb = nil;
        NSUInteger oq = 0, oz = 0, oa = 0, ob = 0, oal = 0, odt = 0, onw = 0, oro = 0, ody = 0;
        NSUInteger osh = 0, ods = 0, odqv = 0, odkv = 0, odqkv = 0, odz = 0, oda = 0, odb = 0;
        resolve_mtl(qkv_act, bq, oq); resolve_mtl(z, bz, oz); resolve_mtl(a, ba, oa); resolve_mtl(b, bb, ob);
        resolve_mtl(A_log, bal, oal); resolve_mtl(dt_bias, bdt, odt); resolve_mtl(norm_w, bnw, onw);
        resolve_mtl(raw_out, bro, oro); resolve_mtl(dy, bdy, ody);
        resolve_mtl(states_hist, bsh, osh); resolve_mtl(dS_buf, bds, ods);
        resolve_mtl(dq_vh, bdqv, odqv); resolve_mtl(dk_vh, bdkv, odkv);
        if (dqkv) resolve_mtl(*dqkv, bdqkv, odqkv); else { bdqkv = bq; odqkv = oq; }
        if (dz) resolve_mtl(*dz, bdz, odz); else { bdz = bz; odz = oz; }
        if (da) resolve_mtl(*da, bda, oda); else { bda = ba; oda = oa; }
        if (db) resolve_mtl(*db, bdb, odb); else { bdb = bb; odb = ob; }

        NSUInteger tg = 1;
        int max_d = std::max(kd, vd);
        while (tg < static_cast<NSUInteger>(max_d) && tg < 256) tg <<= 1;
        if (tg < 32) tg = 32;

        for (int hoff = 0; hoff < n_vh; hoff += chunk_heads) {
            int cur_h = std::min(chunk_heads, n_vh - hoff);
            struct { int S, n_kh, kd, n_vh, vd; float eps; int head_offset, flags; } p = {
                seq_len, n_kh, kd, n_vh, vd, eps, hoff, flags
            };
            EncoderScope scope;
            [scope.enc setComputePipelineState:state().pso_dn_bwd];
            [scope.enc setBuffer:bq offset:oq atIndex:0];
            [scope.enc setBuffer:bz offset:oz atIndex:1];
            [scope.enc setBuffer:ba offset:oa atIndex:2];
            [scope.enc setBuffer:bb offset:ob atIndex:3];
            [scope.enc setBuffer:bal offset:oal atIndex:4];
            [scope.enc setBuffer:bdt offset:odt atIndex:5];
            [scope.enc setBuffer:bnw offset:onw atIndex:6];
            [scope.enc setBuffer:bro offset:oro atIndex:7];
            [scope.enc setBuffer:bdy offset:ody atIndex:8];
            [scope.enc setBuffer:bsh offset:osh atIndex:9];
            [scope.enc setBuffer:bds offset:ods atIndex:10];
            [scope.enc setBuffer:bdqv offset:odqv atIndex:11];
            [scope.enc setBuffer:bdkv offset:odkv atIndex:12];
            [scope.enc setBuffer:bdqkv offset:odqkv atIndex:13];
            [scope.enc setBuffer:bdz offset:odz atIndex:14];
            [scope.enc setBuffer:bda offset:oda atIndex:15];
            [scope.enc setBuffer:bdb offset:odb atIndex:16];
            [scope.enc setBytes:&p length:sizeof(p) atIndex:17];
            [scope.enc dispatchThreadgroups:MTLSizeMake(cur_h, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        if (dqkv) {
            struct { int S, n_kh, kd, n_vh, vd; float eps; int head_offset, flags; } p = {
                seq_len, n_kh, kd, n_vh, vd, eps, 0, flags
            };
            EncoderScope scope;
            [scope.enc setComputePipelineState:state().pso_dn_reduce_qk];
            [scope.enc setBuffer:bdqv offset:odqv atIndex:0];
            [scope.enc setBuffer:bdkv offset:odkv atIndex:1];
            [scope.enc setBuffer:bdqkv offset:odqkv atIndex:2];
            [scope.enc setBytes:&p length:sizeof(p) atIndex:3];
            [scope.enc dispatchThreads:MTLSizeMake(n_kh * kd, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
    }
    if (!state().graph_active) scratch_arena().restore(cp);
}

}
}
