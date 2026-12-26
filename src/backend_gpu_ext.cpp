#include "orvex/backends.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace orvex {

static const char* kBuiltinGpuKernels = R"(
extern "C" __global__ void orvex_gpu_gemm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, int transA, int transB, float beta)
{
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (K + 15) / 16; ++t) {
        int ac = t * 16 + threadIdx.x;
        int br = t * 16 + threadIdx.y;
        float av = 0.0f;
        if (row < M && ac < K) av = transA ? A[ac * M + row] : A[row * K + ac];
        float bv = 0.0f;
        if (br < K && col < N) bv = transB ? B[col * K + br] : B[br * N + col];
        As[threadIdx.y][threadIdx.x] = av;
        Bs[threadIdx.y][threadIdx.x] = bv;
        __syncthreads();
        for (int k = 0; k < 16; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) {
        int idx = row * N + col;
        C[idx] = (beta == 0.0f) ? acc : (beta * C[idx] + acc);
    }
}

extern "C" __global__ void orvex_gpu_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned int N)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

extern "C" __global__ void orvex_gpu_swiglu_bwd_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ dy,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    unsigned int N)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    dup[i] += dy[i] * silu;
    dgate[i] += dy[i] * up[i] * dsilu;
}

extern "C" __global__ void orvex_gpu_gelu_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int N)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = x[i];
    out[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

extern "C" __global__ void orvex_gpu_layer_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ g,
    const float* __restrict__ b,
    float* __restrict__ out,
    int rows, int cols, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    float* yr = out + r * cols;
    __shared__ float sh[256];
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += xr[c];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    float mean = sh[0] / (float)cols;
    float v = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) { float d = xr[c] - mean; v += d * d; }
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = (xr[c] - mean) * inv * g[c] + b[c];
}

extern "C" __global__ void orvex_gpu_rope_f32(
    float* __restrict__ x,
    int seq_len, int num_heads, int head_dim, float theta, int backward)
{
    int half = head_dim >> 1;
    int total = seq_len * num_heads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx % half;
    int tmp = idx / half;
    int h = tmp % num_heads;
    int pos = tmp / num_heads;
    int off = (pos * num_heads + h) * head_dim;
    float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
    float ang = (float)pos * freq;
    float cs = cosf(ang);
    float sn = sinf(ang);
    float x0 = x[off + i];
    float x1 = x[off + i + half];
    if (backward) {
        x[off + i] = x0 * cs + x1 * sn;
        x[off + i + half] = -x0 * sn + x1 * cs;
    } else {
        x[off + i] = x0 * cs - x1 * sn;
        x[off + i + half] = x0 * sn + x1 * cs;
    }
}

extern "C" __global__ void orvex_gpu_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows, int cols, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    float* yr = out + r * cols;
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += xr[c] * xr[c];
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh[threadIdx.x] += sh[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] * inv * w[c];
}

extern "C" __global__ void orvex_gpu_causal_attn_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int seq_len, int num_heads, int head_dim, float scale)
{
    int i = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (i >= seq_len || h >= num_heads || d >= head_dim) return;
    int dm = num_heads * head_dim;
    const float* qi = Q + i * dm + h * head_dim;
    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;
    for (int j = 0; j <= i; ++j) {
        const float* kj = K + j * dm + h * head_dim;
        const float* vj = V + j * dm + h * head_dim;
        float dot = 0.0f;
        for (int k = 0; k < head_dim; ++k) dot += qi[k] * kj[k];
        float s = dot * scale;
        float m_new = fmaxf(m_i, s);
        float a = expf(m_i - m_new);
        float b = expf(s - m_new);
        l_i = l_i * a + b;
        acc = acc * a + b * vj[d];
        m_i = m_new;
    }
    O[i * dm + h * head_dim + d] = acc / l_i;
}

extern "C" __global__ void orvex_gpu_cross_entropy_f32(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ losses,
    float* __restrict__ dlogits,
    int rows, int vocab, int compute_grad)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* x = logits + r * vocab;
    int t = targets[r];
    __shared__ float sh[256];
    float lmx = -1e30f;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) lmx = fmaxf(lmx, x[v]);
    sh[threadIdx.x] = lmx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + st]);
        __syncthreads();
    }
    float mx = sh[0];
    __syncthreads();
    float lsm = 0.0f;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) lsm += expf(x[v] - mx);
    sh[threadIdx.x] = lsm;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    float sm = sh[0];
    if (threadIdx.x == 0) losses[r] = (mx - x[t]) + logf(sm);
    if (compute_grad && dlogits != nullptr) {
        float inv_s = 1.0f / sm;
        float inv_r = 1.0f / (float)rows;
        for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
            float p = expf(x[v] - mx) * inv_s;
            dlogits[r * vocab + v] += (p - (v == t ? 1.0f : 0.0f)) * inv_r;
        }
    }
}

extern "C" __global__ void orvex_gpu_adamw_f32(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    unsigned int N, float beta1, float beta2, float ss, float isb2, float eps, float decay)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float gv = g[i];
    float mv = beta1 * m[i] + (1.0f - beta1) * gv;
    float vv = beta2 * v[i] + (1.0f - beta2) * gv * gv;
    m[i] = mv; v[i] = vv;
    p[i] = p[i] * decay - ss * mv / (sqrtf(vv) * isb2 + eps);
}
)";

namespace cuda {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUdeviceptr = unsigned long long;
using nvrtcResult = int;
using nvrtcProgram = void*;

struct CudaRuntime {
    bool probed = false;
    bool ready = false;
    void* libcuda = nullptr;
    void* libnvrtc = nullptr;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUmodule builtin_mod = nullptr;
    CUfunction fn_gemm = nullptr;
    CUfunction fn_swiglu = nullptr;
    CUfunction fn_swiglu_bwd = nullptr;
    CUfunction fn_gelu = nullptr;
    CUfunction fn_layer_norm = nullptr;
    CUfunction fn_rope = nullptr;
    CUfunction fn_rms = nullptr;
    CUfunction fn_attn = nullptr;
    CUfunction fn_ce = nullptr;
    CUfunction fn_adamw = nullptr;
    char dev_name[128]{};
    std::unordered_map<uint64_t, CUfunction> jit_cache;

    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuCtxCreate)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxSynchronize)(void) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, void*, void**, void**) = nullptr;

    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
};

static CudaRuntime& rt() {
    static CudaRuntime r;
    return r;
}

static bool compile_ptx_module(const char* src, CUmodule& out_mod) {
    auto& r = rt();
    if (!r.nvrtcCreateProgram || !r.nvrtcCompileProgram || !r.nvrtcGetPTXSize ||
        !r.nvrtcGetPTX || !r.nvrtcDestroyProgram) return false;
    nvrtcProgram prog = nullptr;
    if (r.nvrtcCreateProgram(&prog, src, "orvex.cu", 0, nullptr, nullptr) != 0) return false;
    const char* opts[] = {"--use_fast_math"};
    if (r.nvrtcCompileProgram(prog, 1, opts) != 0) {
        r.nvrtcDestroyProgram(&prog);
        return false;
    }
    size_t ptx_sz = 0;
    if (r.nvrtcGetPTXSize(prog, &ptx_sz) || !ptx_sz) { r.nvrtcDestroyProgram(&prog); return false; }
    std::vector<char> ptx(ptx_sz);
    if (r.nvrtcGetPTX(prog, ptx.data())) { r.nvrtcDestroyProgram(&prog); return false; }
    r.nvrtcDestroyProgram(&prog);
    return r.cuModuleLoadData(&out_mod, ptx.data()) == 0;
}

bool initialize() {
    auto& r = rt();
    if (r.probed) return r.ready;
    r.probed = true;

    r.libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!r.libcuda) r.libcuda = dlopen("libcuda.so", RTLD_LAZY);
    if (!r.libcuda) return false;

    r.cuInit = reinterpret_cast<decltype(r.cuInit)>(dlsym(r.libcuda, "cuInit"));
    r.cuDeviceGet = reinterpret_cast<decltype(r.cuDeviceGet)>(dlsym(r.libcuda, "cuDeviceGet"));
    r.cuDeviceGetName = reinterpret_cast<decltype(r.cuDeviceGetName)>(dlsym(r.libcuda, "cuDeviceGetName"));
    r.cuCtxCreate = reinterpret_cast<decltype(r.cuCtxCreate)>(dlsym(r.libcuda, "cuCtxCreate_v2"));
    if (!r.cuCtxCreate) r.cuCtxCreate = reinterpret_cast<decltype(r.cuCtxCreate)>(dlsym(r.libcuda, "cuCtxCreate"));
    r.cuCtxSynchronize = reinterpret_cast<decltype(r.cuCtxSynchronize)>(dlsym(r.libcuda, "cuCtxSynchronize"));
    r.cuMemAlloc = reinterpret_cast<decltype(r.cuMemAlloc)>(dlsym(r.libcuda, "cuMemAlloc_v2"));
    r.cuMemFree = reinterpret_cast<decltype(r.cuMemFree)>(dlsym(r.libcuda, "cuMemFree_v2"));
    r.cuMemcpyHtoD = reinterpret_cast<decltype(r.cuMemcpyHtoD)>(dlsym(r.libcuda, "cuMemcpyHtoD_v2"));
    r.cuMemcpyDtoH = reinterpret_cast<decltype(r.cuMemcpyDtoH)>(dlsym(r.libcuda, "cuMemcpyDtoH_v2"));
    r.cuModuleLoadData = reinterpret_cast<decltype(r.cuModuleLoadData)>(dlsym(r.libcuda, "cuModuleLoadData"));
    r.cuModuleGetFunction = reinterpret_cast<decltype(r.cuModuleGetFunction)>(dlsym(r.libcuda, "cuModuleGetFunction"));
    r.cuLaunchKernel = reinterpret_cast<decltype(r.cuLaunchKernel)>(dlsym(r.libcuda, "cuLaunchKernel"));

    if (!r.cuInit || !r.cuDeviceGet || !r.cuCtxCreate || !r.cuMemAlloc || !r.cuLaunchKernel ||
        !r.cuMemFree || !r.cuCtxSynchronize || !r.cuModuleLoadData || !r.cuModuleGetFunction ||
        !r.cuMemcpyHtoD || !r.cuMemcpyDtoH) return false;
    if (r.cuInit(0) != 0) return false;
    if (r.cuDeviceGet(&r.dev, 0) != 0) return false;
    if (r.cuCtxCreate(&r.ctx, 0, r.dev) != 0) return false;
    if (r.cuDeviceGetName) r.cuDeviceGetName(r.dev_name, sizeof(r.dev_name), r.dev);

    r.libnvrtc = dlopen("libnvrtc.so", RTLD_LAZY);
    if (!r.libnvrtc) r.libnvrtc = dlopen("libnvrtc.so.12", RTLD_LAZY);
    if (r.libnvrtc) {
        r.nvrtcCreateProgram = reinterpret_cast<decltype(r.nvrtcCreateProgram)>(dlsym(r.libnvrtc, "nvrtcCreateProgram"));
        r.nvrtcCompileProgram = reinterpret_cast<decltype(r.nvrtcCompileProgram)>(dlsym(r.libnvrtc, "nvrtcCompileProgram"));
        r.nvrtcGetPTXSize = reinterpret_cast<decltype(r.nvrtcGetPTXSize)>(dlsym(r.libnvrtc, "nvrtcGetPTXSize"));
        r.nvrtcGetPTX = reinterpret_cast<decltype(r.nvrtcGetPTX)>(dlsym(r.libnvrtc, "nvrtcGetPTX"));
        r.nvrtcDestroyProgram = reinterpret_cast<decltype(r.nvrtcDestroyProgram)>(dlsym(r.libnvrtc, "nvrtcDestroyProgram"));
        if (compile_ptx_module(kBuiltinGpuKernels, r.builtin_mod)) {
            r.cuModuleGetFunction(&r.fn_gemm, r.builtin_mod, "orvex_gpu_gemm_f32");
            r.cuModuleGetFunction(&r.fn_swiglu, r.builtin_mod, "orvex_gpu_swiglu_f32");
            r.cuModuleGetFunction(&r.fn_swiglu_bwd, r.builtin_mod, "orvex_gpu_swiglu_bwd_f32");
            r.cuModuleGetFunction(&r.fn_gelu, r.builtin_mod, "orvex_gpu_gelu_f32");
            r.cuModuleGetFunction(&r.fn_layer_norm, r.builtin_mod, "orvex_gpu_layer_norm_f32");
            r.cuModuleGetFunction(&r.fn_rope, r.builtin_mod, "orvex_gpu_rope_f32");
            r.cuModuleGetFunction(&r.fn_rms, r.builtin_mod, "orvex_gpu_rms_norm_f32");
            r.cuModuleGetFunction(&r.fn_attn, r.builtin_mod, "orvex_gpu_causal_attn_f32");
            r.cuModuleGetFunction(&r.fn_ce, r.builtin_mod, "orvex_gpu_cross_entropy_f32");
            r.cuModuleGetFunction(&r.fn_adamw, r.builtin_mod, "orvex_gpu_adamw_f32");
        }
    }
    r.ready = r.fn_gemm && r.fn_swiglu && r.fn_swiglu_bwd && r.fn_gelu && r.fn_layer_norm &&
              r.fn_rope && r.fn_rms && r.fn_attn && r.fn_ce && r.fn_adamw;
    return r.ready;
}

bool is_available() { return initialize(); }

orvx_device_info_t device_info() {
    orvx_device_info_t info{};
    info.backend = ORVX_BACKEND_CUDA;
    if (initialize()) {
        std::snprintf(info.name, sizeof(info.name), "%s (CUDA NVRTC)", rt().dev_name[0] ? rt().dev_name : "NVIDIA GPU");
    }
    return info;
}

void* alloc_device(size_t bytes) {
    if (!initialize()) return nullptr;
    CUdeviceptr ptr = 0;
    return (rt().cuMemAlloc(&ptr, bytes) == 0) ? reinterpret_cast<void*>(ptr) : nullptr;
}

void free_device(void* ptr) {
    if (ptr && rt().ready) rt().cuMemFree(reinterpret_cast<CUdeviceptr>(ptr));
}

bool copy_h2d(void* dst_dev, const void* src_host, size_t bytes) {
    return initialize() && rt().cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dst_dev), src_host, bytes) == 0;
}

bool copy_d2h(void* dst_host, const void* src_dev, size_t bytes) {
    return initialize() && rt().cuMemcpyDtoH(dst_host, reinterpret_cast<CUdeviceptr>(src_dev), bytes) == 0;
}

bool compile_and_launch_jit(const KernelCodegen::GeneratedKernel& kernel,
                            const std::vector<void*>& dev_inputs,
                            void* dev_output, uint32_t num_elements) {
    if (kernel.target != ORVX_BACKEND_CUDA || kernel.num_inputs != dev_inputs.size() ||
        !dev_output || !num_elements) return false;
    for (auto* input : dev_inputs) if (!input) return false;
    if (!initialize()) return false;
    auto& r = rt();
    CUfunction fn = nullptr;
    auto it = r.jit_cache.find(kernel.cache_key);
    if (it != r.jit_cache.end()) {
        fn = it->second;
    } else {
        CUmodule mod = nullptr;
        if (!compile_ptx_module(kernel.source_code.c_str(), mod)) return false;
        if (r.cuModuleGetFunction(&fn, mod, kernel.kernel_name.c_str()) != 0) return false;
        r.jit_cache[kernel.cache_key] = fn;
    }
    std::vector<CUdeviceptr> ptrs;
    ptrs.reserve(dev_inputs.size() + 1);
    for (void* p : dev_inputs) ptrs.push_back(reinterpret_cast<CUdeviceptr>(p));
    ptrs.push_back(reinterpret_cast<CUdeviceptr>(dev_output));
    std::vector<void*> args;
    for (auto& p : ptrs) args.push_back(&p);
    args.push_back(&num_elements);
    unsigned int grid = (num_elements + 255) / 256;
    return r.cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, nullptr, args.data(), nullptr) == 0;
}

bool matmul_f32(void* dA, void* dB, void* dC, int M, int N, int K, bool transA, bool transB, float beta) {
    if (!initialize() || !rt().fn_gemm) return false;
    CUdeviceptr a = reinterpret_cast<CUdeviceptr>(dA);
    CUdeviceptr b = reinterpret_cast<CUdeviceptr>(dB);
    CUdeviceptr c = reinterpret_cast<CUdeviceptr>(dC);
    int tA = transA ? 1 : 0;
    int tB = transB ? 1 : 0;
    void* args[] = {&a, &b, &c, &M, &N, &K, &tA, &tB, &beta};
    return rt().cuLaunchKernel(rt().fn_gemm, (N + 15) / 16, (M + 15) / 16, 1,
                               16, 16, 1, 0, nullptr, args, nullptr) == 0;
}

bool fused_swiglu_f32(void* dGate, void* dUp, void* dOut, uint32_t n) {
    if (!initialize() || !rt().fn_swiglu) return false;
    CUdeviceptr g = reinterpret_cast<CUdeviceptr>(dGate);
    CUdeviceptr u = reinterpret_cast<CUdeviceptr>(dUp);
    CUdeviceptr o = reinterpret_cast<CUdeviceptr>(dOut);
    void* args[] = {&g, &u, &o, &n};
    return rt().cuLaunchKernel(rt().fn_swiglu, (n + 255) / 256, 1, 1,
                               256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool fused_swiglu_backward_f32(void* dGate, void* dUp, void* dY, void* dGateOut, void* dUpOut, uint32_t n) {
    if (!initialize() || !rt().fn_swiglu_bwd) return false;
    CUdeviceptr g = reinterpret_cast<CUdeviceptr>(dGate), u = reinterpret_cast<CUdeviceptr>(dUp),
                dy = reinterpret_cast<CUdeviceptr>(dY), dg = reinterpret_cast<CUdeviceptr>(dGateOut),
                du = reinterpret_cast<CUdeviceptr>(dUpOut);
    void* args[] = {&g, &u, &dy, &dg, &du, &n};
    return rt().cuLaunchKernel(rt().fn_swiglu_bwd, (n + 255) / 256, 1, 1,
                               256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool gelu_f32(void* dX, void* dOut, uint32_t n) {
    if (!initialize() || !rt().fn_gelu) return false;
    CUdeviceptr x = reinterpret_cast<CUdeviceptr>(dX), o = reinterpret_cast<CUdeviceptr>(dOut);
    void* args[] = {&x, &o, &n};
    return rt().cuLaunchKernel(rt().fn_gelu, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool layer_norm_f32(void* dX, void* dG, void* dB, void* dOut, int rows, int cols, float eps) {
    if (!initialize() || !rt().fn_layer_norm) return false;
    CUdeviceptr x = reinterpret_cast<CUdeviceptr>(dX), g = reinterpret_cast<CUdeviceptr>(dG),
                b = reinterpret_cast<CUdeviceptr>(dB), o = reinterpret_cast<CUdeviceptr>(dOut);
    void* args[] = {&x, &g, &b, &o, &rows, &cols, &eps};
    return rt().cuLaunchKernel(rt().fn_layer_norm, rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool apply_rope_f32(void* dX, int seq_len, int num_heads, int head_dim, float theta, bool backward) {
    if (!initialize() || !rt().fn_rope) return false;
    CUdeviceptr x = reinterpret_cast<CUdeviceptr>(dX);
    int bwd = backward ? 1 : 0;
    int total = seq_len * num_heads * (head_dim / 2);
    void* args[] = {&x, &seq_len, &num_heads, &head_dim, &theta, &bwd};
    return rt().cuLaunchKernel(rt().fn_rope, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool rms_norm_f32(void* dX, void* dW, void* dOut, int rows, int cols, float eps) {
    if (!initialize() || !rt().fn_rms) return false;
    CUdeviceptr x = reinterpret_cast<CUdeviceptr>(dX), w = reinterpret_cast<CUdeviceptr>(dW), o = reinterpret_cast<CUdeviceptr>(dOut);
    void* args[] = {&x, &w, &o, &rows, &cols, &eps};
    return rt().cuLaunchKernel(rt().fn_rms, rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool causal_attention_f32(void* dQ, void* dK, void* dV, void* dO, int seq_len, int num_heads, int head_dim) {
    if (!initialize() || !rt().fn_attn) return false;
    CUdeviceptr q = reinterpret_cast<CUdeviceptr>(dQ), k = reinterpret_cast<CUdeviceptr>(dK), v = reinterpret_cast<CUdeviceptr>(dV), o = reinterpret_cast<CUdeviceptr>(dO);
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    void* args[] = {&q, &k, &v, &o, &seq_len, &num_heads, &head_dim, &scale};
    return rt().cuLaunchKernel(rt().fn_attn, seq_len, num_heads, 1, head_dim, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool cross_entropy_f32(void* dLogits, void* dTargets, void* dLoss, void* dLogitsGrad, int rows, int vocab) {
    if (!initialize() || !rt().fn_ce) return false;
    CUdeviceptr l = reinterpret_cast<CUdeviceptr>(dLogits), t = reinterpret_cast<CUdeviceptr>(dTargets), ls = reinterpret_cast<CUdeviceptr>(dLoss), dg = reinterpret_cast<CUdeviceptr>(dLogitsGrad);
    int cg = dLogitsGrad ? 1 : 0;
    void* args[] = {&l, &t, &ls, &dg, &rows, &vocab, &cg};
    return rt().cuLaunchKernel(rt().fn_ce, rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool fused_adamw_f32(void* dP, void* dG, void* dM, void* dV, uint32_t n, float lr, float b1, float b2, float eps, float wd, int step) {
    if (!initialize() || !rt().fn_adamw) return false;
    CUdeviceptr p = reinterpret_cast<CUdeviceptr>(dP), g = reinterpret_cast<CUdeviceptr>(dG), m = reinterpret_cast<CUdeviceptr>(dM), v = reinterpret_cast<CUdeviceptr>(dV);
    float ss = lr / (1.0f - std::pow(b1, static_cast<float>(step)));
    float isb2 = 1.0f / std::sqrt(1.0f - std::pow(b2, static_cast<float>(step)));
    float decay = 1.0f - lr * wd;
    void* args[] = {&p, &g, &m, &v, &n, &b1, &b2, &ss, &isb2, &eps, &decay};
    return rt().cuLaunchKernel(rt().fn_adamw, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

void sync() {
    if (rt().ready && rt().cuCtxSynchronize) rt().cuCtxSynchronize();
}

}

namespace hip {

using hipError_t = int;
using hipModule_t = void*;
using hipFunction_t = void*;
using hiprtcResult = int;
using hiprtcProgram = void*;

struct HipRuntime {
    bool probed = false;
    bool ready = false;
    void* libhip = nullptr;
    void* libhiprtc = nullptr;
    hipModule_t builtin_mod = nullptr;
    hipFunction_t fn_gemm = nullptr;
    hipFunction_t fn_swiglu = nullptr;
    hipFunction_t fn_swiglu_bwd = nullptr;
    hipFunction_t fn_gelu = nullptr;
    hipFunction_t fn_layer_norm = nullptr;
    hipFunction_t fn_rope = nullptr;
    hipFunction_t fn_rms = nullptr;
    hipFunction_t fn_attn = nullptr;
    hipFunction_t fn_ce = nullptr;
    hipFunction_t fn_adamw = nullptr;
    std::unordered_map<uint64_t, hipFunction_t> jit_cache;

    hipError_t (*hipInit)(unsigned int) = nullptr;
    hipError_t (*hipMalloc)(void**, size_t) = nullptr;
    hipError_t (*hipFree)(void*) = nullptr;
    hipError_t (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
    hipError_t (*hipDeviceSynchronize)(void) = nullptr;
    hipError_t (*hipModuleLoadData)(hipModule_t*, const void*) = nullptr;
    hipError_t (*hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*) = nullptr;
    hipError_t (*hipModuleLaunchKernel)(hipFunction_t, unsigned int, unsigned int, unsigned int,
                                        unsigned int, unsigned int, unsigned int,
                                        unsigned int, void*, void**, void**) = nullptr;

    hiprtcResult (*hiprtcCreateProgram)(hiprtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    hiprtcResult (*hiprtcCompileProgram)(hiprtcProgram, int, const char* const*) = nullptr;
    hiprtcResult (*hiprtcGetCodeSize)(hiprtcProgram, size_t*) = nullptr;
    hiprtcResult (*hiprtcGetCode)(hiprtcProgram, char*) = nullptr;
    hiprtcResult (*hiprtcDestroyProgram)(hiprtcProgram*) = nullptr;
};

static HipRuntime& hrt() {
    static HipRuntime r;
    return r;
}

static bool compile_hip_module(const char* src, hipModule_t& out_mod) {
    auto& r = hrt();
    if (!r.hiprtcCreateProgram || !r.hiprtcCompileProgram || !r.hiprtcGetCodeSize ||
        !r.hiprtcGetCode || !r.hiprtcDestroyProgram) return false;
    hiprtcProgram prog = nullptr;
    if (r.hiprtcCreateProgram(&prog, src, "orvex.hip", 0, nullptr, nullptr) != 0) return false;
    if (r.hiprtcCompileProgram(prog, 0, nullptr) != 0) {
        r.hiprtcDestroyProgram(&prog);
        return false;
    }
    size_t sz = 0;
    if (r.hiprtcGetCodeSize(prog, &sz) || !sz) { r.hiprtcDestroyProgram(&prog); return false; }
    std::vector<char> code(sz);
    if (r.hiprtcGetCode(prog, code.data())) { r.hiprtcDestroyProgram(&prog); return false; }
    r.hiprtcDestroyProgram(&prog);
    return r.hipModuleLoadData(&out_mod, code.data()) == 0;
}

bool initialize() {
    auto& r = hrt();
    if (r.probed) return r.ready;
    r.probed = true;

    r.libhip = dlopen("libamdhip64.so", RTLD_LAZY);
    if (!r.libhip) return false;

    r.hipInit = reinterpret_cast<decltype(r.hipInit)>(dlsym(r.libhip, "hipInit"));
    r.hipMalloc = reinterpret_cast<decltype(r.hipMalloc)>(dlsym(r.libhip, "hipMalloc"));
    r.hipFree = reinterpret_cast<decltype(r.hipFree)>(dlsym(r.libhip, "hipFree"));
    r.hipMemcpy = reinterpret_cast<decltype(r.hipMemcpy)>(dlsym(r.libhip, "hipMemcpy"));
    r.hipDeviceSynchronize = reinterpret_cast<decltype(r.hipDeviceSynchronize)>(dlsym(r.libhip, "hipDeviceSynchronize"));
    r.hipModuleLoadData = reinterpret_cast<decltype(r.hipModuleLoadData)>(dlsym(r.libhip, "hipModuleLoadData"));
    r.hipModuleGetFunction = reinterpret_cast<decltype(r.hipModuleGetFunction)>(dlsym(r.libhip, "hipModuleGetFunction"));
    r.hipModuleLaunchKernel = reinterpret_cast<decltype(r.hipModuleLaunchKernel)>(dlsym(r.libhip, "hipModuleLaunchKernel"));

    if (!r.hipMalloc || !r.hipMemcpy || !r.hipModuleLaunchKernel ||
        !r.hipFree || !r.hipDeviceSynchronize || !r.hipModuleLoadData || !r.hipModuleGetFunction) return false;
    if (r.hipInit && r.hipInit(0) != 0) return false;

    r.libhiprtc = dlopen("libhiprtc.so", RTLD_LAZY);
    if (r.libhiprtc) {
        r.hiprtcCreateProgram = reinterpret_cast<decltype(r.hiprtcCreateProgram)>(dlsym(r.libhiprtc, "hiprtcCreateProgram"));
        r.hiprtcCompileProgram = reinterpret_cast<decltype(r.hiprtcCompileProgram)>(dlsym(r.libhiprtc, "hiprtcCompileProgram"));
        r.hiprtcGetCodeSize = reinterpret_cast<decltype(r.hiprtcGetCodeSize)>(dlsym(r.libhiprtc, "hiprtcGetCodeSize"));
        r.hiprtcGetCode = reinterpret_cast<decltype(r.hiprtcGetCode)>(dlsym(r.libhiprtc, "hiprtcGetCode"));
        r.hiprtcDestroyProgram = reinterpret_cast<decltype(r.hiprtcDestroyProgram)>(dlsym(r.libhiprtc, "hiprtcDestroyProgram"));
        std::string hip_src = std::string("#include <hip/hip_runtime.h>\n") + kBuiltinGpuKernels;
        if (compile_hip_module(hip_src.c_str(), r.builtin_mod)) {
            r.hipModuleGetFunction(&r.fn_gemm, r.builtin_mod, "orvex_gpu_gemm_f32");
            r.hipModuleGetFunction(&r.fn_swiglu, r.builtin_mod, "orvex_gpu_swiglu_f32");
            r.hipModuleGetFunction(&r.fn_swiglu_bwd, r.builtin_mod, "orvex_gpu_swiglu_bwd_f32");
            r.hipModuleGetFunction(&r.fn_gelu, r.builtin_mod, "orvex_gpu_gelu_f32");
            r.hipModuleGetFunction(&r.fn_layer_norm, r.builtin_mod, "orvex_gpu_layer_norm_f32");
            r.hipModuleGetFunction(&r.fn_rope, r.builtin_mod, "orvex_gpu_rope_f32");
            r.hipModuleGetFunction(&r.fn_rms, r.builtin_mod, "orvex_gpu_rms_norm_f32");
            r.hipModuleGetFunction(&r.fn_attn, r.builtin_mod, "orvex_gpu_causal_attn_f32");
            r.hipModuleGetFunction(&r.fn_ce, r.builtin_mod, "orvex_gpu_cross_entropy_f32");
            r.hipModuleGetFunction(&r.fn_adamw, r.builtin_mod, "orvex_gpu_adamw_f32");
        }
    }
    r.ready = r.fn_gemm && r.fn_swiglu && r.fn_swiglu_bwd && r.fn_gelu && r.fn_layer_norm &&
              r.fn_rope && r.fn_rms && r.fn_attn && r.fn_ce && r.fn_adamw;
    return r.ready;
}

bool is_available() { return initialize(); }

orvx_device_info_t device_info() {
    orvx_device_info_t info{};
    info.backend = ORVX_BACKEND_HIP;
    if (initialize()) std::snprintf(info.name, sizeof(info.name), "AMD ROCm GPU (HIPRTC)");
    return info;
}

void* alloc_device(size_t bytes) {
    if (!initialize()) return nullptr;
    void* ptr = nullptr;
    return (hrt().hipMalloc(&ptr, bytes) == 0) ? ptr : nullptr;
}

void free_device(void* ptr) {
    if (ptr && hrt().ready) hrt().hipFree(ptr);
}

bool copy_h2d(void* dst_dev, const void* src_host, size_t bytes) {
    return initialize() && hrt().hipMemcpy(dst_dev, src_host, bytes, 1) == 0;
}

bool copy_d2h(void* dst_host, const void* src_dev, size_t bytes) {
    return initialize() && hrt().hipMemcpy(dst_host, src_dev, bytes, 2) == 0;
}

bool compile_and_launch_jit(const KernelCodegen::GeneratedKernel& kernel,
                            const std::vector<void*>& dev_inputs,
                            void* dev_output, uint32_t num_elements) {
    if (kernel.target != ORVX_BACKEND_HIP || kernel.num_inputs != dev_inputs.size() ||
        !dev_output || !num_elements) return false;
    for (auto* input : dev_inputs) if (!input) return false;
    if (!initialize()) return false;
    auto& r = hrt();
    hipFunction_t fn = nullptr;
    auto it = r.jit_cache.find(kernel.cache_key);
    if (it != r.jit_cache.end()) {
        fn = it->second;
    } else {
        hipModule_t mod = nullptr;
        if (!compile_hip_module(kernel.source_code.c_str(), mod)) return false;
        if (r.hipModuleGetFunction(&fn, mod, kernel.kernel_name.c_str()) != 0) return false;
        r.jit_cache[kernel.cache_key] = fn;
    }
    std::vector<void*> ptrs = dev_inputs;
    ptrs.push_back(dev_output);
    std::vector<void*> args;
    for (auto& p : ptrs) args.push_back(&p);
    args.push_back(&num_elements);
    return r.hipModuleLaunchKernel(fn, (num_elements + 255) / 256, 1, 1,
                                   256, 1, 1, 0, nullptr, args.data(), nullptr) == 0;
}

bool matmul_f32(void* dA, void* dB, void* dC, int M, int N, int K, bool transA, bool transB, float beta) {
    if (!initialize() || !hrt().fn_gemm) return false;
    int tA = transA ? 1 : 0;
    int tB = transB ? 1 : 0;
    void* args[] = {&dA, &dB, &dC, &M, &N, &K, &tA, &tB, &beta};
    return hrt().hipModuleLaunchKernel(hrt().fn_gemm, (N + 15) / 16, (M + 15) / 16, 1,
                                       16, 16, 1, 0, nullptr, args, nullptr) == 0;
}

bool fused_swiglu_f32(void* dGate, void* dUp, void* dOut, uint32_t n) {
    if (!initialize() || !hrt().fn_swiglu) return false;
    void* args[] = {&dGate, &dUp, &dOut, &n};
    return hrt().hipModuleLaunchKernel(hrt().fn_swiglu, (n + 255) / 256, 1, 1,
                                       256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool fused_swiglu_backward_f32(void* dGate, void* dUp, void* dY, void* dGateOut, void* dUpOut, uint32_t n) {
    if (!initialize() || !hrt().fn_swiglu_bwd) return false;
    void* args[] = {&dGate, &dUp, &dY, &dGateOut, &dUpOut, &n};
    return hrt().hipModuleLaunchKernel(hrt().fn_swiglu_bwd, (n + 255) / 256, 1, 1,
                                       256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool gelu_f32(void* dX, void* dOut, uint32_t n) {
    if (!initialize() || !hrt().fn_gelu) return false;
    void* args[] = {&dX, &dOut, &n};
    return hrt().hipModuleLaunchKernel(hrt().fn_gelu, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool layer_norm_f32(void* dX, void* dG, void* dB, void* dOut, int rows, int cols, float eps) {
    if (!initialize() || !hrt().fn_layer_norm) return false;
    void* args[] = {&dX, &dG, &dB, &dOut, &rows, &cols, &eps};
    return hrt().hipModuleLaunchKernel(hrt().fn_layer_norm, rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool apply_rope_f32(void* dX, int seq_len, int num_heads, int head_dim, float theta, bool backward) {
    if (!initialize() || !hrt().fn_rope) return false;
    int bwd = backward ? 1 : 0;
    int total = seq_len * num_heads * (head_dim / 2);
    void* args[] = {&dX, &seq_len, &num_heads, &head_dim, &theta, &bwd};
    return hrt().hipModuleLaunchKernel(hrt().fn_rope, (total + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool rms_norm_f32(void* dX, void* dW, void* dOut, int rows, int cols, float eps) {
    if (!initialize() || !hrt().fn_rms) return false;
    void* args[] = {&dX, &dW, &dOut, &rows, &cols, &eps};
    return hrt().hipModuleLaunchKernel(hrt().fn_rms, rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool causal_attention_f32(void* dQ, void* dK, void* dV, void* dO, int seq_len, int num_heads, int head_dim) {
    if (!initialize() || !hrt().fn_attn) return false;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    void* args[] = {&dQ, &dK, &dV, &dO, &seq_len, &num_heads, &head_dim, &scale};
    return hrt().hipModuleLaunchKernel(hrt().fn_attn, seq_len, num_heads, 1, head_dim, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool cross_entropy_f32(void* dLogits, void* dTargets, void* dLoss, void* dLogitsGrad, int rows, int vocab) {
    if (!initialize() || !hrt().fn_ce) return false;
    int cg = dLogitsGrad ? 1 : 0;
    void* args[] = {&dLogits, &dTargets, &dLoss, &dLogitsGrad, &rows, &vocab, &cg};
    return hrt().hipModuleLaunchKernel(hrt().fn_ce, rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

bool fused_adamw_f32(void* dP, void* dG, void* dM, void* dV, uint32_t n, float lr, float b1, float b2, float eps, float wd, int step) {
    if (!initialize() || !hrt().fn_adamw) return false;
    float ss = lr / (1.0f - std::pow(b1, static_cast<float>(step)));
    float isb2 = 1.0f / std::sqrt(1.0f - std::pow(b2, static_cast<float>(step)));
    float decay = 1.0f - lr * wd;
    void* args[] = {&dP, &dG, &dM, &dV, &n, &b1, &b2, &ss, &isb2, &eps, &decay};
    return hrt().hipModuleLaunchKernel(hrt().fn_adamw, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr) == 0;
}

void sync() {
    if (hrt().ready && hrt().hipDeviceSynchronize) hrt().hipDeviceSynchronize();
}

}

}
