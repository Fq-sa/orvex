#include "orvex/abi.h"
#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/graph.hpp"
#include "orvex/vision.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <mutex>
#include <new>

namespace {
// The C ABI shares scratch storage and backend state, including when ctypes
// releases the GIL. Serialize each call and unwind the arena on failures.
std::mutex api_mutex;
struct CallScope {
    std::lock_guard<std::mutex> lock{api_mutex};
    orvex::UnifiedArena::Checkpoint checkpoint = orvex::scratch_arena().save();
    ~CallScope() { orvex::scratch_arena().restore(checkpoint); }
};

bool fits(std::initializer_list<int> dims) {
    size_t count = 1;
    for (int d : dims) {
        if (d <= 0 || count > INT32_MAX / static_cast<size_t>(d)) return false;
        count *= d;
    }
    return true;
}

bool valid_ids(const int32_t* ids, int rows, int vocab) {
    return fits({rows, vocab}) && std::all_of(ids, ids + rows, [=](auto id) { return id >= 0 && id < vocab; });
}
} // namespace

extern "C" {

int orvex_init(void) {
    std::lock_guard<std::mutex> lock(api_mutex);
    if (orvex::metal::initialize()) return 1;
    if (orvex::cuda::initialize()) return 1;
    if (orvex::hip::initialize()) return 1;
    return 0;
}

void orvex_device_name(char* out_buf, size_t max_len) {
    std::lock_guard<std::mutex> lock(api_mutex);
    if (!out_buf || max_len == 0) return;
    orvx_device_info_t info{};
    if (orvex::metal::is_available()) info = orvex::metal::device_info();
    else if (orvex::cuda::is_available()) info = orvex::cuda::device_info();
    else if (orvex::hip::is_available()) info = orvex::hip::device_info();
    else info = orvex::cpu::device_info();
    std::strncpy(out_buf, info.name, max_len - 1);
    out_buf[max_len - 1] = '\0';
}

int orvex_matmul_f32(const float* A, const float* B, float* C, int M, int N, int K) try {
    CallScope scope;
    if (!A || !B || !C || !fits({M, K}) || !fits({K, N}) || !fits({M, N})) return ORVX_ERR_INVALID;
    if (orvex::metal::is_available()) {
        auto ba = orvex::scratch_arena().allocate(static_cast<size_t>(M) * K * sizeof(float));
        auto bb = orvex::scratch_arena().allocate(static_cast<size_t>(K) * N * sizeof(float));
        auto bc = orvex::scratch_arena().allocate(static_cast<size_t>(M) * N * sizeof(float));
        std::memcpy(ba.host_ptr, A, ba.size_bytes);
        std::memcpy(bb.host_ptr, B, bb.size_bytes);
        orvex::metal::matmul_f32(ba, bb, bc, M, N, K);
        std::memcpy(C, bc.host_ptr, bc.size_bytes);
        return ORVX_OK;
    }
    if (orvex::cuda::is_available()) {
        size_t sa = static_cast<size_t>(M) * K * sizeof(float);
        size_t sb = static_cast<size_t>(K) * N * sizeof(float);
        size_t sc = static_cast<size_t>(M) * N * sizeof(float);
        void* dA = orvex::cuda::alloc_device(sa);
        void* dB = orvex::cuda::alloc_device(sb);
        void* dC = orvex::cuda::alloc_device(sc);
        bool ok = dA && dB && dC &&
                  orvex::cuda::copy_h2d(dA, A, sa) &&
                  orvex::cuda::copy_h2d(dB, B, sb) &&
                  orvex::cuda::matmul_f32(dA, dB, dC, M, N, K);
        if (ok) { orvex::cuda::sync(); ok = orvex::cuda::copy_d2h(C, dC, sc); }
        orvex::cuda::free_device(dA); orvex::cuda::free_device(dB); orvex::cuda::free_device(dC);
        if (ok) return ORVX_OK;
    }
    if (orvex::hip::is_available()) {
        size_t sa = static_cast<size_t>(M) * K * sizeof(float);
        size_t sb = static_cast<size_t>(K) * N * sizeof(float);
        size_t sc = static_cast<size_t>(M) * N * sizeof(float);
        void* dA = orvex::hip::alloc_device(sa);
        void* dB = orvex::hip::alloc_device(sb);
        void* dC = orvex::hip::alloc_device(sc);
        bool ok = dA && dB && dC &&
                  orvex::hip::copy_h2d(dA, A, sa) &&
                  orvex::hip::copy_h2d(dB, B, sb) &&
                  orvex::hip::matmul_f32(dA, dB, dC, M, N, K);
        if (ok) { orvex::hip::sync(); ok = orvex::hip::copy_d2h(C, dC, sc); }
        orvex::hip::free_device(dA); orvex::hip::free_device(dB); orvex::hip::free_device(dC);
        if (ok) return ORVX_OK;
    }
    orvex::cpu::matmul_f32(A, B, C, M, N, K);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_fused_swiglu_f32(const float* gate, const float* up, float* out, size_t n) try {
    CallScope scope;
    if (!n || n > INT32_MAX) return ORVX_ERR_INVALID;
    if (!gate || !up || !out) return ORVX_ERR_INVALID;
    if (orvex::metal::is_available() && (n & 3) == 0 && n > 0) {
        auto bg = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bu = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bg.host_ptr, gate, bg.size_bytes);
        std::memcpy(bu.host_ptr, up, bu.size_bytes);
        orvex::metal::fused_swiglu_f32(bg, bu, bo, n);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        return ORVX_OK;
    }
    if (orvex::cuda::is_available() && n > 0) {
        size_t sz = n * sizeof(float);
        void* dg = orvex::cuda::alloc_device(sz);
        void* du = orvex::cuda::alloc_device(sz);
        void* do_ = orvex::cuda::alloc_device(sz);
        bool ok = dg && du && do_ &&
                  orvex::cuda::copy_h2d(dg, gate, sz) &&
                  orvex::cuda::copy_h2d(du, up, sz) &&
                  orvex::cuda::fused_swiglu_f32(dg, du, do_, static_cast<uint32_t>(n));
        if (ok) { orvex::cuda::sync(); ok = orvex::cuda::copy_d2h(out, do_, sz); }
        orvex::cuda::free_device(dg); orvex::cuda::free_device(du); orvex::cuda::free_device(do_);
        if (ok) return ORVX_OK;
    }
    if (orvex::hip::is_available() && n > 0) {
        size_t sz = n * sizeof(float);
        void* dg = orvex::hip::alloc_device(sz);
        void* du = orvex::hip::alloc_device(sz);
        void* do_ = orvex::hip::alloc_device(sz);
        bool ok = dg && du && do_ &&
                  orvex::hip::copy_h2d(dg, gate, sz) &&
                  orvex::hip::copy_h2d(du, up, sz) &&
                  orvex::hip::fused_swiglu_f32(dg, du, do_, static_cast<uint32_t>(n));
        if (ok) { orvex::hip::sync(); ok = orvex::hip::copy_d2h(out, do_, sz); }
        orvex::hip::free_device(dg); orvex::hip::free_device(du); orvex::hip::free_device(do_);
        if (ok) return ORVX_OK;
    }
    orvex::cpu::fused_swiglu_f32(gate, up, out, n);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_fused_swiglu_backward_f32(const float* gate, const float* up, const float* dy,
                                    float* dgate, float* dup, size_t n) try {
    CallScope scope;
    if (!n || n > INT32_MAX) return ORVX_ERR_INVALID;
    if (!gate || !up || !dy || !dgate || !dup) return ORVX_ERR_INVALID;
    if (orvex::metal::is_available() && (n & 3) == 0 && n > 0) {
        auto bg = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bu = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdy = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdg = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdu = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bg.host_ptr, gate, bg.size_bytes);
        std::memcpy(bu.host_ptr, up, bu.size_bytes);
        std::memcpy(bdy.host_ptr, dy, bdy.size_bytes);
        std::memcpy(bdg.host_ptr, dgate, bdg.size_bytes);
        std::memcpy(bdu.host_ptr, dup, bdu.size_bytes);
        orvex::metal::fused_swiglu_backward_f32(bg, bu, bdy, bdg, bdu, n);
        std::memcpy(dgate, bdg.host_ptr, bdg.size_bytes);
        std::memcpy(dup, bdu.host_ptr, bdu.size_bytes);
        return ORVX_OK;
    }
    std::vector<float> tmp_g(n), tmp_u(n);
    orvex::cpu::fused_swiglu_backward_f32(gate, up, dy, tmp_g.data(), tmp_u.data(), n);
    orvex::cpu::add_inplace_f32(dgate, tmp_g.data(), n);
    orvex::cpu::add_inplace_f32(dup, tmp_u.data(), n);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_rms_norm_f32(const float* x, const float* weight, float* out,
                       int rows, int cols, float eps) try {
    CallScope scope;
    if (!x || !weight || !out || !fits({rows, cols}) || !(eps > 0) || !std::isfinite(eps)) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(rows) * cols;
    if (orvex::metal::is_available()) {
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bw = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        std::memcpy(bw.host_ptr, weight, bw.size_bytes);
        orvex::metal::rms_norm_f32(bx, bw, bo, rows, cols, eps);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        return ORVX_OK;
    }
    if (orvex::cuda::is_available()) {
        size_t sx = n * sizeof(float), sw = static_cast<size_t>(cols) * sizeof(float);
        void* dx = orvex::cuda::alloc_device(sx);
        void* dw = orvex::cuda::alloc_device(sw);
        void* do_ = orvex::cuda::alloc_device(sx);
        bool ok = dx && dw && do_ &&
                  orvex::cuda::copy_h2d(dx, x, sx) &&
                  orvex::cuda::copy_h2d(dw, weight, sw) &&
                  orvex::cuda::rms_norm_f32(dx, dw, do_, rows, cols, eps);
        if (ok) { orvex::cuda::sync(); ok = orvex::cuda::copy_d2h(out, do_, sx); }
        orvex::cuda::free_device(dx); orvex::cuda::free_device(dw); orvex::cuda::free_device(do_);
        if (ok) return ORVX_OK;
    }
    if (orvex::hip::is_available()) {
        size_t sx = n * sizeof(float), sw = static_cast<size_t>(cols) * sizeof(float);
        void* dx = orvex::hip::alloc_device(sx);
        void* dw = orvex::hip::alloc_device(sw);
        void* do_ = orvex::hip::alloc_device(sx);
        bool ok = dx && dw && do_ &&
                  orvex::hip::copy_h2d(dx, x, sx) &&
                  orvex::hip::copy_h2d(dw, weight, sw) &&
                  orvex::hip::rms_norm_f32(dx, dw, do_, rows, cols, eps);
        if (ok) { orvex::hip::sync(); ok = orvex::hip::copy_d2h(out, do_, sx); }
        orvex::hip::free_device(dx); orvex::hip::free_device(dw); orvex::hip::free_device(do_);
        if (ok) return ORVX_OK;
    }
    orvex::cpu::rms_norm_f32(x, weight, out, rows, cols, eps);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_rms_norm_backward_f32(const float* x, const float* weight, const float* dy,
                                float* dx, float* dweight, int rows, int cols, float eps) try {
    CallScope scope;
    if (!x || !weight || !dy || !dx || !dweight || !fits({rows, cols}) || !(eps > 0) || !std::isfinite(eps)) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(rows) * cols;
    if (orvex::metal::is_available()) {
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bw = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        auto bdy = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdw = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        std::memcpy(bw.host_ptr, weight, bw.size_bytes);
        std::memcpy(bdy.host_ptr, dy, bdy.size_bytes);
        std::memcpy(bdx.host_ptr, dx, bdx.size_bytes);
        std::memcpy(bdw.host_ptr, dweight, bdw.size_bytes);
        orvex::metal::rms_norm_backward_f32(bx, bw, bdy, bdx, bdw, rows, cols, eps);
        std::memcpy(dx, bdx.host_ptr, bdx.size_bytes);
        std::memcpy(dweight, bdw.host_ptr, bdw.size_bytes);
        return ORVX_OK;
    }
    std::vector<float> tdx(n), tdw(cols);
    orvex::cpu::rms_norm_backward_f32(x, weight, dy, tdx.data(), tdw.data(), rows, cols, eps);
    orvex::cpu::add_inplace_f32(dx, tdx.data(), n);
    orvex::cpu::add_inplace_f32(dweight, tdw.data(), static_cast<size_t>(cols));
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_causal_attention_f32(const float* Q, const float* K, const float* V, float* O,
                               int seq_len, int num_heads, int head_dim) try {
    CallScope scope;
    if (!Q || !K || !V || !O || !fits({seq_len, num_heads, head_dim})) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(seq_len) * num_heads * head_dim;
    if (orvex::metal::is_available() && head_dim <= 1024) {
        auto bq = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bk = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bv = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bq.host_ptr, Q, bq.size_bytes);
        std::memcpy(bk.host_ptr, K, bk.size_bytes);
        std::memcpy(bv.host_ptr, V, bv.size_bytes);
        orvex::metal::causal_attention_f32(bq, bk, bv, bo, seq_len, num_heads, head_dim);
        std::memcpy(O, bo.host_ptr, bo.size_bytes);
        return ORVX_OK;
    }
    if (orvex::cuda::is_available() && head_dim <= 1024) {
        size_t sz = n * sizeof(float);
        void* dq = orvex::cuda::alloc_device(sz);
        void* dk = orvex::cuda::alloc_device(sz);
        void* dv = orvex::cuda::alloc_device(sz);
        void* do_ = orvex::cuda::alloc_device(sz);
        bool ok = dq && dk && dv && do_ &&
                  orvex::cuda::copy_h2d(dq, Q, sz) &&
                  orvex::cuda::copy_h2d(dk, K, sz) &&
                  orvex::cuda::copy_h2d(dv, V, sz) &&
                  orvex::cuda::causal_attention_f32(dq, dk, dv, do_, seq_len, num_heads, head_dim);
        if (ok) { orvex::cuda::sync(); ok = orvex::cuda::copy_d2h(O, do_, sz); }
        orvex::cuda::free_device(dq); orvex::cuda::free_device(dk); orvex::cuda::free_device(dv); orvex::cuda::free_device(do_);
        if (ok) return ORVX_OK;
    }
    if (orvex::hip::is_available() && head_dim <= 1024) {
        size_t sz = n * sizeof(float);
        void* dq = orvex::hip::alloc_device(sz);
        void* dk = orvex::hip::alloc_device(sz);
        void* dv = orvex::hip::alloc_device(sz);
        void* do_ = orvex::hip::alloc_device(sz);
        bool ok = dq && dk && dv && do_ &&
                  orvex::hip::copy_h2d(dq, Q, sz) &&
                  orvex::hip::copy_h2d(dk, K, sz) &&
                  orvex::hip::copy_h2d(dv, V, sz) &&
                  orvex::hip::causal_attention_f32(dq, dk, dv, do_, seq_len, num_heads, head_dim);
        if (ok) { orvex::hip::sync(); ok = orvex::hip::copy_d2h(O, do_, sz); }
        orvex::hip::free_device(dq); orvex::hip::free_device(dk); orvex::hip::free_device(dv); orvex::hip::free_device(do_);
        if (ok) return ORVX_OK;
    }
    orvex::cpu::causal_attention_f32(Q, K, V, O, seq_len, num_heads, head_dim);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_causal_attention_backward_f32(const float* Q, const float* K, const float* V,
                                        const float* dO, float* dQ, float* dK, float* dV,
                                        int seq_len, int num_heads, int head_dim) try {
    CallScope scope;
    if (!Q || !K || !V || !dO || !dQ || !dK || !dV || !fits({seq_len, num_heads, head_dim})) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(seq_len) * num_heads * head_dim;
    if (orvex::metal::is_available() && head_dim <= 1024) {
        auto bq = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bk = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bv = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdo = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdq = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdk = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdv = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bq.host_ptr, Q, bq.size_bytes);
        std::memcpy(bk.host_ptr, K, bk.size_bytes);
        std::memcpy(bv.host_ptr, V, bv.size_bytes);
        std::memcpy(bdo.host_ptr, dO, bdo.size_bytes);
        std::memcpy(bdq.host_ptr, dQ, bdq.size_bytes);
        std::memcpy(bdk.host_ptr, dK, bdk.size_bytes);
        std::memcpy(bdv.host_ptr, dV, bdv.size_bytes);
        orvex::metal::causal_attention_backward_f32(bq, bk, bv, bdo, bdq, bdk, bdv, seq_len, num_heads, head_dim);
        std::memcpy(dQ, bdq.host_ptr, bdq.size_bytes);
        std::memcpy(dK, bdk.host_ptr, bdk.size_bytes);
        std::memcpy(dV, bdv.host_ptr, bdv.size_bytes);
        return ORVX_OK;
    }
    orvex::cpu::causal_attention_backward_f32(Q, K, V, dO, dQ, dK, dV, seq_len, num_heads, head_dim);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_apply_rope_f32(float* x, int seq_len, int num_heads, int head_dim, float theta) try {
    CallScope scope;
    if (head_dim % 2 || !(theta > 0) || !std::isfinite(theta)) return ORVX_ERR_INVALID;
    if (!x || !fits({seq_len, num_heads, head_dim})) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(seq_len) * num_heads * head_dim;
    if (orvex::metal::is_available() && (n & 3) == 0) {
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        orvex::metal::apply_rope_f32(bx, seq_len, num_heads, head_dim, theta);
        std::memcpy(x, bx.host_ptr, bx.size_bytes);
        return ORVX_OK;
    }
    if (orvex::cuda::is_available()) {
        size_t sz = n * sizeof(float);
        void* dx = orvex::cuda::alloc_device(sz);
        bool ok = dx && orvex::cuda::copy_h2d(dx, x, sz) &&
                  orvex::cuda::apply_rope_f32(dx, seq_len, num_heads, head_dim, theta, false);
        if (ok) { orvex::cuda::sync(); ok = orvex::cuda::copy_d2h(x, dx, sz); }
        orvex::cuda::free_device(dx);
        if (ok) return ORVX_OK;
    }
    if (orvex::hip::is_available()) {
        size_t sz = n * sizeof(float);
        void* dx = orvex::hip::alloc_device(sz);
        bool ok = dx && orvex::hip::copy_h2d(dx, x, sz) &&
                  orvex::hip::apply_rope_f32(dx, seq_len, num_heads, head_dim, theta, false);
        if (ok) { orvex::hip::sync(); ok = orvex::hip::copy_d2h(x, dx, sz); }
        orvex::hip::free_device(dx);
        if (ok) return ORVX_OK;
    }
    orvex::cpu::apply_rope_f32(x, seq_len, num_heads, head_dim, theta);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_apply_rope_backward_f32(float* dx, int seq_len, int num_heads, int head_dim, float theta) try {
    CallScope scope;
    if (head_dim % 2 || !(theta > 0) || !std::isfinite(theta)) return ORVX_ERR_INVALID;
    if (!dx || !fits({seq_len, num_heads, head_dim})) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(seq_len) * num_heads * head_dim;
    if (orvex::metal::is_available() && (n & 3) == 0) {
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, dx, bx.size_bytes);
        orvex::metal::apply_rope_backward_f32(bx, seq_len, num_heads, head_dim, theta);
        std::memcpy(dx, bx.host_ptr, bx.size_bytes);
        return ORVX_OK;
    }
    if (orvex::cuda::is_available()) {
        size_t sz = n * sizeof(float);
        void* dev_x = orvex::cuda::alloc_device(sz);
        bool ok = dev_x && orvex::cuda::copy_h2d(dev_x, dx, sz) &&
                  orvex::cuda::apply_rope_f32(dev_x, seq_len, num_heads, head_dim, theta, true);
        if (ok) { orvex::cuda::sync(); ok = orvex::cuda::copy_d2h(dx, dev_x, sz); }
        orvex::cuda::free_device(dev_x);
        if (ok) return ORVX_OK;
    }
    if (orvex::hip::is_available()) {
        size_t sz = n * sizeof(float);
        void* dev_x = orvex::hip::alloc_device(sz);
        bool ok = dev_x && orvex::hip::copy_h2d(dev_x, dx, sz) &&
                  orvex::hip::apply_rope_f32(dev_x, seq_len, num_heads, head_dim, theta, true);
        if (ok) { orvex::hip::sync(); ok = orvex::hip::copy_d2h(dx, dev_x, sz); }
        orvex::hip::free_device(dev_x);
        if (ok) return ORVX_OK;
    }
    orvex::cpu::apply_rope_backward_f32(dx, seq_len, num_heads, head_dim, theta);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_layer_norm_f32(const float* x, const float* gamma, const float* beta,
                         float* out, int rows, int cols, float eps) try {
    CallScope scope;
    if (!x || !gamma || !beta || !out || !fits({rows, cols}) || !(eps > 0) || !std::isfinite(eps)) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(rows) * cols;
    if (orvex::metal::is_available()) {
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bg = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        auto bb = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        std::memcpy(bg.host_ptr, gamma, bg.size_bytes);
        std::memcpy(bb.host_ptr, beta, bb.size_bytes);
        orvex::metal::layer_norm_f32(bx, bg, bb, bo, rows, cols, eps);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        return ORVX_OK;
    }
    if (orvex::cuda::is_available()) {
        size_t sx = n * sizeof(float), sc = static_cast<size_t>(cols) * sizeof(float);
        void* dx = orvex::cuda::alloc_device(sx);
        void* dg = orvex::cuda::alloc_device(sc);
        void* db = orvex::cuda::alloc_device(sc);
        void* do_ = orvex::cuda::alloc_device(sx);
        bool ok = dx && dg && db && do_ &&
                  orvex::cuda::copy_h2d(dx, x, sx) && orvex::cuda::copy_h2d(dg, gamma, sc) &&
                  orvex::cuda::copy_h2d(db, beta, sc) &&
                  orvex::cuda::layer_norm_f32(dx, dg, db, do_, rows, cols, eps);
        if (ok) { orvex::cuda::sync(); ok = orvex::cuda::copy_d2h(out, do_, sx); }
        orvex::cuda::free_device(dx); orvex::cuda::free_device(dg); orvex::cuda::free_device(db); orvex::cuda::free_device(do_);
        if (ok) return ORVX_OK;
    }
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
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_layer_norm_backward_f32(const float* x, const float* gamma, const float* dy,
                                  float* dx, float* dgamma, float* dbeta,
                                  int rows, int cols, float eps) try {
    CallScope scope;
    if (!x || !gamma || !dy || !fits({rows, cols}) || !(eps > 0) || !std::isfinite(eps)) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(rows) * cols;
    if (orvex::metal::is_available()) {
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bg = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float));
        auto bdy = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        std::memcpy(bg.host_ptr, gamma, bg.size_bytes);
        std::memcpy(bdy.host_ptr, dy, bdy.size_bytes);
        orvx_buffer_t bdx{}, bdg{}, bdb{};
        if (dx) { bdx = orvex::scratch_arena().allocate(n * sizeof(float)); std::memcpy(bdx.host_ptr, dx, bdx.size_bytes); }
        if (dgamma) { bdg = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float)); std::memcpy(bdg.host_ptr, dgamma, bdg.size_bytes); }
        if (dbeta) { bdb = orvex::scratch_arena().allocate(static_cast<size_t>(cols) * sizeof(float)); std::memcpy(bdb.host_ptr, dbeta, bdb.size_bytes); }
        orvex::metal::layer_norm_backward_f32(bx, bg, bdy, dx ? &bdx : nullptr, dgamma ? &bdg : nullptr, dbeta ? &bdb : nullptr, rows, cols, eps);
        if (dx) std::memcpy(dx, bdx.host_ptr, bdx.size_bytes);
        if (dgamma) std::memcpy(dgamma, bdg.host_ptr, bdg.size_bytes);
        if (dbeta) std::memcpy(dbeta, bdb.host_ptr, bdb.size_bytes);
        return ORVX_OK;
    }
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        const float* dyr = dy + static_cast<size_t>(r) * cols;
        double mean = 0.0;
        for (int c = 0; c < cols; ++c) mean += xr[c];
        mean /= cols;
        double var = 0.0;
        for (int c = 0; c < cols; ++c) { double d = xr[c] - mean; var += d * d; }
        float inv_std = 1.0f / std::sqrt(static_cast<float>(var / cols) + eps);
        double s1 = 0.0, s2 = 0.0;
        for (int c = 0; c < cols; ++c) {
            float xn = (xr[c] - static_cast<float>(mean)) * inv_std;
            if (dgamma) dgamma[c] += dyr[c] * xn;
            if (dbeta) dbeta[c] += dyr[c];
            double dyg = static_cast<double>(dyr[c]) * gamma[c];
            s1 += dyg;
            s2 += dyg * xn;
        }
        if (dx) {
            float* dxr = dx + static_cast<size_t>(r) * cols;
            for (int c = 0; c < cols; ++c) {
                float xn = (xr[c] - static_cast<float>(mean)) * inv_std;
                double dyg = static_cast<double>(dyr[c]) * gamma[c];
                dxr[c] += static_cast<float>((dyg - (s1 + xn * s2) / cols) * inv_std);
            }
        }
    }
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_gelu_f32(const float* x, float* out, size_t n) try {
    CallScope scope;
    if (!n || n > INT32_MAX) return ORVX_ERR_INVALID;
    if (!x || !out) return ORVX_ERR_INVALID;
    if (orvex::metal::is_available() && n > 0) {
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        orvex::metal::gelu_f32(bx, bo, n);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        return ORVX_OK;
    }
    if (orvex::cuda::is_available() && n > 0) {
        size_t sz = n * sizeof(float);
        void* dx = orvex::cuda::alloc_device(sz);
        void* do_ = orvex::cuda::alloc_device(sz);
        bool ok = dx && do_ && orvex::cuda::copy_h2d(dx, x, sz) &&
                  orvex::cuda::gelu_f32(dx, do_, static_cast<uint32_t>(n));
        if (ok) { orvex::cuda::sync(); ok = orvex::cuda::copy_d2h(out, do_, sz); }
        orvex::cuda::free_device(dx); orvex::cuda::free_device(do_);
        if (ok) return ORVX_OK;
    }
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
    }
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_gelu_backward_f32(const float* x, const float* dy, float* dx, size_t n) try {
    CallScope scope;
    if (!n || n > INT32_MAX) return ORVX_ERR_INVALID;
    if (!x || !dy || !dx) return ORVX_ERR_INVALID;
    if (orvex::metal::is_available() && n > 0) {
        auto bx = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdy = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bdx = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bx.host_ptr, x, bx.size_bytes);
        std::memcpy(bdy.host_ptr, dy, bdy.size_bytes);
        std::memcpy(bdx.host_ptr, dx, bdx.size_bytes);
        orvex::metal::gelu_backward_f32(bx, bdy, bdx, n);
        std::memcpy(dx, bdx.host_ptr, bdx.size_bytes);
        return ORVX_OK;
    }
    constexpr float c0 = 0.7978845608f, c1 = 0.044715f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        float inner = c0 * (v + c1 * v * v * v);
        float t = std::tanh(inner);
        float sech2 = 1.0f - t * t;
        float d_inner = c0 * (1.0f + 3.0f * c1 * v * v);
        dx[i] += dy[i] * (0.5f * (1.0f + t) + 0.5f * v * sech2 * d_inner);
    }
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_conv2d_f32(const float* input, const float* weight, const float* bias, float* out,
                     int N, int C_in, int H, int W, int C_out, int KH, int KW, int stride, int padding) try {
    CallScope scope;
    if (!input || !weight || !out) return ORVX_ERR_INVALID;
    if (stride < 1 || padding < 0 || !fits({N, C_in, H, W}) || !fits({C_out, C_in, KH, KW}) ||
        H + 2LL * padding > INT32_MAX || W + 2LL * padding > INT32_MAX ||
        H + 2LL * padding < KH || W + 2LL * padding < KW) return ORVX_ERR_INVALID;
    int OH = (H + 2 * padding - KH) / stride + 1;
    int OW = (W + 2 * padding - KW) / stride + 1;
    if (!fits({N, C_out, OH, OW})) return ORVX_ERR_INVALID;
    size_t out_n = static_cast<size_t>(N) * C_out * OH * OW;
    if (orvex::metal::is_available()) {
        auto bi = orvex::scratch_arena().allocate(static_cast<size_t>(N) * C_in * H * W * sizeof(float));
        auto bw = orvex::scratch_arena().allocate(static_cast<size_t>(C_out) * C_in * KH * KW * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(out_n * sizeof(float));
        std::memcpy(bi.host_ptr, input, bi.size_bytes);
        std::memcpy(bw.host_ptr, weight, bw.size_bytes);
        orvx_buffer_t bb{};
        const orvx_buffer_t* b_ptr = nullptr;
        if (bias) {
            bb = orvex::scratch_arena().allocate(static_cast<size_t>(C_out) * sizeof(float));
            std::memcpy(bb.host_ptr, bias, bb.size_bytes);
            b_ptr = &bb;
        }
        orvex::metal::conv2d_f32(bi, bw, b_ptr, bo, N, C_in, H, W, C_out, KH, KW, stride, padding);
        std::memcpy(out, bo.host_ptr, bo.size_bytes);
        return ORVX_OK;
    }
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
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_conv2d_backward_f32(const float* input, const float* weight, const float* dy,
                              float* dx, float* dw, float* db,
                              int N, int C_in, int H, int W, int C_out, int KH, int KW, int stride, int padding) try {
    CallScope scope;
    if (!input || !weight || !dy) return ORVX_ERR_INVALID;
    if (stride < 1 || padding < 0 || !fits({N, C_in, H, W}) || !fits({C_out, C_in, KH, KW}) ||
        H + 2LL * padding > INT32_MAX || W + 2LL * padding > INT32_MAX ||
        H + 2LL * padding < KH || W + 2LL * padding < KW) return ORVX_ERR_INVALID;
    int OH = (H + 2 * padding - KH) / stride + 1;
    int OW = (W + 2 * padding - KW) / stride + 1;
    if (!fits({N, C_out, OH, OW})) return ORVX_ERR_INVALID;
    size_t in_n = static_cast<size_t>(N) * C_in * H * W;
    size_t w_n = static_cast<size_t>(C_out) * C_in * KH * KW;
    size_t dy_n = static_cast<size_t>(N) * C_out * OH * OW;
    if (orvex::metal::is_available()) {
        auto bi = orvex::scratch_arena().allocate(in_n * sizeof(float));
        auto bw = orvex::scratch_arena().allocate(w_n * sizeof(float));
        auto bdy = orvex::scratch_arena().allocate(dy_n * sizeof(float));
        std::memcpy(bi.host_ptr, input, bi.size_bytes);
        std::memcpy(bw.host_ptr, weight, bw.size_bytes);
        std::memcpy(bdy.host_ptr, dy, bdy.size_bytes);
        orvx_buffer_t bdx{}, bdw{}, bdb{};
        if (dx) { bdx = orvex::scratch_arena().allocate(in_n * sizeof(float)); std::memcpy(bdx.host_ptr, dx, bdx.size_bytes); }
        if (dw) { bdw = orvex::scratch_arena().allocate(w_n * sizeof(float)); std::memcpy(bdw.host_ptr, dw, bdw.size_bytes); }
        if (db) { bdb = orvex::scratch_arena().allocate(static_cast<size_t>(C_out) * sizeof(float)); std::memcpy(bdb.host_ptr, db, bdb.size_bytes); }
        orvex::metal::conv2d_backward_f32(bi, bw, bdy, dx ? &bdx : nullptr, dw ? &bdw : nullptr, db ? &bdb : nullptr,
                                          N, C_in, H, W, C_out, KH, KW, stride, padding);
        if (dx) std::memcpy(dx, bdx.host_ptr, bdx.size_bytes);
        if (dw) std::memcpy(dw, bdw.host_ptr, bdw.size_bytes);
        if (db) std::memcpy(db, bdb.host_ptr, bdb.size_bytes);
        return ORVX_OK;
    }
    for (int n = 0; n < N; ++n) {
        for (int co = 0; co < C_out; ++co) {
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    float g = dy[((n * C_out + co) * OH + oh) * OW + ow];
                    if (db) db[co] += g;
                    for (int ci = 0; ci < C_in; ++ci) {
                        for (int kh = 0; kh < KH; ++kh) {
                            int ih = oh * stride - padding + kh;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < KW; ++kw) {
                                int iw = ow * stride - padding + kw;
                                if (iw < 0 || iw >= W) continue;
                                size_t i_idx = ((static_cast<size_t>(n) * C_in + ci) * H + ih) * W + iw;
                                size_t w_idx = ((static_cast<size_t>(co) * C_in + ci) * KH + kh) * KW + kw;
                                if (dw) dw[w_idx] += input[i_idx] * g;
                                if (dx) dx[i_idx] += weight[w_idx] * g;
                            }
                        }
                    }
                }
            }
        }
    }
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_cross_entropy_f32(const float* logits, const int32_t* targets,
                            float* loss_out, int rows, int vocab_size) try {
    CallScope scope;
    if (!logits || !targets || !loss_out || !valid_ids(targets, rows, vocab_size)) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(rows) * vocab_size;
    if (orvex::metal::is_available()) {
        auto bl = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bt = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(int32_t));
        auto brl = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        std::memcpy(bl.host_ptr, logits, bl.size_bytes);
        std::memcpy(bt.host_ptr, targets, bt.size_bytes);
        orvex::metal::cross_entropy_f32(bl, bt, brl, bl, rows, vocab_size, false);
        double s = 0.0;
        const float* rl = static_cast<const float*>(brl.host_ptr);
        for (int r = 0; r < rows; ++r) s += rl[r];
        *loss_out = static_cast<float>(s / rows);
        return ORVX_OK;
    }
    orvex::cpu::cross_entropy_f32(logits, targets, loss_out, nullptr, rows, vocab_size);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_cross_entropy_backward_f32(const float* logits, const int32_t* targets,
                                     float* loss_out, float* dlogits, int rows, int vocab_size) try {
    CallScope scope;
    if (!logits || !targets || !loss_out || !dlogits || !valid_ids(targets, rows, vocab_size)) return ORVX_ERR_INVALID;
    size_t n = static_cast<size_t>(rows) * vocab_size;
    if (orvex::metal::is_available()) {
        auto bl = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bt = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(int32_t));
        auto brl = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto bdl = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bl.host_ptr, logits, bl.size_bytes);
        std::memcpy(bt.host_ptr, targets, bt.size_bytes);
        std::memcpy(bdl.host_ptr, dlogits, bdl.size_bytes);
        orvex::metal::cross_entropy_f32(bl, bt, brl, bdl, rows, vocab_size, true);
        double s = 0.0;
        const float* rl = static_cast<const float*>(brl.host_ptr);
        for (int r = 0; r < rows; ++r) s += rl[r];
        *loss_out = static_cast<float>(s / rows);
        std::memcpy(dlogits, bdl.host_ptr, bdl.size_bytes);
        return ORVX_OK;
    }
    orvex::cpu::cross_entropy_f32(logits, targets, loss_out, dlogits, rows, vocab_size);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_grpo_loss_f32(const float* policy_logits, const float* old_logprobs,
                        const float* ref_logprobs, const int32_t* actions,
                        const float* advantages, float* dlogits,
                        float* out_loss, float* out_kl,
                        int rows, int vocab_size, float clip_eps, float kl_coef) try {
    CallScope scope;
    if (!policy_logits || !old_logprobs || !ref_logprobs || !actions || !advantages || !valid_ids(actions, rows, vocab_size) ||
        !(clip_eps >= 0 && clip_eps <= 1) || !(kl_coef >= 0) || !std::isfinite(kl_coef)) {
        return ORVX_ERR_INVALID;
    }
    size_t n = static_cast<size_t>(rows) * vocab_size;
    if (orvex::metal::is_available()) {
        auto bl = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bo = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto br = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto ba = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(int32_t));
        auto badv = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto brl = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto brk = orvex::scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        std::memcpy(bl.host_ptr, policy_logits, bl.size_bytes);
        std::memcpy(bo.host_ptr, old_logprobs, bo.size_bytes);
        std::memcpy(br.host_ptr, ref_logprobs, br.size_bytes);
        std::memcpy(ba.host_ptr, actions, ba.size_bytes);
        std::memcpy(badv.host_ptr, advantages, badv.size_bytes);
        orvx_buffer_t bdl{};
        if (dlogits) {
            bdl = orvex::scratch_arena().allocate(n * sizeof(float));
            std::memcpy(bdl.host_ptr, dlogits, bdl.size_bytes);
        }
        orvex::metal::grpo_loss_f32(bl, bo, br, ba, badv, brl, brk, dlogits ? &bdl : nullptr,
                                    rows, vocab_size, clip_eps, kl_coef);
        double sl = 0.0, sk = 0.0;
        const float* rl = static_cast<const float*>(brl.host_ptr);
        const float* rk = static_cast<const float*>(brk.host_ptr);
        for (int r = 0; r < rows; ++r) { sl += rl[r]; sk += rk[r]; }
        if (out_loss) *out_loss = static_cast<float>(sl / rows);
        if (out_kl) *out_kl = static_cast<float>(sk / rows);
        if (dlogits) std::memcpy(dlogits, bdl.host_ptr, bdl.size_bytes);
        return ORVX_OK;
    }
    orvex::cpu::grpo_loss_f32(policy_logits, old_logprobs, ref_logprobs, actions, advantages,
                              dlogits, out_loss, out_kl, rows, vocab_size, clip_eps, kl_coef);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_fused_adamw_f32(float* param, const float* grad, float* m, float* v,
                          size_t n, float lr, float beta1, float beta2,
                          float eps, float weight_decay, int step) try {
    CallScope scope;
    if (!n || n > INT32_MAX) return ORVX_ERR_INVALID;
    if (!(lr >= 0) || !(beta1 >= 0 && beta1 < 1) || !(beta2 >= 0 && beta2 < 1) ||
        !(eps > 0) || !(weight_decay >= 0) || !std::isfinite(lr + eps + weight_decay)) return ORVX_ERR_INVALID;
    if (!param || !grad || !m || !v || step <= 0) return ORVX_ERR_INVALID;
    if (orvex::metal::is_available() && (n & 3) == 0 && n > 0) {
        auto bp = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bg = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bm = orvex::scratch_arena().allocate(n * sizeof(float));
        auto bv = orvex::scratch_arena().allocate(n * sizeof(float));
        std::memcpy(bp.host_ptr, param, bp.size_bytes);
        std::memcpy(bg.host_ptr, grad, bg.size_bytes);
        std::memcpy(bm.host_ptr, m, bm.size_bytes);
        std::memcpy(bv.host_ptr, v, bv.size_bytes);
        orvex::metal::fused_adamw_f32(bp, bg, bm, bv, n, lr, beta1, beta2, eps, weight_decay, step);
        std::memcpy(param, bp.host_ptr, bp.size_bytes);
        std::memcpy(m, bm.host_ptr, bm.size_bytes);
        std::memcpy(v, bv.host_ptr, bv.size_bytes);
        return ORVX_OK;
    }
    orvex::cpu::fused_adamw_f32(param, grad, m, v, n, lr, beta1, beta2, eps, weight_decay, step);
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

int orvex_emit_kernel(int target_backend, char* out_src, size_t max_len) try {
    CallScope scope;
    if (!out_src || max_len == 0 || target_backend < ORVX_BACKEND_METAL || target_backend > ORVX_BACKEND_WGSL) return ORVX_ERR_INVALID;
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
    if (k.source_code.empty() || k.source_code.size() >= max_len) return ORVX_ERR_INVALID;
    std::strncpy(out_src, k.source_code.c_str(), max_len - 1);
    out_src[max_len - 1] = '\0';
    return ORVX_OK;
} catch (const std::bad_alloc&) {
    return ORVX_ERR_OOM;
} catch (...) {
    return ORVX_ERR_EXEC;
}

}
