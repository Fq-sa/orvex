// Single-threaded benchmark adapter. Keep all buffers resident between
// submissions so neither framework pays for host copies in the measured loop.
#include "orvex/tensor.hpp"
#include <cstring>
#include <array>
#include <cmath>
#include <stdexcept>
namespace orvex::metal {
extern thread_local double audit_ms;
extern thread_local uint64_t audit_serial;
} // namespace orvex::metal
using namespace orvex;
namespace {
std::array<orvx_buffer_t, 10> buffers;
int op, n, d;
enum Case { MM, GELU, SWIGLU, RMS, ATTENTION, ATTENTION_GRAD, LINEAR_CE, LAYER };
} // namespace
extern "C" int prepare(int kind, int size, int width) try {
    if (!metal::initialize() || size <= 0 || width <= 0 || kind < MM || kind > LAYER)
        return 0;
    op = kind;
    n = size;
    d = width;
    auto &pool = scratch_arena();
    pool.reset();
    size_t count = size_t(n) * d;
    for (size_t i = 0; i < buffers.size(); i++) {
        auto &buf = buffers[i];
        size_t elems = 0;
        if (i == 0 || i == 4) elems = count;
        if (op == LINEAR_CE) {
            if (i == 1 || i == 7) elems = size_t(d) * d;
            if (i == 2 || i == 6) elems = n;
            if (i == 5) elems = count;
        } else if (op == RMS || op == LAYER) {
            if (i == 1 || (op == LAYER && i == 2)) elems = d;
        } else if ((op == ATTENTION && i < 3) || (op == ATTENTION_GRAD && i <= 7) ||
                   ((op == MM || op == SWIGLU) && i == 1)) {
            elems = count;
        }
        if (!elems) {
            buf = {};
            continue;
        }
        buf = pool.allocate(elems * sizeof(float));
        if (!buf.device_handle)
            return 0;
        std::memset(buf.host_ptr, 0, buf.size_bytes);
    }
    return 1;
} catch (...) {
    return 0;
}
extern "C" void *address(unsigned i) { return i < buffers.size() ? buffers[i].host_ptr : nullptr; }
extern "C" int run_metal() try {
    auto &b = buffers;
    size_t count = size_t(n) * d;
    uint64_t seq = metal::audit_serial;
    metal::begin_graph();
    switch (op) {
    case MM:
        metal::matmul_f32(b[0], b[1], b[4], n, n, n);
        break;
    case GELU:
        metal::gelu_f32(b[0], b[4], count);
        break;
    case SWIGLU:
        metal::fused_swiglu_f32(b[0], b[1], b[4], count);
        break;
    case RMS:
        metal::rms_norm_f32(b[0], b[1], b[4], n, d, 1e-6f);
        break;
    case LAYER:
        metal::layer_norm_f32(b[0], b[1], b[2], b[4], n, d, 1e-5f);
        break;
    case ATTENTION:
    case ATTENTION_GRAD:
        metal::causal_attention_f32(b[0], b[1], b[2], b[4], n, 4, d / 4);
        if (op == ATTENTION_GRAD) {
            for (int i = 5; i <= 7; i++)
                metal::zero_f32(b[i], count);
            metal::causal_attention_backward_f32(b[0], b[1], b[2], b[3], b[5], b[6], b[7], n, 4, d / 4);
        }
        break;
    case LINEAR_CE:
        metal::matmul_f32(b[0], b[1], b[4], n, d, d);
        metal::zero_f32(b[5], count);
        metal::cross_entropy_f32(b[4], b[2], b[6], b[5], n, d, true);
        metal::matmul_f32(b[0], b[5], b[7], d, d, n, true, false);
        break;
    }
    metal::end_graph_and_sync();
    return metal::audit_serial == seq + 1 && metal::audit_ms > 0;
} catch (...) {
    return 0;
}

// Resident input, output and workspace buffers, excluding unused arena capacity.
extern "C" size_t comparison_buffer_bytes() {
    size_t bytes = 0;
    for (const auto& b : buffers) bytes += b.size_bytes;
    return bytes;
}
