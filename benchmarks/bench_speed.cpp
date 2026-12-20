#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/tensor.hpp"

#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>
#include <vector>

using namespace orvex;
using Clock = std::chrono::high_resolution_clock;

static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
}

int main() {
    metal::initialize();
    RooflineRouter::set_policy(ORVX_BACKEND_METAL);

    {
        NoGradGuard ng;
        constexpr int M = 2048, N = 2048, K = 2048;
        double flops = 2.0 * M * N * K;

        Tensor A32 = Tensor::randn({M, K}, 1, 0.05f, false, true);
        Tensor B32 = Tensor::randn({K, N}, 2, 0.05f, false, true);
        Tensor C32 = Tensor::empty({M, N}, false, true);

        auto A16 = persistent_arena().allocate(static_cast<size_t>(M) * K * 2);
        auto B16 = persistent_arena().allocate(static_cast<size_t>(K) * N * 2);
        auto C16 = persistent_arena().allocate(static_cast<size_t>(M) * N * 2);
        std::memset(A16.host_ptr, 0x3C, static_cast<size_t>(M) * K * 2);
        std::memset(B16.host_ptr, 0x3C, static_cast<size_t>(K) * N * 2);

        for (int i = 0; i < 3; ++i) metal::matmul_f32(A32.buffer(), B32.buffer(), C32.buffer(), M, N, K);
        auto t0 = Clock::now();
        for (int i = 0; i < 15; ++i) metal::matmul_f32(A32.buffer(), B32.buffer(), C32.buffer(), M, N, K);
        auto t1 = Clock::now();
        double ms32 = std::chrono::duration<double, std::milli>(t1 - t0).count() / 15.0;

        for (int i = 0; i < 3; ++i) metal::matmul_f16_native(A16, B16, C16, M, N, K);
        auto t2 = Clock::now();
        for (int i = 0; i < 20; ++i) metal::matmul_f16_native(A16, B16, C16, M, N, K);
        auto t3 = Clock::now();
        double ms16 = std::chrono::duration<double, std::milli>(t3 - t2).count() / 20.0;

        std::cout << "GEMM [2048x2048] Orvex FP32:        " << std::fixed << std::setprecision(2) << ms32
                  << " ms (" << std::setprecision(1) << (flops / (ms32 * 1e6)) << " GFLOP/s)\n";
        std::cout << "GEMM [2048x2048] Orvex FP16-Native: " << std::fixed << std::setprecision(2) << ms16
                  << " ms (" << std::setprecision(1) << (flops / (ms16 * 1e6)) << " GFLOP/s, "
                  << std::setprecision(2) << (ms32 / ms16) << "x faster)\n";
    }

    {
        constexpr int kLayers = 24, kD = 1024, kFF = 4096, kSeq = 1024;
        struct Layer16 {
            orvx_buffer_t w_gate_up, w_down;
        };
        std::vector<Layer16> layers16(kLayers);
        for (int i = 0; i < kLayers; ++i) {
            layers16[i].w_gate_up = persistent_arena().allocate(static_cast<size_t>(kD) * (kFF * 2) * 2);
            layers16[i].w_down = persistent_arena().allocate(static_cast<size_t>(kFF) * kD * 2);
            std::memset(layers16[i].w_gate_up.host_ptr, 0x20, static_cast<size_t>(kD) * (kFF * 2) * 2);
            std::memset(layers16[i].w_down.host_ptr, 0x20, static_cast<size_t>(kFF) * kD * 2);
        }
        auto X16 = persistent_arena().allocate(static_cast<size_t>(kSeq) * kD * 2);
        std::memset(X16.host_ptr, 0x38, static_cast<size_t>(kSeq) * kD * 2);

        auto run_f16_fwd_bwd = [&]() {
            auto cp = scratch_arena().save();
            metal::begin_graph();
            orvx_buffer_t h = X16;
            orvx_buffer_t gu = scratch_arena().allocate(static_cast<size_t>(kSeq) * (kFF * 2) * 2);
            orvx_buffer_t act = scratch_arena().allocate(static_cast<size_t>(kSeq) * kFF * 2);
            orvx_buffer_t down = scratch_arena().allocate(static_cast<size_t>(kSeq) * kD * 2);
            orvx_buffer_t next_h = scratch_arena().allocate(static_cast<size_t>(kSeq) * kD * 2);
            for (int i = 0; i < kLayers; ++i) {
                metal::matmul_f16_native(h, layers16[i].w_gate_up, gu, kSeq, kFF * 2, kD);
                metal::fused_split_swiglu_f16(gu, act, kSeq, kFF);
                metal::matmul_f16_native(act, layers16[i].w_down, down, kSeq, kD, kFF);
                metal::add_f16(h, down, next_h, static_cast<size_t>(kSeq) * kD);
                h = next_h;
            }
            for (int i = kLayers - 1; i >= 0; --i) {
                metal::matmul_f16_native(h, layers16[i].w_down, act, kSeq, kFF, kD, false, true);
                metal::matmul_f16_native(gu, layers16[i].w_gate_up, down, kSeq, kD, kFF * 2, false, true);
            }
            metal::end_graph_and_sync();
            scratch_arena().restore(cp);
        };

        run_f16_fwd_bwd();
        auto t0 = Clock::now();
        constexpr int kSteps = 10;
        for (int s = 0; s < kSteps; ++s) run_f16_fwd_bwd();
        auto t1 = Clock::now();
        double ms16 = std::chrono::duration<double, std::milli>(t1 - t0).count() / kSteps;
        std::cout << "24-Layer 503M-Scale Fused-GateUp (1024 tok) Orvex FP16-Native: "
                  << std::setprecision(2) << ms16 << " ms/step ("
                  << std::setprecision(1) << (kSeq * 1000.0 / ms16) << " tok/s) | Peak RAM: "
                  << std::setprecision(2) << (peak_rss_mb() / 1024.0) << " GB\n";
    }
    return 0;
}
