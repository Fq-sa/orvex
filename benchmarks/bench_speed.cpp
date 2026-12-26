#include "orvex/tensor.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <random>
#include <sys/resource.h>

using namespace orvex;
using Clock = std::chrono::steady_clock;

static double peak_rss_mib() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
    return ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return ru.ru_maxrss / 1024.0;
#endif
}

template<class Run>
static double median_ms(Run run, int repetitions) {
    run();
    std::vector<double> times;
    for (int i = 0; i < repetitions; ++i) {
        auto t = Clock::now();
        run();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t).count());
    }
    std::sort(times.begin(), times.end());
    return times[repetitions / 2];
}

static void report(const char* label, double ms, double operations) {
    std::cout << label << " median_ms=" << ms << " GFLOP/s=" << operations / (ms * 1e6) << "\n";
}

int main() try {
    NoGradGuard ng;
    const bool gpu = metal::initialize();
    const int n = gpu ? 2048 : 512;
    const double flops = 2.0 * n * n * n;
    std::cout << std::fixed << std::setprecision(3)
              << "device=" << (gpu ? metal::device_info() : cpu::device_info()).name
              << " GEMM=" << n << "x" << n << " warmup=1 samples=11\n";
    auto a = Tensor::randn({n, n}, 1, 0.05f);
    auto b = Tensor::randn({n, n}, 2, 0.05f);
    auto c = Tensor::empty({n, n});
    auto gemm = [&] {
        if (gpu) metal::matmul_f32(a.buffer(), b.buffer(), c.buffer(), n, n, n);
        else cpu::matmul_f32(a.data(), b.data(), c.data(), n, n, n);
    };
    double ms = median_ms(gemm, 11);
    for (int row : {0, 1, n / 2, n - 1}) {
        double ref = 0;
        for (int k = 0; k < n; ++k)
            ref += static_cast<double>(a.data()[row*n+k]) * b.data()[k*n+row];
        if (!(std::abs(c.data()[row*n+row] - ref) < 1e-4)) throw std::runtime_error("FP32 GEMM check failed");
    }
    report("FP32", ms, flops);
#ifdef __APPLE__
    if (gpu) {
        auto half_buffer = [](size_t count) { return persistent_arena().allocate(count * sizeof(__fp16)); };
        auto half_data = [](orvx_buffer_t buf) { return static_cast<__fp16*>(buf.host_ptr); };
        auto ah = half_buffer(a.numel()), bh = half_buffer(b.numel()), ch = half_buffer(c.numel());
        std::copy_n(a.data(), a.numel(), half_data(ah));
        std::copy_n(b.data(), b.numel(), half_data(bh));
        auto gemm_half = [&] { metal::matmul_f16_native(ah, bh, ch, n, n, n); };
        double ms16 = median_ms(gemm_half, 11);
        for (size_t i = 0; i < c.numel(); ++i)
            if (!(std::abs(c.data()[i] - half_data(ch)[i]) < 0.003f)) throw std::runtime_error("FP16 GEMM check failed");
        report("FP16", ms16, flops);

        constexpr int layers = 24, d = 1024, ff = 4096, rows = 1024;
        struct Layer { orvx_buffer_t gate_up, down; };
        std::vector<Layer> weights;
        // Deterministic bounded inputs. Exclude initialization and allocation from timing.
        auto init = [&](size_t count, int salt, float scale) {
            auto buf = half_buffer(count);
            std::mt19937 rng(salt);
            std::uniform_real_distribution<float> distribution(-scale, scale);
            for (size_t i = 0; i < count; ++i) half_data(buf)[i] = distribution(rng);
            return buf;
        };
        for (int i = 0; i < layers; ++i)
            weights.push_back({init(d * 2 * ff, i, 0.015f), init(ff * d, i + layers, 0.015f)});
        auto x = init(rows * d, 71, 0.25f);
        auto gu = half_buffer(rows * 2 * ff), act = half_buffer(rows * ff);
        auto down = half_buffer(rows * d);
        orvx_buffer_t residual[2] = {half_buffer(rows * d), half_buffer(rows * d)};
        auto forward = [&] {
            metal::begin_graph();
            auto h = x;
            for (int i = 0; i < layers; ++i) {
                metal::matmul_f16_native(h, weights[i].gate_up, gu, rows, ff * 2, d);
                metal::fused_split_swiglu_f16(gu, act, rows, ff);
                metal::matmul_f16_native(act, weights[i].down, down, rows, d, ff);
                metal::add_f16(h, down, residual[i % 2], rows * d);
                h = residual[i % 2];
            }
            metal::end_graph_and_sync();
        };
        double forward_ms = median_ms(forward, 7);
        auto* out = half_data(residual[(layers - 1) % 2]);
        double change = 0;
        for (int i = 0; i < rows * d; ++i) change += std::abs(static_cast<float>(out[i]) - half_data(x)[i]);
        if (!std::isfinite(change) || change == 0) throw std::runtime_error("Invalid MLP output");
        std::cout << "FP16 residual SwiGLU MLP forward only (24 layers, 1024 rows, 302M weights)"
                  << " warmup=1 samples=7 median_ms=" << forward_ms << "\n";
    }
#endif
    if (!gpu) std::cout << "SKIP Metal FP16 workloads (no Metal device)\n";
    std::cout << "process_peak_rss_MiB=" << peak_rss_mib() << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
