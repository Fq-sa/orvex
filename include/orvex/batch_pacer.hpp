#pragma once
#include <chrono>
#include <thread>

namespace orvex {
// Optional admission control for sustained GPU workloads. Call once before
// submitting a batch. Missed intervals are dropped rather than replayed.
class BatchPacer {
    using Clock = std::chrono::steady_clock;
    Clock::duration interval_;
    Clock::time_point next_{};
public:
    explicit BatchPacer(Clock::duration interval) : interval_(interval) {}
    void wait() {
        if (interval_ <= Clock::duration::zero()) return;
        if (next_ > Clock::now()) std::this_thread::sleep_until(next_);
        next_ = Clock::now() + interval_;
    }
};
}
