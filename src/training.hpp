#pragma once

#include "orvex/tensor.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <tuple>
#include <stdexcept>

namespace orvex::training {

inline int integer(const std::string& text) {
    int result;
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("Expected integer, got " + text);
    return result;
}

inline float number(const std::string& text) {
    size_t consumed = 0;
    float result = std::stof(text, &consumed);
    if (!std::isfinite(result) || consumed != text.size())
        throw std::invalid_argument("Expected finite number, got " + text);
    return result;
}

struct ScratchScope {
    UnifiedArena::Checkpoint cp = scratch_arena().save();
    ~ScratchScope() { scratch_arena().restore(cp); }
};

// For P prompt tokens, row P-1 predicts the first answer token.
inline Tensor response_rows(const Tensor& logits, size_t prefix) {
    if (prefix <= 1) return logits;
    const size_t rows = logits.shape()[0], width = logits.shape()[1];
    if (prefix > rows) throw std::invalid_argument("No response tokens");
    const size_t offset = (prefix - 1) * width;
    auto result = std::make_shared<TensorImpl>();
    result->data = logits.buffer();
    result->data.host_ptr = static_cast<float*>(result->data.host_ptr) + offset;
    result->numel = logits.numel() - offset;
    result->data.size_bytes = result->numel * sizeof(float);
    result->shape = {static_cast<int64_t>(rows - prefix + 1), static_cast<int64_t>(width)};
    result->requires_grad = is_grad_enabled() && logits.requires_grad();
    if (result->requires_grad) {
        auto input = logits.impl();
        result->parents = {input};
        result->backward_fn = [input, offset, out = result.get()] {
            input->ensure_grad();
            cpu::add_inplace_f32(input->grad_ptr() + offset, out->grad_ptr(), out->numel);
        };
    }
    return Tensor(std::move(result));
}

using Tokens = std::vector<int32_t>;
using Forward = std::function<Tensor(const Tokens&)>;

// Only trainable tensors can change. Keep a snapshot of those buffers, and
// evaluate the frozen policy on each sampled history without caching full logits.
class Reference {
    std::vector<Tensor> params;
    std::vector<orvx_buffer_t> saved;
    void exchange() {
        for (size_t i = 0; i < params.size(); ++i) std::swap(params[i].impl()->data, saved[i]);
    }
public:
    explicit Reference(const std::vector<Tensor>& trainable) : params(trainable) {
        for (const auto& p : params) {
            auto buffer = persistent_arena().allocate(p.numel() * sizeof(float));
            std::memcpy(buffer.host_ptr, p.data(), buffer.size_bytes);
            saved.push_back(buffer);
        }
    }
    bool matches_current() const {
        for (size_t i = 0; i < params.size(); ++i) {
            if (std::memcmp(params[i].data(), saved[i].host_ptr, saved[i].size_bytes) != 0) return false;
        }
        return true;
    }
    Tensor evaluate(const Forward& forward, const Tokens& input) {
        exchange();
        try {
            auto logits = forward(input);
            exchange();
            return logits;
        } catch (...) { exchange(); throw; }
    }
};

struct Rollout {
    Tokens input, actions;
    std::vector<float> old_lp, ref_lp;
    float reward = 0, advantage = 0;
};

inline float log_prob(const float* row, int vocab, int action, std::mt19937* rng, int32_t* sampled) {
    float mx = *std::max_element(row, row + vocab);
    double sum = 0;
    std::vector<double> probs(rng ? vocab : 0);
    for (int v = 0; v < vocab; ++v) {
        double p = std::exp(static_cast<double>(row[v]) - mx);
        if (rng) probs[v] = p;
        sum += p;
    }
    if (!(sum > 0) || !std::isfinite(sum)) throw std::runtime_error("Non-finite policy distribution");
    if (rng) {
        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        *sampled = action = dist(*rng);
    }
    return static_cast<float>((static_cast<double>(row[action]) - mx) - std::log(sum));
}

struct Group {
    std::vector<Rollout> samples;
    size_t prefix;
    float reward = 0;
    Group(const Forward& forward, Reference& reference, const Tokens& example, size_t prompt_len,
          int limit, int count, std::mt19937& rng, int eos = -1, int end_turn = -1)
        : prefix(prompt_len) {
        if (prefix == 0 || prefix >= example.size() || count < 2 || limit < 1)
            throw std::invalid_argument("GRPO needs a prompt, targets and at least two samples");
        NoGradGuard ng;
        samples.resize(count);
        size_t length = std::min(example.size() - prefix, static_cast<size_t>(limit));
        for (auto& sample : samples) {
            sample.input.assign(example.begin(), example.begin() + prefix);
            for (size_t t = 0; t < length; ++t) {
                ScratchScope step;
                auto logits = forward(sample.input);
                int vocab = static_cast<int>(logits.shape()[1]);
                const float* last = logits.data() + logits.numel() - vocab;
                int32_t action;
                sample.old_lp.push_back(log_prob(last, vocab, 0, &rng, &action));
                sample.actions.push_back(action);
                if (action == example[prefix + t]) sample.reward += 1.0f / length;
                if (action == eos || action == end_turn || t + 1 == length) break;
                sample.input.push_back(action);
            }
            reward += sample.reward / count;
            ScratchScope step;
            auto logits = response_rows(reference.evaluate(forward, sample.input), prefix);
            int vocab = static_cast<int>(logits.shape()[1]);
            for (size_t t = 0; t < sample.actions.size(); ++t)
                sample.ref_lp.push_back(log_prob(logits.data() + t * vocab, vocab, sample.actions[t], nullptr, nullptr));
        }
        if (!varied_rewards()) {
            reward = samples.front().reward;
            return;
        }
        float variance = 0;
        for (const auto& s : samples) variance += (s.reward - reward) * (s.reward - reward) / count;
        for (auto& s : samples) s.advantage = (s.reward - reward) / (std::sqrt(variance) + 1e-6f);
    }

    bool varied_rewards() const {
        return std::any_of(samples.begin(), samples.end(), [&](const auto& sample) {
            return sample.reward != samples.front().reward;
        });
    }

    bool needs_update(const Reference& reference, float kl_coef) const {
        // With no relative advantage, only KL can contribute. Skip both momentum
        // and weight decay when the current policy is still the frozen reference.
        return varied_rewards() || (kl_coef > 0 && !reference.matches_current());
    }

    std::pair<float, float> backward(const Forward& forward, std::vector<Tensor>& params,
                                     float clip, float kl_coef) const {
        float loss = 0, kl = 0;
        const float weight = 1.0f / samples.size();
        for (auto& p : params) p.zero_grad();
        for (const auto& s : samples) {
            ScratchScope step;
            auto logits = response_rows(forward(s.input), prefix);
            float l, k;
            grpo_loss(logits, s.old_lp, s.ref_lp, s.actions, std::vector<float>(s.actions.size(), s.advantage),
                      clip, kl_coef, &l, &k).backward();
            loss += l * weight;
            kl += k * weight;
        }
        if (!std::isfinite(loss) || !std::isfinite(kl)) throw std::runtime_error("Non-finite GRPO loss");
        for (auto& p : params) {
            if (!p.impl()->grad.host_ptr) continue;
            float* grad = p.grad();
            for (size_t i = 0; i < p.numel(); ++i) grad[i] *= weight;
        }
        return {loss, kl};
    }
};

} // namespace orvex::training
