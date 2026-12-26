#pragma once

#include "arena.hpp"
#include "backends.hpp"
#include "abi.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace orvex {

struct TensorImpl {
    orvx_buffer_t data{};
    orvx_buffer_t grad{};
    std::vector<int64_t> shape;
    size_t numel = 0;
    bool requires_grad = false;
    bool is_persistent = false;

    std::vector<std::shared_ptr<TensorImpl>> parents;
    // Owned by this node. A callback may borrow its output during backward(),
    // but must never capture a shared_ptr to itself.
    std::function<void()> backward_fn;

    float* ptr() { return static_cast<float*>(data.host_ptr); }
    const float* ptr() const { return static_cast<const float*>(data.host_ptr); }
    float* grad_ptr() { return static_cast<float*>(grad.host_ptr); }
    const float* grad_ptr() const { return static_cast<const float*>(grad.host_ptr); }

    void ensure_grad();
    void zero_grad();
};

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::shared_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}

    static Tensor zeros(const std::vector<int64_t>& shape,
                        bool requires_grad = false, bool persistent = false);
    static Tensor ones(const std::vector<int64_t>& shape,
                       bool requires_grad = false, bool persistent = false);
    static Tensor randn(const std::vector<int64_t>& shape, uint64_t seed = 42,
                        float stddev = 0.02f, bool requires_grad = false,
                        bool persistent = false);
    static Tensor empty(const std::vector<int64_t>& shape,
                        bool requires_grad = false, bool persistent = false);

    float* data() { return impl_->ptr(); }
    const float* data() const { return impl_->ptr(); }
    float* grad() { impl_->ensure_grad(); return impl_->grad_ptr(); }

    const orvx_buffer_t& buffer() const { return impl_->data; }
    const orvx_buffer_t& grad_buffer() const { impl_->ensure_grad(); return impl_->grad; }

    const std::vector<int64_t>& shape() const { return impl_->shape; }
    size_t numel() const { return impl_->numel; }
    bool requires_grad() const { return impl_->requires_grad; }

    void zero_grad() { impl_->zero_grad(); }
    void backward();

    std::shared_ptr<TensorImpl> impl() const { return impl_; }

private:
    std::shared_ptr<TensorImpl> impl_;
};

class NoGradGuard {
public:
    NoGradGuard();
    ~NoGradGuard();
private:
    bool prev_;
};

bool is_grad_enabled();

Tensor matmul(const Tensor& A, const Tensor& B);
Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-6f);
Tensor fused_swiglu(const Tensor& gate, const Tensor& up);
Tensor fused_split_swiglu(const Tensor& gate_up);
Tensor apply_rope(const Tensor& x, int num_heads, float theta = 10000.0f);
Tensor causal_attention(const Tensor& Q, const Tensor& K, const Tensor& V, int num_heads);
Tensor cross_entropy(const Tensor& logits, const std::vector<int32_t>& targets, float* scalar_loss_out = nullptr);
Tensor grpo_loss(const Tensor& policy_logits, const std::vector<float>& old_logprobs,
                 const std::vector<float>& ref_logprobs, const std::vector<int32_t>& actions,
                 const std::vector<float>& advantages, float clip_eps = 0.2f, float kl_coef = 0.04f,
                 float* out_loss = nullptr, float* out_kl = nullptr);
Tensor add(const Tensor& a, const Tensor& b);

class FusedAdamW {
public:
    FusedAdamW(std::vector<Tensor> params, float lr = 1e-3f,
               float beta1 = 0.9f, float beta2 = 0.999f,
               float eps = 1e-8f, float weight_decay = 0.01f);

    void step();
    void zero_grad();
    void set_lr(float lr) { lr_ = lr; }

private:
    std::vector<Tensor> params_;
    std::vector<orvx_buffer_t> m_;
    std::vector<orvx_buffer_t> v_;
    float lr_, beta1_, beta2_, eps_, weight_decay_;
    int step_ = 0;
};

class OrvexSCNO {
public:
    OrvexSCNO(std::vector<Tensor> params, float lr = 0.02f,
              float beta_fast = 0.9f, float beta_slow = 0.99f,
              float alpha_slow = 1.5f, float weight_decay = 0.01f,
              int ns_iters = 5);

    void step();
    void zero_grad();
    void set_lr(float lr) { lr_ = lr; }

private:
    std::vector<Tensor> params_;
    std::vector<orvx_buffer_t> m_fast_;
    std::vector<orvx_buffer_t> m_slow_;
    std::vector<orvx_buffer_t> v_1d_;
    float lr_, beta_fast_, beta_slow_, alpha_slow_, weight_decay_;
    int ns_iters_;
    int step_ = 0;
};

class ByteTokenizer {
public:
    static constexpr int kVocabSize = 256;
    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
};

}
