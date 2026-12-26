#include "orvex/tensor.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace orvex {

namespace {
orvx_backend_t g_router_policy = ORVX_BACKEND_AUTO;
thread_local bool g_grad_enabled = true;
}

void RooflineRouter::set_policy(orvx_backend_t policy) { g_router_policy = policy; }
orvx_backend_t RooflineRouter::get_policy() { return g_router_policy; }

orvx_backend_t RooflineRouter::choose_backend(double flops, double bytes, bool is_gemm) {
    (void)flops;
    (void)bytes;
    (void)is_gemm;
    if (g_router_policy == ORVX_BACKEND_CPU) return ORVX_BACKEND_CPU;
    if (g_router_policy == ORVX_BACKEND_METAL) return metal::is_available() ? ORVX_BACKEND_METAL : ORVX_BACKEND_CPU;
    if (g_router_policy == ORVX_BACKEND_CUDA) return cuda::is_available() ? ORVX_BACKEND_CUDA : ORVX_BACKEND_CPU;
    if (g_router_policy == ORVX_BACKEND_HIP) return hip::is_available() ? ORVX_BACKEND_HIP : ORVX_BACKEND_CPU;
    if (metal::is_available()) return ORVX_BACKEND_METAL;
    if (cuda::is_available()) return ORVX_BACKEND_CUDA;
    if (hip::is_available()) return ORVX_BACKEND_HIP;
    return ORVX_BACKEND_CPU;
}

NoGradGuard::NoGradGuard() : prev_(g_grad_enabled) { g_grad_enabled = false; }
NoGradGuard::~NoGradGuard() { g_grad_enabled = prev_; }
bool is_grad_enabled() { return g_grad_enabled; }

void TensorImpl::ensure_grad() {
    if (!grad.host_ptr) {
        auto& arena = is_persistent ? persistent_arena() : scratch_arena();
        grad = arena.allocate(numel * sizeof(float));
        if (metal::in_graph() && (numel & 3) == 0) {
            metal::zero_f32(grad, numel);
        } else {
            std::memset(grad.host_ptr, 0, numel * sizeof(float));
        }
    }
}

void TensorImpl::zero_grad() {
    if (grad.host_ptr) {
        if (metal::in_graph() && (numel & 3) == 0) {
            metal::zero_f32(grad, numel);
        } else {
            std::memset(grad.host_ptr, 0, numel * sizeof(float));
        }
    }
}

static size_t compute_numel(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0 || d > std::numeric_limits<int>::max())
            throw std::invalid_argument("Tensor dimensions must be positive 32-bit integers");
        if (n > SIZE_MAX / sizeof(float) / static_cast<size_t>(d))
            throw std::overflow_error("Tensor size overflow");
        n *= static_cast<size_t>(d);
    }
    return n;
}

Tensor Tensor::empty(const std::vector<int64_t>& shape, bool requires_grad, bool persistent) {
    auto impl = std::make_shared<TensorImpl>();
    impl->shape = shape;
    impl->numel = compute_numel(shape);
    impl->requires_grad = requires_grad;
    impl->is_persistent = persistent;
    auto& arena = persistent ? persistent_arena() : scratch_arena();
    impl->data = arena.allocate(impl->numel * sizeof(float));
    return Tensor(std::move(impl));
}

Tensor Tensor::zeros(const std::vector<int64_t>& shape, bool requires_grad, bool persistent) {
    Tensor t = empty(shape, requires_grad, persistent);
    std::memset(t.data(), 0, t.numel() * sizeof(float));
    return t;
}

Tensor Tensor::ones(const std::vector<int64_t>& shape, bool requires_grad, bool persistent) {
    Tensor t = empty(shape, requires_grad, persistent);
    float* p = t.data();
    for (size_t i = 0; i < t.numel(); ++i) p[i] = 1.0f;
    return t;
}

Tensor Tensor::randn(const std::vector<int64_t>& shape, uint64_t seed,
                     float stddev, bool requires_grad, bool persistent) {
    Tensor t = empty(shape, requires_grad, persistent);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    float* p = t.data();
    for (size_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
    return t;
}

void Tensor::backward() {
    impl_->ensure_grad();
    if (impl_->numel == 1) impl_->grad_ptr()[0] = 1.0f;

    std::vector<std::shared_ptr<TensorImpl>> topo;
    std::unordered_set<TensorImpl*> visited;
    std::function<void(const std::shared_ptr<TensorImpl>&)> dfs =
        [&](const std::shared_ptr<TensorImpl>& node) {
            if (!node || !visited.insert(node.get()).second) return;
            for (const auto& p : node->parents) dfs(p);
            topo.push_back(node);
        };
    dfs(impl_);

    // Preserve the caller's seed and accumulate only at leaves.
    for (const auto& node : topo) {
        if (node != impl_ && node->backward_fn) node->zero_grad();
    }

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        if ((*it)->backward_fn) (*it)->backward_fn();
    }
}

Tensor matmul(const Tensor& A, const Tensor& B) {
    if (A.shape().size() != 2 || B.shape().size() != 2 || A.shape()[1] != B.shape()[0])
        throw std::invalid_argument("matmul requires [M,K] and [K,N]");
    const int M = static_cast<int>(A.shape()[0]);
    const int K = static_cast<int>(A.shape()[1]);
    const int N = static_cast<int>(B.shape()[1]);
    bool req = is_grad_enabled() && (A.requires_grad() || B.requires_grad());
    Tensor C = Tensor::empty({M, N}, req, false);

    double flops = 2.0 * M * N * K;
    double bytes = 4.0 * (static_cast<double>(M) * K + static_cast<double>(K) * N + static_cast<double>(M) * N);
    orvx_backend_t dev = RooflineRouter::choose_backend(flops, bytes, true);

    if (dev == ORVX_BACKEND_METAL) {
        metal::matmul_f32(A.buffer(), B.buffer(), C.buffer(), M, N, K, false, false, 0.0f);
    } else if (dev == ORVX_BACKEND_CUDA) {
        void* dA = cuda::alloc_device(static_cast<size_t>(M) * K * sizeof(float));
        void* dB = cuda::alloc_device(static_cast<size_t>(K) * N * sizeof(float));
        void* dC = cuda::alloc_device(static_cast<size_t>(M) * N * sizeof(float));
        if (dA && dB && dC && cuda::copy_h2d(dA, A.data(), static_cast<size_t>(M) * K * sizeof(float)) &&
            cuda::copy_h2d(dB, B.data(), static_cast<size_t>(K) * N * sizeof(float)) &&
            cuda::matmul_f32(dA, dB, dC, M, N, K, false, false, 0.0f)) {
            cuda::sync();
            if (!cuda::copy_d2h(C.data(), dC, static_cast<size_t>(M) * N * sizeof(float)))
                cpu::matmul_f32(A.data(), B.data(), C.data(), M, N, K);
        } else {
            cpu::matmul_f32(A.data(), B.data(), C.data(), M, N, K, false, false, 1.0f, 0.0f);
        }
        cuda::free_device(dA); cuda::free_device(dB); cuda::free_device(dC);
    } else if (dev == ORVX_BACKEND_HIP) {
        void* dA = hip::alloc_device(static_cast<size_t>(M) * K * sizeof(float));
        void* dB = hip::alloc_device(static_cast<size_t>(K) * N * sizeof(float));
        void* dC = hip::alloc_device(static_cast<size_t>(M) * N * sizeof(float));
        if (dA && dB && dC && hip::copy_h2d(dA, A.data(), static_cast<size_t>(M) * K * sizeof(float)) &&
            hip::copy_h2d(dB, B.data(), static_cast<size_t>(K) * N * sizeof(float)) &&
            hip::matmul_f32(dA, dB, dC, M, N, K, false, false, 0.0f)) {
            hip::sync();
            if (!hip::copy_d2h(C.data(), dC, static_cast<size_t>(M) * N * sizeof(float)))
                cpu::matmul_f32(A.data(), B.data(), C.data(), M, N, K);
        } else {
            cpu::matmul_f32(A.data(), B.data(), C.data(), M, N, K, false, false, 1.0f, 0.0f);
        }
        hip::free_device(dA); hip::free_device(dB); hip::free_device(dC);
    } else {
        cpu::matmul_f32(A.data(), B.data(), C.data(), M, N, K, false, false, 1.0f, 0.0f);
    }

    if (req) {
        auto a_impl = A.impl();
        auto b_impl = B.impl();
        auto c_impl = C.impl();
        c_impl->parents = {a_impl, b_impl};
        c_impl->backward_fn = [a_impl, b_impl, c_impl = c_impl.get(), M, N, K]() {
            orvx_backend_t bdev = metal::in_graph() ? ORVX_BACKEND_METAL : RooflineRouter::choose_backend(2.0 * M * N * K, 0.0, true);
            if (a_impl->requires_grad) {
                a_impl->ensure_grad();
                if (bdev == ORVX_BACKEND_METAL) metal::matmul_f32(c_impl->grad, b_impl->data, a_impl->grad, M, K, N, false, true, 1.0f);
                else cpu::matmul_f32(c_impl->grad_ptr(), b_impl->ptr(), a_impl->grad_ptr(), M, K, N, false, true, 1.0f, 1.0f);
            }
            if (b_impl->requires_grad) {
                b_impl->ensure_grad();
                if (bdev == ORVX_BACKEND_METAL) metal::matmul_f32(a_impl->data, c_impl->grad, b_impl->grad, K, N, M, true, false, 1.0f);
                else cpu::matmul_f32(a_impl->ptr(), c_impl->grad_ptr(), b_impl->grad_ptr(), K, N, M, true, false, 1.0f, 1.0f);
            }
        };
    }
    return C;
}

Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    if (x.shape().size() != 2 || weight.numel() != static_cast<size_t>(x.shape()[1]) || !(eps > 0))
        throw std::invalid_argument("rms_norm: expected matrix, matching weights and positive epsilon");
    const int rows = static_cast<int>(x.shape()[0]);
    const int cols = static_cast<int>(x.shape()[1]);
    bool req = is_grad_enabled() && (x.requires_grad() || weight.requires_grad());
    Tensor out = Tensor::empty(x.shape(), req, false);

    orvx_backend_t dev = RooflineRouter::choose_backend(4.0 * x.numel(), 8.0 * x.numel(), false);
    if (dev == ORVX_BACKEND_METAL) {
        metal::rms_norm_f32(x.buffer(), weight.buffer(), out.buffer(), rows, cols, eps);
    } else {
        cpu::rms_norm_f32(x.data(), weight.data(), out.data(), rows, cols, eps);
    }

    if (req) {
        auto x_impl = x.impl();
        auto w_impl = weight.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl, w_impl};
        o_impl->backward_fn = [x_impl, w_impl, o_impl = o_impl.get(), rows, cols, eps]() {
            bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (x_impl->requires_grad) x_impl->ensure_grad();
            if (w_impl->requires_grad) w_impl->ensure_grad();
            if (use_gpu) {
                orvx_buffer_t dx_buf = x_impl->requires_grad ? x_impl->grad : scratch_arena().allocate(x_impl->numel * sizeof(float));
                orvx_buffer_t dw_buf = w_impl->requires_grad ? w_impl->grad : scratch_arena().allocate(w_impl->numel * sizeof(float));
                metal::rms_norm_backward_f32(x_impl->data, w_impl->data, o_impl->grad,
                                             dx_buf, dw_buf, rows, cols, eps);
            } else {
                auto dx_tmp = scratch_arena().allocate(x_impl->numel * sizeof(float));
                auto dw_tmp = scratch_arena().allocate(w_impl->numel * sizeof(float));
                cpu::rms_norm_backward_f32(x_impl->ptr(), w_impl->ptr(), o_impl->grad_ptr(),
                                           static_cast<float*>(dx_tmp.host_ptr),
                                           static_cast<float*>(dw_tmp.host_ptr), rows, cols, eps);
                if (x_impl->requires_grad) cpu::add_inplace_f32(x_impl->grad_ptr(), static_cast<const float*>(dx_tmp.host_ptr), x_impl->numel);
                if (w_impl->requires_grad) cpu::add_inplace_f32(w_impl->grad_ptr(), static_cast<const float*>(dw_tmp.host_ptr), w_impl->numel);
            }
        };
    }
    return out;
}

Tensor fused_swiglu(const Tensor& gate, const Tensor& up) {
    if (gate.shape() != up.shape())
        throw std::invalid_argument("fused_swiglu: inputs must have the same shape");
    bool req = is_grad_enabled() && (gate.requires_grad() || up.requires_grad());
    Tensor out = Tensor::empty(gate.shape(), req, false);

    orvx_backend_t dev = RooflineRouter::choose_backend(6.0 * gate.numel(), 12.0 * gate.numel(), false);
    if (dev == ORVX_BACKEND_METAL && (gate.numel() & 3) == 0) {
        metal::fused_swiglu_f32(gate.buffer(), up.buffer(), out.buffer(), gate.numel());
    } else {
        cpu::fused_swiglu_f32(gate.data(), up.data(), out.data(), gate.numel());
    }

    if (req) {
        auto g_impl = gate.impl();
        auto u_impl = up.impl();
        auto o_impl = out.impl();
        o_impl->parents = {g_impl, u_impl};
        o_impl->backward_fn = [g_impl, u_impl, o_impl = o_impl.get()]() {
            bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (use_gpu && (g_impl->numel & 3) == 0) {
                g_impl->ensure_grad();
                u_impl->ensure_grad();
                metal::fused_swiglu_backward_f32(g_impl->data, u_impl->data, o_impl->grad,
                                                 g_impl->grad, u_impl->grad, g_impl->numel);
            } else {
                auto dg_tmp = scratch_arena().allocate(g_impl->numel * sizeof(float));
                auto du_tmp = scratch_arena().allocate(u_impl->numel * sizeof(float));
                cpu::fused_swiglu_backward_f32(g_impl->ptr(), u_impl->ptr(), o_impl->grad_ptr(),
                                               static_cast<float*>(dg_tmp.host_ptr),
                                               static_cast<float*>(du_tmp.host_ptr), g_impl->numel);
                if (g_impl->requires_grad) { g_impl->ensure_grad(); cpu::add_inplace_f32(g_impl->grad_ptr(), static_cast<const float*>(dg_tmp.host_ptr), g_impl->numel); }
                if (u_impl->requires_grad) { u_impl->ensure_grad(); cpu::add_inplace_f32(u_impl->grad_ptr(), static_cast<const float*>(du_tmp.host_ptr), u_impl->numel); }
            }
        };
    }
    return out;
}

Tensor fused_split_swiglu(const Tensor& gate_up) {
    if (gate_up.shape().size() != 2 || gate_up.shape()[1] % 2)
        throw std::invalid_argument("fused_split_swiglu: expected an even number of columns");
    const int rows = static_cast<int>(gate_up.shape()[0]);
    const int hidden = static_cast<int>(gate_up.shape()[1]) / 2;
    bool req = is_grad_enabled() && gate_up.requires_grad();
    Tensor out = Tensor::empty({rows, hidden}, req, false);
    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu) {
        metal::fused_split_swiglu_f32(gate_up.buffer(), out.buffer(), rows, hidden);
    } else {
        for (int r = 0; r < rows; ++r) {
            const float* src = gate_up.data() + static_cast<size_t>(r) * (hidden * 2);
            float* dst = out.data() + static_cast<size_t>(r) * hidden;
            cpu::fused_swiglu_f32(src, src + hidden, dst, hidden);
        }
    }
    if (req) {
        auto gu_impl = gate_up.impl();
        auto o_impl = out.impl();
        o_impl->parents = {gu_impl};
        o_impl->backward_fn = [gu_impl, o_impl = o_impl.get(), rows, hidden]() {
            bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            gu_impl->ensure_grad();
            if (gpu) {
                metal::fused_split_swiglu_backward_f32(gu_impl->data, o_impl->grad, gu_impl->grad, rows, hidden);
            } else {
                std::vector<float> dg(hidden), du(hidden);
                for (int r = 0; r < rows; ++r) {
                    const float* src = gu_impl->ptr() + static_cast<size_t>(r) * (hidden * 2);
                    const float* dy = o_impl->grad_ptr() + static_cast<size_t>(r) * hidden;
                    float* drow = gu_impl->grad_ptr() + static_cast<size_t>(r) * (hidden * 2);
                    cpu::fused_swiglu_backward_f32(src, src + hidden, dy, dg.data(), du.data(), hidden);
                    cpu::add_inplace_f32(drow, dg.data(), hidden);
                    cpu::add_inplace_f32(drow + hidden, du.data(), hidden);
                }
            }
        };
    }
    return out;
}

Tensor apply_rope(const Tensor& x, int num_heads, float theta) {
    if (x.shape().size() != 2 || num_heads <= 0 || x.shape()[1] % num_heads ||
        (x.shape()[1] / num_heads) % 2 || !(theta > 0))
        throw std::invalid_argument("apply_rope: expected positive theta and even head width");
    const int seq_len = static_cast<int>(x.shape()[0]);
    const int d_model = static_cast<int>(x.shape()[1]);
    const int head_dim = d_model / num_heads;
    bool req = is_grad_enabled() && x.requires_grad();
    Tensor out = Tensor::empty(x.shape(), req, false);
    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu && (x.numel() & 3) == 0) {
        metal::zero_f32(out.buffer(), x.numel());
        metal::add_inplace_f32(out.buffer(), x.buffer(), x.numel());
        metal::apply_rope_f32(out.buffer(), seq_len, num_heads, head_dim, theta);
    } else {
        std::memcpy(out.data(), x.data(), x.numel() * sizeof(float));
        cpu::apply_rope_f32(out.data(), seq_len, num_heads, head_dim, theta);
    }
    if (req) {
        auto x_impl = x.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl};
        o_impl->backward_fn = [x_impl, o_impl = o_impl.get(), seq_len, num_heads, head_dim, theta]() {
            bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            x_impl->ensure_grad();
            if (gpu && (o_impl->numel & 3) == 0) {
                auto tmp = scratch_arena().allocate(o_impl->numel * sizeof(float));
                metal::zero_f32(tmp, o_impl->numel);
                metal::add_inplace_f32(tmp, o_impl->grad, o_impl->numel);
                metal::apply_rope_backward_f32(tmp, seq_len, num_heads, head_dim, theta);
                metal::add_inplace_f32(x_impl->grad, tmp, x_impl->numel);
            } else {
                auto tmp = scratch_arena().allocate(o_impl->numel * sizeof(float));
                std::memcpy(tmp.host_ptr, o_impl->grad_ptr(), o_impl->numel * sizeof(float));
                cpu::apply_rope_backward_f32(static_cast<float*>(tmp.host_ptr), seq_len, num_heads, head_dim, theta);
                cpu::add_inplace_f32(x_impl->grad_ptr(), static_cast<const float*>(tmp.host_ptr), x_impl->numel);
            }
        };
    }
    return out;
}

static void attach_loss_gradient(Tensor& loss, const Tensor& logits, orvx_buffer_t grad) {
    auto input = logits.impl();
    auto* output = loss.impl().get();
    output->parents = {input};
    output->backward_fn = [input, output, grad]() {
        input->ensure_grad();
        float scale = output->grad_ptr()[0];
        if (metal::in_graph() && (input->numel & 3) == 0) {
            metal::scale_add_inplace_f32(grad, input->grad, scale, input->numel);
        } else {
            const auto* values = static_cast<const float*>(grad.host_ptr);
            for (size_t i = 0; i < input->numel; ++i) input->grad_ptr()[i] += scale * values[i];
        }
    };
}

Tensor grpo_loss(const Tensor& policy_logits, const std::vector<float>& old_logprobs,
                 const std::vector<float>& ref_logprobs, const std::vector<int32_t>& actions,
                 const std::vector<float>& advantages, float clip_eps, float kl_coef,
                 float* out_loss, float* out_kl) {
    if (policy_logits.shape().size() != 2 || actions.size() != static_cast<size_t>(policy_logits.shape()[0]) ||
        old_logprobs.size() != actions.size() || ref_logprobs.size() != actions.size() || advantages.size() != actions.size() ||
        !(clip_eps >= 0 && clip_eps <= 1) || !(kl_coef >= 0) ||
        std::any_of(actions.begin(), actions.end(), [&](auto id) { return id < 0 || id >= policy_logits.shape()[1]; }))
        throw std::invalid_argument("grpo_loss: invalid action, group shape or coefficients");
    const int rows = static_cast<int>(policy_logits.shape()[0]);
    const int vocab = static_cast<int>(policy_logits.shape()[1]);
    bool req = is_grad_enabled() && policy_logits.requires_grad();
    Tensor loss = Tensor::empty({1}, req, false);
    orvx_buffer_t dlogits_buf{};
    if (req) {
        dlogits_buf = scratch_arena().allocate(policy_logits.numel() * sizeof(float));
        std::memset(dlogits_buf.host_ptr, 0, policy_logits.numel() * sizeof(float));
    }

    const bool graph = metal::in_graph();
    bool use_gpu = graph || RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL;
    float lv = 0.0f, klv = 0.0f;
    if (use_gpu) {
        auto b_old = scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto b_ref = scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto b_act = scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(int32_t));
        auto b_adv = scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto b_rl  = scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        auto b_rkl = scratch_arena().allocate(static_cast<size_t>(rows) * sizeof(float));
        std::memcpy(b_old.host_ptr, old_logprobs.data(), b_old.size_bytes);
        std::memcpy(b_ref.host_ptr, ref_logprobs.data(), b_ref.size_bytes);
        std::memcpy(b_act.host_ptr, actions.data(), b_act.size_bytes);
        std::memcpy(b_adv.host_ptr, advantages.data(), b_adv.size_bytes);
        metal::grpo_loss_f32(policy_logits.buffer(), b_old, b_ref, b_act, b_adv,
                             b_rl, b_rkl, req ? &dlogits_buf : nullptr,
                             rows, vocab, clip_eps, kl_coef);
        if (graph) { metal::end_graph_and_sync(); metal::begin_graph(); }
        double sl = 0.0, skl = 0.0;
        const float* rl = static_cast<const float*>(b_rl.host_ptr);
        const float* rkl = static_cast<const float*>(b_rkl.host_ptr);
        for (int r = 0; r < rows; ++r) { sl += rl[r]; skl += rkl[r]; }
        lv = static_cast<float>(sl / std::max(1, rows));
        klv = static_cast<float>(skl / std::max(1, rows));
    } else {
        cpu::grpo_loss_f32(policy_logits.data(), old_logprobs.data(), ref_logprobs.data(),
                           actions.data(), advantages.data(),
                           req ? static_cast<float*>(dlogits_buf.host_ptr) : nullptr,
                           &lv, &klv, rows, vocab, clip_eps, kl_coef);
    }
    loss.data()[0] = lv;
    if (out_loss) *out_loss = lv;
    if (out_kl) *out_kl = klv;

    if (req) attach_loss_gradient(loss, policy_logits, dlogits_buf);
    return loss;
}

Tensor causal_attention(const Tensor& Q, const Tensor& K, const Tensor& V, int num_heads) {
    if (Q.shape().size() != 2 || Q.shape() != K.shape() || Q.shape() != V.shape() ||
        num_heads <= 0 || Q.shape()[1] % num_heads)
        throw std::invalid_argument("causal_attention: invalid Q, K, V shapes or head count");
    const int seq_len = static_cast<int>(Q.shape()[0]);
    const int d_model = static_cast<int>(Q.shape()[1]);
    const int head_dim = d_model / num_heads;
    bool req = is_grad_enabled() && (Q.requires_grad() || K.requires_grad() || V.requires_grad());
    Tensor O = Tensor::empty(Q.shape(), req, false);

    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu && head_dim <= 1024) {
        metal::causal_attention_f32(Q.buffer(), K.buffer(), V.buffer(), O.buffer(), seq_len, num_heads, head_dim);
    } else {
        cpu::causal_attention_f32(Q.data(), K.data(), V.data(), O.data(), seq_len, num_heads, head_dim);
    }

    if (req) {
        auto q_impl = Q.impl();
        auto k_impl = K.impl();
        auto v_impl = V.impl();
        auto o_impl = O.impl();
        o_impl->parents = {q_impl, k_impl, v_impl};
        o_impl->backward_fn = [q_impl, k_impl, v_impl, o_impl = o_impl.get(), seq_len, num_heads, head_dim]() {
            bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            q_impl->ensure_grad();
            k_impl->ensure_grad();
            v_impl->ensure_grad();
            if (gpu && head_dim <= 1024) {
                metal::causal_attention_backward_f32(q_impl->data, k_impl->data, v_impl->data,
                                                     o_impl->grad, q_impl->grad, k_impl->grad, v_impl->grad,
                                                     seq_len, num_heads, head_dim);
            } else {
                cpu::causal_attention_backward_f32(q_impl->ptr(), k_impl->ptr(), v_impl->ptr(),
                                                   o_impl->grad_ptr(), q_impl->grad_ptr(),
                                                   k_impl->grad_ptr(), v_impl->grad_ptr(),
                                                   seq_len, num_heads, head_dim);
            }
        };
    }
    return O;
}

Tensor cross_entropy(const Tensor& logits, const std::vector<int32_t>& targets, float* scalar_loss_out) {
    if (logits.shape().size() != 2 || targets.size() != static_cast<size_t>(logits.shape()[0]) ||
        std::any_of(targets.begin(), targets.end(), [&](auto id) { return id < 0 || id >= logits.shape()[1]; }))
        throw std::invalid_argument("cross_entropy: target count or index out of range");
    const int rows = static_cast<int>(logits.shape()[0]);
    const int vocab = static_cast<int>(logits.shape()[1]);
    bool req = is_grad_enabled() && logits.requires_grad();
    Tensor loss = Tensor::empty({1}, req, false);

    const bool graph = metal::in_graph();
    const bool gpu = graph || RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL;
    orvx_buffer_t grad{};
    if (req) {
        grad = scratch_arena().allocate(logits.numel() * sizeof(float));
        std::memset(grad.host_ptr, 0, grad.size_bytes);
    }
    if (gpu) {
        auto ids = scratch_arena().allocate(targets.size() * sizeof(int32_t));
        std::memcpy(ids.host_ptr, targets.data(), ids.size_bytes);
        auto losses = scratch_arena().allocate(targets.size() * sizeof(float));
        metal::cross_entropy_f32(logits.buffer(), ids, losses, req ? grad : logits.buffer(), rows, vocab, req);
        if (graph) metal::end_graph_and_sync();
        double sum = 0;
        for (int r = 0; r < rows; ++r) sum += static_cast<const float*>(losses.host_ptr)[r];
        loss.data()[0] = static_cast<float>(sum / rows);
        if (graph) metal::begin_graph();
    } else {
        cpu::cross_entropy_f32(logits.data(), targets.data(), loss.data(),
                               static_cast<float*>(grad.host_ptr), rows, vocab);
    }
    if (scalar_loss_out) *scalar_loss_out = loss.data()[0];
    if (req) attach_loss_gradient(loss, logits, grad);
    return loss;
}

Tensor add(const Tensor& a, const Tensor& b) {
    if (a.shape() != b.shape())
        throw std::invalid_argument("add: inputs must have the same shape");
    bool req = is_grad_enabled() && (a.requires_grad() || b.requires_grad());
    Tensor out = Tensor::empty(a.shape(), req, false);

    orvx_backend_t dev = RooflineRouter::choose_backend(1.0 * a.numel(), 12.0 * a.numel(), false);
    if (dev == ORVX_BACKEND_METAL && (a.numel() & 3) == 0) {
        metal::add_f32(a.buffer(), b.buffer(), out.buffer(), a.numel());
    } else {
        cpu::add_f32(a.data(), b.data(), out.data(), a.numel());
    }

    if (req) {
        auto a_impl = a.impl();
        auto b_impl = b.impl();
        auto o_impl = out.impl();
        o_impl->parents = {a_impl, b_impl};
        o_impl->backward_fn = [a_impl, b_impl, o_impl = o_impl.get()]() {
            bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (a_impl->requires_grad) {
                a_impl->ensure_grad();
                if (use_gpu && (a_impl->numel & 3) == 0) metal::add_inplace_f32(a_impl->grad, o_impl->grad, a_impl->numel);
                else cpu::add_inplace_f32(a_impl->grad_ptr(), o_impl->grad_ptr(), a_impl->numel);
            }
            if (b_impl->requires_grad) {
                b_impl->ensure_grad();
                if (use_gpu && (b_impl->numel & 3) == 0) metal::add_inplace_f32(b_impl->grad, o_impl->grad, b_impl->numel);
                else cpu::add_inplace_f32(b_impl->grad_ptr(), o_impl->grad_ptr(), b_impl->numel);
            }
        };
    }
    return out;
}

FusedAdamW::FusedAdamW(std::vector<Tensor> params, float lr,
                       float beta1, float beta2, float eps, float weight_decay)
    : params_(std::move(params)), lr_(lr), beta1_(beta1), beta2_(beta2),
      eps_(eps), weight_decay_(weight_decay) {
    m_.reserve(params_.size());
    v_.reserve(params_.size());
    for (const auto& p : params_) {
        auto mb = persistent_arena().allocate(p.numel() * sizeof(float));
        auto vb = persistent_arena().allocate(p.numel() * sizeof(float));
        std::memset(mb.host_ptr, 0, p.numel() * sizeof(float));
        std::memset(vb.host_ptr, 0, p.numel() * sizeof(float));
        m_.push_back(mb);
        v_.push_back(vb);
    }
}

void FusedAdamW::step() {
    ++step_;
    for (size_t i = 0; i < params_.size(); ++i) {
        auto& p = params_[i];
        if (!p.impl()->grad.host_ptr) continue;
        orvx_backend_t dev = RooflineRouter::choose_backend(10.0 * p.numel(), 16.0 * p.numel(), false);
        if (dev == ORVX_BACKEND_METAL && (p.numel() & 3) == 0) {
            metal::fused_adamw_f32(p.buffer(), p.grad_buffer(), m_[i], v_[i],
                                   p.numel(), lr_, beta1_, beta2_, eps_, weight_decay_, step_);
        } else {
            cpu::fused_adamw_f32(p.data(), p.grad(),
                                 static_cast<float*>(m_[i].host_ptr),
                                 static_cast<float*>(v_[i].host_ptr),
                                 p.numel(), lr_, beta1_, beta2_, eps_, weight_decay_, step_);
        }
    }
}

void FusedAdamW::zero_grad() {
    for (auto& p : params_) p.zero_grad();
}

static void newton_schulz_5(float* X, int rows, int cols, int iters) {
    constexpr float a = 3.4445f;
    constexpr float b = -4.7750f;
    constexpr float c = 2.0315f;

    bool tall = rows > cols;
    int m = tall ? cols : rows;
    int n = tall ? rows : cols;
    size_t sz = static_cast<size_t>(m) * n;

    std::vector<float> cur(sz);
    if (tall) {
        for (int r = 0; r < rows; ++r)
            for (int cl = 0; cl < cols; ++cl)
                cur[static_cast<size_t>(cl) * rows + r] = X[static_cast<size_t>(r) * cols + cl];
    } else {
        std::memcpy(cur.data(), X, sz * sizeof(float));
    }

    double norm_sq = 0.0;
    for (size_t i = 0; i < sz; ++i) norm_sq += static_cast<double>(cur[i]) * cur[i];
    float inv_norm = 1.0f / (static_cast<float>(std::sqrt(norm_sq)) + 1e-7f);
    for (size_t i = 0; i < sz; ++i) cur[i] *= inv_norm;

    std::vector<float> A(static_cast<size_t>(m) * m);
    std::vector<float> B(static_cast<size_t>(m) * m);
    std::vector<float> next(sz);

    for (int it = 0; it < iters; ++it) {
        cpu::matmul_f32(cur.data(), cur.data(), A.data(), m, m, n, false, true, 1.0f, 0.0f);
        cpu::matmul_f32(A.data(), A.data(), B.data(), m, m, m, false, false, c, 0.0f);
        for (size_t i = 0; i < static_cast<size_t>(m) * m; ++i) B[i] += b * A[i];
        cpu::matmul_f32(B.data(), cur.data(), next.data(), m, n, m, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < sz; ++i) cur[i] = a * cur[i] + next[i];
    }

    float aspect = std::sqrt(static_cast<float>(std::max(rows, cols)) / static_cast<float>(std::min(rows, cols)));
    if (tall) {
        for (int r = 0; r < rows; ++r)
            for (int cl = 0; cl < cols; ++cl)
                X[static_cast<size_t>(r) * cols + cl] = cur[static_cast<size_t>(cl) * rows + r] * aspect;
    } else {
        for (size_t i = 0; i < sz; ++i) X[i] = cur[i] * aspect;
    }
}

OrvexSCNO::OrvexSCNO(std::vector<Tensor> params, float lr,
                     float beta_fast, float beta_slow, float alpha_slow,
                     float weight_decay, int ns_iters)
    : params_(std::move(params)), lr_(lr), beta_fast_(beta_fast),
      beta_slow_(beta_slow), alpha_slow_(alpha_slow),
      weight_decay_(weight_decay), ns_iters_(ns_iters) {
    m_fast_.reserve(params_.size());
    m_slow_.reserve(params_.size());
    v_1d_.reserve(params_.size());
    for (const auto& p : params_) {
        auto mf = persistent_arena().allocate(p.numel() * sizeof(float));
        auto ms = persistent_arena().allocate(p.numel() * sizeof(float));
        std::memset(mf.host_ptr, 0, p.numel() * sizeof(float));
        std::memset(ms.host_ptr, 0, p.numel() * sizeof(float));
        m_fast_.push_back(mf);
        m_slow_.push_back(ms);
        orvx_buffer_t v{};
        if (!(p.shape().size() == 2 && p.shape()[0] >= 4 && p.shape()[1] >= 4)) {
            v = persistent_arena().allocate(p.numel() * sizeof(float));
            std::memset(v.host_ptr, 0, p.numel() * sizeof(float));
        }
        v_1d_.push_back(v);
    }
}

void OrvexSCNO::step() {
    ++step_;
    float decay = 1.0f - lr_ * weight_decay_;
    float one_m_bf = 1.0f - beta_fast_;
    float one_m_bs = 1.0f - beta_slow_;

    for (size_t idx = 0; idx < params_.size(); ++idx) {
        auto& p = params_[idx];
        if (!p.impl()->grad.host_ptr) continue;
        float* w = p.data();
        const float* g = p.grad();
        float* mf = static_cast<float*>(m_fast_[idx].host_ptr);
        float* ms = static_cast<float*>(m_slow_[idx].host_ptr);
        size_t n = p.numel();

        if (p.shape().size() == 2 && p.shape()[0] >= 4 && p.shape()[1] >= 4) {
            std::vector<float> u(n);
            for (size_t i = 0; i < n; ++i) {
                float gv = g[i];
                mf[i] = beta_fast_ * mf[i] + one_m_bf * gv;
                ms[i] = beta_slow_ * ms[i] + one_m_bs * gv;
                u[i] = gv + beta_fast_ * mf[i] + alpha_slow_ * ms[i];
            }
            newton_schulz_5(u.data(), static_cast<int>(p.shape()[0]), static_cast<int>(p.shape()[1]), ns_iters_);

            size_t aligned = 0;
            for (size_t i = 0; i < n; ++i) {
                if (u[i] * g[i] > 0.0f) ++aligned;
            }
            float caution_scale = static_cast<float>(n) / (static_cast<float>(aligned) + 1.0f);
            if (caution_scale > 2.5f) caution_scale = 2.5f;
            float eff_lr = lr_ * caution_scale;

            for (size_t i = 0; i < n; ++i) {
                float gate = (u[i] * g[i] > 0.0f) ? 1.0f : 0.15f;
                w[i] = w[i] * decay - eff_lr * gate * u[i];
            }
        } else {
            float* vv = static_cast<float*>(v_1d_[idx].host_ptr);
            float bc1 = 1.0f - std::pow(beta_fast_, static_cast<float>(step_));
            float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(step_));
            float ss = (lr_ * 0.25f) / bc1;
            float isb2 = 1.0f / std::sqrt(bc2);
            for (size_t i = 0; i < n; ++i) {
                float gv = g[i];
                mf[i] = beta_fast_ * mf[i] + one_m_bf * gv;
                ms[i] = beta_slow_ * ms[i] + one_m_bs * gv;
                vv[i] = 0.999f * vv[i] + 0.001f * gv * gv;
                float u = mf[i] + alpha_slow_ * ms[i];
                float gate = (u * gv > 0.0f) ? 1.0f : 0.15f;
                w[i] = w[i] * decay - ss * gate * u / (std::sqrt(vv[i]) * isb2 + 1e-8f);
            }
        }
    }
}

void OrvexSCNO::zero_grad() {
    for (auto& p : params_) p.zero_grad();
}

std::vector<int32_t> ByteTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
    return ids;
}

std::string ByteTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    out.reserve(ids.size());
    for (int32_t id : ids) out.push_back(static_cast<char>(id & 0xFF));
    return out;
}

}
