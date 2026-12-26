#include "orvex/vision.hpp"
#include "orvex/backends.hpp"
#include <cmath>
#include <stdexcept>
#include <cstring>
#include <vector>

namespace orvex {
namespace nn {

static void im2col_f32(const float* data_im, int C, int H, int W,
                       int KH, int KW, int stride, int pad_h, int pad_w,
                       int OH, int OW, float* data_col) {
    int col_idx = 0;
    for (int c = 0; c < C; ++c) {
        for (int kh = 0; kh < KH; ++kh) {
            for (int kw = 0; kw < KW; ++kw) {
                for (int oh = 0; oh < OH; ++oh) {
                    int ih = oh * stride - pad_h + kh;
                    for (int ow = 0; ow < OW; ++ow) {
                        int iw = ow * stride - pad_w + kw;
                        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                            data_col[col_idx++] = data_im[(c * H + ih) * W + iw];
                        } else {
                            data_col[col_idx++] = 0.0f;
                        }
                    }
                }
            }
        }
    }
}

static void col2im_f32(const float* data_col, int C, int H, int W,
                       int KH, int KW, int stride, int pad_h, int pad_w,
                       int OH, int OW, float* data_im) {
    int col_idx = 0;
    for (int c = 0; c < C; ++c) {
        for (int kh = 0; kh < KH; ++kh) {
            for (int kw = 0; kw < KW; ++kw) {
                for (int oh = 0; oh < OH; ++oh) {
                    int ih = oh * stride - pad_h + kh;
                    for (int ow = 0; ow < OW; ++ow) {
                        int iw = ow * stride - pad_w + kw;
                        float val = data_col[col_idx++];
                        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                            data_im[(c * H + ih) * W + iw] += val;
                        }
                    }
                }
            }
        }
    }
}

Tensor conv2d(const Tensor& input, const Tensor& weight, const Tensor& bias,
              int stride, int padding) {
    if (input.shape().size() != 4 || weight.shape().size() != 4 || input.shape()[1] != weight.shape()[1] ||
        stride <= 0 || padding < 0 || (bias.impl() && bias.numel() != static_cast<size_t>(weight.shape()[0])))
        throw std::invalid_argument("conv2d: invalid shapes, stride or padding");
    for (size_t axis = 2; axis < input.shape().size(); ++axis) {
        auto extent = input.shape()[axis] + 2LL * padding;
        if (extent < weight.shape()[axis] || extent > INT32_MAX)
            throw std::invalid_argument("Invalid padded convolution extent");
    }
    const int N = static_cast<int>(input.shape()[0]);
    const int C_in = static_cast<int>(input.shape()[1]);
    const int H = static_cast<int>(input.shape()[2]);
    const int W = static_cast<int>(input.shape()[3]);
    const int C_out = static_cast<int>(weight.shape()[0]);
    const int KH = static_cast<int>(weight.shape()[2]);
    const int KW = static_cast<int>(weight.shape()[3]);
    const int OH = (H + 2 * padding - KH) / stride + 1;
    const int OW = (W + 2 * padding - KW) / stride + 1;

    bool has_bias = (bias.impl() != nullptr && bias.numel() > 0);
    bool req = is_grad_enabled() && (input.requires_grad() || weight.requires_grad() || (has_bias && bias.requires_grad()));
    Tensor out = Tensor::empty({N, C_out, OH, OW}, req, false);

    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu) {
        orvx_buffer_t b_buf{};
        const orvx_buffer_t* b_ptr = nullptr;
        if (has_bias) {
            b_buf = bias.buffer();
            b_ptr = &b_buf;
        }
        metal::conv2d_f32(input.buffer(), weight.buffer(), b_ptr, out.buffer(),
                          N, C_in, H, W, C_out, KH, KW, stride, padding);
    } else {
        const int K = C_in * KH * KW;
        const int P = OH * OW;
        std::vector<float> col(static_cast<size_t>(K) * P);

        for (int n = 0; n < N; ++n) {
            const float* x_n = input.data() + static_cast<size_t>(n) * C_in * H * W;
            float* y_n = out.data() + static_cast<size_t>(n) * C_out * P;
            im2col_f32(x_n, C_in, H, W, KH, KW, stride, padding, padding, OH, OW, col.data());
            cpu::matmul_f32(weight.data(), col.data(), y_n, C_out, P, K, false, false, 1.0f, 0.0f);
            if (has_bias) {
                const float* bp = bias.data();
                for (int c = 0; c < C_out; ++c) {
                    float bv = bp[c];
                    float* yc = y_n + static_cast<size_t>(c) * P;
                    for (int p = 0; p < P; ++p) yc[p] += bv;
                }
            }
        }
    }

    if (req) {
        auto x_impl = input.impl();
        auto w_impl = weight.impl();
        auto b_impl = has_bias ? bias.impl() : nullptr;
        auto o_impl = out.impl();
        o_impl->parents = {x_impl, w_impl};
        if (b_impl) o_impl->parents.push_back(b_impl);
        o_impl->backward_fn = [x_impl, w_impl, b_impl, o_impl = o_impl.get(), N, C_in, H, W, C_out, KH, KW, OH, OW, stride, padding]() {
            if (x_impl->requires_grad) x_impl->ensure_grad();
            if (w_impl->requires_grad) w_impl->ensure_grad();
            if (b_impl && b_impl->requires_grad) b_impl->ensure_grad();

            bool gpu_bwd = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu_bwd) {
                const orvx_buffer_t* dx_p = x_impl->requires_grad ? &x_impl->grad : nullptr;
                const orvx_buffer_t* dw_p = w_impl->requires_grad ? &w_impl->grad : nullptr;
                const orvx_buffer_t* db_p = (b_impl && b_impl->requires_grad) ? &b_impl->grad : nullptr;
                metal::conv2d_backward_f32(x_impl->data, w_impl->data, o_impl->grad,
                                           dx_p, dw_p, db_p,
                                           N, C_in, H, W, C_out, KH, KW, stride, padding);
                return;
            }

            const int K = C_in * KH * KW;
            const int P = OH * OW;
            std::vector<float> col_b(static_cast<size_t>(K) * P);
            std::vector<float> dcol(static_cast<size_t>(K) * P);

            for (int n = 0; n < N; ++n) {
                const float* x_n = x_impl->ptr() + static_cast<size_t>(n) * C_in * H * W;
                const float* dy_n = o_impl->grad_ptr() + static_cast<size_t>(n) * C_out * P;

                if (b_impl && b_impl->requires_grad) {
                    float* db = b_impl->grad_ptr();
                    for (int c = 0; c < C_out; ++c) {
                        const float* dyc = dy_n + static_cast<size_t>(c) * P;
                        float s = 0.0f;
                        for (int p = 0; p < P; ++p) s += dyc[p];
                        db[c] += s;
                    }
                }
                if (w_impl->requires_grad) {
                    im2col_f32(x_n, C_in, H, W, KH, KW, stride, padding, padding, OH, OW, col_b.data());
                    cpu::matmul_f32(dy_n, col_b.data(), w_impl->grad_ptr(), C_out, K, P, false, true, 1.0f, 1.0f);
                }
                if (x_impl->requires_grad) {
                    cpu::matmul_f32(w_impl->ptr(), dy_n, dcol.data(), K, P, C_out, true, false, 1.0f, 0.0f);
                    float* dx_n = x_impl->grad_ptr() + static_cast<size_t>(n) * C_in * H * W;
                    col2im_f32(dcol.data(), C_in, H, W, KH, KW, stride, padding, padding, OH, OW, dx_n);
                }
            }
        };
    }
    return out;
}

Tensor conv1d(const Tensor& input, const Tensor& weight, const Tensor& bias,
              int stride, int padding) {
    if (input.shape().size() != 3 || weight.shape().size() != 3 || input.shape()[1] != weight.shape()[1] ||
        stride <= 0 || padding < 0 || (bias.impl() && bias.numel() != static_cast<size_t>(weight.shape()[0])))
        throw std::invalid_argument("conv1d: invalid shapes, stride or padding");
    for (size_t axis = 2; axis < input.shape().size(); ++axis) {
        auto extent = input.shape()[axis] + 2LL * padding;
        if (extent < weight.shape()[axis] || extent > INT32_MAX)
            throw std::invalid_argument("Invalid padded convolution extent");
    }
    const int N = static_cast<int>(input.shape()[0]);
    const int C_in = static_cast<int>(input.shape()[1]);
    const int L = static_cast<int>(input.shape()[2]);
    const int C_out = static_cast<int>(weight.shape()[0]);
    const int KL = static_cast<int>(weight.shape()[2]);
    const int OL = (L + 2 * padding - KL) / stride + 1;

    bool has_bias = (bias.impl() != nullptr && bias.numel() > 0);
    bool req = is_grad_enabled() && (input.requires_grad() || weight.requires_grad() || (has_bias && bias.requires_grad()));
    Tensor out = Tensor::empty({N, C_out, OL}, req, false);

    const int K = C_in * KL;
    std::vector<float> col(static_cast<size_t>(K) * OL);

    for (int n = 0; n < N; ++n) {
        const float* x_n = input.data() + static_cast<size_t>(n) * C_in * L;
        float* y_n = out.data() + static_cast<size_t>(n) * C_out * OL;
        im2col_f32(x_n, C_in, 1, L, 1, KL, stride, 0, padding, 1, OL, col.data());
        cpu::matmul_f32(weight.data(), col.data(), y_n, C_out, OL, K, false, false, 1.0f, 0.0f);
        if (has_bias) {
            const float* bp = bias.data();
            for (int c = 0; c < C_out; ++c) {
                float bv = bp[c];
                float* yc = y_n + static_cast<size_t>(c) * OL;
                for (int p = 0; p < OL; ++p) yc[p] += bv;
            }
        }
    }

    if (req) {
        auto x_impl = input.impl();
        auto w_impl = weight.impl();
        auto b_impl = has_bias ? bias.impl() : nullptr;
        auto o_impl = out.impl();
        o_impl->parents = {x_impl, w_impl};
        if (b_impl) o_impl->parents.push_back(b_impl);
        o_impl->backward_fn = [x_impl, w_impl, b_impl, o_impl = o_impl.get(), N, C_in, L, C_out, KL, OL, stride, padding]() {
            const int K = C_in * KL;
            std::vector<float> col_b(static_cast<size_t>(K) * OL);
            std::vector<float> dcol(static_cast<size_t>(K) * OL);

            if (x_impl->requires_grad) x_impl->ensure_grad();
            if (w_impl->requires_grad) w_impl->ensure_grad();
            if (b_impl && b_impl->requires_grad) b_impl->ensure_grad();

            for (int n = 0; n < N; ++n) {
                const float* x_n = x_impl->ptr() + static_cast<size_t>(n) * C_in * L;
                const float* dy_n = o_impl->grad_ptr() + static_cast<size_t>(n) * C_out * OL;
                if (b_impl && b_impl->requires_grad) {
                    float* db = b_impl->grad_ptr();
                    for (int c = 0; c < C_out; ++c) {
                        float s = 0.0f;
                        for (int p = 0; p < OL; ++p) s += dy_n[c * OL + p];
                        db[c] += s;
                    }
                }
                if (w_impl->requires_grad) {
                    im2col_f32(x_n, C_in, 1, L, 1, KL, stride, 0, padding, 1, OL, col_b.data());
                    cpu::matmul_f32(dy_n, col_b.data(), w_impl->grad_ptr(), C_out, K, OL, false, true, 1.0f, 1.0f);
                }
                if (x_impl->requires_grad) {
                    cpu::matmul_f32(w_impl->ptr(), dy_n, dcol.data(), K, OL, C_out, true, false, 1.0f, 0.0f);
                    float* dx_n = x_impl->grad_ptr() + static_cast<size_t>(n) * C_in * L;
                    col2im_f32(dcol.data(), C_in, 1, L, 1, KL, stride, 0, padding, 1, OL, dx_n);
                }
            }
        };
    }
    return out;
}

Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta, float eps) {
    if (x.shape().empty() || gamma.numel() != static_cast<size_t>(x.shape().back()) || beta.numel() != gamma.numel() || !(eps > 0))
        throw std::invalid_argument("layer_norm: invalid affine parameters or epsilon");
    const int cols = static_cast<int>(x.shape().back());
    const int rows = static_cast<int>(x.numel() / static_cast<size_t>(cols));
    bool req = is_grad_enabled() && (x.requires_grad() || gamma.requires_grad() || beta.requires_grad());
    Tensor out = Tensor::empty(x.shape(), req, false);

    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu) {
        metal::layer_norm_f32(x.buffer(), gamma.buffer(), beta.buffer(), out.buffer(), rows, cols, eps);
    } else {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x.data() + static_cast<size_t>(r) * cols;
            float* yr = out.data() + static_cast<size_t>(r) * cols;
            double mean = 0.0;
            for (int c = 0; c < cols; ++c) mean += xr[c];
            mean /= cols;
            double var = 0.0;
            for (int c = 0; c < cols; ++c) {
                double d = xr[c] - mean;
                var += d * d;
            }
            float inv_std = 1.0f / std::sqrt(static_cast<float>(var / cols) + eps);
            for (int c = 0; c < cols; ++c) {
                float xn = (xr[c] - static_cast<float>(mean)) * inv_std;
                yr[c] = xn * gamma.data()[c] + beta.data()[c];
            }
        }
    }

    if (req) {
        auto x_impl = x.impl();
        auto g_impl = gamma.impl();
        auto b_impl = beta.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl, g_impl, b_impl};
        o_impl->backward_fn = [x_impl, g_impl, b_impl, o_impl = o_impl.get(), rows, cols, eps]() {
            if (x_impl->requires_grad) x_impl->ensure_grad();
            if (g_impl->requires_grad) g_impl->ensure_grad();
            if (b_impl->requires_grad) b_impl->ensure_grad();

            bool gpu_bwd = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu_bwd) {
                const orvx_buffer_t* dx_p = x_impl->requires_grad ? &x_impl->grad : nullptr;
                const orvx_buffer_t* dg_p = g_impl->requires_grad ? &g_impl->grad : nullptr;
                const orvx_buffer_t* db_p = b_impl->requires_grad ? &b_impl->grad : nullptr;
                metal::layer_norm_backward_f32(x_impl->data, g_impl->data, o_impl->grad,
                                               dx_p, dg_p, db_p, rows, cols, eps);
                return;
            }

            for (int r = 0; r < rows; ++r) {
                const float* xr = x_impl->ptr() + static_cast<size_t>(r) * cols;
                const float* dyr = o_impl->grad_ptr() + static_cast<size_t>(r) * cols;
                double mean = 0.0;
                for (int c = 0; c < cols; ++c) mean += xr[c];
                mean /= cols;
                double var = 0.0;
                for (int c = 0; c < cols; ++c) {
                    double d = xr[c] - mean;
                    var += d * d;
                }
                float inv_std = 1.0f / std::sqrt(static_cast<float>(var / cols) + eps);
                double sum_dyg = 0.0, sum_dyg_xn = 0.0;
                for (int c = 0; c < cols; ++c) {
                    float xn = (xr[c] - static_cast<float>(mean)) * inv_std;
                    if (g_impl->requires_grad) g_impl->grad_ptr()[c] += dyr[c] * xn;
                    if (b_impl->requires_grad) b_impl->grad_ptr()[c] += dyr[c];
                    double dyg = static_cast<double>(dyr[c]) * g_impl->ptr()[c];
                    sum_dyg += dyg;
                    sum_dyg_xn += dyg * xn;
                }
                if (x_impl->requires_grad) {
                    float* dxr = x_impl->grad_ptr() + static_cast<size_t>(r) * cols;
                    for (int c = 0; c < cols; ++c) {
                        float xn = (xr[c] - static_cast<float>(mean)) * inv_std;
                        double dyg = static_cast<double>(dyr[c]) * g_impl->ptr()[c];
                        dxr[c] += static_cast<float>((dyg - (sum_dyg + xn * sum_dyg_xn) / cols) * inv_std);
                    }
                }
            }
        };
    }
    return out;
}

Tensor group_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                  int num_groups, float eps) {
    if (x.shape().size() < 2 || num_groups <= 0 || x.shape()[1] % num_groups ||
        gamma.numel() != static_cast<size_t>(x.shape()[1]) || beta.numel() != gamma.numel() || !(eps > 0))
        throw std::invalid_argument("group_norm: invalid channel groups or affine parameters");
    const int N = static_cast<int>(x.shape()[0]);
    const int C = static_cast<int>(x.shape()[1]);
    const int spatial = static_cast<int>(x.numel() / static_cast<size_t>(N * C));
    const int cpg = C / num_groups;
    const int gsize = cpg * spatial;

    bool req = is_grad_enabled() && (x.requires_grad() || gamma.requires_grad() || beta.requires_grad());
    Tensor out = Tensor::empty(x.shape(), req, false);

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < num_groups; ++g) {
            const float* base = x.data() + static_cast<size_t>(n * C + g * cpg) * spatial;
            float* obase = out.data() + static_cast<size_t>(n * C + g * cpg) * spatial;
            double mean = 0.0;
            for (int i = 0; i < gsize; ++i) mean += base[i];
            mean /= gsize;
            double var = 0.0;
            for (int i = 0; i < gsize; ++i) {
                double d = base[i] - mean;
                var += d * d;
            }
            float inv_std = 1.0f / std::sqrt(static_cast<float>(var / gsize) + eps);
            for (int c = 0; c < cpg; ++c) {
                int ch = g * cpg + c;
                float gv = gamma.data()[ch], bv = beta.data()[ch];
                for (int s = 0; s < spatial; ++s) {
                    int idx = c * spatial + s;
                    float xn = (base[idx] - static_cast<float>(mean)) * inv_std;
                    obase[idx] = xn * gv + bv;
                }
            }
        }
    }

    if (req) {
        auto x_impl = x.impl();
        auto g_impl = gamma.impl();
        auto b_impl = beta.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl, g_impl, b_impl};
        o_impl->backward_fn = [x_impl, g_impl, b_impl, o_impl = o_impl.get(), N, C, spatial, num_groups, cpg, gsize, eps]() {
            if (x_impl->requires_grad) x_impl->ensure_grad();
            if (g_impl->requires_grad) g_impl->ensure_grad();
            if (b_impl->requires_grad) b_impl->ensure_grad();

            for (int n = 0; n < N; ++n) {
                for (int g = 0; g < num_groups; ++g) {
                    const float* base = x_impl->ptr() + static_cast<size_t>(n * C + g * cpg) * spatial;
                    const float* dybase = o_impl->grad_ptr() + static_cast<size_t>(n * C + g * cpg) * spatial;
                    double mean = 0.0;
                    for (int i = 0; i < gsize; ++i) mean += base[i];
                    mean /= gsize;
                    double var = 0.0;
                    for (int i = 0; i < gsize; ++i) {
                        double d = base[i] - mean;
                        var += d * d;
                    }
                    float inv_std = 1.0f / std::sqrt(static_cast<float>(var / gsize) + eps);
                    double sum_dyg = 0.0, sum_dyg_xn = 0.0;
                    for (int c = 0; c < cpg; ++c) {
                        int ch = g * cpg + c;
                        float gv = g_impl->ptr()[ch];
                        for (int s = 0; s < spatial; ++s) {
                            int idx = c * spatial + s;
                            float xn = (base[idx] - static_cast<float>(mean)) * inv_std;
                            if (g_impl->requires_grad) g_impl->grad_ptr()[ch] += dybase[idx] * xn;
                            if (b_impl->requires_grad) b_impl->grad_ptr()[ch] += dybase[idx];
                            double dyg = static_cast<double>(dybase[idx]) * gv;
                            sum_dyg += dyg;
                            sum_dyg_xn += dyg * xn;
                        }
                    }
                    if (x_impl->requires_grad) {
                        float* dxbase = x_impl->grad_ptr() + static_cast<size_t>(n * C + g * cpg) * spatial;
                        for (int c = 0; c < cpg; ++c) {
                            int ch = g * cpg + c;
                            float gv = g_impl->ptr()[ch];
                            for (int s = 0; s < spatial; ++s) {
                                int idx = c * spatial + s;
                                float xn = (base[idx] - static_cast<float>(mean)) * inv_std;
                                double dyg = static_cast<double>(dybase[idx]) * gv;
                                dxbase[idx] += static_cast<float>((dyg - (sum_dyg + xn * sum_dyg_xn) / gsize) * inv_std);
                            }
                        }
                    }
                }
            }
        };
    }
    return out;
}

Tensor gelu(const Tensor& x) {
    bool req = is_grad_enabled() && x.requires_grad();
    Tensor out = Tensor::empty(x.shape(), req, false);
    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu) {
        metal::gelu_f32(x.buffer(), out.buffer(), x.numel());
    } else {
        constexpr float c0 = 0.7978845608f;
        constexpr float c1 = 0.044715f;
        for (size_t i = 0; i < x.numel(); ++i) {
            float v = x.data()[i];
            float t = std::tanh(c0 * (v + c1 * v * v * v));
            out.data()[i] = 0.5f * v * (1.0f + t);
        }
    }
    if (req) {
        auto x_impl = x.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl};
        o_impl->backward_fn = [x_impl, o_impl = o_impl.get()]() {
            x_impl->ensure_grad();
            bool gpu_bwd = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu_bwd) {
                metal::gelu_backward_f32(x_impl->data, o_impl->grad, x_impl->grad, x_impl->numel);
                return;
            }
            constexpr float c0 = 0.7978845608f;
            constexpr float c1 = 0.044715f;
            for (size_t i = 0; i < x_impl->numel; ++i) {
                float v = x_impl->ptr()[i];
                float inner = c0 * (v + c1 * v * v * v);
                float t = std::tanh(inner);
                float sech2 = 1.0f - t * t;
                float d_inner = c0 * (1.0f + 3.0f * c1 * v * v);
                float dgelu = 0.5f * (1.0f + t) + 0.5f * v * sech2 * d_inner;
                x_impl->grad_ptr()[i] += o_impl->grad_ptr()[i] * dgelu;
            }
        };
    }
    return out;
}

Tensor relu(const Tensor& x) {
    bool req = is_grad_enabled() && x.requires_grad();
    Tensor out = Tensor::empty(x.shape(), req, false);
    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu) {
        metal::relu_f32(x.buffer(), out.buffer(), x.numel());
    } else {
        for (size_t i = 0; i < x.numel(); ++i) {
            out.data()[i] = x.data()[i] > 0.0f ? x.data()[i] : 0.0f;
        }
    }
    if (req) {
        auto x_impl = x.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl};
        o_impl->backward_fn = [x_impl, o_impl = o_impl.get()]() {
            x_impl->ensure_grad();
            bool gpu_bwd = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu_bwd) {
                metal::relu_backward_f32(x_impl->data, o_impl->grad, x_impl->grad, x_impl->numel);
                return;
            }
            for (size_t i = 0; i < x_impl->numel; ++i) {
                if (x_impl->ptr()[i] > 0.0f) x_impl->grad_ptr()[i] += o_impl->grad_ptr()[i];
            }
        };
    }
    return out;
}

Tensor avg_pool2d(const Tensor& x, int kernel_size, int stride) {
    if (x.shape().size() != 4 || kernel_size <= 0 || stride <= 0 || kernel_size > x.shape()[2] || kernel_size > x.shape()[3])
        throw std::invalid_argument("avg_pool2d: invalid input or pooling window");
    const int N = static_cast<int>(x.shape()[0]);
    const int C = static_cast<int>(x.shape()[1]);
    const int H = static_cast<int>(x.shape()[2]);
    const int W = static_cast<int>(x.shape()[3]);
    const int OH = (H - kernel_size) / stride + 1;
    const int OW = (W - kernel_size) / stride + 1;
    const float inv_k = 1.0f / static_cast<float>(kernel_size * kernel_size);

    bool req = is_grad_enabled() && x.requires_grad();
    Tensor out = Tensor::empty({N, C, OH, OW}, req, false);

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            const float* xp = x.data() + static_cast<size_t>(n * C + c) * H * W;
            float* yp = out.data() + static_cast<size_t>(n * C + c) * OH * OW;
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    float s = 0.0f;
                    for (int kh = 0; kh < kernel_size; ++kh)
                        for (int kw = 0; kw < kernel_size; ++kw)
                            s += xp[(oh * stride + kh) * W + (ow * stride + kw)];
                    yp[oh * OW + ow] = s * inv_k;
                }
            }
        }
    }

    if (req) {
        auto x_impl = x.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl};
        o_impl->backward_fn = [x_impl, o_impl = o_impl.get(), N, C, H, W, OH, OW, kernel_size, stride, inv_k]() {
            x_impl->ensure_grad();
            for (int n = 0; n < N; ++n) {
                for (int c = 0; c < C; ++c) {
                    float* dxp = x_impl->grad_ptr() + static_cast<size_t>(n * C + c) * H * W;
                    const float* dyp = o_impl->grad_ptr() + static_cast<size_t>(n * C + c) * OH * OW;
                    for (int oh = 0; oh < OH; ++oh) {
                        for (int ow = 0; ow < OW; ++ow) {
                            float g = dyp[oh * OW + ow] * inv_k;
                            for (int kh = 0; kh < kernel_size; ++kh)
                                for (int kw = 0; kw < kernel_size; ++kw)
                                    dxp[(oh * stride + kh) * W + (ow * stride + kw)] += g;
                        }
                    }
                }
            }
        };
    }
    return out;
}

}
}
