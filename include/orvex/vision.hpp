#pragma once

#include "tensor.hpp"
#include <cstdint>

namespace orvex {
namespace nn {

Tensor conv2d(const Tensor& input, const Tensor& weight, const Tensor& bias,
              int stride = 1, int padding = 0);

Tensor conv1d(const Tensor& input, const Tensor& weight, const Tensor& bias,
              int stride = 1, int padding = 0);

Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta, float eps = 1e-5f);

Tensor group_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                  int num_groups, float eps = 1e-5f);

Tensor gelu(const Tensor& x);

Tensor relu(const Tensor& x);

Tensor avg_pool2d(const Tensor& x, int kernel_size, int stride);

}
}
