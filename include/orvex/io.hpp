#pragma once

#include "tensor.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace orvex {
namespace io {

struct TensorMeta {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset_start = 0;
    uint64_t data_offset_end = 0;
};

struct SafetensorsFile {
    std::unordered_map<std::string, TensorMeta> tensors;
    uint64_t header_bytes = 0;
    std::string path;

    bool open(const std::string& file_path);
    Tensor load_tensor(const std::string& name, bool requires_grad = false, bool persistent = true) const;
    std::unordered_map<std::string, Tensor> load_all(bool requires_grad = false, bool persistent = true) const;
};

bool load_weights(const std::string& path, const std::unordered_map<std::string, Tensor>& expected);

bool save_safetensors(const std::string& file_path,
                      const std::unordered_map<std::string, Tensor>& tensors);

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t offset = 0;
};

struct GgufFile {
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    std::vector<GgufTensorInfo> tensors;
    std::string path;

    bool inspect(const std::string& file_path);
};

}
}
