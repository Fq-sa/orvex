#pragma once

#include "io.hpp"
#include "tensor.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orvex {
namespace hf {

struct ModelConfig {
    std::string model_type;
    int hidden_size = 1024;
    int intermediate_size = 4096;
    int num_hidden_layers = 24;
    int num_attention_heads = 16;
    int num_key_value_heads = 16;
    int eos_token_id = -1;
    int vocab_size = 32000;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;

    bool load(const std::string& config_json_path);
};

class BPETokenizer {
public:
    bool load(const std::string& tokenizer_json_path);
    void init_from_vocab_and_merges(const std::unordered_map<std::string, int32_t>& vocab,
                                    const std::vector<std::pair<std::string, std::string>>& merges);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    size_t vocab_size() const { return id_to_token_.size(); }

private:
    bool byte_level_ = false;
    std::unordered_map<std::string, int32_t> special_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<int32_t, std::string> id_to_token_;
    std::unordered_map<std::string, int> merge_ranks_;
};

struct LoadedModel {
    ModelConfig config;
    std::unordered_map<std::string, Tensor> weights;
};

bool load_pretrained_dir(const std::string& dir_path, LoadedModel& out,
                         bool requires_grad = false, bool persistent = true);

}
}
