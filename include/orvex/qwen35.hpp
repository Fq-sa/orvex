#pragma once

#include "hf_model.hpp"
#include "tensor.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace orvex {
namespace qwen35 {

struct Q4Weight {
    int N = 0;
    int K = 0;
    orvx_buffer_t packed{};
    orvx_buffer_t scales{};
    bool valid() const {
        return N > 0 && K > 0 && K % 64 == 0 && packed.host_ptr && scales.host_ptr &&
               packed.size_bytes >= static_cast<size_t>(N) * K / 2 &&
               scales.size_bytes >= static_cast<size_t>(N) * K / 32;
    }
};

struct Qwen35Layer {
    bool is_full_attn = false;
    Tensor input_norm;
    Tensor post_attn_norm;

    Q4Weight in_proj_qkv;
    Q4Weight in_proj_z;
    Q4Weight in_proj_a;
    Q4Weight in_proj_b;
    Q4Weight out_proj;
    Tensor conv1d_w;
    Tensor A_log;
    Tensor dt_bias;
    Tensor lin_norm;

    Q4Weight q_proj;
    Q4Weight k_proj;
    Q4Weight v_proj;
    Q4Weight o_proj;
    Tensor q_norm;
    Tensor k_norm;

    Q4Weight gate_proj;
    Q4Weight up_proj;
    Q4Weight down_proj;

    hf::LoRAAdapter lora_attn_in;
    hf::LoRAAdapter lora_attn_out;
    hf::LoRAAdapter lora_mlp_down;
};

struct Qwen35Config {
    int hidden_size = 2560;
    int intermediate_size = 9216;
    int num_hidden_layers = 32;
    int num_attention_heads = 16;
    int num_key_value_heads = 4;
    int head_dim = 256;
    int rotary_dim = 64;
    float rope_theta = 10000000.0f;
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;
    int linear_conv_kernel = 4;
    int vocab_size = 248320;
    float rms_norm_eps = 1e-6f;
    int full_attention_interval = 4;
};

class Qwen35LM {
public:
    Qwen35Config config;
    Q4Weight embed_tokens;
    Tensor final_norm;
    std::vector<Qwen35Layer> layers;

    bool load_q4_dir(const std::string& dir_path);
    void inject_lora(int rank = 16, float alpha = 32.0f, uint64_t seed = 42);
    bool save_lora(const std::string& path) const;
    bool load_lora(const std::string& path);
    std::vector<Tensor> lora_parameters();

    Tensor forward_logits(const std::vector<int32_t>& token_ids);
    float eval_ce_loss(const std::vector<int32_t>& token_ids, int mask_prefix = 0);
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids,
                                  int max_new_tokens = 48,
                                  float temperature = 0.0f,
                                  int top_k = 40,
                                  uint64_t seed = 42);
private:
    bool read_weights(const std::string& dir_path);
};

Tensor q4_linear(const Tensor& x, const Q4Weight& w, const hf::LoRAAdapter* lora = nullptr);

}
}
