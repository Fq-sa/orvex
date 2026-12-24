#pragma once

#include "hf_loader.hpp"
#include "tensor.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace orvex {
namespace hf {

struct LoRAAdapter {
    Tensor A;
    Tensor B;
    float scale = 1.0f;
    bool active = false;
};

struct TransformerLayer {
    Tensor input_norm;
    Tensor post_attn_norm;
    Tensor w_q;
    Tensor w_k;
    Tensor w_v;
    Tensor w_o;
    Tensor b_q;
    Tensor b_k;
    Tensor b_v;
    Tensor w_gate;
    Tensor w_up;
    Tensor w_down;

    LoRAAdapter lora_q;
    LoRAAdapter lora_v;
    LoRAAdapter lora_o;
};

class TransformerLM {
public:
    ModelConfig config;
    BPETokenizer tokenizer;
    bool has_bpe = false;

    Tensor embed_tokens;
    Tensor final_norm;
    Tensor lm_head;
    bool tied_embeddings = false;
    std::vector<TransformerLayer> layers;

    bool load_from_hf_dir(const std::string& dir_path);
    void init_random(const ModelConfig& cfg, uint64_t seed = 42);
    void inject_lora(int rank = 8, float alpha = 16.0f, uint64_t seed = 100);
    bool save_lora(const std::string& safetensors_path) const;
    bool load_lora(const std::string& safetensors_path);

    std::vector<Tensor> lora_parameters();
    std::vector<Tensor> all_parameters();

    Tensor forward_logits(const std::vector<int32_t>& token_ids);
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids,
                                  int max_new_tokens = 32,
                                  float temperature = 0.0f,
                                  int top_k = 40,
                                  uint64_t seed = 42);
};

}
}
