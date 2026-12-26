#include "orvex/qwen35.hpp"
#include "test_directory.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace orvex;

// A two-block model exercises both attention paths, including all six LoRA
// branches, without requiring a downloaded checkpoint in CI.
static qwen35::Qwen35LM model() {
    qwen35::Qwen35LM lm;
    auto& c = lm.config;
    c.vocab_size = c.hidden_size = c.intermediate_size = 64;
    c.num_hidden_layers = c.full_attention_interval = c.num_attention_heads = 2;
    c.num_key_value_heads = c.linear_num_key_heads = 1;
    c.head_dim = c.linear_key_head_dim = c.linear_value_head_dim = 32;
    c.rotary_dim = 16;
    c.linear_num_value_heads = 2;
    std::mt19937 rng(17);
    auto weight = [&](int n) {
        qwen35::Q4Weight w;
        w.K = 64;
        w.N = n;
        w.packed = persistent_arena().allocate(n * 32);
        w.scales = persistent_arena().allocate(n * 2);
        for (int i = 0; i < n*32; ++i) static_cast<uint8_t*>(w.packed.host_ptr)[i] = rng() % 256;
        std::fill_n(static_cast<uint16_t*>(w.scales.host_ptr), n, 0x2400); // 1/64
        return w;
    };
    lm.embed_tokens = weight(64);
    lm.final_norm = Tensor::ones({64}, false, true);
    lm.layers.resize(2);
    for (auto& layer : lm.layers) {
        layer.input_norm = Tensor::ones({64}, false, true);
        layer.post_attn_norm = Tensor::ones({64}, false, true);
        layer.gate_proj = weight(64);
        layer.up_proj = weight(64);
        layer.down_proj = weight(64);
    }
    auto& dn = lm.layers[0];
    dn.in_proj_qkv = weight(128);
    dn.in_proj_z = weight(64);
    dn.in_proj_a = weight(2);
    dn.in_proj_b = weight(2);
    dn.out_proj = weight(64);
    dn.conv1d_w = Tensor::randn({128,1,4}, 24, .5f, false, true);
    dn.A_log = Tensor::zeros({2}, false, true);
    dn.dt_bias = Tensor::ones({2}, false, true);
    dn.lin_norm = Tensor::ones({32}, false, true);
    auto& full = lm.layers[1];
    full.is_full_attn = true;
    full.q_proj = weight(128);
    full.k_proj = weight(32);
    full.v_proj = weight(32);
    full.o_proj = weight(64);
    full.q_norm = Tensor::ones({32}, false, true);
    full.k_norm = Tensor::ones({32}, false, true);
    lm.inject_lora(4, 4.f);
    return lm;
}

int main() try {
    TestDirectory tmp;
    auto lm = model();
    std::vector<int32_t> ids{1,2,3,5,8,13}, targets{2,3,5,8,13,21};
    auto params = lm.lora_parameters();
    auto run = [&](orvx_backend_t backend) {
        auto cp = scratch_arena().save();
        RooflineRouter::set_policy(backend);
        for (auto& t : params) t.zero_grad();
        auto logits = lm.forward_logits(ids);
        auto loss = cross_entropy(logits, targets);
        loss.backward();
        std::vector<float> result(logits.data(), logits.data() + logits.numel());
        for (auto& t : params) result.insert(result.end(), t.grad(), t.grad() + t.numel());
        scratch_arena().restore(cp);
        return result;
    };
    auto ref = run(ORVX_BACKEND_CPU);
    for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("Non-finite CPU result");
    auto& b = params[1];
    auto idx = std::max_element(b.grad(), b.grad() + b.numel(),
        [](float x, float y) { return std::abs(x) < std::abs(y); }) - b.grad();
    if (std::abs(b.grad()[idx]) < 1e-6f) throw std::runtime_error("No DeltaNet adapter gradient");
    b.data()[idx] = .001f;
    float plus = lm.eval_ce_loss({1,2,3,5,8,13,21});
    b.data()[idx] = -.001f;
    float minus = lm.eval_ce_loss({1,2,3,5,8,13,21});
    b.data()[idx] = 0;
    float numeric = (plus - minus) / .002f;
    std::cout << "DeltaNet finite difference " << numeric << " analytical " << b.grad()[idx] << "\n";
    if (!(std::abs(numeric - b.grad()[idx]) < .002f)) return 1;
    if (metal::initialize()) {
        auto actual = run(ORVX_BACKEND_METAL);
        float error = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(actual[i])) throw std::runtime_error("Non-finite Metal result");
            error = std::max(error, std::abs(actual[i] - ref[i]));
        }
        std::cout << "CPU / Metal logits and adapter gradients, max error " << error << "\n";
        if (error > 2e-4f) return 1;
    }
    std::string adapter = tmp.path + "/adapter.safetensors";
    if (!lm.save_lora(adapter)) return 1;
    b.data()[idx] = 1;
    if (!lm.load_lora(adapter) || b.data()[idx] != 0) return 1;
    std::ofstream(tmp.path + "/manifest.json") << R"({"model.language_model.embed_tokens.weight":{"kind":"q4","shape":[64,64],"packed_offset":0,"packed_bytes":2048}})";
    std::ofstream(tmp.path + "/weights.orvxq4") << "short";
    if (lm.load_q4_dir(tmp.path) || !lm.embed_tokens.valid()) return 1;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
