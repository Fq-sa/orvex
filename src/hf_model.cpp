#include "orvex/hf_model.hpp"
#include "orvex/backends.hpp"
#include "orvex/io.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include <unordered_map>

namespace orvex {
namespace hf {

static Tensor transpose_2d_persistent(const Tensor& src) {
    int64_t R = src.shape()[0];
    int64_t C = src.shape()[1];
    Tensor dst = Tensor::empty({C, R}, false, true);
    const float* s = src.data();
    float* d = dst.data();
    for (int64_t r = 0; r < R; ++r) {
        for (int64_t c = 0; c < C; ++c) {
            d[c * R + r] = s[r * C + c];
        }
    }
    return dst;
}

static Tensor add_row_bias(const Tensor& x, const Tensor& bias) {
    if (!bias.impl() || bias.numel() == 0) return x;
    const int64_t rows = x.shape()[0];
    const int64_t cols = x.shape()[1];
    Tensor out = Tensor::empty(x.shape(), x.requires_grad() || bias.requires_grad(), false);
    const float* xp = x.data();
    const float* bp = bias.data();
    float* op = out.data();
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = xp + r * cols;
        float* orow = op + r * cols;
        for (int64_t c = 0; c < cols; ++c) orow[c] = xr[c] + bp[c];
    }
    if (out.requires_grad()) {
        auto x_impl = x.impl();
        auto b_impl = bias.impl();
        auto o_impl = out.impl();
        o_impl->parents = {x_impl, b_impl};
        o_impl->backward_fn = [x_impl, b_impl, o_impl = o_impl.get(), rows, cols]() {
            if (x_impl->requires_grad) {
                x_impl->ensure_grad();
                cpu::add_inplace_f32(x_impl->grad_ptr(), o_impl->grad_ptr(), x_impl->numel);
            }
            if (b_impl->requires_grad) {
                b_impl->ensure_grad();
                float* db = b_impl->grad_ptr();
                for (int64_t r = 0; r < rows; ++r) {
                    const float* gr = o_impl->grad_ptr() + r * cols;
                    for (int64_t c = 0; c < cols; ++c) db[c] += gr[c];
                }
            }
        };
    }
    return out;
}

static Tensor linear_with_lora(const Tensor& x, const Tensor& w, const LoRAAdapter& lora) {
    Tensor base = matmul(x, w);
    if (!lora.active) return base;
    Tensor h = matmul(x, lora.A);
    Tensor delta = matmul(h, lora.B);
    Tensor scaled = Tensor::empty(delta.shape(), delta.requires_grad(), false);
    const float sc = lora.scale;
    const size_t n = delta.numel();
    bool use_gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
    if (use_gpu) {
        metal::scale_f32(delta.buffer(), scaled.buffer(), sc, n);
    } else {
        for (size_t i = 0; i < n; ++i) scaled.data()[i] = delta.data()[i] * sc;
    }
    if (delta.requires_grad()) {
        auto d_impl = delta.impl();
        auto s_impl = scaled.impl();
        s_impl->parents = {d_impl};
        s_impl->backward_fn = [d_impl, s_impl = s_impl.get(), sc]() {
            d_impl->ensure_grad();
            bool gpu = metal::in_graph() || (RooflineRouter::choose_backend(0, 0, false) == ORVX_BACKEND_METAL);
            if (gpu) {
                metal::scale_add_inplace_f32(s_impl->grad, d_impl->grad, sc, d_impl->numel);
            } else {
                const float* g = s_impl->grad_ptr();
                float* dg = d_impl->grad_ptr();
                for (size_t i = 0; i < d_impl->numel; ++i) dg[i] += g[i] * sc;
            }
        };
    }
    return add(base, scaled);
}

static Tensor expand_kv_heads(const Tensor& kv, int seq_len, int num_kv_heads, int num_heads, int head_dim) {
    if (num_kv_heads == num_heads) return kv;
    int repeat = num_heads / num_kv_heads;
    int d_model = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    Tensor out = Tensor::empty({seq_len, d_model}, kv.requires_grad(), false);
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < num_heads; ++h) {
            int kvh = h / repeat;
            std::memcpy(out.data() + (s * d_model + h * head_dim),
                        kv.data() + (s * kv_dim + kvh * head_dim),
                        static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
    if (kv.requires_grad()) {
        auto k_impl = kv.impl();
        auto o_impl = out.impl();
        o_impl->parents = {k_impl};
        o_impl->backward_fn = [k_impl, o_impl = o_impl.get(), seq_len, num_heads, head_dim, repeat, d_model, kv_dim]() {
            k_impl->ensure_grad();
            for (int s = 0; s < seq_len; ++s) {
                for (int h = 0; h < num_heads; ++h) {
                    int kvh = h / repeat;
                    const float* g = o_impl->grad_ptr() + (s * d_model + h * head_dim);
                    float* dk = k_impl->grad_ptr() + (s * kv_dim + kvh * head_dim);
                    for (int d = 0; d < head_dim; ++d) dk[d] += g[d];
                }
            }
        };
    }
    return out;
}

bool TransformerLM::load_from_hf_dir(const std::string& dir_path) {
    LoadedModel lm;
    if (!load_pretrained_dir(dir_path, lm, false, true)) return false;
    config = lm.config;
    const int D = config.hidden_size, I = config.intermediate_size;
    if (D % config.num_attention_heads || (D / config.num_attention_heads) % 2 ||
        static_cast<size_t>(config.num_hidden_layers) > lm.weights.size() / 9) return false;
    const int KV = D / config.num_attention_heads * config.num_key_value_heads;
    auto matches = [](const Tensor* t, const std::vector<int64_t>& shape) {
        return t && t->shape() == shape;
    };

    std::string tok_path = (std::filesystem::path(dir_path) / "tokenizer.json").string();
    has_bpe = false;
    if (std::filesystem::exists(tok_path)) {
        has_bpe = tokenizer.load(tok_path);
        if (!has_bpe) return false;
    }

    auto find_w = [&](const std::string& k) -> Tensor* {
        auto it = lm.weights.find(k);
        return (it != lm.weights.end()) ? &it->second : nullptr;
    };

    Tensor* emb = find_w("model.embed_tokens.weight");
    Tensor* fnorm = find_w("model.norm.weight");
    if (!matches(emb, {config.vocab_size, D}) || !matches(fnorm, {D})) return false;
    embed_tokens = *emb;
    final_norm = *fnorm;

    Tensor* head = find_w("lm_head.weight");
    if (head) {
        if (!matches(head, {config.vocab_size, D})) return false;
        lm_head = transpose_2d_persistent(*head);
        tied_embeddings = false;
    } else {
        lm_head = transpose_2d_persistent(embed_tokens);
        tied_embeddings = true;
    }

    layers.clear();
    layers.resize(static_cast<size_t>(config.num_hidden_layers));
    for (int l = 0; l < config.num_hidden_layers; ++l) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        auto& ly = layers[static_cast<size_t>(l)];
        Tensor* in_n = find_w(p + "input_layernorm.weight");
        Tensor* po_n = find_w(p + "post_attention_layernorm.weight");
        Tensor* wq = find_w(p + "self_attn.q_proj.weight");
        Tensor* wk = find_w(p + "self_attn.k_proj.weight");
        Tensor* wv = find_w(p + "self_attn.v_proj.weight");
        Tensor* wo = find_w(p + "self_attn.o_proj.weight");
        Tensor* wg = find_w(p + "mlp.gate_proj.weight");
        Tensor* wu = find_w(p + "mlp.up_proj.weight");
        Tensor* wd = find_w(p + "mlp.down_proj.weight");
        if (!matches(in_n, {D}) || !matches(po_n, {D}) || !matches(wq, {D,D}) ||
            !matches(wk, {KV,D}) || !matches(wv, {KV,D}) || !matches(wo, {D,D}) ||
            !matches(wg, {I,D}) || !matches(wu, {I,D}) || !matches(wd, {D,I})) return false;
        for (const auto& [name, width] : {std::pair{"q", D}, {"k", KV}, {"v", KV}}) {
            auto* bias = find_w(p + "self_attn." + name + "_proj.bias");
            if (bias && !matches(bias, {width})) return false;
        }

        ly.input_norm = *in_n;
        ly.post_attn_norm = *po_n;
        ly.w_q = transpose_2d_persistent(*wq);
        ly.w_k = transpose_2d_persistent(*wk);
        ly.w_v = transpose_2d_persistent(*wv);
        ly.w_o = transpose_2d_persistent(*wo);
        if (Tensor* bq = find_w(p + "self_attn.q_proj.bias")) ly.b_q = *bq;
        if (Tensor* bk = find_w(p + "self_attn.k_proj.bias")) ly.b_k = *bk;
        if (Tensor* bv = find_w(p + "self_attn.v_proj.bias")) ly.b_v = *bv;
        ly.w_gate = transpose_2d_persistent(*wg);
        ly.w_up = transpose_2d_persistent(*wu);
        ly.w_down = transpose_2d_persistent(*wd);
    }
    return true;
}

void TransformerLM::init_random(const ModelConfig& cfg, uint64_t seed) {
    config = cfg;
    if (config.num_key_value_heads <= 0) config.num_key_value_heads = config.num_attention_heads;
    int D = config.hidden_size;
    int I = config.intermediate_size;
    int V = config.vocab_size;
    int head_dim = D / config.num_attention_heads;
    int kv_dim = config.num_key_value_heads * head_dim;

    embed_tokens = Tensor::randn({V, D}, seed + 1, 0.05f, false, true);
    final_norm = Tensor::ones({D}, false, true);
    lm_head = Tensor::randn({D, V}, seed + 2, 0.05f, false, true);
    tied_embeddings = false;

    layers.clear();
    layers.resize(static_cast<size_t>(config.num_hidden_layers));
    for (int l = 0; l < config.num_hidden_layers; ++l) {
        auto& ly = layers[static_cast<size_t>(l)];
        uint64_t s = seed + 100 + static_cast<uint64_t>(l) * 16;
        ly.input_norm = Tensor::ones({D}, false, true);
        ly.post_attn_norm = Tensor::ones({D}, false, true);
        ly.w_q = Tensor::randn({D, D}, s + 1, 0.05f, false, true);
        ly.w_k = Tensor::randn({D, kv_dim}, s + 2, 0.05f, false, true);
        ly.w_v = Tensor::randn({D, kv_dim}, s + 3, 0.05f, false, true);
        ly.w_o = Tensor::randn({D, D}, s + 4, 0.05f, false, true);
        ly.w_gate = Tensor::randn({D, I}, s + 5, 0.05f, false, true);
        ly.w_up = Tensor::randn({D, I}, s + 6, 0.05f, false, true);
        ly.w_down = Tensor::randn({I, D}, s + 7, 0.05f, false, true);
    }
}

void TransformerLM::inject_lora(int rank, float alpha, uint64_t seed) {
    if (rank <= 0 || !std::isfinite(alpha)) throw std::invalid_argument("Invalid LoRA rank or alpha");
    float sc = alpha / static_cast<float>(rank);
    for (size_t l = 0; l < layers.size(); ++l) {
        auto& ly = layers[l];
        auto make_adapter = [&](const Tensor& base, uint64_t s) {
            LoRAAdapter ad;
            int64_t in_d = base.shape()[0];
            int64_t out_d = base.shape()[1];
            float std_a = 1.0f / std::sqrt(static_cast<float>(in_d));
            ad.A = Tensor::randn({in_d, rank}, s, std_a, true, true);
            ad.B = Tensor::zeros({rank, out_d}, true, true);
            ad.scale = sc;
            ad.active = true;
            return ad;
        };
        ly.lora_q = make_adapter(ly.w_q, seed + l * 10 + 1);
        ly.lora_v = make_adapter(ly.w_v, seed + l * 10 + 2);
        ly.lora_o = make_adapter(ly.w_o, seed + l * 10 + 3);
    }
}

static std::unordered_map<std::string, Tensor> adapter_weights(const TransformerLM& lm) {
    std::unordered_map<std::string, Tensor> out;
    for (size_t l = 0; l < lm.layers.size(); ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        const auto& ly = lm.layers[l];
        if (ly.lora_q.active) { out[p + "q.A"] = ly.lora_q.A; out[p + "q.B"] = ly.lora_q.B; }
        if (ly.lora_v.active) { out[p + "v.A"] = ly.lora_v.A; out[p + "v.B"] = ly.lora_v.B; }
        if (ly.lora_o.active) { out[p + "o.A"] = ly.lora_o.A; out[p + "o.B"] = ly.lora_o.B; }
    }
    return out;
}

bool TransformerLM::save_lora(const std::string& path) const {
    auto weights = adapter_weights(*this);
    return !weights.empty() && io::save_safetensors(path, weights);
}

bool TransformerLM::load_lora(const std::string& path) {
    return io::load_weights(path, adapter_weights(*this));
}

std::vector<Tensor> TransformerLM::lora_parameters() {
    std::vector<Tensor> ps;
    for (auto& ly : layers) {
        if (ly.lora_q.active) { ps.push_back(ly.lora_q.A); ps.push_back(ly.lora_q.B); }
        if (ly.lora_v.active) { ps.push_back(ly.lora_v.A); ps.push_back(ly.lora_v.B); }
        if (ly.lora_o.active) { ps.push_back(ly.lora_o.A); ps.push_back(ly.lora_o.B); }
    }
    return ps;
}

std::vector<Tensor> TransformerLM::all_parameters() {
    std::vector<Tensor> ps = {embed_tokens, final_norm, lm_head};
    for (auto& ly : layers) {
        ps.push_back(ly.input_norm);
        ps.push_back(ly.post_attn_norm);
        ps.push_back(ly.w_q); ps.push_back(ly.w_k); ps.push_back(ly.w_v); ps.push_back(ly.w_o);
        ps.push_back(ly.w_gate); ps.push_back(ly.w_up); ps.push_back(ly.w_down);
    }
    return ps;
}

Tensor TransformerLM::forward_logits(const std::vector<int32_t>& token_ids) {
    const int S = static_cast<int>(token_ids.size());
    const int D = config.hidden_size;
    const int H = config.num_attention_heads;
    const int KVH = config.num_key_value_heads;
    const int HD = D / H;

    if (std::any_of(token_ids.begin(), token_ids.end(), [&](auto id) { return id < 0 || id >= config.vocab_size; }))
        throw std::invalid_argument("Token outside the model vocabulary");
    Tensor h = Tensor::empty({S, D}, is_grad_enabled() && embed_tokens.requires_grad(), false);
    for (int s = 0; s < S; ++s) {
        int id = std::max(0, std::min(config.vocab_size - 1, token_ids[static_cast<size_t>(s)]));
        std::memcpy(h.data() + static_cast<size_t>(s) * D,
                    embed_tokens.data() + static_cast<size_t>(id) * D,
                    static_cast<size_t>(D) * sizeof(float));
    }
    if (h.requires_grad()) {
        auto e_impl = embed_tokens.impl();
        auto h_impl = h.impl();
        int V = config.vocab_size;
        h_impl->parents = {e_impl};
        h_impl->backward_fn = [e_impl, h_impl = h_impl.get(), token_ids, S, D, V]() {
            e_impl->ensure_grad();
            for (int s = 0; s < S; ++s) {
                int id = std::max(0, std::min(V - 1, token_ids[static_cast<size_t>(s)]));
                const float* g = h_impl->grad_ptr() + static_cast<size_t>(s) * D;
                float* de = e_impl->grad_ptr() + static_cast<size_t>(id) * D;
                for (int d = 0; d < D; ++d) de[d] += g[d];
            }
        };
    }
    for (auto& ly : layers) {
        Tensor hn = rms_norm(h, ly.input_norm, config.rms_norm_eps);
        Tensor q = apply_rope(add_row_bias(linear_with_lora(hn, ly.w_q, ly.lora_q), ly.b_q), H, config.rope_theta);
        Tensor k = apply_rope(add_row_bias(matmul(hn, ly.w_k), ly.b_k), KVH, config.rope_theta);
        Tensor v = add_row_bias(linear_with_lora(hn, ly.w_v, ly.lora_v), ly.b_v);

        Tensor k_exp = expand_kv_heads(k, S, KVH, H, HD);
        Tensor v_exp = expand_kv_heads(v, S, KVH, H, HD);

        Tensor attn = causal_attention(q, k_exp, v_exp, H);
        Tensor ao = linear_with_lora(attn, ly.w_o, ly.lora_o);
        h = add(h, ao);

        Tensor fn = rms_norm(h, ly.post_attn_norm, config.rms_norm_eps);
        Tensor gate = matmul(fn, ly.w_gate);
        Tensor up = matmul(fn, ly.w_up);
        Tensor act = fused_swiglu(gate, up);
        h = add(h, matmul(act, ly.w_down));
    }
    Tensor hf = rms_norm(h, final_norm, config.rms_norm_eps);
    return matmul(hf, lm_head);
}

std::vector<int32_t> TransformerLM::generate(const std::vector<int32_t>& prompt_ids,
                                             int max_new_tokens,
                                             float temperature,
                                             int top_k,
                                             uint64_t seed) {
    NoGradGuard ng;
    std::vector<int32_t> seq = prompt_ids;
    if (seq.empty()) seq.push_back(0);
    std::mt19937 rng(static_cast<uint32_t>(seed));
    const int V = config.vocab_size;

    for (int step = 0; step < max_new_tokens; ++step) {
        auto cp = scratch_arena().save();
        Tensor logits = forward_logits(seq);
        const float* last = logits.data() + (seq.size() - 1) * static_cast<size_t>(V);

        int32_t next_id = 0;
        if (temperature <= 1e-5f) {
            float best = last[0];
            for (int v = 1; v < V; ++v) {
                if (last[v] > best) { best = last[v]; next_id = v; }
            }
        } else {
            std::vector<std::pair<float, int32_t>> cand(static_cast<size_t>(V));
            for (int v = 0; v < V; ++v) cand[static_cast<size_t>(v)] = {last[v] / temperature, v};
            int k = std::max(1, std::min(top_k, V));
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            float mx = cand[0].first;
            std::vector<double> probs(static_cast<size_t>(k));
            for (int i = 0; i < k; ++i) probs[static_cast<size_t>(i)] = std::exp(cand[static_cast<size_t>(i)].first - mx);
            std::discrete_distribution<int> dist(probs.begin(), probs.end());
            next_id = cand[static_cast<size_t>(dist(rng))].second;
        }
        scratch_arena().restore(cp);
        seq.push_back(next_id);
        if (next_id == config.eos_token_id) break;
    }
    return seq;
}

}
}
