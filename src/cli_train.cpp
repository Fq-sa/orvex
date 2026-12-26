#include "output.hpp"
#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include "orvex/hf_model.hpp"
#include "orvex/tensor.hpp"
#include "training.hpp"
#include <array>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace orvex;
using Clock = std::chrono::high_resolution_clock;

static double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
}

struct TrainConfig {
    std::string mode = "finetune";
    std::string optimizer = "scno";
    int layers = 6;
    int d_model = 512;
    int num_heads = 8;
    int d_ff = 2048;
    int vocab = 256;
    int lora_rank = 16;
    int seq_len = 128;
    int steps = 200;
    int warmup = 15;
    int log_every = 25;
    int group_size = 4;
    int rollout_length = 8;
    float lr = 1e-3f;
    float clip_eps = 0.2f;
    float kl_coef = 0.04f;
    std::string data_path;
    std::string save_path;
    std::string resume_path;
    std::string hf_dir;
    std::string prompt = "Orvex";
    int max_new_tokens = 24;
    float temperature = 0.0f;
};

struct TransformerLayer {
    Tensor rms1, wq, wk, wv, wo;
    Tensor rms2, w_gate, w_up, w_down;
    Tensor aq, bq, av, bv, ag, bg, ad, bd;
};

static const char* kDefaultCorpus =
    "A river flows through a valley. In the morning, light passes through the trees and falls on the water. "
    "A small boat crosses the river. The boat carries fruit from the farm to the market. "
    "At the market, people buy apples and pears. They meet their friends and walk along the river. "
    "The afternoon is warm. A bird flies above the trees, and the wind moves through the leaves. "
    "In the evening the boat returns to the farm. The river is quiet and the valley is cool. "
    "At night, the moon shines on the water. From the bank, the farmer can see the hills and the bridge. "
    "In the morning the farmer loads the boat again and follows the river to the market. "
    "The children stand on the bridge and wave as the little boat passes under them.";

static std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read " + path);
    std::string text((std::istreambuf_iterator<char>(f)), {});
    if (text.empty()) throw std::runtime_error("Empty data file " + path);
    return text;
}

static Tensor embed(const Tensor& table, const training::Tokens& ids) {
    const int64_t width = table.shape()[1];
    auto x = Tensor::empty({static_cast<int64_t>(ids.size()), width}, is_grad_enabled() && table.requires_grad());
    for (size_t i = 0; i < ids.size(); ++i)
        std::memcpy(x.data() + i * width, table.data() + ids[i] * width, width * sizeof(float));
    if (x.requires_grad()) {
        auto parent = table.impl();
        x.impl()->parents = {parent};
        x.impl()->backward_fn = [parent, out = x.impl().get(), ids, width] {
            parent->ensure_grad();
            for (size_t i = 0; i < ids.size(); ++i)
                cpu::add_inplace_f32(parent->grad_ptr() + ids[i] * width, out->grad_ptr() + i * width, width);
        };
    }
    return x;
}

int main(int argc, char** argv) try {
    TrainConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) cfg.mode = argv[++i];
        else if (a == "--opt" && i + 1 < argc) cfg.optimizer = argv[++i];
        else if (a == "--layers" && i + 1 < argc) cfg.layers = training::integer(argv[++i]);
        else if (a == "--d-model" && i + 1 < argc) cfg.d_model = training::integer(argv[++i]);
        else if (a == "--heads" && i + 1 < argc) cfg.num_heads = training::integer(argv[++i]);
        else if (a == "--d-ff" && i + 1 < argc) cfg.d_ff = training::integer(argv[++i]);
        else if (a == "--vocab" && i + 1 < argc) cfg.vocab = training::integer(argv[++i]);
        else if (a == "--rank" && i + 1 < argc) cfg.lora_rank = training::integer(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) cfg.seq_len = training::integer(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) cfg.steps = training::integer(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) cfg.warmup = training::integer(argv[++i]);
        else if (a == "--log-every" && i + 1 < argc) cfg.log_every = training::integer(argv[++i]);
        else if (a == "--group-size" && i + 1 < argc) cfg.group_size = training::integer(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) cfg.lr = training::number(argv[++i]);
        else if (a == "--clip-eps" && i + 1 < argc) cfg.clip_eps = training::number(argv[++i]);
        else if (a == "--kl-coef" && i + 1 < argc) cfg.kl_coef = training::number(argv[++i]);
        else if (a == "--data" && i + 1 < argc) cfg.data_path = argv[++i];
        else if (a == "--save" && i + 1 < argc) cfg.save_path = argv[++i];
        else if (a == "--resume" && i + 1 < argc) cfg.resume_path = argv[++i];
        else if (a == "--hf-dir" && i + 1 < argc) cfg.hf_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) cfg.prompt = argv[++i];
        else if (a == "--max-new-tokens" && i + 1 < argc) cfg.max_new_tokens = training::integer(argv[++i]);
        else if (a == "--temperature" && i + 1 < argc) cfg.temperature = training::number(argv[++i]);
        else if (a == "--rollout-length" && i + 1 < argc) cfg.rollout_length = training::integer(argv[++i]);
        else if (a == "--help") {
            std::cout << "orvex-train --mode cp|finetune|rl [--data FILE] [--save FILE] [--resume FILE]\n"
                         "  --layers N --d-model N --heads N --d-ff N --vocab N --rank N --seq-len N\n"
                         "  --steps N --warmup N --log-every N --lr F --opt scno|adamw\n"
                         "  --group-size N --rollout-length N --clip-eps F --kl-coef F\n"
                         "orvex-train --hf-dir DIR --mode generate|lora [--prompt TEXT | --data FILE]\n"
                         "  --max-new-tokens N --temperature F --rank N --save FILE --resume FILE\n";
            return 0;
        } else throw std::invalid_argument("Unknown or incomplete option " + a);
    }
    if (cfg.optimizer != "adamw" && cfg.optimizer != "scno") throw std::invalid_argument("Unknown optimizer");
    if (cfg.layers <= 0 || cfg.d_model <= 0 || cfg.d_ff <= 0 || cfg.num_heads <= 0 ||
        cfg.d_model % cfg.num_heads || (cfg.d_model / cfg.num_heads) % 2 || cfg.vocab < 2 ||
        cfg.lora_rank < 1 || cfg.seq_len < 1 || cfg.steps < 1 || cfg.warmup < 0 || cfg.log_every < 1 ||
        cfg.group_size < 2 || cfg.rollout_length < 1 || cfg.lr <= 0 || cfg.clip_eps < 0 || cfg.clip_eps > 1 ||
        cfg.kl_coef < 0 || cfg.max_new_tokens < 0 || cfg.temperature < 0)
        throw std::invalid_argument("Invalid settings. Check dimensions, head width, counts and rates with --help");
    if (cfg.hf_dir.empty()) {
        if (cfg.mode != "cp" && cfg.mode != "finetune" && cfg.mode != "rl")
            throw std::invalid_argument("Choose cp, finetune or rl. Generation and lora require --hf-dir");
    } else if (cfg.mode != "generate" && cfg.mode != "lora" && cfg.mode != "finetune") {
        throw std::invalid_argument("--hf-dir supports generate and LoRA fine-tuning only");
    }
    io::protect_input(cfg.save_path, cfg.data_path);
    if (!cfg.hf_dir.empty() && !cfg.save_path.empty()) {
        namespace fs = std::filesystem;
        for (const auto& entry : fs::directory_iterator(cfg.hf_dir)) {
            auto filename = entry.path().filename().string();
            if (entry.path().extension() == ".json" || filename == "model.safetensors" ||
                (filename.starts_with("model-") && entry.path().extension() == ".safetensors"))
                io::protect_input(cfg.save_path, entry.path());
        }
    }
    const std::string text = cfg.data_path.empty() ? (cfg.hf_dir.empty() ? kDefaultCorpus : cfg.prompt) : read_text(cfg.data_path);
    RooflineRouter::set_policy(ORVX_BACKEND_AUTO);
    const bool use_scno = cfg.optimizer == "scno";

    if (!cfg.hf_dir.empty()) {
        auto t_load0 = Clock::now();
        hf::TransformerLM lm;
        if (!lm.load_from_hf_dir(cfg.hf_dir)) {
            std::cerr << "Failed to load Hugging Face model dir: " << cfg.hf_dir << "\n";
            return 1;
        }
        double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
        std::cout << "Loaded HF model: " << lm.config.model_type
                  << " | layers=" << lm.config.num_hidden_layers
                  << " | hidden=" << lm.config.hidden_size
                  << " | heads=" << lm.config.num_attention_heads << ":" << lm.config.num_key_value_heads
                  << " | vocab=" << lm.config.vocab_size
                  << " | load_time=" << std::fixed << std::setprecision(2) << load_s << "s"
                  << " | peak_rss=" << peak_rss_mb() << " MiB\n";

        if (!lm.has_bpe) throw std::runtime_error("Text input requires a supported tokenizer.json");
        auto prompt_ids = lm.tokenizer.encode(text);
        if (prompt_ids.empty()) throw std::invalid_argument("Empty prompt");
        if (cfg.mode != "generate" || !cfg.resume_path.empty()) {
            lm.inject_lora(cfg.lora_rank, 2.0f * cfg.lora_rank);
            if (!cfg.resume_path.empty() && !lm.load_lora(cfg.resume_path))
                throw std::runtime_error("Incompatible adapter " + cfg.resume_path);
        }
        if (cfg.mode == "generate") {
            if (!cfg.save_path.empty()) throw std::invalid_argument("--save is for training");
            auto out_ids = lm.generate(prompt_ids, cfg.max_new_tokens, cfg.temperature);
            std::string txt = lm.tokenizer.decode(out_ids);
            std::cout << txt << "\n";
            return 0;
        }
        if (prompt_ids.size() < 2) throw std::invalid_argument("Training requires at least two tokens");
        auto params = lm.lora_parameters();
        std::unique_ptr<FusedAdamW> adam;
        std::unique_ptr<OrvexSCNO> scno;
        if (use_scno) scno = std::make_unique<OrvexSCNO>(params, cfg.lr);
        else adam = std::make_unique<FusedAdamW>(params, cfg.lr);
        auto t_tr0 = Clock::now();
        size_t processed = 0;
        for (int s = 1; s <= cfg.steps; ++s) {
            size_t from = processed % (prompt_ids.size() - 1);
            size_t len = std::min<size_t>(cfg.seq_len, prompt_ids.size() - 1 - from);
            auto first = prompt_ids.begin() + from;
            training::Tokens inp(first, first + len), tgt(first + 1, first + len + 1);
            processed += len;
            auto cp = scratch_arena().save();
            if (use_scno) scno->zero_grad();
            else adam->zero_grad();
            float loss_val = 0.0f;
            Tensor logits = lm.forward_logits(inp);
            Tensor loss = cross_entropy(logits, tgt, &loss_val);
            loss.backward();
            if (!std::isfinite(loss_val)) throw std::runtime_error("Non-finite training loss");
            if (use_scno) scno->step();
            else adam->step();
            scratch_arena().restore(cp);
            if (s == 1 || s == cfg.steps || (cfg.log_every > 0 && s % cfg.log_every == 0)) {
                double el = std::chrono::duration<double>(Clock::now() - t_tr0).count();
                double tps = static_cast<double>(processed) / std::max(1e-6, el);
                std::cout << "hf_lora step=" << s
                          << " loss=" << std::setprecision(4) << loss_val
                          << " tok/s=" << std::setprecision(1) << tps
                          << " peak_rss=" << std::setprecision(1) << peak_rss_mb() << " MiB\n";
            }
        }
        if (!cfg.save_path.empty() && !lm.save_lora(cfg.save_path)) throw std::runtime_error("Failed to save adapter");
        return 0;
    }

    bool is_cp = (cfg.mode == "cp");
    bool is_ft = (cfg.mode == "finetune");
    bool is_rl = (cfg.mode == "rl");

    std::vector<TransformerLayer> layers(cfg.layers);
    auto all_ids = ByteTokenizer{}.encode(text);
    if (all_ids.size() < 4) throw std::invalid_argument("Need at least four bytes for a disjoint train/validation split");
    if (*std::max_element(all_ids.begin(), all_ids.end()) >= cfg.vocab)
        throw std::invalid_argument("Byte outside --vocab range");
    const size_t split_idx = std::min(all_ids.size() - 2, all_ids.size() * 4 / 5);
    cfg.seq_len = static_cast<int>(std::min<size_t>(cfg.seq_len, split_idx - 1));
    const auto val_len = std::min<size_t>(cfg.seq_len, all_ids.size() - split_idx - 1);
    training::Tokens val_input(all_ids.begin() + split_idx, all_ids.begin() + split_idx + val_len);
    training::Tokens tgt_val(all_ids.begin() + split_idx + 1, all_ids.begin() + split_idx + val_len + 1);
    std::vector<Tensor> trainable, weights, adapters;
    size_t total_params = 0;
    size_t trainable_params = 0;
    uint64_t seed = 100;

    for (int i = 0; i < cfg.layers; ++i) {
        auto& L = layers[i];
        L.rms1   = Tensor::ones({cfg.d_model}, is_cp, true);
        L.wq     = Tensor::randn({cfg.d_model, cfg.d_model}, seed++, 0.02f, is_cp, true);
        L.wk     = Tensor::randn({cfg.d_model, cfg.d_model}, seed++, 0.02f, is_cp, true);
        L.wv     = Tensor::randn({cfg.d_model, cfg.d_model}, seed++, 0.02f, is_cp, true);
        L.wo     = Tensor::randn({cfg.d_model, cfg.d_model}, seed++, 0.02f, is_cp, true);
        L.rms2   = Tensor::ones({cfg.d_model}, is_cp, true);
        L.w_gate = Tensor::randn({cfg.d_model, cfg.d_ff}, seed++, 0.02f, is_cp, true);
        L.w_up   = Tensor::randn({cfg.d_model, cfg.d_ff}, seed++, 0.02f, is_cp, true);
        L.w_down = Tensor::randn({cfg.d_ff, cfg.d_model}, seed++, 0.02f, is_cp, true);

        total_params += L.rms1.numel() + L.wq.numel() + L.wk.numel() + L.wv.numel() +
                        L.wo.numel() + L.rms2.numel() + L.w_gate.numel() + L.w_up.numel() + L.w_down.numel();

        weights.insert(weights.end(), {L.rms1, L.wq, L.wk, L.wv, L.wo, L.rms2, L.w_gate, L.w_up, L.w_down});
        if (is_cp) {
            trainable.insert(trainable.end(), {L.rms1, L.wq, L.wk, L.wv, L.wo, L.rms2, L.w_gate, L.w_up, L.w_down});
            trainable_params += L.rms1.numel() + L.wq.numel() + L.wk.numel() + L.wv.numel() +
                                L.wo.numel() + L.rms2.numel() + L.w_gate.numel() + L.w_up.numel() + L.w_down.numel();
        }
        if (is_ft || is_rl) {
            L.aq = Tensor::randn({cfg.d_model, cfg.lora_rank}, seed++, 0.02f, true, true);
            L.bq = Tensor::zeros({cfg.lora_rank, cfg.d_model}, true, true);
            L.av = Tensor::randn({cfg.d_model, cfg.lora_rank}, seed++, 0.02f, true, true);
            L.bv = Tensor::zeros({cfg.lora_rank, cfg.d_model}, true, true);
            L.ag = Tensor::randn({cfg.d_model, cfg.lora_rank}, seed++, 0.02f, true, true);
            L.bg = Tensor::zeros({cfg.lora_rank, cfg.d_ff}, true, true);
            L.ad = Tensor::randn({cfg.d_ff, cfg.lora_rank}, seed++, 0.02f, true, true);
            L.bd = Tensor::zeros({cfg.lora_rank, cfg.d_model}, true, true);
            adapters.insert(adapters.end(), {L.aq, L.bq, L.av, L.bv, L.ag, L.bg, L.ad, L.bd});
            trainable.insert(trainable.end(), {L.aq, L.bq, L.av, L.bv, L.ag, L.bg, L.ad, L.bd});
            trainable_params += L.aq.numel() + L.bq.numel() + L.av.numel() + L.bv.numel() +
                                L.ag.numel() + L.bg.numel() + L.ad.numel() + L.bd.numel();
        }
    }

    Tensor embed_w = Tensor::randn({cfg.vocab, cfg.d_model}, seed++, 0.05f, is_cp, true);
    Tensor lm_head = Tensor::randn({cfg.d_model, cfg.vocab}, seed++, 0.02f, true, true);
    total_params += embed_w.numel() + lm_head.numel();
    trainable.push_back(lm_head);
    trainable_params += lm_head.numel();

    weights.insert(weights.end(), {embed_w, lm_head});
    const size_t base_count = weights.size();
    weights.insert(weights.end(), adapters.begin(), adapters.end());
    total_params += is_cp ? 0 : trainable_params - lm_head.numel();
    std::array<int32_t, 6> architecture = {cfg.layers, cfg.d_model, cfg.num_heads, cfg.d_ff, cfg.vocab, is_cp ? 0 : cfg.lora_rank};
    if (!cfg.resume_path.empty()) {
        std::ifstream in(cfg.resume_path, std::ios::binary);
        char magic[8]{};
        if (!in.read(magic, 8)) throw std::runtime_error("Cannot read checkpoint " + cfg.resume_path);
        const bool legacy = std::memcmp(magic, "ORVEX001", 8) == 0;
        size_t expected = trainable.size();
        if (!legacy) {
            std::array<int32_t, 6> saved{};
            if (std::memcmp(magic, "ORVEX002", 8) != 0 || !in.read(reinterpret_cast<char*>(saved.data()), sizeof(saved)) ||
                !std::equal(saved.begin(), saved.end() - 1, architecture.begin()) || (saved.back() && saved.back() != architecture.back()))
                throw std::runtime_error("Invalid checkpoint or incompatible architecture");
            expected = saved.back() ? weights.size() : base_count;
        }
        uint32_t count;
        if (!in.read(reinterpret_cast<char*>(&count), sizeof(count)) || count != expected)
            throw std::runtime_error("Incompatible checkpoint tensor count");
        for (size_t i = 0; i < count; ++i) {
            auto& t = legacy ? trainable[i] : weights[i];
            uint64_t n;
            if (!in.read(reinterpret_cast<char*>(&n), sizeof(n)) || n != t.numel() ||
                !in.read(reinterpret_cast<char*>(t.data()), n * sizeof(float)))
                throw std::runtime_error("Truncated or incompatible checkpoint");
        }
        if (in.peek() != EOF) throw std::runtime_error("Unexpected trailing checkpoint data");
        if (legacy) std::cerr << "Legacy checkpoint: only trainable weights were stored\n";
    }
    if (is_cp) {
        trainable.push_back(embed_w);
        trainable_params += embed_w.numel();
    }
    std::unique_ptr<FusedAdamW> opt_adamw;
    std::unique_ptr<OrvexSCNO> opt_scno;
    if (use_scno) opt_scno = std::make_unique<OrvexSCNO>(trainable, cfg.lr);
    else opt_adamw = std::make_unique<FusedAdamW>(trainable, cfg.lr);

    auto forward_logits = [&](const Tensor& X_in, bool use_lora) {
        Tensor h = X_in;
        for (int i = 0; i < cfg.layers; ++i) {
            const auto& L = layers[i];
            Tensor n1 = rms_norm(h, L.rms1);
            Tensor q = matmul(n1, L.wq);
            Tensor k = matmul(n1, L.wk);
            Tensor v = matmul(n1, L.wv);
            if (use_lora) {
                q = add(q, matmul(matmul(n1, L.aq), L.bq));
                v = add(v, matmul(matmul(n1, L.av), L.bv));
            }
            q = apply_rope(q, cfg.num_heads);
            k = apply_rope(k, cfg.num_heads);
            Tensor attn_out = causal_attention(q, k, v, cfg.num_heads);
            h = add(h, matmul(attn_out, L.wo));

            Tensor n2 = rms_norm(h, L.rms2);
            Tensor gate = matmul(n2, L.w_gate);
            Tensor up = matmul(n2, L.w_up);
            if (use_lora) gate = add(gate, matmul(matmul(n2, L.ag), L.bg));
            Tensor act = fused_swiglu(gate, up);
            Tensor down = matmul(act, L.w_down);
            if (use_lora) down = add(down, matmul(matmul(act, L.ad), L.bd));
            h = add(h, down);
        }
        return matmul(h, lm_head);
    };

    auto eval_ce = [&]() {
        NoGradGuard ng;
        auto cp = scratch_arena().save();
        Tensor logits = forward_logits(embed(embed_w, val_input), is_ft || is_rl);
        float lv = 0.0f;
        cross_entropy(logits, tgt_val, &lv);
        scratch_arena().restore(cp);
        return lv;
    };

    auto schedule_lr = [&](int step) {
        if (step < cfg.warmup) {
            return cfg.lr * static_cast<float>(step + 1) / static_cast<float>(std::max(1, cfg.warmup));
        }
        float prog = static_cast<float>(step - cfg.warmup) / static_cast<float>(std::max(1, cfg.steps - cfg.warmup));
        float cosine = 0.5f * (1.0f + std::cos(3.14159265f * prog));
        return cfg.lr * (0.1f + 0.9f * cosine);
    };

    if (cfg.data_path.empty()) std::cout << "Using built-in demonstration text (byte tokens)\n";
    std::cout << "Orvex Trainer | Mode=" << cfg.mode << " | Opt=" << cfg.optimizer
              << " | Params=" << std::fixed << std::setprecision(2) << (total_params / 1e6) << "M"
              << " (Trainable=" << (trainable_params / 1e6) << "M)"
              << " | Seq=" << cfg.seq_len << " | Steps=" << cfg.steps << "\n";

    std::mt19937 rng(42);
    auto t0 = Clock::now();

    if (is_rl) {
        training::Reference reference(trainable);
        training::Forward forward = [&](const training::Tokens& ids) {
            return forward_logits(embed(embed_w, ids), true);
        };
        for (int s = 0; s < cfg.steps; ++s) {
            if (use_scno) opt_scno->set_lr(schedule_lr(s));
            else opt_adamw->set_lr(schedule_lr(s));
            size_t offset = (static_cast<size_t>(s) * 37) % (split_idx - cfg.seq_len);
            auto from = all_ids.begin() + offset;
            training::Tokens example(from, from + cfg.seq_len + 1);
            size_t prefix = example.size() - std::min(cfg.rollout_length, cfg.seq_len);
            training::Group group(forward, reference, example, prefix, cfg.rollout_length, cfg.group_size, rng);
            float step_loss = 0, step_kl = 0;
            const int epochs = group.needs_update(reference, cfg.kl_coef) ? 2 : 0;
            for (int ep = 0; ep < epochs; ++ep) {
                training::ScratchScope scope;
                std::tie(step_loss, step_kl) = group.backward(forward, trainable, cfg.clip_eps, cfg.kl_coef);
                if (use_scno) opt_scno->step();
                else opt_adamw->step();
            }

            if (s == 0 || (s + 1) % cfg.log_every == 0 || s + 1 == cfg.steps) {
                float val_ce = eval_ce();
                std::cout << "  [GRPO Step " << std::setw(3) << (s + 1) << "]"
                          << " reward=" << std::setprecision(4) << group.reward
                          << " | grpo_loss=" << step_loss
                          << " | kl=" << step_kl
                          << " | updates=" << epochs << " | val_ce=" << val_ce << "\n";
            }
        }
    } else {
        float val0 = eval_ce();
        std::cout << "  [Step   0] val_loss=" << std::setprecision(4) << val0
                  << " (val_ppl=" << std::setprecision(2) << std::exp(val0) << ")\n";

        for (int s = 0; s < cfg.steps; ++s) {
            float cur_lr = schedule_lr(s);
            if (use_scno) opt_scno->set_lr(cur_lr);
            else opt_adamw->set_lr(cur_lr);

            size_t batch_start = (static_cast<size_t>(s) * 37) % std::max<size_t>(1, split_idx - cfg.seq_len);
            auto from = all_ids.begin() + batch_start;
            training::Tokens inp(from, from + cfg.seq_len), tgt_train(from + 1, from + cfg.seq_len + 1);

            auto cp = scratch_arena().save();
            if (use_scno) opt_scno->zero_grad();
            else opt_adamw->zero_grad();

            float tr_loss = 0.0f;
            Tensor logits = forward_logits(embed(embed_w, inp), is_ft);
            Tensor loss = cross_entropy(logits, tgt_train, &tr_loss);
            if (!std::isfinite(tr_loss)) throw std::runtime_error("Non-finite training loss");
            loss.backward();
            if (use_scno) opt_scno->step();
            else opt_adamw->step();
            scratch_arena().restore(cp);

            if ((s + 1) % cfg.log_every == 0 || s + 1 == cfg.steps) {
                float vl = eval_ce();
                std::cout << "  [Step " << std::setw(3) << (s + 1) << "]"
                          << " train_loss=" << std::setprecision(4) << tr_loss
                          << " | val_loss=" << vl
                          << " (val_ppl=" << std::setprecision(2) << std::exp(vl) << ")\n";
            }
        }
    }

    auto t1 = Clock::now();
    double ms_step = std::chrono::duration<double, std::milli>(t1 - t0).count() / cfg.steps;
    double rss = peak_rss_mb();
    std::cout << "  Summary: " << std::setprecision(1) << ms_step << " ms/step | Peak RSS: "
              << rss << " MiB (" << std::setprecision(2) << (rss / 1024.0) << " GiB)\n";

    if (!cfg.save_path.empty()) {
        io::CheckpointOutput ofs(cfg.save_path);
        ofs.write("ORVEX002", 8);
        ofs.write(reinterpret_cast<const char*>(architecture.data()), sizeof(architecture));
        uint32_t count = static_cast<uint32_t>(weights.size());
        ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (const auto& t : weights) {
            uint64_t n = t.numel();
            ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
            ofs.write(reinterpret_cast<const char*>(t.data()), n * sizeof(float));
        }
        ofs.commit();
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "orvex-train: " << e.what() << "\n";
    return 1;
}
