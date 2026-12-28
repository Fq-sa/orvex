#include "output.hpp"
#include "test_directory.hpp"
#include "orvex/distributed.hpp"
#include "orvex/hf_model.hpp"
#include "orvex/qwen35.hpp"
#include "orvex/vision.hpp"
#include "training.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace orvex;

static void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<class F> static void invalid(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid input accepted");
}

static void gradients(orvx_backend_t backend) {
    RooflineRouter::set_policy(backend);
    training::ScratchScope scope;
    auto x = Tensor::ones({1, 4}, true);
    std::weak_ptr<TensorImpl> weak;
    {
        auto shared = add(x, x);
        weak = shared.impl();
        auto loss = cross_entropy(shared, {1});
        auto twice = add(loss, loss);
        twice.backward();
        check(std::abs(x.grad()[1] + 3.f) < 1e-6f, "Lost upstream loss gradient");
        twice.backward();
        check(std::abs(x.grad()[1] + 6.f) < 1e-6f, "Non-leaf gradients accumulated");
    }
    check(weak.expired(), "Autograd graph retained after last tensor was dropped");
    auto logits = Tensor::zeros({3, 4}, true);
    auto suffix = training::response_rows(logits, 2);
    cross_entropy(suffix, {1, 2}).backward();
    check(logits.grad()[0] == 0 && logits.grad()[5] == -0.375f && logits.grad()[10] == -0.375f,
          "Prompt leaked into loss or first response token was masked");
    if (backend == ORVX_BACKEND_METAL) metal::begin_graph();
    float ce = 0;
    cross_entropy(logits, {0, 1, 2}, &ce).backward();
    if (backend == ORVX_BACKEND_METAL) metal::end_graph_and_sync();
    check(std::abs(ce - std::log(4.f)) < 1e-6f, "Missing graph loss");
    auto wide = Tensor::ones({1, 8});
    std::fill_n(wide.data(), 8, 1.0e9f);
    check(std::abs(cross_entropy(wide, {0}).data()[0] - std::log(8.f)) < 1e-6f, "Unstable log-sum-exp");

    auto line = Tensor::ones({1,1,3}, true);
    auto kernel = Tensor::ones({1,1,3}, true);
    auto y = nn::conv1d(line, kernel, {}, 1, 1);
    check(y.data()[0] == 2 && y.data()[1] == 3 && y.data()[2] == 2, "Padded Conv1D");
    std::fill_n(y.grad(), 3, 1.f);
    y.backward();
    check(line.grad()[0] == 2 && kernel.grad()[1] == 3, "Padded Conv1D backward");

    auto a = Tensor::ones({2,4});
    invalid([&] { matmul(a, a); });
    invalid([&] { causal_attention(a, a, a, 3); });
    invalid([&] { apply_rope(a, 0); });
    invalid([&] { cross_entropy(a, {1}); });
    invalid([&] { cross_entropy(a, {0,4}); });
    invalid([&] { grpo_loss(a, {}, {}, {0,0}, {}); });
    invalid([&] { nn::conv1d(line, kernel, {}, 0, 0); });
    invalid([&] { nn::group_norm(line, kernel, kernel, 0); });
    invalid([&] { Tensor::zeros({-1, 2}); });
}

static void rollout() {
    RooflineRouter::set_policy(ORVX_BACKEND_CPU);
    auto w = Tensor::zeros({2, 2}, true, true);
    std::vector<Tensor> params{w};
    training::Reference ref(params);
    w.data()[0] = 0.25f;
    std::vector<training::Tokens> histories;
    auto forward = [&](const training::Tokens& ids) {
        histories.push_back(ids);
        auto x = Tensor::zeros({static_cast<int64_t>(ids.size()), 2});
        for (size_t i = 0; i < ids.size(); ++i) x.data()[2*i + ids[i]] = 1;
        return matmul(x, w);
    };
    std::mt19937 rng(123);
    training::Group group(forward, ref, {0, 1, 1}, 1, 2, 16, rng);
    check(group.reward > 0 && group.reward < 1, "Missing rollout diversity");
    for (size_t i = 0; i < group.samples.size(); ++i) {
        const auto& s = group.samples[i];
        check(histories[3*i + 1][1] == s.actions[0] && histories[3*i + 2] == s.input,
              "Policy and reference must receive the sampled prefix");
        check(std::abs(s.ref_lp[0] + std::log(2.f)) < 1e-6f, "Reference weights changed");
    }
    check(group.needs_update(ref, 0), "Different rewards should trigger policy updates");
    auto equal = group;
    for (auto& sample : equal.samples) sample.reward = 0.5f;
    check(!equal.needs_update(ref, 0) && equal.needs_update(ref, .04f), "KL-only update");
    w.data()[0] = 0;
    check(!equal.needs_update(ref, .04f), "Reference should stay unchanged without a reward signal");
    w.data()[0] = .25f;
    auto [loss, kl] = group.backward(forward, params, 0.2f, 0.04f);
    check(kl > 0 && std::abs(loss - kl * .04f) < 1e-5f && w.grad()[1] < 0, "GRPO gradient and KL");
    auto g = w.grad()[1];
    auto copy = group.samples;
    group.samples.insert(group.samples.end(), copy.begin(), copy.end());
    group.backward(forward, params, 0.2f, 0.04f);
    check(std::abs(g - w.grad()[1]) < 1e-5f, "Group averaging");
}

static void formats() {
    TestDirectory tmp;
    const std::string path = tmp.path + "/regression.safetensors";
    auto save = [&](const std::string& header) {
        std::ofstream file(path, std::ios::binary);
        uint64_t size = header.size();
        file.write(reinterpret_cast<char*>(&size), 8);
        file << header;
    };
    io::SafetensorsFile reader;
    save(R"({"x":{"shape":[4],"dtype":"F32","data_offsets":[0,16]}})");
    check(!reader.open(path), "Truncated payload accepted");
    save(R"({"x":{"shape":[invalid],"dtype":"F32","data_offsets":[0,0]}})");
    check(!reader.open(path), "Invalid JSON accepted");
    save(R"({"x":{},"x":{}})");
    check(!reader.open(path), "Duplicate tensor accepted");
    auto t = Tensor::ones({2, 4});
    check(io::save_safetensors(path, {{"a", t}}), "Save failed");
    {
        io::CheckpointOutput abandoned(path);
        abandoned.write("partial", 7);
    }
    check(reader.open(path) && reader.tensors.count("a"), "Interrupted save destroyed old weights");
    check(!io::save_safetensors(path, {{"bad", Tensor{}}}), "Null tensor accepted");
    check(!io::load_weights(path, {{"a", Tensor::zeros({4,2})}}), "Wrong adapter shape accepted");
    check(!io::load_weights(path, {{"b", t}}), "Missing adapter accepted");
    std::ofstream(tmp.path + "/config.json") << R"({"hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"vocab_size":10})";
    check(io::save_safetensors(tmp.path + "/part.safetensors", {{"b", t}}), "Save second shard");
    check(io::save_safetensors(tmp.path + "/adapter.safetensors", {{"a", t}}), "Save unrelated adapter");
    const auto index = tmp.path + "/model.safetensors.index.json";
    std::ofstream(index) << R"({"weight_map":{"a":"regression.safetensors","b":"part.safetensors"}})";
    hf::LoadedModel model;
    check(hf::load_pretrained_dir(tmp.path, model) && model.weights.size() == 2, "Sharded model index");
    std::ofstream(index) << R"({"weight_map":{"a":"part.safetensors"}})";
    check(!hf::load_pretrained_dir(tmp.path, model) && model.weights.size() == 2, "Wrong shard accepted");
    std::ofstream(index) << R"({"weight_map":{"a":"absent.safetensors"}})";
    check(!hf::load_pretrained_dir(tmp.path, model), "Missing shard accepted");
    std::filesystem::remove(path);
    std::ofstream gg(tmp.path + "/truncated.gguf", std::ios::binary);
    uint32_t v = 3;
    uint64_t count = 1, zero = 0;
    gg.write("GGUF",4).write(reinterpret_cast<char*>(&v),4).write(reinterpret_cast<char*>(&count),8)
      .write(reinterpret_cast<char*>(&zero),8);
    gg.close();
    check(!io::GgufFile{}.inspect(tmp.path + "/truncated.gguf"), "Truncated GGUF accepted");
    std::filesystem::remove(tmp.path + "/truncated.gguf");
    std::ofstream(tmp.path + "/bpe.json") << R"({"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"\u0120":0,"Ù":1,"ħ":2,"a":3},"merges":[]},"added_tokens":[{"id":4,"content":"<e>"}]})";
    hf::BPETokenizer bpe;
    check(bpe.load(tmp.path + "/bpe.json"), "BPE load");
    auto encoded = bpe.encode(" مa<e>");
    check(encoded == training::Tokens{0,1,2,3,4} && bpe.decode(encoded) == " مa<e>", "ByteLevel round trip");
    std::filesystem::remove(tmp.path + "/bpe.json");
}

static void arena_growth() {
    constexpr size_t page = UnifiedArena::kPageAlignment;
    UnifiedArena arena(page);
    auto first = arena.allocate(page);
    auto saved = arena.save();
    auto large = arena.allocate(3 * page, page);
    check(arena.bytes_capacity() == 4 * page, "Unexpected extra page in large slab");
    check(reinterpret_cast<uintptr_t>(large.host_ptr) % page == 0, "Misaligned slab");
    check(arena.resolve_binding(first).found && arena.resolve_binding(large).found,
          "Lost allocation on slab growth");
    arena.restore(saved);
    check(arena.allocate(3 * page, page).host_ptr == large.host_ptr, "Slab not reused");
}

int main() try {
    arena_growth();
    gradients(ORVX_BACKEND_CPU);
    if (metal::initialize()) gradients(ORVX_BACKEND_METAL);
    auto kernel = [](OpKind op) {
        EGraphIR ir;
        auto x = ir.add_input({16});
        auto y = ir.add_op(op, {x}, {16});
        auto z = ir.add_op(OpKind::Neg, {y}, {16});
        return KernelCodegen::emit_fused_elementwise(ir, ir.optimize(z), ORVX_BACKEND_METAL);
    };
    check(kernel(OpKind::Exp).cache_key != kernel(OpKind::Silu).cache_key, "Cache key collision between graphs");
    rollout();
    formats();
    dist::ProcessGroup pg;
    check(!pg.barrier() && !pg.init(2, 2, "127.0.0.1", 1234), "Invalid process group accepted");
    check(pg.init(0, 1, "127.0.0.1", 1234) && pg.barrier(), "Single rank");
    check(!pg.broadcast(nullptr, 0, 1), "Out of range broadcast root");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
