#include "orvex/hf_loader.hpp"
#include "json.hpp"
#include <array>
#include <queue>
#include <map>
#include <set>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace orvex {
namespace hf {

bool ModelConfig::load(const std::string& path) try {
    auto doc = json::read(path);
    const auto& cfg = doc.fields.count("text_config") ? doc.at("text_config") : doc;
    ModelConfig next;
    if (doc.fields.count("model_type")) next.model_type = doc.at("model_type").string();
    next.hidden_size = cfg.at("hidden_size").integer<int>();
    next.intermediate_size = cfg.at("intermediate_size").integer<int>();
    next.num_hidden_layers = cfg.at("num_hidden_layers").integer<int>();
    next.num_attention_heads = cfg.at("num_attention_heads").integer<int>();
    next.num_key_value_heads = cfg.fields.count("num_key_value_heads") ?
        cfg.at("num_key_value_heads").integer<int>() : next.num_attention_heads;
    next.vocab_size = cfg.at("vocab_size").integer<int>();
    if (cfg.fields.count("rms_norm_eps")) next.rms_norm_eps = cfg.at("rms_norm_eps").positive_float();
    const auto& rope = cfg.fields.count("rope_parameters") ? cfg.at("rope_parameters") : cfg;
    if (rope.fields.count("rope_theta")) next.rope_theta = rope.at("rope_theta").positive_float();
    if (cfg.fields.count("eos_token_id") && cfg.at("eos_token_id").type == '#')
        next.eos_token_id = cfg.at("eos_token_id").integer<int>();
    if (next.hidden_size <= 0 || next.intermediate_size <= 0 || next.num_hidden_layers <= 0 ||
        next.num_attention_heads <= 0 || next.num_key_value_heads <= 0 || next.vocab_size <= 0 ||
        next.num_attention_heads % next.num_key_value_heads) return false;
    *this = next;
    return true;
} catch (const std::exception&) { return false; }

void BPETokenizer::init_from_vocab_and_merges(
    const std::unordered_map<std::string, int32_t>& vocab,
    const std::vector<std::pair<std::string, std::string>>& merges) {
    byte_level_ = false;
    special_.clear();
    token_to_id_ = vocab;
    id_to_token_.clear();
    for (const auto& kv : vocab) id_to_token_[kv.second] = kv.first;
    merge_ranks_.clear();
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_ranks_[merges[i].first + "\x01" + merges[i].second] = static_cast<int>(i);
    }
}

namespace {
// ByteLevel BPE maps all 256 byte values to printable Unicode symbols.
struct ByteAlphabet {
    std::array<std::string, 256> symbols;
    std::unordered_map<std::string, char> bytes;
    ByteAlphabet() {
        unsigned extra = 256;
        for (unsigned i = 0; i < 256; ++i) {
            bool direct = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
            json::append_utf8(symbols[i], direct ? i : extra++);
            bytes[symbols[i]] = static_cast<char>(i);
        }
    }
};
const ByteAlphabet& alphabet() { static const ByteAlphabet a; return a; }

bool byte_level(const json::Value& v) {
    if (v.fields.count("type") && v.at("type").text == "ByteLevel") return true;
    for (const auto& field : v.fields) if (byte_level(field.second)) return true;
    for (const auto& item : v.items) if (byte_level(item)) return true;
    return false;
}
}

bool BPETokenizer::load(const std::string& path) try {
    auto doc = json::read(path);
    const auto& model = doc.at("model");
    if (model.fields.count("type") && model.at("type").string() != "BPE") return false;
    std::unordered_map<std::string, int32_t> vocab;
    for (const auto& [token, id] : model.at("vocab").fields) {
        if (token.empty() || id.integer<int32_t>() < 0) return false;
        vocab.emplace(token, id.integer<int32_t>());
    }
    if (vocab.empty()) return false;
    std::vector<std::pair<std::string, std::string>> merges;
    for (const auto& entry : model.at("merges").array()) {
        if (entry.type == '[') {
            if (entry.items.size() != 2) return false;
            merges.emplace_back(entry.items[0].string(), entry.items[1].string());
        } else {
            auto& pair = entry.string();
            auto split = pair.find(' ');
            if (split == std::string::npos) return false;
            merges.emplace_back(pair.substr(0, split), pair.substr(split + 1));
        }
    }
    init_from_vocab_and_merges(vocab, merges);
    if (id_to_token_.size() != vocab.size()) return false;
    byte_level_ = (doc.fields.count("pre_tokenizer") && byte_level(doc.at("pre_tokenizer"))) ||
                  (doc.fields.count("decoder") && byte_level(doc.at("decoder")));
    if (doc.fields.count("added_tokens")) {
        for (const auto& extra : doc.at("added_tokens").array()) {
            const auto& token = extra.at("content").string();
            auto id = extra.at("id").integer<int32_t>();
            if (token.empty() || id < 0) return false;
            special_[token] = id;
            id_to_token_[id] = token;
        }
    }
    return true;
} catch (const std::exception&) { return false; }

std::vector<int32_t> BPETokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    // Merge adjacent symbols by rank and leftmost position. Stale queue
    // entries are discarded when either neighbor changes.
    auto encode_span = [&](size_t from, size_t to) {
        size_t n = to - from;
        if (!n) return;
        std::vector<std::string> syms(n);
        std::vector<size_t> next(n), prev(n);
        using Pair = std::pair<int, size_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<>> pairs;
        auto rank = [&](size_t i) {
            if (i >= n || next[i] >= n) return -1;
            auto it = merge_ranks_.find(syms[i] + "\x01" + syms[next[i]]);
            return it == merge_ranks_.end() ? -1 : it->second;
        };
        auto enqueue = [&](size_t i) {
            int r = rank(i);
            if (r >= 0) pairs.emplace(r, i);
        };
        for (size_t i = 0; i < n; ++i) {
            unsigned char c = text[from + i];
            syms[i] = byte_level_ ? alphabet().symbols[c] : std::string(1, c);
            prev[i] = i ? i - 1 : n;
            next[i] = i + 1;
            if (i) enqueue(i - 1);
        }
        while (!pairs.empty()) {
            auto [r, i] = pairs.top();
            pairs.pop();
            if (rank(i) != r) continue;
            size_t j = next[i];
            syms[i] += syms[j];
            next[i] = next[j];
            next[j] = n;
            if (next[i] < n) prev[next[i]] = i;
            enqueue(prev[i]);
            enqueue(i);
        }
        for (size_t i = 0; i < n; i = next[i]) {
            auto it = token_to_id_.find(syms[i]);
            if (it == token_to_id_.end()) throw std::invalid_argument("Input symbol missing from BPE vocabulary");
            ids.push_back(it->second);
        }
    };
    size_t start = 0;
    while (start < text.size()) {
        size_t pos = text.size(), length = 0;
        int32_t id = -1;
        for (const auto& [token, value] : special_) {
            size_t p = text.find(token, start);
            if (p < pos || (p == pos && token.size() > length)) {
                pos = p;
                length = token.size();
                id = value;
            }
        }
        encode_span(start, pos);
        if (id >= 0) ids.push_back(id);
        start = pos + length;
    }
    return ids;
}

std::string BPETokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        auto it = id_to_token_.find(id);
        if (it == id_to_token_.end()) throw std::invalid_argument("Unknown BPE token id");
        const auto& token = it->second;
        if (!byte_level_ || special_.count(token)) { out += token; continue; }
        for (size_t i = 0; i < token.size();) {
            size_t len = static_cast<unsigned char>(token[i]) < 128 ? 1 : 2;
            out += alphabet().bytes.at(token.substr(i, len));
            i += len;
        }
    }
    return out;
}

bool load_pretrained_dir(const std::string& dir_path, LoadedModel& out,
                         bool requires_grad, bool persistent) try {
    namespace fs = std::filesystem;
    const fs::path dir(dir_path);
    LoadedModel next;
    if (!fs::is_directory(dir) || !next.config.load((dir / "config.json").string())) return false;

    // Respect the index so unrelated adapters in the directory cannot become base weights.
    const auto index = dir / "model.safetensors.index.json";
    const bool indexed = fs::is_regular_file(index);
    std::map<fs::path, std::set<std::string>> shards;
    if (indexed) {
        auto doc = json::read(index.string());
        for (const auto& [name, node] : doc.at("weight_map").fields) {
            const fs::path file(node.string());
            if (file.has_parent_path() || file.extension() != ".safetensors" ||
                node.string().find('\0') != std::string::npos) return false;
            shards[dir / file].insert(name);
        }
    } else if (fs::is_regular_file(dir / "model.safetensors")) {
        shards.try_emplace(dir / "model.safetensors");
    } else {
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors")
                shards.try_emplace(entry.path());
        }
    }
    if (shards.empty()) return false;

    // Validate every header before reserving potentially gigabytes of persistent space.
    std::vector<io::SafetensorsFile> files;
    std::set<std::string> seen;
    for (const auto& [path, expected] : shards) {
        auto& file = files.emplace_back();
        if (!file.open(path.string()) || (indexed && file.tensors.size() != expected.size())) return false;
        for (const auto& [name, meta] : file.tensors) {
            if ((indexed && !expected.count(name)) || !seen.insert(name).second) return false;
        }
    }
    if (seen.empty()) return false;
    for (const auto& file : files) next.weights.merge(file.load_all(requires_grad, persistent));
    out = std::move(next);
    return true;
} catch (const std::exception&) { return false; }

}
}
