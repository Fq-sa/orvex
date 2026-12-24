#include "orvex/hf_loader.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace orvex {
namespace hf {

static std::string read_file_str(const std::string& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return "";
    return std::string((std::istreambuf_iterator<char>(ifs)), {});
}

static bool extract_json_number(const std::string& json, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    char* endp = nullptr;
    out = std::strtod(json.c_str() + pos, &endp);
    return endp != json.c_str() + pos;
}

static bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    ++pos;
    size_t end = json.find('"', pos);
    if (end == std::string::npos) return false;
    out = json.substr(pos, end - pos);
    return true;
}

bool ModelConfig::load(const std::string& config_json_path) {
    std::string txt = read_file_str(config_json_path);
    if (txt.empty()) return false;
    extract_json_string(txt, "model_type", model_type);
    std::string scope = txt;
    size_t tc = txt.find("\"text_config\"");
    if (tc != std::string::npos) {
        size_t ob = txt.find('{', tc);
        if (ob != std::string::npos) {
            int depth = 0;
            size_t j = ob;
            do {
                if (txt[j] == '{') ++depth;
                else if (txt[j] == '}') --depth;
                ++j;
            } while (j < txt.size() && depth > 0);
            scope = txt.substr(ob, j - ob);
        }
    }
    double v = 0.0;
    if (extract_json_number(scope, "hidden_size", v)) hidden_size = static_cast<int>(v);
    if (extract_json_number(scope, "intermediate_size", v)) intermediate_size = static_cast<int>(v);
    if (extract_json_number(scope, "num_hidden_layers", v)) num_hidden_layers = static_cast<int>(v);
    if (extract_json_number(scope, "num_attention_heads", v)) num_attention_heads = static_cast<int>(v);
    if (extract_json_number(scope, "num_key_value_heads", v)) num_key_value_heads = static_cast<int>(v);
    else num_key_value_heads = num_attention_heads;
    if (extract_json_number(scope, "vocab_size", v)) vocab_size = static_cast<int>(v);
    if (extract_json_number(scope, "rms_norm_eps", v)) rms_norm_eps = static_cast<float>(v);
    if (extract_json_number(scope, "rope_theta", v)) rope_theta = static_cast<float>(v);
    return true;
}

void BPETokenizer::init_from_vocab_and_merges(
    const std::unordered_map<std::string, int32_t>& vocab,
    const std::vector<std::pair<std::string, std::string>>& merges) {
    token_to_id_ = vocab;
    id_to_token_.clear();
    for (const auto& kv : vocab) id_to_token_[kv.second] = kv.first;
    merge_ranks_.clear();
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_ranks_[merges[i].first + "\x01" + merges[i].second] = static_cast<int>(i);
    }
}

static std::string parse_str_at(const std::string& s, size_t& i) {
    while (i < s.size() && s[i] != '"') ++i;
    if (i >= s.size()) return "";
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            char c = s[i++];
            if (c == 'n') out.push_back('\n');
            else if (c == 't') out.push_back('\t');
            else if (c == 'r') out.push_back('\r');
            else out.push_back(c);
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

bool BPETokenizer::load(const std::string& tokenizer_json_path) {
    std::string txt = read_file_str(tokenizer_json_path);
    if (txt.empty()) return false;

    std::unordered_map<std::string, int32_t> vocab;
    size_t vpos = txt.find("\"vocab\"");
    if (vpos != std::string::npos) {
        size_t i = txt.find('{', vpos);
        if (i != std::string::npos) {
            ++i;
            while (i < txt.size()) {
                while (i < txt.size() && (txt[i] == ' ' || txt[i] == '\n' || txt[i] == '\r' || txt[i] == '\t' || txt[i] == ',')) ++i;
                if (i >= txt.size() || txt[i] == '}') break;
                std::string tok = parse_str_at(txt, i);
                while (i < txt.size() && txt[i] != ':') ++i;
                if (i < txt.size()) ++i;
                char* endp = nullptr;
                int32_t id = static_cast<int32_t>(std::strtol(txt.c_str() + i, &endp, 10));
                if (endp == txt.c_str() + i) break;
                i = static_cast<size_t>(endp - txt.c_str());
                vocab[tok] = id;
            }
        }
    }

    std::vector<std::pair<std::string, std::string>> merges;
    size_t mpos = txt.find("\"merges\"");
    if (mpos != std::string::npos) {
        size_t i = txt.find('[', mpos);
        if (i != std::string::npos) {
            ++i;
            while (i < txt.size()) {
                while (i < txt.size() && (txt[i] == ' ' || txt[i] == '\n' || txt[i] == '\r' || txt[i] == '\t' || txt[i] == ',')) ++i;
                if (i >= txt.size() || txt[i] == ']') break;
                if (txt[i] == '[') {
                    ++i;
                    std::string a = parse_str_at(txt, i);
                    std::string b = parse_str_at(txt, i);
                    while (i < txt.size() && txt[i] != ']') ++i;
                    if (i < txt.size() && txt[i] == ']') ++i;
                    if (!a.empty() && !b.empty()) merges.emplace_back(std::move(a), std::move(b));
                } else {
                    std::string entry = parse_str_at(txt, i);
                    size_t sp = entry.find(' ');
                    if (sp != std::string::npos) {
                        merges.emplace_back(entry.substr(0, sp), entry.substr(sp + 1));
                    }
                }
            }
        }
    }

    if (vocab.empty()) return false;
    init_from_vocab_and_merges(vocab, merges);
    return true;
}

std::vector<int32_t> BPETokenizer::encode(const std::string& text) const {
    std::vector<std::string> syms;
    syms.reserve(text.size());
    for (char c : text) syms.emplace_back(1, c);

    while (syms.size() >= 2) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_idx = syms.size();
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merge_ranks_.find(syms[i] + "\x01" + syms[i + 1]);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == syms.size()) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> ids;
    ids.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) ids.push_back(it->second);
        else if (!s.empty()) ids.push_back(static_cast<unsigned char>(s[0]));
    }
    return ids;
}

std::string BPETokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        auto it = id_to_token_.find(id);
        if (it != id_to_token_.end()) out += it->second;
    }
    return out;
}

bool load_pretrained_dir(const std::string& dir_path, LoadedModel& out,
                         bool requires_grad, bool persistent) {
    namespace fs = std::filesystem;
    if (!fs::exists(dir_path)) return false;
    out.config.load((fs::path(dir_path) / "config.json").string());
    out.weights.clear();

    std::vector<std::string> st_files;
    for (const auto& entry : fs::directory_iterator(dir_path)) {
        if (entry.path().extension() == ".safetensors") {
            st_files.push_back(entry.path().string());
        }
    }
    std::sort(st_files.begin(), st_files.end());
    if (st_files.empty()) return false;

    for (const auto& f : st_files) {
        io::SafetensorsFile sf;
        if (!sf.open(f)) return false;
        auto loaded = sf.load_all(requires_grad, persistent);
        for (auto& kv : loaded) out.weights[kv.first] = std::move(kv.second);
    }
    return !out.weights.empty();
}

}
}
