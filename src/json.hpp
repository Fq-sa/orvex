#pragma once

#include <string_view>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace orvex::json {

// Keep numeric lexemes intact. Tensor offsets must not round through a double.
struct Value {
    char type = 0;
    std::string text;
    std::unordered_map<std::string, Value> fields;
    std::vector<Value> items;

    const Value& at(const std::string& key) const { return fields.at(key); }
    const std::string& string() const {
        if (type != '"') throw std::invalid_argument("Expected JSON string");
        return text;
    }
    const std::vector<Value>& array() const {
        if (type != '[') throw std::invalid_argument("Expected JSON array");
        return items;
    }
    template<class T> T integer() const {
        T result{};
        auto end = text.data() + text.size();
        auto parsed = std::from_chars(text.data(), end, result);
        if (type != '#' || parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::invalid_argument("Expected JSON integer in range");
        return result;
    }
    float positive_float() const {
        if (type != '#') throw std::invalid_argument("Expected JSON number");
        float x = std::stof(text);
        if (!std::isfinite(x) || x <= 0) throw std::invalid_argument("Expected positive number");
        return x;
    }
    std::vector<int64_t> shape() const {
        std::vector<int64_t> dims;
        for (const auto& d : array()) {
            int n = d.integer<int>();
            if (n <= 0) throw std::invalid_argument("Invalid tensor dimension");
            dims.push_back(n);
        }
        return dims;
    }
};

inline void append_utf8(std::string& result, unsigned cp) {
    if (cp < 128) { result += static_cast<char>(cp); return; }
    if (cp < 2048) result += static_cast<char>(0xc0 | (cp >> 6));
    else {
        if (cp < 65536) result += static_cast<char>(0xe0 | (cp >> 12));
        else {
            result += static_cast<char>(0xf0 | (cp >> 18));
            result += static_cast<char>(0x80 | ((cp >> 12) & 63));
        }
        result += static_cast<char>(0x80 | ((cp >> 6) & 63));
    }
    result += static_cast<char>(0x80 | (cp & 63));
}

class Parser {
    const std::string& s;
    size_t pos = 0;
    static void require(bool ok) { if (!ok) throw std::invalid_argument("Invalid JSON metadata"); }
    char peek() const { return pos < s.size() ? s[pos] : 0; }
    bool take(char c) { if (peek() != c) return false; ++pos; return true; }
    void space() { while (take(' ') || take('\n') || take('\r') || take('\t')) {} }
    unsigned hex4() {
        require(s.size() - pos >= 4);
        unsigned u = 0;
        const char* p = s.data() + pos;
        require(std::from_chars(p, p + 4, u, 16).ptr == p + 4);
        pos += 4;
        return u;
    }
    std::string string() {
        require(take('"'));
        std::string out;
        while (!take('"')) {
            require(static_cast<unsigned char>(peek()) >= 32);
            if (!take('\\')) { out += s[pos++]; continue; }
            if (take('u')) {
                unsigned cp = hex4();
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    require(take('\\') && take('u'));
                    unsigned lo = hex4();
                    require(lo >= 0xdc00 && lo <= 0xdfff);
                    cp = 0x10000 + ((cp - 0xd800) << 10) + lo - 0xdc00;
                }
                require(cp < 0xd800 || cp > 0xdfff);
                append_utf8(out, cp);
            } else {
                auto i = std::string_view("\"\\/bfnrt").find(peek());
                require(i != std::string_view::npos);
                out += "\"\\/\b\f\n\r\t"[i];
                ++pos;
            }
        }
        return out;
    }
    void digits() {
        size_t start = pos;
        while (peek() >= '0' && peek() <= '9') ++pos;
        require(pos > start);
    }
    Value value(int depth) {
        require(depth < 64);
        space();
        Value v;
        v.type = peek();
        if (take('{')) {
            space();
            if (take('}')) return v;
            do {
                space();
                auto key = string();
                space();
                require(take(':'));
                require(v.fields.emplace(std::move(key), value(depth + 1)).second);
                space();
            } while (take(','));
            require(take('}'));
        } else if (take('[')) {
            space();
            if (take(']')) return v;
            do {
                v.items.push_back(value(depth + 1));
                space();
            } while (take(','));
            require(take(']'));
        } else if (peek() == '"') v.text = string();
        else if (peek() == 't' || peek() == 'f' || peek() == 'n') {
            v.text = peek() == 't' ? "true" : peek() == 'f' ? "false" : "null";
            require(s.compare(pos, v.text.size(), v.text) == 0);
            pos += v.text.size();
        } else {
            v.type = '#';
            auto start = pos;
            take('-');
            if (!take('0')) digits();
            if (take('.')) digits();
            if (take('e') || take('E')) { if (!take('-')) take('+'); digits(); }
            v.text = s.substr(start, pos - start);
        }
        return v;
    }
public:
    explicit Parser(const std::string& data) : s(data) {}
    Value object() {
        Value v = value(0);
        space();
        require(pos == s.size() && v.type == '{');
        return v;
    }
};

inline Value read(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto size = file.tellg();
    if (size <= 0 || size > (128 << 20)) throw std::runtime_error("Invalid JSON file: " + path);
    std::string data(static_cast<size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(data.data(), size)) throw std::runtime_error("Cannot read " + path);
    return Parser(data).object();
}

} // namespace orvex::json
