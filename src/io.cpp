#include "orvex/io.hpp"
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace orvex {
namespace io {

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            exp++; mant &= ~0x0400u;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

static std::string parse_json_string(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return "";
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            out.push_back(s[i++]);
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

static int64_t parse_json_int(const std::string& s, size_t& i) {
    skip_ws(s, i);
    bool neg = false;
    if (i < s.size() && s[i] == '-') { neg = true; ++i; }
    int64_t val = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        val = val * 10 + (s[i++] - '0');
    }
    return neg ? -val : val;
}

static void skip_json_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { parse_json_string(s, i); return; }
    if (s[i] == '{') {
        int depth = 0;
        do {
            if (s[i] == '"') { parse_json_string(s, i); continue; }
            if (s[i] == '{') ++depth;
            else if (s[i] == '}') --depth;
            ++i;
        } while (i < s.size() && depth > 0);
        return;
    }
    if (s[i] == '[') {
        int depth = 0;
        do {
            if (s[i] == '"') { parse_json_string(s, i); continue; }
            if (s[i] == '[') ++depth;
            else if (s[i] == ']') --depth;
            ++i;
        } while (i < s.size() && depth > 0);
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
}

bool SafetensorsFile::open(const std::string& file_path) {
    path = file_path;
    tensors.clear();
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) return false;
    uint64_t hlen = 0;
    ifs.read(reinterpret_cast<char*>(&hlen), 8);
    if (!ifs || hlen == 0 || hlen > (128ULL << 20)) return false;
    header_bytes = hlen;
    std::string hdr(hlen, '\0');
    ifs.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (!ifs) return false;

    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') return false;
    ++i;

    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] == '}') break;
        std::string key = parse_json_string(hdr, i);
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ':') ++i;
        skip_ws(hdr, i);

        if (key == "__metadata__") {
            skip_json_value(hdr, i);
        } else if (i < hdr.size() && hdr[i] == '{') {
            ++i;
            TensorMeta meta;
            meta.name = key;
            while (i < hdr.size()) {
                skip_ws(hdr, i);
                if (i >= hdr.size() || hdr[i] == '}') { ++i; break; }
                std::string field = parse_json_string(hdr, i);
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ':') ++i;
                skip_ws(hdr, i);
                if (field == "dtype") {
                    meta.dtype = parse_json_string(hdr, i);
                } else if (field == "shape" && i < hdr.size() && hdr[i] == '[') {
                    ++i;
                    while (i < hdr.size()) {
                        skip_ws(hdr, i);
                        if (hdr[i] == ']') { ++i; break; }
                        meta.shape.push_back(parse_json_int(hdr, i));
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (field == "data_offsets" && i < hdr.size() && hdr[i] == '[') {
                    ++i;
                    meta.data_offset_start = static_cast<uint64_t>(parse_json_int(hdr, i));
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == ',') ++i;
                    meta.data_offset_end = static_cast<uint64_t>(parse_json_int(hdr, i));
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == ']') ++i;
                } else {
                    skip_json_value(hdr, i);
                }
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            tensors[meta.name] = std::move(meta);
        } else {
            skip_json_value(hdr, i);
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return true;
}

Tensor SafetensorsFile::load_tensor(const std::string& name, bool requires_grad, bool persistent) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("Tensor not found in safetensors: " + name);
    const auto& m = it->second;

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open safetensors file");
    struct stat st{};
    fstat(fd, &st);
    size_t file_sz = static_cast<size_t>(st.st_size);
    void* mapped = mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed");

    const uint8_t* base = static_cast<const uint8_t*>(mapped) + 8 + header_bytes + m.data_offset_start;
    Tensor t = Tensor::empty(m.shape, requires_grad, persistent);
    size_t n = t.numel();

    if (m.dtype == "F32") {
        std::memcpy(t.data(), base, n * sizeof(float));
    } else if (m.dtype == "F16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base);
        for (size_t k = 0; k < n; ++k) t.data()[k] = f16_to_f32(src[k]);
    } else if (m.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base);
        for (size_t k = 0; k < n; ++k) t.data()[k] = bf16_to_f32(src[k]);
    } else {
        munmap(mapped, file_sz);
        throw std::runtime_error("Unsupported safetensors dtype: " + m.dtype);
    }

    munmap(mapped, file_sz);
    return t;
}

std::unordered_map<std::string, Tensor> SafetensorsFile::load_all(bool requires_grad, bool persistent) const {
    std::unordered_map<std::string, Tensor> out;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open safetensors file");
    struct stat st{};
    fstat(fd, &st);
    size_t file_sz = static_cast<size_t>(st.st_size);
    void* mapped = mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) throw std::runtime_error("mmap failed");

    for (const auto& kv : tensors) {
        const auto& m = kv.second;
        const uint8_t* base = static_cast<const uint8_t*>(mapped) + 8 + header_bytes + m.data_offset_start;
        Tensor t = Tensor::empty(m.shape, requires_grad, persistent);
        size_t n = t.numel();
        if (m.dtype == "F32") {
            std::memcpy(t.data(), base, n * sizeof(float));
        } else if (m.dtype == "F16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(base);
            for (size_t k = 0; k < n; ++k) t.data()[k] = f16_to_f32(src[k]);
        } else if (m.dtype == "BF16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(base);
            for (size_t k = 0; k < n; ++k) t.data()[k] = bf16_to_f32(src[k]);
        } else {
            munmap(mapped, file_sz);
            throw std::runtime_error("Unsupported safetensors dtype: " + m.dtype);
        }
        out[kv.first] = std::move(t);
    }
    munmap(mapped, file_sz);
    return out;
}

bool save_safetensors(const std::string& file_path,
                      const std::unordered_map<std::string, Tensor>& tensors) {
    std::vector<std::string> keys;
    keys.reserve(tensors.size());
    for (const auto& kv : tensors) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());

    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (size_t idx = 0; idx < keys.size(); ++idx) {
        const auto& name = keys[idx];
        const auto& t = tensors.at(name);
        uint64_t bytes = t.numel() * sizeof(float);
        if (idx > 0) hdr << ",";
        hdr << "\"" << name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < t.shape().size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << t.shape()[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
        offset += bytes;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() & 7) != 0) hstr.push_back(' ');

    std::ofstream ofs(file_path, std::ios::binary);
    if (!ofs) return false;
    uint64_t hlen = hstr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& name : keys) {
        const auto& t = tensors.at(name);
        ofs.write(reinterpret_cast<const char*>(t.data()), static_cast<std::streamsize>(t.numel() * sizeof(float)));
    }
    return ofs.good();
}

static bool skip_gguf_value(std::ifstream& ifs, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: ifs.seekg(1, std::ios::cur); return ifs.good();
        case 2: case 3: ifs.seekg(2, std::ios::cur); return ifs.good();
        case 4: case 5: case 6: ifs.seekg(4, std::ios::cur); return ifs.good();
        case 10: case 11: case 12: ifs.seekg(8, std::ios::cur); return ifs.good();
        case 8: {
            uint64_t len = 0;
            ifs.read(reinterpret_cast<char*>(&len), 8);
            if (!ifs) return false;
            ifs.seekg(static_cast<std::streamoff>(len), std::ios::cur);
            return ifs.good();
        }
        case 9: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            ifs.read(reinterpret_cast<char*>(&elem_type), 4);
            ifs.read(reinterpret_cast<char*>(&count), 8);
            if (!ifs) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_value(ifs, elem_type)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

bool GgufFile::inspect(const std::string& file_path) {
    path = file_path;
    tensors.clear();
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs) return false;
    char magic[4]{};
    ifs.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) return false;
    ifs.read(reinterpret_cast<char*>(&version), 4);
    ifs.read(reinterpret_cast<char*>(&tensor_count), 8);
    ifs.read(reinterpret_cast<char*>(&kv_count), 8);
    if (!ifs.good() || (version != 2 && version != 3)) return false;

    for (uint64_t i = 0; i < kv_count; ++i) {
        uint64_t klen = 0;
        ifs.read(reinterpret_cast<char*>(&klen), 8);
        if (!ifs) return true;
        ifs.seekg(static_cast<std::streamoff>(klen), std::ios::cur);
        uint32_t vtype = 0;
        ifs.read(reinterpret_cast<char*>(&vtype), 4);
        if (!ifs || !skip_gguf_value(ifs, vtype)) return true;
    }

    tensors.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count, 65536ULL)));
    for (uint64_t t = 0; t < tensor_count; ++t) {
        uint64_t nlen = 0;
        ifs.read(reinterpret_cast<char*>(&nlen), 8);
        if (!ifs || nlen > 4096) break;
        GgufTensorInfo info;
        info.name.resize(static_cast<size_t>(nlen));
        ifs.read(info.name.data(), static_cast<std::streamsize>(nlen));
        uint32_t ndims = 0;
        ifs.read(reinterpret_cast<char*>(&ndims), 4);
        if (!ifs || ndims > 16) break;
        info.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            ifs.read(reinterpret_cast<char*>(&info.dims[d]), 8);
        }
        ifs.read(reinterpret_cast<char*>(&info.ggml_type), 4);
        ifs.read(reinterpret_cast<char*>(&info.offset), 8);
        if (!ifs) break;
        tensors.push_back(std::move(info));
    }
    return true;
}

}
}
