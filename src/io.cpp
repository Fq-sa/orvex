#include "output.hpp"
#include "orvex/io.hpp"
#include "json.hpp"
#include <iomanip>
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

static size_t tensor_bytes(const TensorMeta& m) {
    size_t bytes = m.dtype == "F32" ? 4 : (m.dtype == "F16" || m.dtype == "BF16") ? 2 : 0;
    if (!bytes) throw std::invalid_argument("Unsupported tensor dtype");
    for (auto extent : m.shape) {
        if (extent <= 0 || static_cast<uint64_t>(extent) > SIZE_MAX / bytes)
            throw std::invalid_argument("Invalid tensor size");
        bytes *= extent;
    }
    return bytes;
}

bool SafetensorsFile::open(const std::string& file_path) try {
    *this = {};
    std::ifstream in(file_path, std::ios::binary | std::ios::ate);
    auto size = in.tellg();
    if (size < 10) return false;
    in.seekg(0);
    uint64_t hlen = 0;
    if (!in.read(reinterpret_cast<char*>(&hlen), 8) || hlen > (100ULL << 20) ||
        hlen > static_cast<uint64_t>(size) - 8) return false;
    std::string header(hlen, '\0');
    if (!in.read(header.data(), hlen)) return false;
    auto doc = json::Parser(header).object();
    decltype(tensors) parsed;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& [name, obj] : doc.fields) {
        if (name == "__metadata__") {
            if (obj.type != '{') return false;
            for (const auto& field : obj.fields) field.second.string();
            continue;
        }
        TensorMeta m;
        m.name = name;
        m.dtype = obj.at("dtype").string();
        m.shape = obj.at("shape").shape();
        const auto& offsets = obj.at("data_offsets").array();
        if (offsets.size() != 2) return false;
        m.data_offset_start = offsets[0].integer<uint64_t>();
        m.data_offset_end = offsets[1].integer<uint64_t>();
        if (m.data_offset_end < m.data_offset_start ||
            m.data_offset_end - m.data_offset_start != tensor_bytes(m)) return false;
        ranges.emplace_back(m.data_offset_start, m.data_offset_end);
        parsed.emplace(name, std::move(m));
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t end = 0;
    for (auto [from, to] : ranges) {
        if (from != end) return false;
        end = to;
    }
    if (end != static_cast<uint64_t>(size) - 8 - hlen) return false;
    tensors = std::move(parsed);
    header_bytes = hlen;
    path = file_path;
    return true;
} catch (const std::exception&) { return false; }

namespace {
struct Mapping {
    void* ptr;
    size_t size;
    explicit Mapping(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) {
            ::close(fd);
            throw std::runtime_error("Invalid file size");
        }
        size = static_cast<size_t>(st.st_size);
        ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed");
    }
    ~Mapping() { munmap(ptr, size); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;

    Tensor load(const TensorMeta& m, uint64_t header, bool grad, bool persistent) const {
        if (header > size - 8 || m.data_offset_end > size - 8 - header ||
            m.data_offset_end < m.data_offset_start || m.data_offset_end - m.data_offset_start != tensor_bytes(m))
            throw std::runtime_error("Invalid tensor payload: " + m.name);
        auto* base = static_cast<const uint8_t*>(ptr) + 8 + header + m.data_offset_start;
        Tensor t = Tensor::empty(m.shape, grad, persistent);
        if (m.dtype == "F32") std::memcpy(t.data(), base, t.numel() * sizeof(float));
        else {
            const bool bf = m.dtype == "BF16";
            for (size_t i = 0; i < t.numel(); ++i) {
                uint16_t h;
                std::memcpy(&h, base + i * 2, 2);
                t.data()[i] = bf ? bf16_to_f32(h) : f16_to_f32(h);
            }
        }
        return t;
    }
};
}

Tensor SafetensorsFile::load_tensor(const std::string& name, bool requires_grad, bool persistent) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("Tensor not found in safetensors: " + name);
    return Mapping(path).load(it->second, header_bytes, requires_grad, persistent);
}

std::unordered_map<std::string, Tensor> SafetensorsFile::load_all(bool requires_grad, bool persistent) const {
    Mapping file(path);
    std::unordered_map<std::string, Tensor> out;
    for (const auto& [name, meta] : tensors)
        out.emplace(name, file.load(meta, header_bytes, requires_grad, persistent));
    return out;
}

// Check the entire adapter before changing any existing parameters.
bool load_weights(const std::string& path, const std::unordered_map<std::string, Tensor>& expected) {
    SafetensorsFile file;
    if (expected.empty() || !file.open(path) || file.tensors.size() != expected.size()) return false;
    for (const auto& [name, t] : expected) {
        auto it = file.tensors.find(name);
        if (it == file.tensors.end() || it->second.shape != t.shape()) return false;
    }
    auto cp = scratch_arena().save();
    try {
        auto loaded = file.load_all(false, false);
        for (auto [name, t] : expected)
            std::memcpy(t.data(), loaded.at(name).data(), t.numel() * sizeof(float));
    } catch (...) {
        scratch_arena().restore(cp);
        throw;
    }
    scratch_arena().restore(cp);
    return true;
}

bool save_safetensors(const std::string& file_path,
                      const std::unordered_map<std::string, Tensor>& tensors) try {
    if (tensors.empty()) return false;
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
        if (!t.impl() || !t.data()) return false;
        uint64_t bytes = t.numel() * sizeof(float);
        if (idx > 0) hdr << ",";
        if (name == "__metadata__" || std::any_of(name.begin(), name.end(), [](unsigned char c) { return c < 32; })) return false;
        hdr << std::quoted(name) << ":{\"dtype\":\"F32\",\"shape\":[";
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

    CheckpointOutput ofs(file_path);
    uint64_t hlen = hstr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& name : keys) {
        const auto& t = tensors.at(name);
        ofs.write(reinterpret_cast<const char*>(t.data()), static_cast<std::streamsize>(t.numel() * sizeof(float)));
    }
    ofs.commit();
    return true;
} catch (const std::exception&) { return false; }

static bool skip_gguf_value(std::ifstream& ifs, uint32_t vtype, int depth = 0) {
    if (depth > 32) return false;
    switch (vtype) {
        case 0: case 1: case 7: ifs.seekg(1, std::ios::cur); return ifs.good();
        case 2: case 3: ifs.seekg(2, std::ios::cur); return ifs.good();
        case 4: case 5: case 6: ifs.seekg(4, std::ios::cur); return ifs.good();
        case 10: case 11: case 12: ifs.seekg(8, std::ios::cur); return ifs.good();
        case 8: {
            uint64_t len = 0;
            ifs.read(reinterpret_cast<char*>(&len), 8);
            if (!ifs || len > INT64_MAX) return false;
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
                if (!skip_gguf_value(ifs, elem_type, depth + 1)) return false;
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
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    auto size = ifs.tellg();
    ifs.seekg(0);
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
        if (!ifs || klen > INT64_MAX) return false;
        ifs.seekg(static_cast<std::streamoff>(klen), std::ios::cur);
        uint32_t vtype = 0;
        ifs.read(reinterpret_cast<char*>(&vtype), 4);
        if (!ifs || !skip_gguf_value(ifs, vtype) || ifs.tellg() > size) return false;
    }

    tensors.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count, 65536ULL)));
    for (uint64_t t = 0; t < tensor_count; ++t) {
        uint64_t nlen = 0;
        ifs.read(reinterpret_cast<char*>(&nlen), 8);
        if (!ifs || nlen > 4096) return false;
        GgufTensorInfo info;
        info.name.resize(static_cast<size_t>(nlen));
        ifs.read(info.name.data(), static_cast<std::streamsize>(nlen));
        uint32_t ndims = 0;
        ifs.read(reinterpret_cast<char*>(&ndims), 4);
        if (!ifs || ndims == 0 || ndims > 16) return false;
        info.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            ifs.read(reinterpret_cast<char*>(&info.dims[d]), 8);
        }
        ifs.read(reinterpret_cast<char*>(&info.ggml_type), 4);
        ifs.read(reinterpret_cast<char*>(&info.offset), 8);
        if (!ifs) return false;
        tensors.push_back(std::move(info));
    }
    return true;
}

}
}
