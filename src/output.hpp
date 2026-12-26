#pragma once

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace orvex::io {

// Write next to the destination. A failed write or flush must leave the
// previously usable checkpoint in place, including when resuming in-place.
class CheckpointOutput {
    std::string path_, temporary_;
    std::FILE* stream_ = nullptr;
public:
    explicit CheckpointOutput(const std::string& path)
        : path_(path), temporary_(path + ".tmp.XXXXXX") {
        namespace fs = std::filesystem;
        if (path.empty() || (fs::exists(path) && !fs::is_regular_file(path)))
            throw std::runtime_error("Invalid checkpoint path " + path);
        const int fd = ::mkstemp(temporary_.data());
        if (fd < 0) throw std::runtime_error("Cannot create checkpoint near " + path);
        stream_ = ::fdopen(fd, "wb");
        if (!stream_) {
            ::close(fd);
            std::remove(temporary_.c_str());
            throw std::runtime_error("Cannot write checkpoint " + path);
        }
    }
    CheckpointOutput(const CheckpointOutput&) = delete;
    CheckpointOutput& operator=(const CheckpointOutput&) = delete;
    ~CheckpointOutput() {
        if (stream_) std::fclose(stream_);
        if (!temporary_.empty()) std::remove(temporary_.c_str());
    }

    void write(const void* data, size_t size) {
        if (std::fwrite(data, 1, size, stream_) != size)
            throw std::runtime_error("Incomplete checkpoint " + path_);
    }
    void commit() {
        const int status = std::fclose(stream_);
        stream_ = nullptr;
        if (status || std::rename(temporary_.c_str(), path_.c_str()))
            throw std::runtime_error("Cannot finalize checkpoint " + path_);
        temporary_.clear();
    }
};

inline void protect_input(const std::filesystem::path& output, const std::filesystem::path& input) {
    namespace fs = std::filesystem;
    if (!output.empty() && !input.empty() && fs::exists(output) && fs::exists(input) &&
        fs::equivalent(input, output))
        throw std::invalid_argument("Output would overwrite an input file " + input.string());
}

}
