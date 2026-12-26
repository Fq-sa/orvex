#pragma once

#include <unistd.h>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

// Give each test process its own files, even when two builds run at once.
struct TestDirectory {
    std::string path;
    TestDirectory() : path((std::filesystem::temp_directory_path() / "orvex-XXXXXX").string()) {
        if (!mkdtemp(path.data())) throw std::runtime_error("Cannot create test directory");
    }
    ~TestDirectory() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TestDirectory(const TestDirectory&) = delete;
    TestDirectory& operator=(const TestDirectory&) = delete;
};
