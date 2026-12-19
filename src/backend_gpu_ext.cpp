#include "orvex/backends.hpp"
#include <cstdio>
#include <dlfcn.h>

namespace orvex {

namespace cuda {

static void* load_cuda_driver() {
    static void* handle = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!handle) handle = dlopen("libcuda.so", RTLD_LAZY);
    return handle;
}

bool is_available() {
    void* h = load_cuda_driver();
    if (!h) return false;
    using cuInit_t = int (*)(unsigned int);
    auto fn = reinterpret_cast<cuInit_t>(dlsym(h, "cuInit"));
    return fn && (fn(0) == 0);
}

orvx_device_info_t device_info() {
    orvx_device_info_t info{};
    info.backend = ORVX_BACKEND_CUDA;
    if (is_available()) {
        std::snprintf(info.name, sizeof(info.name), "NVIDIA CUDA Driver (Dynamic PTX)");
    }
    return info;
}

}

namespace hip {

static void* load_hip_runtime() {
    static void* handle = dlopen("libamdhip64.so", RTLD_LAZY);
    return handle;
}

bool is_available() {
    return load_hip_runtime() != nullptr;
}

orvx_device_info_t device_info() {
    orvx_device_info_t info{};
    info.backend = ORVX_BACKEND_HIP;
    if (is_available()) {
        std::snprintf(info.name, sizeof(info.name), "AMD ROCm HIP Runtime (Dynamic)");
    }
    return info;
}

}

}
