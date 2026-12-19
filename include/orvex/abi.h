#ifndef ORVEX_ABI_H
#define ORVEX_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum orvx_status_t {
    ORVX_OK = 0,
    ORVX_ERR_INVALID = -1,
    ORVX_ERR_OOM = -2,
    ORVX_ERR_NO_DEVICE = -3,
    ORVX_ERR_COMPILE = -4,
    ORVX_ERR_EXEC = -5
} orvx_status_t;

typedef enum orvx_backend_t {
    ORVX_BACKEND_AUTO = 0,
    ORVX_BACKEND_CPU = 1,
    ORVX_BACKEND_METAL = 2,
    ORVX_BACKEND_CUDA = 3,
    ORVX_BACKEND_HIP = 4,
    ORVX_BACKEND_WGSL = 5
} orvx_backend_t;

typedef struct orvx_device_info_t {
    orvx_backend_t backend;
    char name[128];
    uint64_t memory_bytes;
    uint32_t compute_units;
    double peak_fp32_gflops;
    double bandwidth_gbps;
    int zero_copy;
} orvx_device_info_t;

typedef struct orvx_buffer_t {
    void* host_ptr;
    void* device_handle;
    size_t size_bytes;
    size_t capacity_bytes;
    uint32_t arena_id;
    int owns_memory;
} orvx_buffer_t;

#ifdef __cplusplus
}
#endif

#endif
