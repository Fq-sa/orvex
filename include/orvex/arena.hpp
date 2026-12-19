#pragma once

#include "abi.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace orvex {

class UnifiedArena {
public:
    static constexpr size_t kPageAlignment = 16384;
    static constexpr size_t kDefaultSlabBytes = 256ULL * 1024ULL * 1024ULL;

    explicit UnifiedArena(size_t slab_bytes = kDefaultSlabBytes);
    ~UnifiedArena();

    UnifiedArena(const UnifiedArena&) = delete;
    UnifiedArena& operator=(const UnifiedArena&) = delete;

    orvx_buffer_t allocate(size_t bytes, size_t align = 64);

    struct Checkpoint {
        size_t slab_index;
        size_t offset;
    };

    Checkpoint save() const;
    void restore(Checkpoint cp);
    void reset();

    size_t bytes_used() const;
    size_t bytes_capacity() const;

    struct SlabBinding {
        void* base_ptr = nullptr;
        void* metal_buffer = nullptr;
        size_t offset = 0;
        bool found = false;
    };

    SlabBinding resolve_binding(const orvx_buffer_t& buf) const;

private:
    struct Slab {
        void* base = nullptr;
        void* metal_buf = nullptr;
        size_t capacity = 0;
        size_t offset = 0;
    };

    void add_slab(size_t min_bytes);

    size_t slab_size_;
    std::vector<Slab> slabs_;
    size_t active_slab_ = 0;
};

UnifiedArena& persistent_arena();
UnifiedArena& scratch_arena();

}
