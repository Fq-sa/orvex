#include "orvex/arena.hpp"
#include "orvex/backends.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

namespace orvex {

static size_t align_up(size_t n, size_t align) {
    if (n > SIZE_MAX - (align - 1)) throw std::bad_alloc();
    return (n + align - 1) & ~(align - 1);
}

UnifiedArena::UnifiedArena(size_t slab_bytes)
    : slab_size_(align_up(slab_bytes, kPageAlignment)) {
    add_slab(slab_size_);
}

UnifiedArena::~UnifiedArena() {
    for (auto& s : slabs_) {
        if (s.metal_buf) {
            metal::release_metal_buffer(s.metal_buf);
            s.metal_buf = nullptr;
        }
        if (s.base) {
            std::free(s.base);
            s.base = nullptr;
        }
    }
}

void UnifiedArena::add_slab(size_t min_bytes) {
    size_t cap = align_up(std::max(slab_size_, min_bytes), kPageAlignment);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kPageAlignment, cap) != 0 || !ptr) {
        throw std::bad_alloc();
    }
    void* mtl_buf = nullptr;
    if (metal::is_available()) {
        mtl_buf = metal::wrap_zero_copy_buffer(ptr, cap);
    }
    Slab s;
    s.base = ptr;
    s.metal_buf = mtl_buf;
    s.capacity = cap;
    s.offset = 0;
    slabs_.push_back(s);
}

orvx_buffer_t UnifiedArena::allocate(size_t bytes, size_t align) {
    if (bytes == 0) bytes = 64;
    if (align == 0 || (align & (align - 1)) || align > kPageAlignment)
        throw std::invalid_argument("Arena alignment must be a power of two up to 16 KiB");
    if (align < 64) align = 64;
    if (bytes > SIZE_MAX - align) throw std::bad_alloc();

    while (true) {
        Slab& cur = slabs_[active_slab_];
        size_t aligned_off = align_up(cur.offset, align);
        if (aligned_off <= cur.capacity && bytes <= cur.capacity - aligned_off) {
            cur.offset = aligned_off + bytes;
            orvx_buffer_t buf{};
            buf.host_ptr = static_cast<uint8_t*>(cur.base) + aligned_off;
            buf.device_handle = cur.metal_buf;
            buf.size_bytes = bytes;
            buf.capacity_bytes = cur.capacity;
            buf.arena_id = static_cast<uint32_t>(active_slab_);
            buf.owns_memory = 0;
            return buf;
        }
        if (active_slab_ + 1 < slabs_.size()) {
            ++active_slab_;
            slabs_[active_slab_].offset = 0;
        } else {
            // New slabs start at a page boundary, already aligned.
            add_slab(bytes);
            active_slab_ = slabs_.size() - 1;
        }
    }
}

UnifiedArena::Checkpoint UnifiedArena::save() const {
    return Checkpoint{active_slab_, slabs_[active_slab_].offset};
}

void UnifiedArena::restore(Checkpoint cp) {
    if (cp.slab_index >= slabs_.size() || cp.offset > slabs_[cp.slab_index].capacity)
        throw std::invalid_argument("Invalid arena checkpoint");
    // allocate() clears a later slab on entry, so restore never needs to scan it.
    active_slab_ = cp.slab_index;
    slabs_[active_slab_].offset = cp.offset;
}

void UnifiedArena::reset() {
    restore({0, 0});
}

size_t UnifiedArena::bytes_used() const {
    size_t total = 0;
    for (size_t i = 0; i <= active_slab_ && i < slabs_.size(); ++i) total += slabs_[i].offset;
    return total;
}

size_t UnifiedArena::bytes_capacity() const {
    size_t total = 0;
    for (const auto& s : slabs_) total += s.capacity;
    return total;
}

UnifiedArena::SlabBinding UnifiedArena::resolve_binding(const orvx_buffer_t& buf) const {
    for (const auto& s : slabs_) {
        auto base = reinterpret_cast<uintptr_t>(s.base);
        auto ptr = reinterpret_cast<uintptr_t>(buf.host_ptr);
        if (ptr >= base && ptr < base + s.capacity) {
            return SlabBinding{s.base, s.metal_buf, static_cast<size_t>(ptr - base), true};
        }
    }
    return SlabBinding{nullptr, nullptr, 0, false};
}

UnifiedArena& persistent_arena() {
    static UnifiedArena arena(2ULL * 1024ULL * 1024ULL);
    return arena;
}

UnifiedArena& scratch_arena() {
    static UnifiedArena arena(2ULL * 1024ULL * 1024ULL);
    return arena;
}

}
