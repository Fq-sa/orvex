#pragma once

#include "tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace orvex {
namespace dist {

class ProcessGroup {
public:
    ProcessGroup() = default;
    ~ProcessGroup();

    ProcessGroup(const ProcessGroup&) = delete;
    ProcessGroup& operator=(const ProcessGroup&) = delete;

    bool init(int rank, int world_size, const std::string& host, int base_port);
    void shutdown();

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    bool is_initialized() const { return initialized_; }

    bool all_reduce_sum(float* data, size_t count);
    bool all_reduce_avg(float* data, size_t count);
    bool broadcast(float* data, size_t count, int root = 0);
    bool barrier();

    bool sync_gradients(std::vector<Tensor>& params);

private:
    bool send_all(int fd, const void* buf, size_t bytes);
    bool recv_all(int fd, void* buf, size_t bytes);
    bool exchange_ring(const void* send_buf, size_t send_bytes, void* recv_buf, size_t recv_bytes);

    int rank_ = 0;
    int world_size_ = 1;
    bool initialized_ = false;
    int send_fd_ = -1;
    int recv_fd_ = -1;
};

}
}
