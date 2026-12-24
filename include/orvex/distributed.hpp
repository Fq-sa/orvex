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
    bool init_multinode(int rank, int world_size, const std::string& next_host, int my_port, int next_port);
    void shutdown();

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    bool is_initialized() const { return initialized_; }

    bool all_reduce_sum(float* data, size_t count);
    bool all_reduce_avg(float* data, size_t count);
    bool all_gather(const float* local_shard, float* full_out, size_t shard_len);
    bool reduce_scatter_avg(const float* full_in, float* local_shard_out, size_t shard_len);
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

struct ShardedParam {
    std::vector<int64_t> full_shape;
    size_t full_numel = 0;
    size_t shard_len = 0;
    int step = 0;
    std::vector<float> weight_shard;
    std::vector<float> m_shard;
    std::vector<float> v_shard;
};

class FSDPZeRO3 {
public:
    FSDPZeRO3(ProcessGroup& pg, float lr = 1e-3f, float beta1 = 0.9f,
              float beta2 = 0.999f, float eps = 1e-8f, float weight_decay = 0.01f);

    size_t register_param(const std::vector<int64_t>& full_shape, const float* full_init_data);
    bool gather_param(size_t idx, float* full_out);
    bool reduce_scatter_and_step(size_t idx, const float* full_grad);
    size_t total_local_params() const;
    size_t total_full_params() const;
    const ShardedParam& param(size_t idx) const { return params_[idx]; }

private:
    ProcessGroup& pg_;
    float lr_;
    float beta1_;
    float beta2_;
    float eps_;
    float weight_decay_;
    std::vector<ShardedParam> params_;
};

class ColumnParallelLinear {
public:
    ColumnParallelLinear(ProcessGroup& pg, int in_dim, int out_dim, const float* full_weight_init = nullptr);
    void forward(const float* x, float* y_local, int batch_rows) const;
    int in_dim() const { return in_dim_; }
    int local_out_dim() const { return local_out_; }
    const std::vector<float>& local_weight() const { return w_local_; }

private:
    ProcessGroup& pg_;
    int in_dim_;
    int out_dim_;
    int local_out_;
    std::vector<float> w_local_;
};

class RowParallelLinear {
public:
    RowParallelLinear(ProcessGroup& pg, int in_dim, int out_dim, const float* full_weight_init = nullptr);
    bool forward(const float* x_local, float* y_full, int batch_rows);
    int local_in_dim() const { return local_in_; }
    int out_dim() const { return out_dim_; }
    const std::vector<float>& local_weight() const { return w_local_; }

private:
    ProcessGroup& pg_;
    int out_dim_;
    int local_in_;
    std::vector<float> w_local_;
};

}
}
