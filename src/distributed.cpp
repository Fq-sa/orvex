#include "orvex/distributed.hpp"
#include "orvex/backends.hpp"
#include <arpa/inet.h>
#include <chrono>
#include <cerrno>
#include <poll.h>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace orvex {
namespace dist {

ProcessGroup::~ProcessGroup() {
    shutdown();
}

void ProcessGroup::shutdown() {
    if (send_fd_ >= 0) { ::close(send_fd_); send_fd_ = -1; }
    if (recv_fd_ >= 0) { ::close(recv_fd_); recv_fd_ = -1; }
    initialized_ = false;
}

static int create_listener(int port, bool local) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(local ? INADDR_LOOPBACK : INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return -1;
    }
    if (::listen(fd, 8) < 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static int connect_retry(const std::string& host, int port, int max_retries = 100) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) return -1;

    for (int i = 0; i < max_retries; ++i) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        int flag = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
#ifdef SO_NOSIGPIPE
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &flag, sizeof(flag));
#endif
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            return fd;
        }
        ::close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return -1;
}

bool ProcessGroup::init(int rank, int world_size, const std::string& host, int base_port) {
    if (world_size < 1 || rank < 0 || rank >= world_size || base_port < 1 || world_size > 65536 - base_port)
        return false;
    int my_port = base_port + rank;
    int next_rank = (rank + 1) % std::max(1, world_size);
    int next_port = base_port + next_rank;
    return init_multinode(rank, world_size, host, my_port, next_port);
}

bool ProcessGroup::init_multinode(int rank, int world_size, const std::string& next_host, int my_port, int next_port) {
    if (world_size <= 0 || rank < 0 || rank >= world_size || my_port < 1 || my_port > 65535 ||
        next_port < 1 || next_port > 65535) return false;
    shutdown();
    rank_ = rank;
    world_size_ = world_size;
    if (world_size <= 1) {
        initialized_ = true;
        return true;
    }

    int listen_fd = create_listener(my_port, next_host == "127.0.0.1");
    if (listen_fd < 0) return false;
    // listen() queues the incoming peer while we connect. Do not wait
    // indefinitely in accept if the previous rank never arrives.
    send_fd_ = connect_retry(next_host, next_port);
    pollfd listener{listen_fd, POLLIN, 0};
    if (send_fd_ >= 0 && ::poll(&listener, 1, 5000) > 0 && (listener.revents & POLLIN)) {
        recv_fd_ = ::accept(listen_fd, nullptr, nullptr);
        int flag = 1;
        if (recv_fd_ >= 0) setsockopt(recv_fd_, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
    }
    ::close(listen_fd);

    if (send_fd_ < 0 || recv_fd_ < 0) {
        shutdown();
        return false;
    }
    initialized_ = true;
    return true;
}

bool ProcessGroup::send_all(int fd, const void* buf, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
#ifdef MSG_NOSIGNAL
    constexpr int flags = MSG_NOSIGNAL;
#else
    constexpr int flags = 0;
#endif
    size_t sent = 0;
    while (sent < bytes) {
        ssize_t n = ::send(fd, p + sent, bytes - sent, flags);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool ProcessGroup::recv_all(int fd, void* buf, size_t bytes) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < bytes) {
        ssize_t n = ::recv(fd, p + got, bytes - got, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

bool ProcessGroup::exchange_ring(const void* send_buf, size_t send_bytes, void* recv_buf, size_t recv_bytes) {
    bool send_ok = false;
    std::thread sth([&]() {
        send_ok = send_all(send_fd_, send_buf, send_bytes);
    });
    bool recv_ok = recv_all(recv_fd_, recv_buf, recv_bytes);
    sth.join();
    return send_ok && recv_ok;
}

bool ProcessGroup::all_reduce_sum(float* data, size_t count) {
    if (!initialized_ || (!data && count)) return false;
    if (world_size_ <= 1 || count == 0) return true;

    std::vector<size_t> offsets(world_size_ + 1, 0);
    size_t base = count / static_cast<size_t>(world_size_);
    size_t rem = count % static_cast<size_t>(world_size_);
    for (int i = 0; i < world_size_; ++i) {
        offsets[i + 1] = offsets[i] + base + (static_cast<size_t>(i) < rem ? 1 : 0);
    }

    size_t max_chunk = base + 1;
    std::vector<float> recv_buf(max_chunk);

    for (int step = 0; step < world_size_ - 1; ++step) {
        int send_chunk = (rank_ - step + world_size_) % world_size_;
        int recv_chunk = (rank_ - step - 1 + world_size_) % world_size_;
        size_t s_cnt = offsets[send_chunk + 1] - offsets[send_chunk];
        size_t r_cnt = offsets[recv_chunk + 1] - offsets[recv_chunk];
        if (!exchange_ring(data + offsets[send_chunk], s_cnt * sizeof(float),
                           recv_buf.data(), r_cnt * sizeof(float))) {
            return false;
        }
        float* dst = data + offsets[recv_chunk];
        for (size_t i = 0; i < r_cnt; ++i) dst[i] += recv_buf[i];
    }

    for (int step = 0; step < world_size_ - 1; ++step) {
        int send_chunk = (rank_ - step + 1 + world_size_) % world_size_;
        int recv_chunk = (rank_ - step + world_size_) % world_size_;
        size_t s_cnt = offsets[send_chunk + 1] - offsets[send_chunk];
        size_t r_cnt = offsets[recv_chunk + 1] - offsets[recv_chunk];
        if (!exchange_ring(data + offsets[send_chunk], s_cnt * sizeof(float),
                           data + offsets[recv_chunk], r_cnt * sizeof(float))) {
            return false;
        }
    }
    return true;
}

bool ProcessGroup::all_reduce_avg(float* data, size_t count) {
    if (!all_reduce_sum(data, count)) return false;
    float inv = 1.0f / static_cast<float>(world_size_);
    for (size_t i = 0; i < count; ++i) data[i] *= inv;
    return true;
}

bool ProcessGroup::broadcast(float* data, size_t count, int root) {
    if (root < 0 || root >= world_size_) return false;
    if (!initialized_ || (!data && count)) return false;
    if (world_size_ <= 1 || count == 0) return true;
    if (rank_ != root) {
        std::memset(data, 0, count * sizeof(float));
    }
    return all_reduce_sum(data, count);
}

bool ProcessGroup::barrier() {
    float token = 1.0f;
    return all_reduce_sum(&token, 1);
}

bool ProcessGroup::sync_gradients(std::vector<Tensor>& params) {
    if (!initialized_) return false;
    if (world_size_ <= 1) return true;
    for (auto& p : params) {
        // Every rank must participate even when its local gradient is zero.
        if (!all_reduce_avg(p.grad(), p.numel())) return false;
    }
    return true;
}

bool ProcessGroup::all_gather(const float* local_shard, float* full_out, size_t shard_len) {
    if (!initialized_ || ((!local_shard || !full_out) && shard_len)) return false;
    if (!shard_len) return true;
    std::memcpy(full_out + static_cast<size_t>(rank_) * shard_len, local_shard, shard_len * sizeof(float));
    if (world_size_ <= 1) return true;
    for (int step = 0; step < world_size_ - 1; ++step) {
        int send_chunk = (rank_ - step + world_size_) % world_size_;
        int recv_chunk = (rank_ - step - 1 + world_size_) % world_size_;
        if (!exchange_ring(full_out + static_cast<size_t>(send_chunk) * shard_len, shard_len * sizeof(float),
                           full_out + static_cast<size_t>(recv_chunk) * shard_len, shard_len * sizeof(float))) {
            return false;
        }
    }
    return true;
}

bool ProcessGroup::reduce_scatter_avg(const float* full_in, float* local_shard_out, size_t shard_len) {
    if (!initialized_ || ((!full_in || !local_shard_out) && shard_len)) return false;
    if (!shard_len) return true;
    if (world_size_ <= 1) {
        std::memcpy(local_shard_out, full_in, shard_len * sizeof(float));
        return true;
    }
    std::vector<float> work(full_in, full_in + static_cast<size_t>(world_size_) * shard_len);
    std::vector<float> recv_buf(shard_len);
    for (int step = 0; step < world_size_ - 1; ++step) {
        int send_chunk = (rank_ - step + world_size_) % world_size_;
        int recv_chunk = (rank_ - step - 1 + world_size_) % world_size_;
        if (!exchange_ring(work.data() + static_cast<size_t>(send_chunk) * shard_len, shard_len * sizeof(float),
                           recv_buf.data(), shard_len * sizeof(float))) {
            return false;
        }
        float* dst = work.data() + static_cast<size_t>(recv_chunk) * shard_len;
        for (size_t i = 0; i < shard_len; ++i) dst[i] += recv_buf[i];
    }
    int my_final_chunk = (rank_ + 1) % world_size_;
    std::vector<float> tmp(shard_len);
    int cur_chunk = my_final_chunk;
    float* cur_ptr = work.data() + static_cast<size_t>(cur_chunk) * shard_len;
    if (cur_chunk == rank_) {
        float inv = 1.0f / static_cast<float>(world_size_);
        for (size_t i = 0; i < shard_len; ++i) local_shard_out[i] = cur_ptr[i] * inv;
        return true;
    }
    std::vector<float> shifted(work.data() + static_cast<size_t>(my_final_chunk) * shard_len,
                               work.data() + static_cast<size_t>(my_final_chunk + 1) * shard_len);
    if (!exchange_ring(shifted.data(), shard_len * sizeof(float),
                       tmp.data(), shard_len * sizeof(float))) {
        return false;
    }
    float inv = 1.0f / static_cast<float>(world_size_);
    for (size_t i = 0; i < shard_len; ++i) local_shard_out[i] = tmp[i] * inv;
    return true;
}

FSDPZeRO3::FSDPZeRO3(ProcessGroup& pg, float lr, float beta1, float beta2, float eps, float weight_decay)
    : pg_(pg), lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), weight_decay_(weight_decay) {}

size_t FSDPZeRO3::register_param(const std::vector<int64_t>& full_shape, const float* full_init_data) {
    size_t full_n = 1;
    if (!pg_.is_initialized() || !full_init_data) throw std::invalid_argument("Missing process group or parameter data");
    for (auto d : full_shape) {
        if (d <= 0 || static_cast<size_t>(d) > SIZE_MAX / sizeof(float) / full_n)
            throw std::invalid_argument("Invalid sharded parameter dimensions");
        full_n *= static_cast<size_t>(d);
    }
    size_t w = static_cast<size_t>(std::max(1, pg_.world_size()));
    size_t shard = (full_n + w - 1) / w;

    ShardedParam sp;
    sp.full_shape = full_shape;
    sp.full_numel = full_n;
    sp.shard_len = shard;
    sp.weight_shard.assign(shard, 0.0f);
    sp.m_shard.assign(shard, 0.0f);
    sp.v_shard.assign(shard, 0.0f);

    size_t start = static_cast<size_t>(pg_.rank()) * shard;
    for (size_t i = 0; i < shard && (start + i) < full_n; ++i) {
        sp.weight_shard[i] = full_init_data[start + i];
    }
    params_.push_back(std::move(sp));
    return params_.size() - 1;
}

bool FSDPZeRO3::gather_param(size_t idx, float* full_out) {
    if (idx >= params_.size() || !full_out) return false;
    const auto& sp = params_[idx];
    size_t w = static_cast<size_t>(std::max(1, pg_.world_size()));
    std::vector<float> padded(w * sp.shard_len, 0.0f);
    if (!pg_.all_gather(sp.weight_shard.data(), padded.data(), sp.shard_len)) return false;
    std::memcpy(full_out, padded.data(), sp.full_numel * sizeof(float));
    return true;
}

bool FSDPZeRO3::reduce_scatter_and_step(size_t idx, const float* full_grad) {
    if (idx >= params_.size() || !full_grad) return false;
    auto& sp = params_[idx];
    size_t w = static_cast<size_t>(std::max(1, pg_.world_size()));
    std::vector<float> padded(w * sp.shard_len, 0.0f);
    std::memcpy(padded.data(), full_grad, sp.full_numel * sizeof(float));
    std::vector<float> grad_shard(sp.shard_len, 0.0f);
    if (!pg_.reduce_scatter_avg(padded.data(), grad_shard.data(), sp.shard_len)) return false;

    ++sp.step;
    float bc1 = 1.0f - std::pow(beta1_, static_cast<float>(sp.step));
    float bc2 = 1.0f - std::pow(beta2_, static_cast<float>(sp.step));
    float decay = 1.0f - lr_ * weight_decay_;
    for (size_t i = 0; i < sp.shard_len; ++i) {
        float g = grad_shard[i];
        sp.m_shard[i] = beta1_ * sp.m_shard[i] + (1.0f - beta1_) * g;
        sp.v_shard[i] = beta2_ * sp.v_shard[i] + (1.0f - beta2_) * g * g;
        float m_hat = sp.m_shard[i] / bc1;
        float v_hat = sp.v_shard[i] / bc2;
        sp.weight_shard[i] = sp.weight_shard[i] * decay - lr_ * m_hat / (std::sqrt(v_hat) + eps_);
    }
    return true;
}

size_t FSDPZeRO3::total_local_params() const {
    size_t s = 0;
    for (const auto& p : params_) s += p.shard_len;
    return s;
}

size_t FSDPZeRO3::total_full_params() const {
    size_t s = 0;
    for (const auto& p : params_) s += p.full_numel;
    return s;
}

ColumnParallelLinear::ColumnParallelLinear(ProcessGroup& pg, int in_dim, int out_dim, const float* full_weight_init)
    : pg_(pg), in_dim_(in_dim), out_dim_(out_dim), local_out_(out_dim / std::max(1, pg.world_size())) {
    if (!pg.is_initialized() || in_dim <= 0 || out_dim <= 0 || out_dim % pg.world_size())
        throw std::invalid_argument("Invalid parallel linear dimensions or process group");
    w_local_.assign(static_cast<size_t>(in_dim_) * local_out_, 0.0f);
    if (full_weight_init) {
        int col_off = pg_.rank() * local_out_;
        for (int r = 0; r < in_dim_; ++r) {
            std::memcpy(w_local_.data() + static_cast<size_t>(r) * local_out_,
                        full_weight_init + static_cast<size_t>(r) * out_dim_ + col_off,
                        static_cast<size_t>(local_out_) * sizeof(float));
        }
    }
}

void ColumnParallelLinear::forward(const float* x, float* y_local, int batch_rows) const {
    cpu::matmul_f32(x, w_local_.data(), y_local, batch_rows, local_out_, in_dim_);
}

RowParallelLinear::RowParallelLinear(ProcessGroup& pg, int in_dim, int out_dim, const float* full_weight_init)
    : pg_(pg), out_dim_(out_dim), local_in_(in_dim / std::max(1, pg.world_size())) {
    if (!pg.is_initialized() || in_dim <= 0 || out_dim <= 0 || in_dim % pg.world_size())
        throw std::invalid_argument("Invalid parallel linear dimensions or process group");
    w_local_.assign(static_cast<size_t>(local_in_) * out_dim_, 0.0f);
    if (full_weight_init) {
        int row_off = pg_.rank() * local_in_;
        std::memcpy(w_local_.data(),
                    full_weight_init + static_cast<size_t>(row_off) * out_dim_,
                    static_cast<size_t>(local_in_) * out_dim_ * sizeof(float));
    }
}

bool RowParallelLinear::forward(const float* x_local, float* y_full, int batch_rows) {
    cpu::matmul_f32(x_local, w_local_.data(), y_full, batch_rows, out_dim_, local_in_);
    return pg_.all_reduce_sum(y_full, static_cast<size_t>(batch_rows) * out_dim_);
}

}
}
