#include "orvex/distributed.hpp"
#include <arpa/inet.h>
#include <chrono>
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

static int create_listener(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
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
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    for (int i = 0; i < max_retries; ++i) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        int flag = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            return fd;
        }
        ::close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return -1;
}

bool ProcessGroup::init(int rank, int world_size, const std::string& host, int base_port) {
    rank_ = rank;
    world_size_ = world_size;
    if (world_size <= 1) {
        initialized_ = true;
        return true;
    }

    int my_port = base_port + rank;
    int next_rank = (rank + 1) % world_size;
    int next_port = base_port + next_rank;

    int listen_fd = create_listener(my_port);
    if (listen_fd < 0) return false;

    int accepted_fd = -1;
    std::thread accept_th([&]() {
        sockaddr_in peer{};
        socklen_t len = sizeof(peer);
        accepted_fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &len);
        if (accepted_fd >= 0) {
            int flag = 1;
            setsockopt(accepted_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
        }
    });

    send_fd_ = connect_retry(host, next_port);
    accept_th.join();
    ::close(listen_fd);
    recv_fd_ = accepted_fd;

    if (send_fd_ < 0 || recv_fd_ < 0) {
        shutdown();
        return false;
    }
    initialized_ = true;
    return true;
}

bool ProcessGroup::send_all(int fd, const void* buf, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < bytes) {
        ssize_t n = ::send(fd, p + sent, bytes - sent, 0);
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
    if (!initialized_ || world_size_ <= 1 || count == 0) return true;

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
    if (!initialized_ || world_size_ <= 1 || count == 0) return true;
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
    if (!initialized_ || world_size_ <= 1) return true;
    for (auto& p : params) {
        if (!p.impl()->grad.host_ptr) continue;
        if (!all_reduce_avg(p.grad(), p.numel())) return false;
    }
    return true;
}

}
}
