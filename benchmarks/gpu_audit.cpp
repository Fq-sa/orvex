// Each timed sample is one completed Metal command buffer. Reference checks
// read shared buffers after the timer stops. No CPU benchmark path.
#include "orvex/tensor.hpp"
#include <algorithm>
#include "orvex/batch_pacer.hpp"
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <sys/resource.h>

using namespace orvex;
namespace orvex::metal {
extern thread_local double audit_ms;
extern thread_local uint64_t audit_serial, audit_bytes;
} // namespace orvex::metal
using Clock = std::chrono::steady_clock;
using Buf = orvx_buffer_t;
using Half = __fp16;
using std::string;
struct Scope {
    UnifiedArena::Checkpoint cp = scratch_arena().save();
    ~Scope() { scratch_arena().restore(cp); }
};
static std::mt19937 rng;
static int failures;
static Buf alloc(size_t bytes) {
    auto b = scratch_arena().allocate(bytes);
    if (!b.device_handle)
        throw std::runtime_error("No Metal buffer");
    std::memset(b.host_ptr, 0, bytes);
    return b;
}
template <class T = float> T *data(Buf b) { return static_cast<T *>(b.host_ptr); }
template <class T = float> Buf input(size_t n, float scale = .25f) {
    auto b = alloc(n * sizeof(T));
    std::uniform_real_distribution<float> r(-scale, scale);
    for (size_t i = 0; i < n; i++)
        data<T>(b)[i] = r(rng);
    return b;
}
static double wall;
template <class F> void dispatch(F f) {
    auto seq = metal::audit_serial;
    auto t = Clock::now();
    metal::begin_graph();
    f();
    metal::end_graph_and_sync();
    wall = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    if (metal::audit_serial != seq + 1 || !(metal::audit_ms > 0 && std::isfinite(metal::audit_ms)))
        throw std::runtime_error("Missing GPU timestamp or unexpected command count");
}
struct Check {
    double err = 0;
    size_t count = 0;
    void add(double actual, double expected) {
        ++count;
        auto d = std::abs(actual - expected);
        err = std::isfinite(d) ? std::max(err, d) : INFINITY;
    }
};
static void logrow(string name, string shape, int seed, int rep, double work, Check c, double limit) {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    if (!c.count || c.err > limit)
        ++failures;
    std::cout << name << ',' << shape << ',' << seed << ',' << rep << ',' << wall << ',' << metal::audit_ms
              << ',' << work << ',' << c.count << ',' << c.err << ',' << limit << ','
              << ru.ru_maxrss / 1048576. << ',' << metal::audit_bytes / 1048576. << '\n';
}
template <class T> void gemm(int n, int seed, int loops, bool soak = false, int rate = 0) {
    Scope scope;
    size_t size = size_t(n) * n;
    auto a = input<T>(size), b = input<T>(size), c = alloc(size * sizeof(T));
    int batch = soak ? 8 : 1;
    auto run = [&] {
        for (int i = 0; i < batch; ++i) {
            if constexpr (sizeof(T) == 2)
                metal::matmul_f16_native(a, b, c, n, n, n);
            else
                metal::matmul_f32(a, b, c, n, n, n);
        }
    };
    for (int i = 0; i < 3; ++i)
        dispatch(run);
    BatchPacer pacer(std::chrono::nanoseconds(rate ? 1000000000LL / rate : 0));
    auto start = Clock::now();
    for (int r = 0; soak ? std::chrono::duration<double>(Clock::now() - start).count() < 120 : r < loops;
         ++r) {
        if (rate) {
            pacer.wait();
            if (Clock::now() - start >= std::chrono::seconds(120)) break;
        }
        int row = (r * 13) % n;
        data<T>(a)[row * n] = r % 2 ? .5f : -.5f;
        dispatch(run);
        Check check;
        for (int j = 0; j < (soak ? 4 : 32); ++j) {
            int x = j ? (17 * r + 97 * j) % n : row, y = (r * 11 + j * 41) % n;
            double ref = 0;
            for (int k = 0; k < n; k++)
                ref += double(data<T>(a)[x * n + k]) * double(data<T>(b)[k * n + y]);
            check.add(data<T>(c)[x * n + y], ref);
        }
        logrow(soak             ? "soak"
               : sizeof(T) == 2 ? "fp16"
                                : "fp32",
               std::to_string(n), seed, r, 2. * size * n * batch, check, sizeof(T) == 2 ? .02 : .0002);
        if (r % 50 == 0)
            std::cout.flush();
    }
}
static void suite(int);
static void deep(int);
static void edges(int);
int main(int argc, char **argv) try {
    if (!metal::initialize())
        throw std::runtime_error("Metal required");
    RooflineRouter::set_policy(ORVX_BACKEND_METAL);
    std::cerr << metal::device_info().name << '\n';
    std::cout << std::setprecision(10)
              << "op,shape,seed,rep,wall_ms,gpu_ms,work,checks,abs_max,limit,rss_mib,allocated_mib\n";
    string mode = argc == 2 ? argv[1] : "all";
    if (mode == "soak" || mode == "paced" || mode == "paced15") {
        rng.seed(91);
        gemm<Half>(2048, 91, 0, true, mode == "paced" ? 12 : mode == "paced15" ? 15 : 0);
    } else
        for (int seed : {19, 43, 71}) {
            rng.seed(seed);
            if (mode == "all" || mode == "gemm")
                for (int n : {128, 256, 512, 1024, 1536, 2048, 3072, 4096}) {
                    gemm<float>(n, seed, 21);
                    gemm<Half>(n, seed, 21);
                }
            rng.seed(seed);
            if (mode == "all" || mode == "suite")
                suite(seed);
            rng.seed(seed);
            if (mode == "all" || mode == "deep")
                deep(seed);
            rng.seed(seed);
            if (mode == "all" || mode == "edges")
                edges(seed);
        }
    if (!metal::audit_serial)
        return 2;
    std::cerr << "buffers including warmup=" << metal::audit_serial << " failed samples=" << failures << '\n';
    return failures ? 1 : 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}
template <class F, class V>
static void bench(string name, string shape, int seed, double work, double limit, F f, V validate,
                  int reps = 15) {
    for (int r = -3; r < reps; r++) {
        dispatch(f);
        if (r >= 0)
            logrow(name, shape, seed, r, work, validate(), limit);
    }
}
static string str(int n) { return std::to_string(n); }
static void vectors(int n, int seed) {
    Scope s;
    auto x = input(n, 6), y = input(n, 3), z = alloc(4 * n), g = alloc(4 * n), h = alloc(4 * n);
    auto each = [&](auto ref) {
        Check c;
        for (int i = 0; i < n; i += std::max(1, n / 4096))
            ref(c, i, double(data(x)[i]), double(data(y)[i]));
        return c;
    };
    bench(
        "add", str(n), seed, 12. * n, 1e-6, [&] { metal::add_f32(x, y, z, n); },
        [&] { return each([&](Check &c, int i, double a, double b) { c.add(data(z)[i], a + b); }); });
    bench(
        "gelu", str(n), seed, 0, 1e-5,
        [&] {
            metal::zero_f32(g, n);
            metal::gelu_f32(x, z, n);
            metal::gelu_backward_f32(x, y, g, n);
        },
        [&] {
            return each([&](Check &c, int i, double a, double b) {
                double t = tanh(.7978845608 * (a + .044715 * a * a * a));
                c.add(data(z)[i], .5 * a * (1 + t));
                c.add(data(g)[i],
                      .5 * b * (1 + t + a * (1 - t * t) * .7978845608 * (1 + 3 * .044715 * a * a)));
            });
        });
    bench(
        "swiglu", str(n), seed, 0, 2e-5,
        [&] {
            metal::zero_f32(g, n);
            metal::zero_f32(h, n);
            metal::fused_swiglu_f32(x, y, z, n);
            metal::fused_swiglu_backward_f32(x, y, y, g, h, n);
        },
        [&] {
            return each([&](Check &c, int i, double a, double b) {
                double t = 1 / (1 + exp(-a));
                c.add(data(z)[i], a * t * b);
                c.add(data(g)[i], b * b * t * (1 + a * (1 - t)));
                c.add(data(h)[i], b * a * t);
            });
        });
}
static void norms(int d, int seed) {
    Scope s;
    int r = 128, n = r * d;
    auto x = input(n), w = input(d, 1), y = alloc(n * 4), dy = input(n), dx = alloc(n * 4), dw = alloc(d * 4);
    bench(
        "rms", str(d), seed, 0, 5e-5,
        [&] {
            metal::zero_f32(dx, n);
            metal::zero_f32(dw, d);
            metal::rms_norm_f32(x, w, y, r, d);
            metal::rms_norm_backward_f32(x, w, dy, dx, dw, r, d);
        },
        [&] {
            Check c;
            double grad = 0;
            for (int i = 0; i < r; i++) {
                double ss = 0, p = 0;
                for (int j = 0; j < d; j++) {
                    int k = i * d + j;
                    double a = data(x)[k];
                    ss += a * a;
                    p += a * data(w)[j] * data(dy)[k];
                }
                double t = 1 / sqrt(ss / d + 1e-6);
                int j = (i * 37) % d, k = i * d + j;
                c.add(data(y)[k], data(x)[k] * t * data(w)[j]);
                c.add(data(dx)[k], t * (double(data(dy)[k]) * data(w)[j] - data(x)[k] * p * t * t / d));
                grad += data(x)[i * d] * t * data(dy)[i * d];
            }
            c.add(data(dw)[0], grad);
            return c;
        });
    bench(
        "rope", str(d), seed, 0, 2e-5,
        [&] {
            metal::scale_f32(x, y, 1, n);
            metal::apply_rope_f32(y, r, 4, d / 4);
            metal::apply_rope_backward_f32(y, r, 4, d / 4);
        },
        [&] {
            Check c;
            for (int i = 0; i < n; ++i)
                c.add(data(y)[i], data(x)[i]);
            return c;
        });
}
static void entropy(int v, int seed) {
    Scope s;
    int r = 16, n = r * v;
    auto x = input(n, 100), t = alloc(4 * r), loss = alloc(4 * r), dx = alloc(4 * n);
    for (int i = 0; i < r; i++)
        data<int>(t)[i] = (i * 131) % v;
    std::fill_n(data(x), v, 1e9f);
    std::fill_n(data(x) + v, v, -1e9f);
    std::vector<double> l(r), p(r);
    for (int i = 0; i < r; i++) {
        auto row = data(x) + i * v;
        double mx = *std::max_element(row, row + v), a = row[data<int>(t)[i]], sum = 0;
        for (int j = 0; j < v; ++j)
            sum += exp(row[j] - mx);
        l[i] = mx - a + log(sum);
        p[i] = (exp(a - mx) / sum - 1) / r;
    }
    bench(
        "ce", str(v), seed, 0, 5e-5,
        [&] {
            metal::zero_f32(dx, n);
            metal::cross_entropy_f32(x, t, loss, dx, r, v, true);
        },
        [&] {
            Check c;
            for (int i = 0; i < r; ++i) {
                c.add(data(loss)[i], l[i]);
                c.add(data(dx)[i * v + data<int>(t)[i]], p[i]);
                double sum = 0;
                for (int j = 0; j < v; ++j)
                    sum += data(dx)[i * v + j];
                c.add(sum, 0);
            }
            return c;
        });
}
static void q4(int m, int k, int seed) {
    Scope s;
    int n = 1024;
    auto a = input(m * k), q = alloc(n * k / 2), sc = alloc(n * k / 32), y = alloc(m * n * 4),
         dy = input(m * n), dx = alloc(m * k * 4);
    for (int i = 0; i < n * k / 2; i++)
        data<uint8_t>(q)[i] = rng() % 256;
    for (int i = 0; i < n * k / 64; i++)
        data<Half>(sc)[i] = (.001f * (1 + rng() % 40));
    auto weight = [&](int i) {
        int b = data<uint8_t>(q)[i / 2];
        return double(((b >> (4 * (i % 2))) & 15) - 8) * data<Half>(sc)[i / 64];
    };
    bench(
        "q4", str(m) + "x" + str(k), seed, 4. * m * n * k, .0001,
        [&] {
            metal::zero_f32(dx, m * k);
            metal::matmul_q4_f32(a, q, sc, y, m, n, k);
            metal::matmul_q4_backward_dx_f32(dy, q, sc, dx, m, n, k);
        },
        [&] {
            Check c;
            for (int i = 0; i < 32; i++) {
                int row = (i * 7) % m, col = (i * 37) % n, u = (i * 53) % k;
                double f = 0, b = 0;
                for (int j = 0; j < k; j++)
                    f += data(a)[row * k + j] * weight(col * k + j);
                for (int j = 0; j < n; j++)
                    b += data(dy)[row * n + j] * weight(j * k + u);
                c.add(data(y)[row * n + col], f);
                c.add(data(dx)[row * k + u], b);
            }
            return c;
        });
}
static void attention(int r, int d, int seed) {
    Scope s;
    int heads = 4, w = heads * d, n = r * w;
    auto q = input(n, 1), k = input(n, 1), v = input(n, 1), y = alloc(4 * n), dy = input(n),
         dq = alloc(4 * n), dk = alloc(4 * n), dv = alloc(4 * n);
    // Independent softmax for the final query. The final key and value only affect it.
    std::vector<double> p(r), dp(r), ref(d), dr(d);
    int last = (r - 1) * w;
    double denom = 0, avg = 0;
    for (int i = 0; i < r; i++) {
        for (int j = 0; j < d; j++) {
            p[i] += double(data(q)[last + j]) * data(k)[i * w + j];
            dp[i] += double(data(dy)[last + j]) * data(v)[i * w + j];
        }
        denom += p[i] = exp(p[i] / sqrt(d));
    }
    for (int i = 0; i < r; i++)
        avg += (p[i] /= denom) * dp[i];
    for (int i = 0; i < r; i++)
        for (int j = 0; j < d; j++) {
            ref[j] += p[i] * data(v)[i * w + j];
            dr[j] += p[i] * (dp[i] - avg) * data(k)[i * w + j] / sqrt(d);
        }
    auto name = str(r) + "x" + str(d);
    auto check = [&] {
        Check c;
        for (int j = 0; j < d; j++) {
            c.add(data(y)[last + j], ref[j]);
            c.add(data(y)[j], data(v)[j]);
        }
        return c;
    };
    bench(
        "attention", name, seed, 0, 5e-5, [&] { metal::causal_attention_f32(q, k, v, y, r, heads, d); },
        check);
    if (r <= 512)
        bench(
            "attn_grad", name, seed, 0, 5e-5,
            [&] {
                metal::zero_f32(dq, n);
                metal::zero_f32(dk, n);
                metal::zero_f32(dv, n);
                metal::causal_attention_backward_f32(q, k, v, dy, dq, dk, dv, r, heads, d);
            },
            [&] {
                Check c;
                for (int j = 0; j < d; j++) {
                    c.add(data(dq)[last + j], dr[j]);
                    c.add(data(dk)[last + j], p.back() * (dp.back() - avg) * data(q)[last + j] / sqrt(d));
                    c.add(data(dv)[last + j], p.back() * data(dy)[last + j]);
                }
                return c;
            });
}
static void conv(int r, int seed) {
    Scope s;
    int n = 8 * r * r;
    auto x = input(n), w = input(8 * 8 * 9), y = alloc(4 * n), dy = input(n), dx = alloc(4 * n),
         dw = alloc(4 * 8 * 8 * 9);
    bench(
        "conv", str(r), seed, 0, 2e-4,
        [&] {
            metal::zero_f32(dx, n);
            metal::zero_f32(dw, 8 * 8 * 9);
            metal::conv2d_f32(x, w, nullptr, y, 1, 8, r, r, 8, 3, 3, 1, 1);
            metal::conv2d_backward_f32(x, w, dy, &dx, &dw, nullptr, 1, 8, r, r, 8, 3, 3, 1, 1);
        },
        [&] {
            Check c;
            for (int i : {0, r / 2, r - 1})
                for (int j : {0, r / 2, r - 1}) {
                    double f = 0, b = 0;
                    for (int a = 0; a < 8; a++)
                        for (int u = 0; u < 3; u++)
                            for (int t = 0; t < 3; t++) {
                                int h = i + u - 1, l = j + t - 1;
                                if (h < 0 || l < 0 || h >= r || l >= r)
                                    continue;
                                f += double(data(x)[(a * r + h) * r + l]) * data(w)[a * 9 + u * 3 + t];
                                b += double(data(dy)[(a * r + h) * r + l]) * data(w)[a * 72 + 8 - u * 3 - t];
                            }
                    c.add(data(y)[i * r + j], f);
                    c.add(data(dx)[i * r + j], b);
                }
            double g = 0;
            for (int i = 0; i < r * r; i++)
                g += double(data(dy)[i]) * data(x)[i];
            c.add(data(dw)[4], g);
            return c;
        });
}
static void train(int seed) {
    Scope scope;
    constexpr int rows = 256, d = 512, v = 256;
    auto x = input(rows * d, 1), w = input(d * v, .01f), y = alloc(rows * v * 4), dy = alloc(rows * v * 4),
         dw = alloc(d * v * 4);
    auto m = alloc(d * v * 4), u = alloc(d * v * 4), loss = alloc(4 * rows), ids = alloc(4 * rows);
    for (int i = 0; i < rows; i++)
        data<int>(ids)[i] = i;
    double initial = 0;
    for (int t = 1; t <= 1000; t++) {
        dispatch([&] {
            metal::matmul_f32(x, w, y, rows, v, d);
            metal::zero_f32(dy, rows * v);
            metal::cross_entropy_f32(y, ids, loss, dy, rows, v, true);
            metal::matmul_f32(x, dy, dw, d, v, rows, true, false);
            metal::fused_adamw_f32(w, dw, m, u, d * v, .001f, .9f, .999f, 1e-8f, .01f, t);
        });
        double mean = 0;
        for (int i = 0; i < rows; i++)
            mean += data(loss)[i] / double(rows);
        if (t == 1)
            initial = mean;
        Check c;
        for (int i = 0; i < d * v; i++)
            c.add(std::isfinite(data(w)[i]) ? 0 : 1, 0);
        c.add(std::isfinite(mean) && mean >= 0 && (t < 1000 || mean < .1 * initial) ? 0 : 1, 0);
        logrow("train", str(rows), seed, t, mean, c, 0);
    }
}
static void suite(int seed) {
    for (int n : {256, 4096, 65536, 1048576, 4194304, 16777216})
        vectors(n, seed);
    for (int d : {64, 256, 768, 1024, 2560, 4096})
        norms(d, seed);
    for (int v : {4, 31, 257, 4096, 32000, 248320})
        entropy(v, seed);
    for (int m : {1, 16, 128})
        for (int k : {64, 512, 2560})
            q4(m, k, seed);
    for (int r : {1, 17, 64, 127, 256, 512, 1024, 2048})
        attention(r, 64, seed);
    for (int d : {32, 96, 128, 256})
        attention(128, d, seed);
    for (int r : {8, 32, 64, 128})
        conv(r, seed);
    train(seed);
}
static void deep(int seed) {
    Scope scope;
    constexpr int d = 1024, h = 4096;
    struct Layer {
        Buf gate, down;
    };
    std::vector<Layer> layers;
    for (int depth : {12, 24, 36}) {
        while (int(layers.size()) < depth)
            layers.push_back({input<Half>(2 * d * h, .015f), input<Half>(h * d, .015f)});
        for (int r : {256, 1024}) {
            Scope batch;
            auto x = input<Half>(r * d), gu = alloc(4 * r * h), act = alloc(2 * r * h), z = alloc(2 * r * d);
            Buf res[2] = {alloc(2 * r * d), alloc(2 * r * d)};
            bench(
                "deep", str(depth) + "x" + str(r), seed, 6. * r * d * h * depth, .001,
                [&] {
                    Buf a = x;
                    for (int i = 0; i < depth; i++) {
                        metal::matmul_f16_native(a, layers[i].gate, gu, r, 2 * h, d);
                        metal::fused_split_swiglu_f16(gu, act, r, h);
                        metal::matmul_f16_native(act, layers[i].down, z, r, d, h);
                        metal::add_f16(a, z, res[i % 2], r * d);
                        a = res[i % 2];
                    }
                },
                [&] {
                    Check c;
                    double change = 0;
                    for (int i = 0; i < r * d; i++)
                        change += std::abs(double(data<Half>(res[1])[i]) - data<Half>(x)[i]);
                    c.add(std::isfinite(change) && change > 0 ? 0 : 1, 0);
                    for (int j = 0; j < 32; j++) {
                        int a = (j * 29) % r, b = (j * 113) % d;
                        double f = data<Half>(res[0])[a * d + b];
                        for (int k = 0; k < h; k++)
                            f += double(data<Half>(act)[a * h + k]) *
                                 data<Half>(layers.back().down)[k * d + b];
                        c.add(data<Half>(res[1])[a * d + b], f);
                    }
                    return c;
                },
                11);
        }
    }
}
static void edges(int seed) {
    for (int m : {1, 7, 31, 65, 127})
        for (int t = 0; t < 4; t++) {
            Scope scope;
            int n = m + 4, k = 2 * m + 1;
            auto a = input(m * k), b = input(n * k), y = alloc(4 * m * n);
            bool ta = t & 1, tb = t & 2;
            std::vector<double> ref(m * n);
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                    for (int z = 0; z < k; z++)
                        ref[i * n + j] +=
                            double(data(a)[ta ? z * m + i : i * k + z]) * data(b)[tb ? j * k + z : z * n + j];
            bench(
                "odd", str(m) + "x" + str(t), seed, 2. * m * n * k, 2e-5,
                [&] { metal::matmul_f32(a, b, y, m, n, k, ta, tb); },
                [&] {
                    Check c;
                    for (int i = 0; i < m * n; i++)
                        c.add(data(y)[i], ref[i]);
                    return c;
                },
                9);
        }
    for (int r : {17, 127, 256, 513, 1024}) {
        Scope scope;
        int n = r * 256;
        auto x = input(n, 2), v = input(n, 2), y = alloc(4 * n), z = alloc(4 * n);
        dispatch([&] { metal::causal_attention_f32(x, x, v, z, r, 4, 64); });
        for (int j = n / 2 / 256 * 256; j < n; j++)
            data(v)[j] += 100;
        bench(
            "mask", str(r), seed, 0, 1e-6, [&] { metal::causal_attention_f32(x, x, v, y, r, 4, 64); },
            [&] {
                Check c;
                for (int i = 0; i < (r / 2) * 256; i++)
                    c.add(data(y)[i], data(z)[i]);
                c.add(std::abs(data(y)[n - 1] - data(z)[n - 1]) > 0 ? 0 : 1, 0);
                return c;
            },
            9);
    }
    for (int v : {4, 37, 1024, 32000, 248320}) {
        Scope scope;
        int r = 12;
        auto x = alloc(4 * v * r), old = alloc(4 * r), ref = alloc(4 * r), actions = alloc(4 * r),
             adv = alloc(4 * r);
        auto l = alloc(4 * r), kl = alloc(4 * r), grad = alloc(4 * v * r);
        for (int i = 0; i < r; i++) {
            data(old)[i] = -log(v) + ((i % 3) - 1) * .5;
            data(ref)[i] = -log(v) + (i < 6 ? -.25 : .25);
            data(adv)[i] = i % 2 ? 1 : -1;
            data<int>(actions)[i] = i % v;
        }
        bench(
            "grpo", str(v), seed, 0, 5e-6,
            [&] {
                metal::zero_f32(grad, v * r);
                metal::grpo_loss_f32(x, old, ref, actions, adv, l, kl, &grad, r, v, .2f, .04f);
            },
            [&] {
                Check c;
                for (int i = 0; i < r; i++) {
                    double a = data(adv)[i], ratio = exp(-log(v) - data(old)[i]),
                           delta = data(ref)[i] + log(v);
                    double alt = std::clamp(ratio, .8, 1.2) * a, pen = exp(delta) - 1 - delta;
                    double f = (ratio * a <= alt ? -ratio * a : 0) + .04 * (1 - exp(delta));
                    c.add(data(l)[i], -std::min(alt, ratio * a) + .04 * pen);
                    c.add(data(kl)[i], pen);
                    c.add(data(grad)[i * v + i % v], f * (1. - 1. / v) / r);
                }
                return c;
            });
    }
}
