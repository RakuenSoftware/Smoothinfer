#include <dlfcn.h>
#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SI_XDNA_X86_64 1
#else
#define SI_XDNA_X86_64 0
#endif

#include "smoothinfer/hal.h"

namespace si::xdna {

namespace {

namespace fs = std::filesystem;

int xdna_ioctl(int fd, unsigned long req, void* arg) {
    int ret;
    do {
        ret = ::ioctl(fd, req, arg);
    } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
    return ret;
}

template <typename T>
bool query_xdna_info(int fd, uint32_t param, T& out) {
    std::memset(&out, 0, sizeof(T));
    amdxdna_drm_get_info info{};
    info.param = param;
    info.buffer_size = static_cast<uint32_t>(sizeof(T));
    info.buffer = reinterpret_cast<uint64_t>(&out);
    return xdna_ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &info) == 0;
}

const char* power_mode_name(uint8_t mode) noexcept {
    switch (mode) {
        case POWER_MODE_DEFAULT: return "default";
        case POWER_MODE_LOW:     return "low";
        case POWER_MODE_MEDIUM:  return "medium";
        case POWER_MODE_HIGH:    return "high";
        case POWER_MODE_TURBO:   return "turbo";
        default:                 return "unknown";
    }
}

std::size_t align_page(std::size_t bytes) noexcept {
    const long ps = ::sysconf(_SC_PAGESIZE);
    const std::size_t page = ps > 0 ? static_cast<std::size_t>(ps) : 4096;
    if (bytes == 0) return page;
    return ((bytes + page - 1) / page) * page;
}

std::size_t detect_physical_cores() noexcept {
    if (const char* env = std::getenv("SI_CPU_THREADS"); env && env[0]) {
        const long val = std::strtol(env, nullptr, 10);
        if (val > 0 && val <= 1024) return static_cast<std::size_t>(val);
    }
    std::error_code ec;
    const fs::path cpu_root("/sys/devices/system/cpu");
    if (fs::exists(cpu_root, ec) && fs::is_directory(cpu_root, ec)) {
        std::set<std::pair<int, int>> cores;
        for (const auto& entry : fs::directory_iterator(cpu_root, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0 ||
                name[3] < '0' || name[3] > '9') continue;
            std::ifstream f_pkg(entry.path() / "topology/physical_package_id");
            std::ifstream f_core(entry.path() / "topology/core_id");
            int pkg = 0, core = -1;
            if ((f_pkg >> pkg) && (f_core >> core) && core >= 0) cores.emplace(pkg, core);
        }
        if (!cores.empty()) return cores.size();
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<std::size_t>(hw) : 1u;
}

// Self-contained lock-free event-driven worker pool (C++20 std::atomic::wait -> Linux futex,
// zero busy-spin, zero core back-link deps).
class XdnaPool {
public:
    explicit XdnaPool(std::size_t n_threads = 0) {
        n_threads_ = n_threads > 0 ? n_threads : detect_physical_cores();
        if (n_threads_ > 1) {
            workers_.reserve(n_threads_ - 1);
            for (std::size_t i = 1; i < n_threads_; ++i) {
                workers_.emplace_back([this, i] { loop(i); });
            }
        }
    }

    ~XdnaPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        gen_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    template <typename Fn>
    void parallel_for(std::size_t count, const Fn& fn) {
        parallel_for_capped(count, 0u, fn);
    }

    template <typename Fn>
    void parallel_for_capped(std::size_t count, uint32_t max_threads, const Fn& fn) {
        if (count == 0) return;
        const std::size_t eff = (max_threads > 0u && max_threads < n_threads_)
                                    ? static_cast<std::size_t>(max_threads)
                                    : n_threads_;
        if (eff <= 1 || count == 1) {
            fn(0, count);
            return;
        }
        std::function<void(std::size_t, std::size_t)> wrapped = fn;
        std::lock_guard<std::mutex> lock(call_mu_);
        cur_count_ = count;
        active_cap_ = eff - 1u;
        cur_tile_ = std::max<std::size_t>(1u, count / (std::min(eff, count) * 4u));
        next_.store(0, std::memory_order_relaxed);
        cur_fn_ = &wrapped;
        rem_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        gen_.notify_all();

        const std::size_t tile = cur_tile_;
        while (true) {
            const std::size_t b = next_.fetch_add(tile, std::memory_order_relaxed);
            if (b >= count) break;
            wrapped(b, std::min(count, b + tile));
        }

        uint32_t r = rem_.load(std::memory_order_acquire);
        while (r != 0u) {
            rem_.wait(r, std::memory_order_acquire);
            r = rem_.load(std::memory_order_acquire);
        }
        cur_fn_ = nullptr;
    }

private:
    void loop(std::size_t worker_idx) {
        uint32_t seen = 0;
        while (true) {
            gen_.wait(seen, std::memory_order_acquire);
            const uint32_t g = gen_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_acquire)) return;
            seen = g;
            const auto* fn = cur_fn_;
            const std::size_t count = cur_count_;
            const std::size_t tile = cur_tile_;
            if (fn && count > 0 && worker_idx <= active_cap_) {
                while (true) {
                    const std::size_t b = next_.fetch_add(tile, std::memory_order_relaxed);
                    if (b >= count) break;
                    (*fn)(b, std::min(count, b + tile));
                }
            }
            if (rem_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                rem_.notify_one();
            }
        }
    }

    std::size_t n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    alignas(64) std::atomic<uint32_t> gen_{0};
    alignas(64) std::atomic<uint32_t> rem_{0};
    alignas(64) std::atomic<std::size_t> next_{0};
    alignas(64) std::atomic<bool> stop_{false};
    std::size_t cur_count_ = 0;
    std::size_t cur_tile_ = 1;
    std::size_t active_cap_ = 0;
    const std::function<void(std::size_t, std::size_t)>* cur_fn_ = nullptr;
};

// Self-contained F16 / BF16 / Q8_0 / Q4_0 / Q4_K / Q6_K decoders so libsi_xdna.so has zero core back-link deps.
inline float xdna_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    if (exp == 0) {
        if (frac == 0) return std::bit_cast<float>(sign);
        const float v = static_cast<float>(frac) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31) return std::bit_cast<float>(sign | 0x7F800000u | (frac << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (frac << 13));
}

inline float xdna_bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline void xdna_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

inline float xdna_fp8_e4m3_pos_to_f32(uint8_t u) noexcept {
    const uint32_t v = static_cast<uint32_t>(u) & 0x7Fu;
    const uint32_t e = (v >> 3u) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return std::bit_cast<float>(((e + 120u) << 23u) | (m << 20u));
}

static constexpr float kXdnaE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
struct XdnaQ8_1 {
    float d;
    int32_t sum_q0;
    int32_t sum_q1;
    float s;
    int8_t qs[32];
};

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline int32_t xdna_hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline int32_t xdna_hsum128_epi32(__m128i v) noexcept {
    __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
void xdna_quantize_q8_1(const float* src, XdnaQ8_1* dst, uint32_t K) noexcept {
    const uint32_t nb = K >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + (b << 5);
        const __m512 v0 = _mm512_loadu_ps(x);
        const __m512 v1 = _mm512_loadu_ps(x + 16);
        const __m512 amax = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
        const float max_v = _mm512_reduce_max_ps(amax);
        const float d = max_v / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const __m512 vid = _mm512_set1_ps(id);
        const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vid));
        const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vid));
        const int32_t s0 = _mm512_reduce_add_epi32(i0);
        const int32_t s1 = _mm512_reduce_add_epi32(i1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs), _mm512_cvtsepi32_epi8(i0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm512_cvtsepi32_epi8(i1));
        dst[b].d = d;
        dst[b].sum_q0 = s0;
        dst[b].sum_q1 = s1;
        dst[b].s = d * static_cast<float>(s0 + s1);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float xdna_dot_f32_avx512(const float* a, const float* b, uint32_t K) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 32 <= K; k += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(b + k + 16), acc1);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; k < K; ++k) sum += a[k] * b[k];
    return sum;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float xdna_dot_f16_avx512(const float* a, const uint16_t* b, uint32_t K) noexcept {
    __m512 acc = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_cvtph_ps(h), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; k < K; ++k) sum += a[k] * xdna_f16_to_f32(b[k]);
    return sum;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float xdna_dot_bf16_avx512(const float* a, const uint16_t* b, uint32_t K) noexcept {
    __m512 acc = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
        const __m512i bf = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_castsi512_ps(bf), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; k < K; ++k) sum += a[k] * xdna_bf16_to_f32(b[k]);
    return sum;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float xdna_dot_q8_0_vnni(const XdnaQ8_1* a, const uint8_t* b_row, uint32_t K) noexcept {
    const uint32_t nb = K >> 5;
    const __m512i v_xor = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i v_zero = _mm512_setzero_si512();
    float total = 0.0f;
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t* p0 = b_row + b * 34u;
        const uint8_t* p1 = p0 + 34u;
        uint16_t h0, h1;
        std::memcpy(&h0, p0, 2);
        std::memcpy(&h1, p1, 2);
        const __m512i wu = _mm512_xor_si512(
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 2))),
                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 2)), 1),
            v_xor);
        const __m512i av = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs)), 1);
        const __m512i prod = _mm512_dpbusd_epi32(v_zero, wu, av);
        const int32_t d0 = xdna_hsum256_epi32(_mm512_castsi512_si256(prod)) - 128 * (a[b].sum_q0 + a[b].sum_q1);
        const int32_t d1 = xdna_hsum256_epi32(_mm512_extracti64x4_epi64(prod, 1)) - 128 * (a[b + 1].sum_q0 + a[b + 1].sum_q1);
        total += _cvtsh_ss(h0) * a[b].d * static_cast<float>(d0) +
                 _cvtsh_ss(h1) * a[b + 1].d * static_cast<float>(d1);
    }
    if (b < nb) {
        const uint8_t* p0 = b_row + b * 34u;
        uint16_t h0; std::memcpy(&h0, p0, 2);
        const __m256i wu = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 2)),
                                            _mm256_set1_epi8(static_cast<char>(0x80)));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu,
                                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)));
        const int32_t d0 = xdna_hsum256_epi32(prod) - 128 * (a[b].sum_q0 + a[b].sum_q1);
        total += _cvtsh_ss(h0) * a[b].d * static_cast<float>(d0);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float xdna_dot_q4_0_vnni(const XdnaQ8_1* a, const uint8_t* b_row, uint32_t K) noexcept {
    const uint32_t nb = K >> 5;
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    const __m512i v_zero = _mm512_setzero_si512();
    float total = 0.0f;
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t* p0 = b_row + b * 18u;
        const uint8_t* p1 = p0 + 18u;
        uint16_t h0, h1; std::memcpy(&h0, p0, 2); std::memcpy(&h1, p1, 2);
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 2));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 2));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m_lo), _mm_and_si128(r0, m_lo));
        const __m256i q1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), m_lo), _mm_and_si128(r1, m_lo));
        const __m512i qv = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
        const __m512i av = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b + 1].qs)), 1);
        const __m512i prod = _mm512_dpbusd_epi32(v_zero, qv, av);
        const int32_t d0 = xdna_hsum256_epi32(_mm512_castsi512_si256(prod)) - 8 * (a[b].sum_q0 + a[b].sum_q1);
        const int32_t d1 = xdna_hsum256_epi32(_mm512_extracti64x4_epi64(prod, 1)) - 8 * (a[b + 1].sum_q0 + a[b + 1].sum_q1);
        total += _cvtsh_ss(h0) * a[b].d * static_cast<float>(d0) +
                 _cvtsh_ss(h1) * a[b + 1].d * static_cast<float>(d1);
    }
    if (b < nb) {
        const uint8_t* p0 = b_row + b * 18u;
        uint16_t h0; std::memcpy(&h0, p0, 2);
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 2));
        const __m256i q0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), m_lo), _mm_and_si128(r0, m_lo));
        const __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q0,
                                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs)));
        const int32_t d0 = xdna_hsum256_epi32(prod) - 8 * (a[b].sum_q0 + a[b].sum_q1);
        total += _cvtsh_ss(h0) * a[b].d * static_cast<float>(d0);
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float xdna_dot_q4_k_vnni(const XdnaQ8_1* a, const uint8_t* b_row, uint32_t K) noexcept {
    const uint32_t nb = K >> 8;
    const __m256i m_lo = _mm256_set1_epi8(0x0F);
    const __m512i v_zero = _mm512_setzero_si512();
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = b_row + b * 144u;
        uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
        const float d = _cvtsh_ss(dh);
        const float dmin = _cvtsh_ss(dmh);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const XdnaQ8_1* ab = a + (b << 3);
        float blk_acc = 0.0f, min_acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            const int s0 = g * 2, s1 = g * 2 + 1;
            uint8_t sc0, m0, sc1, m1;
            xdna_get_scale_min_k4(s0, scales, sc0, m0);
            xdna_get_scale_min_k4(s1, scales, sc1, m1);
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
            const __m512i q64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(raw, m_lo)),
                _mm256_and_si256(_mm256_srli_epi16(raw, 4), m_lo), 1);
            const __m512i a64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s0].qs))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab[s1].qs)), 1);
            const __m512i prod = _mm512_dpbusd_epi32(v_zero, q64, a64);
            blk_acc += static_cast<float>(sc0) * ab[s0].d * static_cast<float>(xdna_hsum256_epi32(_mm512_castsi512_si256(prod))) +
                       static_cast<float>(sc1) * ab[s1].d * static_cast<float>(xdna_hsum256_epi32(_mm512_extracti64x4_epi64(prod, 1)));
            min_acc += static_cast<float>(m0) * ab[s0].s + static_cast<float>(m1) * ab[s1].s;
        }
        total += d * blk_acc - dmin * min_acc;
    }
    return total;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
inline float xdna_q6k_pair(__m256i qa, __m256i qb, const XdnaQ8_1* an, const int8_t* scn, int ua, int ub) noexcept {
    const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(qa), qb, 1);
    const __m512i a64 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[ua].qs))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(an[ub].qs)), 1);
    const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, a64);
    const int32_t p0 = xdna_hsum128_epi32(_mm512_extracti32x4_epi32(prod, 0)) - 32 * an[ua].sum_q0;
    const int32_t p1 = xdna_hsum128_epi32(_mm512_extracti32x4_epi32(prod, 1)) - 32 * an[ua].sum_q1;
    const int32_t p2 = xdna_hsum128_epi32(_mm512_extracti32x4_epi32(prod, 2)) - 32 * an[ub].sum_q0;
    const int32_t p3 = xdna_hsum128_epi32(_mm512_extracti32x4_epi32(prod, 3)) - 32 * an[ub].sum_q1;
    return an[ua].d * static_cast<float>(scn[2 * ua + 0] * p0 + scn[2 * ua + 1] * p1) +
           an[ub].d * static_cast<float>(scn[2 * ub + 0] * p2 + scn[2 * ub + 1] * p3);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
float xdna_dot_q6_k_vnni(const XdnaQ8_1* a, const uint8_t* b_row, uint32_t K) noexcept {
    const uint32_t nb = K >> 8;
    const __m256i m_lo4 = _mm256_set1_epi8(0x0F);
    const __m256i m_hi2 = _mm256_set1_epi8(0x03);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = b_row + b * 210u;
        uint16_t dh; std::memcpy(&dh, blk + 208, 2);
        const float d = _cvtsh_ss(dh);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const XdnaQ8_1* ab = a + (b << 3);
        float blk_acc = 0.0f;
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + n * 64));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + n * 64 + 32));
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + n * 32));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(qhv, m_hi2), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m_hi2), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m_hi2), 4));
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m_lo4),
                                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m_hi2), 4));
            blk_acc += xdna_q6k_pair(q1, q2, ab + n * 4, sc + n * 8, 0, 1);
            blk_acc += xdna_q6k_pair(q3, q4, ab + n * 4, sc + n * 8, 2, 3);
        }
        total += d * blk_acc;
    }
    return total;
}
__attribute__((target("avx512f,fma")))
inline void xdna_tr16_avx512(__m512i r[16]) noexcept {
    __m512i t[16], u[16], v[16];
    for (int i = 0; i < 8; ++i) {
        t[2 * i]     = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    for (int q = 0; q < 4; ++q) {
        u[4 * q + 0] = _mm512_unpacklo_epi64(t[4 * q],     t[4 * q + 2]);
        u[4 * q + 1] = _mm512_unpackhi_epi64(t[4 * q],     t[4 * q + 2]);
        u[4 * q + 2] = _mm512_unpacklo_epi64(t[4 * q + 1], t[4 * q + 3]);
        u[4 * q + 3] = _mm512_unpackhi_epi64(t[4 * q + 1], t[4 * q + 3]);
    }
    for (int c = 0; c < 4; ++c) {
        v[c]      = _mm512_shuffle_i32x4(u[c],     u[4 + c],  0x88);
        v[4 + c]  = _mm512_shuffle_i32x4(u[c],     u[4 + c],  0xdd);
        v[8 + c]  = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0x88);
        v[12 + c] = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0xdd);
    }
    for (int c = 0; c < 4; ++c) {
        r[c]      = _mm512_shuffle_i32x4(v[c],     v[8 + c],  0x88);
        r[8 + c]  = _mm512_shuffle_i32x4(v[c],     v[8 + c],  0xdd);
        r[4 + c]  = _mm512_shuffle_i32x4(v[4 + c], v[12 + c], 0x88);
        r[12 + c] = _mm512_shuffle_i32x4(v[4 + c], v[12 + c], 0xdd);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void xdna_f32_to_bf16_pairs_avx512(const float* src, uint32_t* dst_pairs, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 lo = _mm512_loadu_ps(src + i);
        const __m512 hi = _mm512_loadu_ps(src + i + 16);
        const __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(dst_pairs + (i >> 1), reinterpret_cast<__m512i>(bh));
    }
    for (; i + 1 < n; i += 2) {
        uint32_t b0, b1;
        std::memcpy(&b0, &src[i], 4);
        std::memcpy(&b1, &src[i + 1], 4);
        b0 = (b0 + 0x7FFFu + ((b0 >> 16) & 1u)) >> 16;
        b1 = (b1 + 0x7FFFu + ((b1 >> 16) & 1u)) >> 16;
        dst_pairs[i >> 1] = (b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void xdna_pack_subpanel_16_bf16_avx512(const float* src16, uint32_t ld, uint32_t kc,
                                       uint32_t c0, uint32_t* dst_pairs) noexcept {
    constexpr uint32_t NR = 48;
    const uint32_t kp_total = kc >> 1;
    for (uint32_t kp = 0; kp < kp_total; kp += 16) {
        __m512i r[16];
        for (int i = 0; i < 16; ++i) {
            const float* sp = src16 + static_cast<std::size_t>(i) * ld + (kp << 1);
            r[i] = reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(_mm512_loadu_ps(sp + 16), _mm512_loadu_ps(sp)));
        }
        xdna_tr16_avx512(r);
        for (int j = 0; j < 16; ++j) {
            _mm512_storeu_si512(dst_pairs + (kp + j) * NR + c0, r[j]);
        }
    }
}

template <int MR>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void xdna_microkernel_48_bf16_avx512(const uint32_t* A_pairs, uint32_t lda_pairs,
                                     const uint32_t* P_pairs, uint32_t kp_total, float* C) noexcept {
    constexpr uint32_t NR = 48;
    __m512 acc[MR][3];
    for (int i = 0; i < MR; ++i) {
        acc[i][0] = _mm512_loadu_ps(C + i * NR +  0);
        acc[i][1] = _mm512_loadu_ps(C + i * NR + 16);
        acc[i][2] = _mm512_loadu_ps(C + i * NR + 32);
    }
    for (uint32_t kp = 0; kp < kp_total; ++kp) {
        const uint32_t* pk = P_pairs + static_cast<std::size_t>(kp) * NR;
        const __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(pk +  0));
        const __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(pk + 16));
        const __m512bh b2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(pk + 32));
        for (int i = 0; i < MR; ++i) {
            const __m512bh va = reinterpret_cast<__m512bh>(
                _mm512_set1_epi32(static_cast<int>(A_pairs[static_cast<std::size_t>(i) * lda_pairs + kp])));
            acc[i][0] = _mm512_dpbf16_ps(acc[i][0], va, b0);
            acc[i][1] = _mm512_dpbf16_ps(acc[i][1], va, b1);
            acc[i][2] = _mm512_dpbf16_ps(acc[i][2], va, b2);
        }
    }
    for (int i = 0; i < MR; ++i) {
        _mm512_storeu_ps(C + i * NR +  0, acc[i][0]);
        _mm512_storeu_ps(C + i * NR + 16, acc[i][1]);
        _mm512_storeu_ps(C + i * NR + 32, acc[i][2]);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void xdna_run_panel_48_bf16_avx512(const uint32_t* A_pairs, uint32_t M, uint32_t lda_pairs,
                                   const uint32_t* P_pairs, uint32_t kp_total, float* C_tile) noexcept {
    constexpr uint32_t NR = 48;
    uint32_t m = 0;
    for (; m + 8 <= M; m += 8) {
        xdna_microkernel_48_bf16_avx512<8>(A_pairs + static_cast<std::size_t>(m) * lda_pairs, lda_pairs,
                                           P_pairs, kp_total, C_tile + static_cast<std::size_t>(m) * NR);
    }
    const uint32_t rem = M - m;
    const uint32_t* Am = A_pairs + static_cast<std::size_t>(m) * lda_pairs;
    float* Cm = C_tile + static_cast<std::size_t>(m) * NR;
    switch (rem) {
        case 7: xdna_microkernel_48_bf16_avx512<7>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 6: xdna_microkernel_48_bf16_avx512<6>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 5: xdna_microkernel_48_bf16_avx512<5>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 4: xdna_microkernel_48_bf16_avx512<4>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 3: xdna_microkernel_48_bf16_avx512<3>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 2: xdna_microkernel_48_bf16_avx512<2>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        case 1: xdna_microkernel_48_bf16_avx512<1>(Am, lda_pairs, P_pairs, kp_total, Cm); break;
        default: break;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void xdna_dequantize_row_avx512(DType dt, const uint8_t* src, float* dst, uint32_t n) noexcept {
    switch (dt) {
        case DType::F32:
            std::memcpy(dst, src, static_cast<std::size_t>(n) * sizeof(float));
            return;
        case DType::I8: {
            const auto* s8 = reinterpret_cast<const int8_t*>(src);
            uint32_t i = 0;
            for (; i + 16 <= n; i += 16) {
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s8 + i));
                _mm512_storeu_ps(dst + i, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)));
            }
            for (; i < n; ++i) dst[i] = static_cast<float>(s8[i]);
            return;
        }
        case DType::F16: {
            const auto* h = reinterpret_cast<const uint16_t*>(src);
            for (uint32_t i = 0; i < n; i += 16) {
                _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + i))));
            }
            return;
        }
        case DType::BF16: {
            const auto* h = reinterpret_cast<const uint16_t*>(src);
            for (uint32_t i = 0; i < n; i += 16) {
                const __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + i));
                _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hv), 16)));
            }
            return;
        }
        case DType::Q8_0: {
            const uint32_t nb = n >> 5;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 34u;
                uint16_t dh; std::memcpy(&dh, blk, 2);
                const __m512 vd = _mm512_set1_ps(_cvtsh_ss(dh));
                const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
                const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
                _mm512_storeu_ps(dst + b * 32u,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vd));
                _mm512_storeu_ps(dst + b * 32u + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vd));
            }
            return;
        }
        case DType::Q4_0: {
            const uint32_t nb = n >> 5;
            const __m128i m_lo = _mm_set1_epi8(0x0F);
            const __m512i v8 = _mm512_set1_epi32(8);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 18u;
                uint16_t dh; std::memcpy(&dh, blk, 2);
                const __m512 vd = _mm512_set1_ps(_cvtsh_ss(dh));
                const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
                const __m128i lo = _mm_and_si128(qs, m_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m_lo);
                _mm512_storeu_ps(dst + b * 32u,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), v8)), vd));
                _mm512_storeu_ps(dst + b * 32u + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), v8)), vd));
            }
            return;
        }
        case DType::Q4_K: {
            const uint32_t nb = n >> 8;
            const __m128i m_lo = _mm_set1_epi8(0x0F);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 144u;
                uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
                const float d = _cvtsh_ss(dh), dmin = _cvtsh_ss(dmh);
                const uint8_t* sc = blk + 4;
                const uint8_t* q = blk + 16;
                float* out = dst + b * 256u;
                for (int is = 0; is < 8; is += 2, q += 32, out += 64) {
                    uint8_t s0, m0, s1, m1;
                    xdna_get_scale_min_k4(is + 0, sc, s0, m0);
                    xdna_get_scale_min_k4(is + 1, sc, s1, m1);
                    const __m512 vd0 = _mm512_set1_ps(d * s0), vm0 = _mm512_set1_ps(-dmin * m0);
                    const __m512 vd1 = _mm512_set1_ps(d * s1), vm1 = _mm512_set1_ps(-dmin * m1);
                    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
                    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
                    _mm512_storeu_ps(out +  0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b0, m_lo))), vd0, vm0));
                    _mm512_storeu_ps(out + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b1, m_lo))), vd0, vm0));
                    _mm512_storeu_ps(out + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b0, 4), m_lo))), vd1, vm1));
                    _mm512_storeu_ps(out + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b1, 4), m_lo))), vd1, vm1));
                }
            }
            return;
        }
        case DType::Q6_K: {
            const uint32_t nb = n >> 8;
            const __m128i m_lo4 = _mm_set1_epi8(0x0F);
            const __m128i m_hi2 = _mm_set1_epi8(0x03);
            const __m512i v32 = _mm512_set1_epi32(32);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 210u;
                uint16_t dh; std::memcpy(&dh, blk + 208, 2);
                const float d = _cvtsh_ss(dh);
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
                float* out = dst + b * 256u;
                for (int n2 = 0; n2 < 2; ++n2, ql += 64, qh += 32, sc += 8, out += 128) {
                    for (int h = 0; h < 2; ++h) {
                        const int off = h * 16;
                        const __m128i l0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + off));
                        const __m128i l1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 32 + off));
                        const __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off));
                        const __m128i q1 = _mm_or_si128(_mm_and_si128(l0, m_lo4), _mm_slli_epi16(_mm_and_si128(hv, m_hi2), 4));
                        const __m128i q2 = _mm_or_si128(_mm_and_si128(l1, m_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hv, 2), m_hi2), 4));
                        const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0, 4), m_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hv, 4), m_hi2), 4));
                        const __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1, 4), m_lo4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hv, 6), m_hi2), 4));
                        _mm512_storeu_ps(out +  0 + off, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q1), v32)), _mm512_set1_ps(d * sc[h + 0])));
                        _mm512_storeu_ps(out + 32 + off, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q2), v32)), _mm512_set1_ps(d * sc[h + 2])));
                        _mm512_storeu_ps(out + 64 + off, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q3), v32)), _mm512_set1_ps(d * sc[h + 4])));
                        _mm512_storeu_ps(out + 96 + off, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q4), v32)), _mm512_set1_ps(d * sc[h + 6])));
                    }
                }
            }
            return;
        }
        case DType::Q5_K: {
            const uint32_t nb = n >> 8u;
            const __m128i m_lo = _mm_set1_epi8(0x0F);
            const __m128i v16 = _mm_set1_epi8(16);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 176u;
                uint16_t dh, dminh;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dminh, blk + 2, 2);
                const float d = xdna_f16_to_f32(dh);
                const float dmin = xdna_f16_to_f32(dminh);
                const uint8_t* sc = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* ql = blk + 48;
                const __m128i qh0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh));
                const __m128i qh1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 16));
                float* out = dst + b * 256u;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t s1, m1, s2, m2;
                    if (is < 4) {
                        s1 = sc[is] & 63; m1 = sc[is + 4] & 63;
                        s2 = sc[is + 1] & 63; m2 = sc[is + 5] & 63;
                    } else {
                        s1 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
                        m1 = (sc[is + 4] >> 4)  | ((sc[is]     >> 6) << 4);
                        s2 = (sc[is + 5] & 0xF) | ((sc[is - 3] >> 6) << 4);
                        m2 = (sc[is + 5] >> 4)  | ((sc[is + 1] >> 6) << 4);
                    }
                    const __m512 vd1 = _mm512_set1_ps(d * s1), vm1 = _mm512_set1_ps(-dmin * m1);
                    const __m512 vd2 = _mm512_set1_ps(d * s2), vm2 = _mm512_set1_ps(-dmin * m2);
                    const __m128i vu1 = _mm_set1_epi8(static_cast<char>(1u << is));
                    const __m128i vu2 = _mm_set1_epi8(static_cast<char>(1u << (is + 1)));
                    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql));
                    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + 16));
                    const __m128i h0_1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu1), vu1), v16);
                    const __m128i h1_1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu1), vu1), v16);
                    const __m128i h0_2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, vu2), vu2), v16);
                    const __m128i h1_2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, vu2), vu2), v16);
                    _mm512_storeu_ps(out + j +  0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(b0, m_lo), h0_1))), vd1, vm1));
                    _mm512_storeu_ps(out + j + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(b1, m_lo), h1_1))), vd1, vm1));
                    _mm512_storeu_ps(out + j + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b0, 4), m_lo), h0_2))), vd2, vm2));
                    _mm512_storeu_ps(out + j + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b1, 4), m_lo), h1_2))), vd2, vm2));
                    ql += 32; is += 2;
                }
            }
            return;
        }
        case DType::MXFP4: {
            const uint32_t nb = n >> 5u;
            const __m512 lut = _mm512_loadu_ps(kXdnaE2M1Lut);
            const __m128i m_lo = _mm_set1_epi8(0x0F);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 17u;
                const uint8_t e = blk[0];
                const uint32_t fbits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23u);
                float d_half; std::memcpy(&d_half, &fbits, 4);
                const __m512 vd = _mm512_set1_ps(2.0f * d_half);
                const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
                const __m512i lo16 = _mm512_cvtepu8_epi32(_mm_and_si128(raw16, m_lo));
                const __m512i hi16 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw16, 4), m_lo));
                float* out = dst + b * 32u;
                _mm512_storeu_ps(out + 0,  _mm512_mul_ps(_mm512_permutexvar_ps(lo16, lut), vd));
                _mm512_storeu_ps(out + 16, _mm512_mul_ps(_mm512_permutexvar_ps(hi16, lut), vd));
            }
            return;
        }
        case DType::NVFP4: {
            const uint32_t nb = n >> 6u;
            const __m512 lut = _mm512_loadu_ps(kXdnaE2M1Lut);
            const __m128i m_lo = _mm_set1_epi8(0x0F);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 40u;
                float d;
                std::memcpy(&d, blk, 4);
                const uint8_t* sc = blk + 4;
                const uint8_t* qs = blk + 8;
                float* out = dst + b * 64u;
                for (int sb = 0; sb < 4; ++sb) {
                    const __m512 vsc = _mm512_set1_ps(d * xdna_fp8_e4m3_pos_to_f32(sc[sb]));
                    const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + sb * 8));
                    const __m128i lo = _mm_and_si128(raw8, m_lo);
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo);
                    const __m128i nib16 = _mm_unpacklo_epi8(lo, hi);
                    const __m512i idx = _mm512_cvtepu8_epi32(nib16);
                    _mm512_storeu_ps(out + sb * 16, _mm512_mul_ps(_mm512_permutexvar_ps(idx, lut), vsc));
                }
            }
            return;
        }
        default:
            std::fill_n(dst, n, 0.0f);
            return;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
void xdna_dequantize_nvfp4_split_slice_avx512(const uint8_t* full_row, uint32_t total_k,
                                              uint32_t k0, float* dst, uint32_t n) noexcept {
    const uint32_t nb = n >> 4u;
    const uint8_t* nib_p = full_row + (k0 >> 1u);
    const uint8_t* sc_p  = full_row + (total_k >> 1u) + (k0 >> 4u);
    const __m512 lut = _mm512_loadu_ps(kXdnaE2M1Lut);
    const __m128i m_lo = _mm_set1_epi8(0x0F);
    for (uint32_t b = 0; b < nb; ++b) {
        const __m512 vsc = _mm512_set1_ps(xdna_fp8_e4m3_pos_to_f32(sc_p[b]));
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(nib_p + b * 8u));
        const __m128i lo = _mm_and_si128(raw8, m_lo);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw8, 4), m_lo);
        const __m128i nib16 = _mm_unpacklo_epi8(lo, hi);
        const __m512i idx = _mm512_cvtepu8_epi32(nib16);
        _mm512_storeu_ps(dst + b * 16u, _mm512_mul_ps(_mm512_permutexvar_ps(idx, lut), vsc));
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,f16c")))
void xdna_f32_to_bf16_u16_avx512(const float* src, uint16_t* dst, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 lo = _mm512_loadu_ps(src + i);
        const __m512 hi = _mm512_loadu_ps(src + i + 16);
        const __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(dst + i, reinterpret_cast<__m512i>(bh));
    }
    for (; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, src + i, 4);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        dst[i] = static_cast<uint16_t>(bits >> 16);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,f16c")))
void xdna_f16_to_bf16_u16_avx512(const uint16_t* src, uint16_t* dst, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        const __m512 hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16)));
        const __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(dst + i, reinterpret_cast<__m512i>(bh));
    }
    for (; i < n; ++i) {
        const float f = xdna_f16_to_f32(src[i]);
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        dst[i] = static_cast<uint16_t>(bits >> 16);
    }
}

__attribute__((target("avx512f,fma")))
void xdna_accum_row_avx512(const float* src, float* dst, uint32_t n,
                           float alpha, float beta, bool first_k) noexcept {
    if (first_k) {
        if (beta == 0.0f && alpha == 1.0f) {
            std::memcpy(dst, src, static_cast<std::size_t>(n) * sizeof(float));
            return;
        }
        uint32_t i = 0;
        const __m512 va = _mm512_set1_ps(alpha);
        if (beta == 0.0f) {
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), va));
            }
            for (; i < n; ++i) dst[i] = alpha * src[i];
        } else {
            const __m512 vb = _mm512_set1_ps(beta);
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_loadu_ps(src + i), va,
                                                          _mm512_mul_ps(_mm512_loadu_ps(dst + i), vb)));
            }
            for (; i < n; ++i) dst[i] = alpha * src[i] + beta * dst[i];
        }
    } else {
        uint32_t i = 0;
        if (alpha == 1.0f) {
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
            }
            for (; i < n; ++i) dst[i] += src[i];
        } else {
            const __m512 va = _mm512_set1_ps(alpha);
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_loadu_ps(src + i), va, _mm512_loadu_ps(dst + i)));
            }
            for (; i < n; ++i) dst[i] += alpha * src[i];
        }
    }
}
#endif

// Scalar fallback dot product over AMDXDNA_BO_SHMEM / DMA-BUF memory.
float aie2_tiled_dot_scalar(DType b_dt, const float* a, const uint8_t* b_row, uint32_t K) noexcept {
    switch (b_dt) {
        case DType::F32: {
            const auto* bf = reinterpret_cast<const float*>(b_row);
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += a[k] * bf[k];
            return acc;
        }
        case DType::I8: {
            const auto* b8 = reinterpret_cast<const int8_t*>(b_row);
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += a[k] * static_cast<float>(b8[k]);
            return acc;
        }
        case DType::F16: {
            const auto* bh = reinterpret_cast<const uint16_t*>(b_row);
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += a[k] * xdna_f16_to_f32(bh[k]);
            return acc;
        }
        case DType::BF16: {
            const auto* bh = reinterpret_cast<const uint16_t*>(b_row);
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += a[k] * xdna_bf16_to_f32(bh[k]);
            return acc;
        }
        case DType::Q8_0: {
            const uint32_t nb = K / 32u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = b_row + b * 34u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const float d = xdna_f16_to_f32(dh);
                const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
                const float* ab = a + b * 32u;
                float s = 0.0f;
                for (int j = 0; j < 32; ++j) s += ab[j] * static_cast<float>(qs[j]);
                total += s * d;
            }
            return total;
        }
        case DType::Q4_0: {
            const uint32_t nb = K / 32u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = b_row + b * 18u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                const float d = xdna_f16_to_f32(dh);
                const uint8_t* qs = bp + 2;
                const float* ab = a + b * 32u;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t v = qs[j];
                    s += ab[j]      * static_cast<float>(static_cast<int>(v & 0x0Fu) - 8);
                    s += ab[j + 16] * static_cast<float>(static_cast<int>(v >> 4) - 8);
                }
                total += s * d;
            }
            return total;
        }
        case DType::Q4_K: {
            const uint32_t nb = K / 256u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = b_row + b * 144u;
                uint16_t dh, dmh; std::memcpy(&dh, blk, 2); std::memcpy(&dmh, blk + 2, 2);
                const float d = xdna_f16_to_f32(dh);
                const float dmin = xdna_f16_to_f32(dmh);
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                const float* ab = a + b * 256u;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    xdna_get_scale_min_k4(is + 0, scales, sc1, m1);
                    xdna_get_scale_min_k4(is + 1, scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        total += ab[j + l]      * (d1 * static_cast<float>(q[l] & 0x0Fu) - min1);
                        total += ab[j + l + 32] * (d2 * static_cast<float>(q[l] >> 4) - min2);
                    }
                    q += 32; is += 2;
                }
            }
            return total;
        }
        case DType::Q6_K: {
            const uint32_t nb = K / 256u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = b_row + b * 210u;
                uint16_t dh; std::memcpy(&dh, blk + 208, 2);
                const float d = xdna_f16_to_f32(dh);
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float* ab = a + b * 256u;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>(((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        const int8_t q3 = static_cast<int8_t>(((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32);
                        const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32);
                        total += ab[n + l + 0]  * (d * sc[is + 0] * q1);
                        total += ab[n + l + 32] * (d * sc[is + 2] * q2);
                        total += ab[n + l + 64] * (d * sc[is + 4] * q3);
                        total += ab[n + l + 96] * (d * sc[is + 6] * q4);
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            return total;
        }
        case DType::Q5_K: {
            const uint32_t nb = K / 256u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = b_row + b * 176u;
                uint16_t dh, dminh;
                std::memcpy(&dh, blk, 2); std::memcpy(&dminh, blk + 2, 2);
                const float d = xdna_f16_to_f32(dh), dmin = xdna_f16_to_f32(dminh);
                const uint8_t* sc = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* ql = blk + 48;
                const float* ab = a + b * 256u;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t s1, m1, s2, m2;
                    if (is < 4) { s1 = sc[is] & 63; m1 = sc[is + 4] & 63; s2 = sc[is + 1] & 63; m2 = sc[is + 5] & 63; }
                    else {
                        s1 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
                        m1 = (sc[is + 4] >> 4)  | ((sc[is]     >> 6) << 4);
                        s2 = (sc[is + 5] & 0xF) | ((sc[is - 3] >> 6) << 4);
                        m2 = (sc[is + 5] >> 4)  | ((sc[is + 1] >> 6) << 4);
                    }
                    const float d1 = d * s1, min1 = dmin * m1, d2 = d * s2, min2 = dmin * m2;
                    const uint8_t u1 = static_cast<uint8_t>(1u << is), u2 = static_cast<uint8_t>(1u << (is + 1));
                    for (int l = 0; l < 32; ++l) {
                        total += ab[j + l]      * (d1 * static_cast<float>((ql[l] & 0xFu) + ((qh[l] & u1) ? 16u : 0u)) - min1);
                        total += ab[j + l + 32] * (d2 * static_cast<float>((ql[l] >> 4u)   + ((qh[l] & u2) ? 16u : 0u)) - min2);
                    }
                    ql += 32; is += 2;
                }
            }
            return total;
        }
        case DType::MXFP4: {
            const uint32_t nb = K >> 5u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = b_row + b * 17u;
                const uint8_t e = blk[0];
                const uint32_t fbits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23u);
                float d_half; std::memcpy(&d_half, &fbits, 4);
                const float d = 2.0f * d_half;
                const float* ab = a + b * 32u;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t pk = blk[1 + j];
                    s += ab[j] * kXdnaE2M1Lut[pk & 0x0Fu] + ab[j + 16] * kXdnaE2M1Lut[pk >> 4u];
                }
                total += s * d;
            }
            return total;
        }
        case DType::NVFP4: {
            const uint32_t nb = K >> 6u;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = b_row + b * 40u;
                float d;
                std::memcpy(&d, blk, 4);
                const uint8_t* sc = blk + 4;
                const uint8_t* qs = blk + 8;
                const float* ab = a + b * 64u;
                for (int sb = 0; sb < 4; ++sb) {
                    const float eff = d * xdna_fp8_e4m3_pos_to_f32(sc[sb]);
                    float s = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t byte = qs[sb * 8 + j];
                        s += ab[sb * 16 + j * 2 + 0] * kXdnaE2M1Lut[byte & 0x0Fu];
                        s += ab[sb * 16 + j * 2 + 1] * kXdnaE2M1Lut[byte >> 4u];
                    }
                    total += s * eff;
                }
            }
            return total;
        }
        case DType::NVFP4_SPLIT: {
            const uint32_t nb = K >> 4u;
            const uint8_t* sc = b_row + (K >> 1u);
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float eff = xdna_fp8_e4m3_pos_to_f32(sc[b]);
                const float* ab = a + b * 16u;
                float s = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t byte = b_row[b * 8u + j];
                    s += ab[j * 2 + 0] * kXdnaE2M1Lut[byte & 0x0Fu];
                    s += ab[j * 2 + 1] * kXdnaE2M1Lut[byte >> 4u];
                }
                total += s * eff;
            }
            return total;
        }
        default:
            return 0.0f;
    }
}

class XdnaDevice;

class XdnaBuffer final : public Buffer {
public:
    XdnaBuffer(XdnaDevice& dev, int drm_fd, uint32_t bo_handle, std::size_t req_size,
               std::size_t mapped_size, MemDomain domain, void* mapped, uint64_t xdna_addr)
        : dev_(dev),
          drm_fd_(drm_fd),
          bo_handle_(bo_handle),
          req_size_(req_size),
          mapped_size_(mapped_size),
          domain_(domain),
          mapped_(mapped),
          xdna_addr_(xdna_addr) {}

    ~XdnaBuffer() override {
        if (mapped_ && mapped_ != MAP_FAILED) {
            ::munmap(mapped_, mapped_size_);
            mapped_ = nullptr;
        }
        if (bo_handle_ != AMDXDNA_INVALID_BO_HANDLE && drm_fd_ >= 0) {
            drm_gem_close close_req{};
            close_req.handle = bo_handle_;
            (void)xdna_ioctl(drm_fd_, DRM_IOCTL_GEM_CLOSE, &close_req);
        }
    }

    Device& device() const noexcept override;
    std::size_t size_bytes() const noexcept override { return req_size_; }
    MemDomain domain() const noexcept override { return domain_; }
    void* host_ptr() const noexcept override { return mapped_; }
    void* native_handle() const noexcept override {
        return reinterpret_cast<void*>(static_cast<uintptr_t>(bo_handle_));
    }

    uint32_t bo_handle() const noexcept { return bo_handle_; }
    uint64_t xdna_addr() const noexcept { return xdna_addr_; }

    int export_dmabuf_fd() const noexcept override {
        if (bo_handle_ == AMDXDNA_INVALID_BO_HANDLE || drm_fd_ < 0) return -1;
        drm_prime_handle prime{};
        prime.handle = bo_handle_;
        prime.flags = DRM_CLOEXEC | DRM_RDWR;
        prime.fd = -1;
        if (xdna_ioctl(drm_fd_, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime) != 0) {
            return -1;
        }
        return prime.fd;
    }

private:
    XdnaDevice& dev_;
    int drm_fd_ = -1;
    uint32_t bo_handle_ = AMDXDNA_INVALID_BO_HANDLE;
    std::size_t req_size_ = 0;
    std::size_t mapped_size_ = 0;
    MemDomain domain_ = MemDomain::UnifiedShared;
    void* mapped_ = nullptr;
    uint64_t xdna_addr_ = 0;
};

class XdnaStream final : public Stream {
public:
    explicit XdnaStream(XdnaDevice& dev) : dev_(dev) {}
    Device& device() const noexcept override;
    Status synchronize() override { return Status::ok(); }

private:
    XdnaDevice& dev_;
};

class XdnaDevice final : public Device {
public:
    XdnaDevice(std::string dev_path, int fd, uint32_t index)
        : dev_path_(std::move(dev_path)), fd_(fd), index_(index), stream_(*this) {}

    ~XdnaDevice() override {
        destroy_hwctx();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    Status init() {
        info_.id = "xdna:" + std::to_string(index_);
        info_.backend_name = "xdna";
        info_.vendor = "AMD";
        info_.kind = DeviceKind::Npu;
        info_.device_index = index_;

        amdxdna_drm_query_aie_metadata meta{};
        const bool has_meta = query_xdna_info(fd_, DRM_AMDXDNA_QUERY_AIE_METADATA, meta);

        amdxdna_drm_query_clock_metadata clocks{};
        const bool has_clocks = query_xdna_info(fd_, DRM_AMDXDNA_QUERY_CLOCK_METADATA, clocks);

        amdxdna_drm_query_firmware_version fw{};
        const bool has_fw = query_xdna_info(fd_, DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, fw);

        amdxdna_drm_get_resource_info res{};
        const bool has_res = query_xdna_info(fd_, DRM_AMDXDNA_QUERY_RESOURCE_INFO, res);

        amdxdna_drm_get_power_mode pmode{};
        const bool has_pmode = query_xdna_info(fd_, DRM_AMDXDNA_GET_POWER_MODE, pmode);

        uint32_t aie_major = 0;
        uint32_t aie_minor = 0;
        if (has_meta) {
            aie_major = meta.version.major;
            aie_minor = meta.version.minor;
            info_.compute_units = static_cast<uint32_t>(meta.cols) * meta.core.row_count;
        } else {
            amdxdna_drm_query_aie_version ver{};
            if (query_xdna_info(fd_, DRM_AMDXDNA_QUERY_AIE_VERSION, ver)) {
                aie_major = ver.major;
                aie_minor = ver.minor;
            }
        }

        if (aie_major >= 2) {
            info_.arch = "xdna2";
            info_.name = "AMD XDNA2 NPU (AIE2P)";
        } else if (aie_major == 1) {
            info_.arch = "xdna1";
            info_.name = "AMD XDNA1 NPU (Phoenix AIE2)";
        } else {
            info_.arch = "xdna";
            info_.name = "AMD XDNA NPU";
        }

        if (has_clocks) {
            info_.clock_mhz = clocks.h_clock.freq_mhz > 0 ? clocks.h_clock.freq_mhz
                                                          : clocks.mp_npu_clock.freq_mhz;
        }
        if (has_res) {
            if (info_.clock_mhz == 0 && res.npu_clk_max > 0) {
                info_.clock_mhz = static_cast<uint32_t>(res.npu_clk_max);
            }
            if (res.npu_tops_max > 0) {
                info_.tflops_int8 = static_cast<double>(res.npu_tops_max);
            }
        }
        if (info_.tflops_int8 == 0.0 && info_.compute_units > 0 && info_.clock_mhz > 0) {
            info_.tflops_int8 = (static_cast<double>(info_.compute_units) * 512.0 *
                                 static_cast<double>(info_.clock_mhz) * 1e6) /
                                1e12;
        }

        struct sysinfo si_mem{};
        if (::sysinfo(&si_mem) == 0) {
            const uint64_t unit = si_mem.mem_unit ? si_mem.mem_unit : 1;
            info_.mem_total_bytes = static_cast<uint64_t>(si_mem.totalram) * unit;
            info_.mem_avail_bytes = static_cast<uint64_t>(si_mem.freeram) * unit;
        }
        {
            std::ifstream mf("/proc/meminfo");
            std::string key;
            uint64_t kb = 0;
            std::string unit_s;
            while (mf >> key >> kb >> unit_s) {
                if (key == "MemAvailable:") {
                    info_.mem_avail_bytes = kb * 1024ull;
                    break;
                }
            }
        }

        if (const char* xdir = std::getenv("SMOOTHINFER_XDNA_XCLBIN_DIR"); xdir && xdir[0]) {
            xclbin_dir_ = xdir;
        }
        hwctx_ready_ = init_aie2_hw(aie_major, has_meta ? meta.cols : 4u);
        if (hwctx_ready_ && query_xdna_info(fd_, DRM_AMDXDNA_QUERY_CLOCK_METADATA, clocks)) {
            if (clocks.h_clock.freq_mhz > 0) info_.clock_mhz = clocks.h_clock.freq_mhz;
        }

#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        has_avx512_vnni_ = (__builtin_cpu_supports("avx512f") != 0 &&
                            __builtin_cpu_supports("avx512bw") != 0 &&
                            __builtin_cpu_supports("avx512vl") != 0 &&
                            __builtin_cpu_supports("avx512vnni") != 0 &&
                            __builtin_cpu_supports("fma") != 0 &&
                            __builtin_cpu_supports("f16c") != 0);
        has_avx512_bf16_ = (has_avx512_vnni_ && __builtin_cpu_supports("avx512bf16") != 0);
        has_clflushopt_ = (__builtin_cpu_supports("clflushopt") != 0);
#endif

        info_.unified_memory = true;
        info_.supports_dmabuf = true;
        info_.coherent_host_group_id = 1;
        info_.supported_ops = OpBit::Gemm | OpBit::Copy;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::Q8_0 | QuantBit::Q4_0 | QuantBit::Q4_K |
                                 QuantBit::Q5_K | QuantBit::Q6_K | QuantBit::I8 | QuantBit::MXFP4 | QuantBit::NVFP4 | QuantBit::NVFP4_SPLIT;

        char hwctx_desc[64];
        if (aie2_ready_) {
            std::snprintf(hwctx_desc, sizeof(hwctx_desc), "live(16cores,%zucus)", aie2_kernels_.size());
        } else if (hwctx_ready_) {
            std::snprintf(hwctx_desc, sizeof(hwctx_desc), "live(no-kernels)");
        } else {
            std::snprintf(hwctx_desc, sizeof(hwctx_desc), "shmem-tiled");
        }
        char extra[448];
        std::snprintf(
            extra, sizeof(extra),
            "dev=%s aie=%u.%u grid=%ux%u(core=%u,mem=%u,shim=%u) clk=%uMHz fw=%u.%u.%u.%u power=%s hwctx=%s",
            dev_path_.c_str(),
            aie_major, aie_minor,
            has_meta ? meta.cols : 0u,
            has_meta ? meta.rows : 0u,
            has_meta ? meta.core.row_count : 0u,
            has_meta ? meta.mem.row_count : 0u,
            has_meta ? meta.shim.row_count : 0u,
            info_.clock_mhz,
            has_fw ? fw.major : 0u,
            has_fw ? fw.minor : 0u,
            has_fw ? fw.patch : 0u,
            has_fw ? fw.build : 0u,
            has_pmode ? power_mode_name(pmode.power_mode) : "n/a",
            hwctx_desc);
        info_.extra_info = extra;

        return Status::ok();
    }

    const DeviceInfo& info() const noexcept override { return info_; }
    DeviceInfo& mutable_info() noexcept override { return info_; }

    StatusOr<BufferPtr> allocate(std::size_t bytes, MemDomain domain) override {
        const std::size_t aligned = align_page(bytes);

        amdxdna_drm_create_bo create_req{};
        create_req.flags = 0;
        create_req.vaddr = 0;
        create_req.size = aligned;
        create_req.type = AMDXDNA_BO_SHMEM;
        create_req.handle = AMDXDNA_INVALID_BO_HANDLE;

        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &create_req) != 0) {
            return Status::out_of_memory(
                "DRM_IOCTL_AMDXDNA_CREATE_BO failed: " + std::string(std::strerror(errno)));
        }

        amdxdna_drm_get_bo_info bo_info{};
        bo_info.handle = create_req.handle;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &bo_info) != 0) {
            drm_gem_close close_req{};
            close_req.handle = create_req.handle;
            (void)xdna_ioctl(drm_fd_or_fd(), DRM_IOCTL_GEM_CLOSE, &close_req);
            return Status::device_error(
                "DRM_IOCTL_AMDXDNA_GET_BO_INFO failed: " + std::string(std::strerror(errno)));
        }

        void* mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED,
                              fd_, static_cast<off_t>(bo_info.map_offset));
        if (mapped == MAP_FAILED) {
            drm_gem_close close_req{};
            close_req.handle = create_req.handle;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &close_req);
            return Status::io_error(
                "mmap(AMDXDNA_BO_SHMEM) failed: " + std::string(std::strerror(errno)));
        }

        const MemDomain eff_domain = (domain == MemDomain::DeviceLocal)
                                         ? MemDomain::UnifiedShared
                                         : domain;
        return BufferPtr(std::make_shared<XdnaBuffer>(
            *this, fd_, create_req.handle, bytes, aligned, eff_domain, mapped, bo_info.xdna_addr));
    }

    StatusOr<BufferPtr> import_dmabuf(int dmabuf_fd, std::size_t bytes) override {
        if (dmabuf_fd < 0 || bytes == 0) {
            return Status::invalid_argument("Invalid DMA-BUF fd or size for xdna:0");
        }

        drm_prime_handle prime{};
        prime.fd = dmabuf_fd;
        if (xdna_ioctl(fd_, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime) != 0) {
            return Status::device_error(
                "DRM_IOCTL_PRIME_FD_TO_HANDLE failed on amdxdna: " +
                std::string(std::strerror(errno)));
        }

        const std::size_t aligned = align_page(bytes);
        void* mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf_fd, 0);
        if (mapped == MAP_FAILED) {
            amdxdna_drm_get_bo_info bo_info{};
            bo_info.handle = prime.handle;
            if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &bo_info) == 0) {
                mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED,
                                fd_, static_cast<off_t>(bo_info.map_offset));
            }
            if (mapped == MAP_FAILED) mapped = nullptr;
        }

        return BufferPtr(std::make_shared<XdnaBuffer>(
            *this, fd_, prime.handle, bytes, aligned, MemDomain::DmaBuf, mapped, 0));
    }

    Status copy_to_device(Buffer& dst, std::size_t dst_offset,
                          const void* src, std::size_t bytes) override {
        if (!dst.host_ptr() || dst_offset + bytes > dst.size_bytes()) {
            return Status::invalid_argument("xdna copy_to_device out of range");
        }
        if (bytes > 0) {
            std::memcpy(static_cast<uint8_t*>(dst.host_ptr()) + dst_offset, src, bytes);
            if (hwctx_ready_) sync_bo(dst, SYNC_DIRECT_TO_DEVICE, dst_offset, bytes);
        }
        return Status::ok();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (!src.host_ptr() || src_offset + bytes > src.size_bytes()) {
            return Status::invalid_argument("xdna copy_from_device out of range");
        }
        if (bytes > 0) {
            if (hwctx_ready_) sync_bo(src, SYNC_DIRECT_FROM_DEVICE, src_offset, bytes);
            std::memcpy(dst, static_cast<const uint8_t*>(src.host_ptr()) + src_offset, bytes);
        }
        return Status::ok();
    }

    // Parallel SIMD GEMM operating directly on AMDXDNA_BO_SHMEM / zero-copy DMA-BUF allocations.
    // Supports F32, F16, BF16, Q8_0, Q4_0, Q4_K, and Q6_K weights (trans_b=true).
    Status op_gemm(Stream&, const Buffer& a, const Buffer& b, Buffer& c,
                   const GemmParams& p) override {
        if (p.M == 0 || p.N == 0 || p.K == 0) return Status::ok();
        if (!a.host_ptr() || !b.host_ptr() || !c.host_ptr()) {
            return Status::invalid_argument("xdna:0 op_gemm requires mapped AMDXDNA_BO_SHMEM/DMA-BUF buffers");
        }
        if (!p.trans_b && p.b_dtype != DType::F32) {
            return Status::invalid_argument("xdna:0 quantized op_gemm requires trans_b=true");
        }

        const auto* ap = static_cast<const float*>(a.host_ptr());
        const auto* bp = static_cast<const uint8_t*>(b.host_ptr());
        auto* cp = static_cast<float*>(c.host_ptr());
        const std::size_t out_ldc = (p.ldc > 0u) ? p.ldc : p.N;
        const std::size_t b_row_bytes = dtype_nbytes(p.b_dtype, p.K);

        // Primary path: native 16-core Phoenix AIE2 NPU silicon execution via amdxdna DRM ioctls!
        // Process bulk rows in AIE2 tiles while rem_m >= 64; any small tail (e.g. M=513 -> 1 row)
        // falls through directly to the AVX-512 VNNI/BF16 tail path instead of padding 1 row to 128!
        uint32_t m_done = 0u;
        if (aie2_ready_ && p.trans_b && p.M >= 64u && p.N >= 256u && p.K >= 256u) {
            if (try_op_gemm_aie2_hw(ap, bp, cp, b_row_bytes, p, m_done)) {
                if (m_done >= p.M) return Status::ok();
                // Advance pointers and reduce M to just the remaining tail rows (< 64)
                ap += static_cast<std::size_t>(m_done) * p.K;
                cp += static_cast<std::size_t>(m_done) * out_ldc;
            }
        }
        const uint32_t eff_M = p.M - m_done;

#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
        // High-throughput AVX-512_BF16 8x48 outer-product tiled prefill over AMDXDNA_BO_SHMEM / DMA-BUF!
        const bool bf16_dt_ok = (p.b_dtype == DType::F32 || p.b_dtype == DType::F16 ||
                                 p.b_dtype == DType::BF16 || p.b_dtype == DType::I8 || p.b_dtype == DType::Q8_0 ||
                                 p.b_dtype == DType::Q4_0 || p.b_dtype == DType::Q4_K ||
                                 p.b_dtype == DType::Q5_K || p.b_dtype == DType::Q6_K || p.b_dtype == DType::MXFP4 || p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT);
        const uint32_t blk_el = static_cast<uint32_t>(dtype_block_elements(p.b_dtype));
        const uint32_t blk_sz = static_cast<uint32_t>(dtype_block_bytes(p.b_dtype));
        if (has_avx512_bf16_ && p.trans_b && bf16_dt_ok && eff_M >= 16u && p.K >= 256u &&
            (p.K % 32u == 0u) && (p.K % blk_el == 0u)) {
            constexpr uint32_t NR = 48u;
            const uint32_t kc_base = std::max<uint32_t>(blk_el, (512u / blk_el) * blk_el);
            const uint32_t n_panels = (p.N + NR - 1u) / NR;
            const uint32_t k_pairs = p.K >> 1;
            thread_local std::vector<uint32_t> a_bf16;
            const std::size_t need_a = static_cast<std::size_t>(eff_M) * k_pairs;
            if (a_bf16.size() < need_a) a_bf16.resize(need_a);
            uint32_t* const dst_bf16 = a_bf16.data();
            if (static_cast<std::size_t>(eff_M) * p.K >= 262144u) {
                pool_.parallel_for_capped(eff_M, p.max_threads, [&](std::size_t m_b, std::size_t m_e) {
                    for (std::size_t m = m_b; m < m_e; ++m) {
                        xdna_f32_to_bf16_pairs_avx512(ap + m * p.K, dst_bf16 + m * k_pairs, p.K);
                    }
                });
            } else {
                for (uint32_t m = 0; m < eff_M; ++m) {
                    xdna_f32_to_bf16_pairs_avx512(ap + static_cast<std::size_t>(m) * p.K,
                                                  dst_bf16 + static_cast<std::size_t>(m) * k_pairs, p.K);
                }
            }
            const uint32_t* const a_bf16_ptr = a_bf16.data();
            pool_.parallel_for_capped(n_panels, p.max_threads, [&](std::size_t p_begin, std::size_t p_end) {
                thread_local std::vector<float> tmp16;
                thread_local std::vector<uint32_t> packed_bf16;
                thread_local std::vector<float> c_tile;
                const std::size_t need_t = 16ull * kc_base;
                const std::size_t need_pb = static_cast<std::size_t>(kc_base >> 1) * NR;
                const std::size_t need_ct = static_cast<std::size_t>(eff_M) * NR;
                if (tmp16.size() < need_t) tmp16.resize(need_t);
                if (packed_bf16.size() < need_pb) packed_bf16.resize(need_pb);
                if (c_tile.size() < need_ct) c_tile.resize(need_ct);
                for (std::size_t pi = p_begin; pi < p_end; ++pi) {
                    const uint32_t n0 = static_cast<uint32_t>(pi) * NR;
                    const uint32_t cols = std::min<uint32_t>(NR, p.N - n0);
                    std::fill(c_tile.begin(), c_tile.begin() + need_ct, 0.0f);
                    for (uint32_t k0 = 0; k0 < p.K; k0 += kc_base) {
                        const uint32_t kc = std::min<uint32_t>(kc_base, p.K - k0);
                        const std::size_t byte_off = (k0 / blk_el) * blk_sz;
                        for (uint32_t c0 = 0; c0 < NR; c0 += 16) {
                            const uint32_t sub_cols = (c0 < cols) ? std::min<uint32_t>(16u, cols - c0) : 0u;
                            for (uint32_t i = 0; i < sub_cols; ++i) {
                                if (p.b_dtype == DType::NVFP4_SPLIT) {
                                    xdna_dequantize_nvfp4_split_slice_avx512(bp + (n0 + c0 + i) * b_row_bytes, p.K, k0,
                                                                             tmp16.data() + static_cast<std::size_t>(i) * kc, kc);
                                } else {
                                    xdna_dequantize_row_avx512(p.b_dtype,
                                                               bp + (n0 + c0 + i) * b_row_bytes + byte_off,
                                                               tmp16.data() + static_cast<std::size_t>(i) * kc, kc);
                                }
                            }
                            for (uint32_t i = sub_cols; i < 16u; ++i) {
                                std::fill_n(tmp16.data() + static_cast<std::size_t>(i) * kc, kc, 0.0f);
                            }
                            xdna_pack_subpanel_16_bf16_avx512(tmp16.data(), kc, kc, c0, packed_bf16.data());
                        }
                        xdna_run_panel_48_bf16_avx512(a_bf16_ptr + (k0 >> 1), eff_M, k_pairs,
                                                      packed_bf16.data(), kc >> 1, c_tile.data());
                    }
                    for (uint32_t m = 0; m < eff_M; ++m) {
                        float* dst_row = cp + static_cast<std::size_t>(m) * out_ldc + p.c_col_offset + n0;
                        const float* src_row = c_tile.data() + static_cast<std::size_t>(m) * NR;
                        if (p.beta == 0.0f) {
                            if (p.alpha == 1.0f) {
                                std::memcpy(dst_row, src_row, cols * sizeof(float));
                            } else {
                                for (uint32_t cc = 0; cc < cols; ++cc) dst_row[cc] = p.alpha * src_row[cc];
                            }
                        } else {
                            for (uint32_t cc = 0; cc < cols; ++cc) {
                                dst_row[cc] = p.alpha * src_row[cc] + p.beta * dst_row[cc];
                            }
                        }
                    }
                }
            });
            return Status::ok();
        }

        const bool q_vnni_ok = has_avx512_vnni_ && p.trans_b && p.K >= 256u && p.N >= 32u &&
                               ((p.b_dtype == DType::Q8_0 && (p.K & 31u) == 0u) ||
                                (p.b_dtype == DType::Q4_0 && (p.K & 31u) == 0u) ||
                                (p.b_dtype == DType::Q4_K && (p.K & 255u) == 0u) ||
                                (p.b_dtype == DType::Q6_K && (p.K & 255u) == 0u));
        if (q_vnni_ok) {
            const uint32_t nb = p.K >> 5;
            thread_local std::vector<XdnaQ8_1> a_q8;
            const std::size_t need = static_cast<std::size_t>(eff_M) * nb;
            if (a_q8.size() < need) a_q8.resize(need);
            for (uint32_t m = 0; m < eff_M; ++m) {
                xdna_quantize_q8_1(ap + static_cast<std::size_t>(m) * p.K,
                                   a_q8.data() + static_cast<std::size_t>(m) * nb, p.K);
            }
            const XdnaQ8_1* const a_q8_ptr = a_q8.data();
            pool_.parallel_for_capped(p.N, p.max_threads, [&](std::size_t n_begin, std::size_t n_end) {
                for (std::size_t j = n_begin; j < n_end; ++j) {
                    if (j + 2 < n_end) __builtin_prefetch(bp + (j + 2) * b_row_bytes, 0, 1);
                    const uint8_t* brow = bp + j * b_row_bytes;
                    for (uint32_t i = 0; i < eff_M; ++i) {
                        const XdnaQ8_1* ai = a_q8_ptr + static_cast<std::size_t>(i) * nb;
                        float acc = 0.0f;
                        switch (p.b_dtype) {
                            case DType::Q8_0: acc = xdna_dot_q8_0_vnni(ai, brow, p.K); break;
                            case DType::Q4_0: acc = xdna_dot_q4_0_vnni(ai, brow, p.K); break;
                            case DType::Q4_K: acc = xdna_dot_q4_k_vnni(ai, brow, p.K); break;
                            case DType::Q6_K: acc = xdna_dot_q6_k_vnni(ai, brow, p.K); break;
                            default: break;
                        }
                        const float val = p.alpha * acc;
                        float& dst = cp[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                        dst = (p.beta == 0.0f) ? val : (val + p.beta * dst);
                    }
                }
            });
            return Status::ok();
        }
#endif

        pool_.parallel_for_capped(p.N, p.max_threads, [&](std::size_t n_begin, std::size_t n_end) {
            for (std::size_t j = n_begin; j < n_end; ++j) {
                const uint8_t* brow = bp + j * b_row_bytes;
                for (uint32_t i = 0; i < eff_M; ++i) {
                    const float* ai = ap + static_cast<std::size_t>(i) * p.K;
                    float acc = 0.0f;
                    if (p.trans_b) {
#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
                        if (has_avx512_vnni_) {
                            if (p.b_dtype == DType::F32) acc = xdna_dot_f32_avx512(ai, reinterpret_cast<const float*>(brow), p.K);
                            else if (p.b_dtype == DType::F16) acc = xdna_dot_f16_avx512(ai, reinterpret_cast<const uint16_t*>(brow), p.K);
                            else if (p.b_dtype == DType::BF16) acc = xdna_dot_bf16_avx512(ai, reinterpret_cast<const uint16_t*>(brow), p.K);
                            else acc = aie2_tiled_dot_scalar(p.b_dtype, ai, brow, p.K);
                        } else
#endif
                        {
                            acc = aie2_tiled_dot_scalar(p.b_dtype, ai, brow, p.K);
                        }
                    } else {
                        const auto* bf = reinterpret_cast<const float*>(bp);
                        for (uint32_t k = 0; k < p.K; ++k) {
                            acc += ai[k] * bf[static_cast<std::size_t>(k) * p.N + j];
                        }
                    }
                    const float val = p.alpha * acc;
                    float& dst = cp[static_cast<std::size_t>(i) * out_ldc + p.c_col_offset + j];
                    dst = (p.beta == 0.0f) ? val : (val + p.beta * dst);
                }
            }
        });
        return Status::ok();
    }

    Stream& default_stream() noexcept override { return stream_; }
    Status synchronize() override { return Status::ok(); }

private:
    int drm_fd_or_fd() const noexcept { return fd_; }

    struct RawBo {
        uint32_t handle = AMDXDNA_INVALID_BO_HANDLE;
        std::size_t size = 0;
        void* mapped = nullptr;
        uint64_t xdna_addr = 0;
        bool own_mmap = false;
    };

    struct Aie2Kernel {
        uint32_t cu_idx = 0;
        uint32_t M = 0;
        uint32_t K = 0;
        uint32_t N = 0;
        RawBo pdi_bo{};
        RawBo insts_bo{};
        uint32_t insts_words = 0;
    };

    void sync_bo_handle(uint32_t handle, uint32_t dir, std::size_t off, std::size_t sz) const noexcept {
        if (handle == AMDXDNA_INVALID_BO_HANDLE || sz == 0 || fd_ < 0) return;
        amdxdna_drm_sync_bo sync{};
        sync.handle = handle;
        sync.direction = dir;
        sync.offset = off;
        sync.size = sz;
        (void)xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_SYNC_BO, &sync);
    }

    void sync_bo(const Buffer& buf, uint32_t dir, std::size_t off, std::size_t sz) const noexcept {
        if (auto* xb = dynamic_cast<const XdnaBuffer*>(&buf)) {
            sync_bo_handle(xb->bo_handle(), dir, off, align_page(sz));
        }
    }

    bool create_raw_bo(std::size_t bytes, uint32_t bo_type, RawBo& out) {
        out = {};
        const std::size_t aligned = align_page(bytes);
        amdxdna_drm_create_bo req{};
        req.size = aligned;
        req.type = bo_type;
        req.handle = AMDXDNA_INVALID_BO_HANDLE;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &req) != 0 ||
            req.handle == AMDXDNA_INVALID_BO_HANDLE) {
            return false;
        }
        amdxdna_drm_get_bo_info info{};
        info.handle = req.handle;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info) != 0) {
            drm_gem_close cl{};
            cl.handle = req.handle;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            return false;
        }
        out.handle = req.handle;
        out.size = aligned;
        out.xdna_addr = info.xdna_addr;
        if (bo_type == AMDXDNA_BO_DEV) {
            // DEV BO lives inside the 64 MiB-aligned DEV_HEAP mapping.
            if (!dev_heap_mapped_ || info.xdna_addr < dev_heap_xdna_addr_) {
                free_raw_bo(out);
                return false;
            }
            out.mapped = static_cast<uint8_t*>(dev_heap_mapped_) + (info.xdna_addr - dev_heap_xdna_addr_);
            out.own_mmap = false;
        } else {
            void* ptr = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED,
                               fd_, static_cast<off_t>(info.map_offset));
            if (ptr == MAP_FAILED) {
                free_raw_bo(out);
                return false;
            }
            out.mapped = ptr;
            out.own_mmap = true;
        }
        return true;
    }

    void free_raw_bo(RawBo& bo) noexcept {
        if (bo.own_mmap && bo.mapped && bo.mapped != MAP_FAILED) {
            ::munmap(bo.mapped, bo.size);
        }
        bo.mapped = nullptr;
        bo.own_mmap = false;
        if (bo.handle != AMDXDNA_INVALID_BO_HANDLE && fd_ >= 0) {
            drm_gem_close cl{};
            cl.handle = bo.handle;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            bo.handle = AMDXDNA_INVALID_BO_HANDLE;
        }
        bo.size = 0;
        bo.xdna_addr = 0;
    }

    static bool read_binary_file(const fs::path& path, std::vector<uint8_t>& out) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) return false;
        const auto sz = ifs.tellg();
        if (sz <= 0) return false;
        out.resize(static_cast<std::size_t>(sz));
        ifs.seekg(0, std::ios::beg);
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
    }

    std::vector<fs::path> candidate_kernel_dirs() const {
        std::vector<fs::path> dirs;
        if (!xclbin_dir_.empty()) dirs.emplace_back(xclbin_dir_);
        Dl_info dli{};
        if (::dladdr(reinterpret_cast<const void*>(&xdna_ioctl), &dli) != 0 && dli.dli_fname) {
            std::error_code ec;
            fs::path so_dir = fs::weakly_canonical(fs::path(dli.dli_fname), ec).parent_path();
            if (!so_dir.empty()) {
                dirs.push_back(so_dir / "xdna_kernels" / "npu1");
                dirs.push_back(so_dir / "xdna_kernels");
            }
        }
#ifdef SI_XDNA_DEFAULT_KERNEL_DIR
        dirs.emplace_back(SI_XDNA_DEFAULT_KERNEL_DIR);
#endif
        return dirs;
    }

    bool init_aie2_hw(uint32_t aie_major, uint32_t num_cols) {
        if (const char* dis = std::getenv("SI_XDNA_DISABLE_AIE2"); dis && dis[0] == '1') {
            return false;
        }
        if (aie_major != 1u || num_cols < 4u) return false;

        // 1. Allocate 64 MiB AMDXDNA_BO_DEV_HEAP and map it at a 64 MiB-aligned virtual address
        //    (required by Phoenix AIE2 firmware aie2_send_host_buf_msgs).
        constexpr std::size_t kHeapSize = 64ull * 1024ull * 1024ull;
        amdxdna_drm_create_bo heap_req{};
        heap_req.size = kHeapSize;
        heap_req.type = AMDXDNA_BO_DEV_HEAP;
        heap_req.handle = AMDXDNA_INVALID_BO_HANDLE;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &heap_req) != 0 ||
            heap_req.handle == AMDXDNA_INVALID_BO_HANDLE) {
            return false;
        }
        amdxdna_drm_get_bo_info heap_info{};
        heap_info.handle = heap_req.handle;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &heap_info) != 0) {
            drm_gem_close cl{};
            cl.handle = heap_req.handle;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            return false;
        }
        void* reserve = ::mmap(nullptr, kHeapSize * 2u, PROT_NONE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (reserve == MAP_FAILED) {
            drm_gem_close cl{};
            cl.handle = heap_req.handle;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            return false;
        }
        const uintptr_t aligned_addr =
            (reinterpret_cast<uintptr_t>(reserve) + kHeapSize - 1u) & ~(kHeapSize - 1u);
        void* mapped = ::mmap(reinterpret_cast<void*>(aligned_addr), kHeapSize,
                              PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                              fd_, static_cast<off_t>(heap_info.map_offset));
        if (mapped == MAP_FAILED) {
            ::munmap(reserve, kHeapSize * 2u);
            drm_gem_close cl{};
            cl.handle = heap_req.handle;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            return false;
        }
        dev_heap_handle_ = heap_req.handle;
        dev_heap_reserve_ = reserve;
        dev_heap_reserve_size_ = kHeapSize * 2u;
        dev_heap_mapped_ = mapped;
        dev_heap_xdna_addr_ = heap_info.xdna_addr;

        // 2. Create live 16-core (4x4 column) hardware context + timeline syncobj.
        amdxdna_qos_info qos{};
        qos.gops = 10000u;
        qos.dma_bandwidth = 30u;
        qos.priority = AMDXDNA_QOS_HIGH_PRIORITY;

        amdxdna_drm_create_hwctx hreq{};
        hreq.qos_p = reinterpret_cast<uint64_t>(&qos);
        hreq.num_tiles = 16u;
        hreq.max_opc = 8192u;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &hreq) != 0 ||
            hreq.handle == AMDXDNA_INVALID_CTX_HANDLE) {
            destroy_hwctx();
            return false;
        }
        hwctx_handle_ = hreq.handle;
        syncobj_handle_ = hreq.syncobj_handle;

        // 3. Discover and load prebuilt 16-core Phoenix AIE2 BF16->FP32 GEMM PDIs + insts.
        struct Spec { const char* tag; uint32_t M; uint32_t K; uint32_t N; };
        static constexpr Spec kSpecs[] = {
            {"bf16_f32_128x512x512",   128u,  512u,  512u},
            {"bf16_f32_128x1024x512",  128u, 1024u,  512u},
            {"bf16_f32_256x1024x1024", 256u, 1024u, 1024u},
            {"bf16_f32_512x512x512",   512u,  512u,  512u},
            {"bf16_f32_512x1024x1024", 512u, 1024u, 1024u},
            {"bf16_f32_256x2048x512",  256u, 2048u,  512u},
            {"bf16_f32_256x2048x768",  256u, 2048u,  768u},
            {"bf16_f32_512x2048x512",  512u, 2048u,  512u},
            {"bf16_f32_512x2048x768",  512u, 2048u,  768u},
        };

        fs::path kdir;
        for (const auto& cand : candidate_kernel_dirs()) {
            std::error_code ec;
            if (fs::exists(cand / "bf16_f32_128x512x512.pdi", ec)) {
                kdir = cand;
                break;
            }
        }
        if (kdir.empty()) {
            return true; // hwctx is live, but no prebuilt kernels found
        }

        std::vector<uint8_t> pdi_bytes, insts_bytes;
        uint32_t max_a_bytes = 0, max_b_bytes = 0, max_c_bytes = 0;
        for (const auto& s : kSpecs) {
            if (!read_binary_file(kdir / (std::string(s.tag) + ".pdi"), pdi_bytes) ||
                !read_binary_file(kdir / (std::string(s.tag) + ".insts.bin"), insts_bytes) ||
                (insts_bytes.size() % 4u) != 0u) {
                continue;
            }
            Aie2Kernel k{};
            k.cu_idx = static_cast<uint32_t>(aie2_kernels_.size());
            k.M = s.M;
            k.K = s.K;
            k.N = s.N;
            k.insts_words = static_cast<uint32_t>(insts_bytes.size() / 4u);
            if (!create_raw_bo(pdi_bytes.size(), AMDXDNA_BO_DEV, k.pdi_bo) ||
                !create_raw_bo(insts_bytes.size(), AMDXDNA_BO_DEV, k.insts_bo)) {
                free_raw_bo(k.pdi_bo);
                free_raw_bo(k.insts_bo);
                continue;
            }
            std::memcpy(k.pdi_bo.mapped, pdi_bytes.data(), pdi_bytes.size());
            std::memcpy(k.insts_bo.mapped, insts_bytes.data(), insts_bytes.size());
            sync_bo_handle(k.pdi_bo.handle, SYNC_DIRECT_TO_DEVICE, 0, k.pdi_bo.size);
            sync_bo_handle(k.insts_bo.handle, SYNC_DIRECT_TO_DEVICE, 0, k.insts_bo.size);

            max_a_bytes = std::max(max_a_bytes, s.M * s.K * 2u);
            max_b_bytes = std::max(max_b_bytes, s.N * s.K * 2u);
            max_c_bytes = std::max(max_c_bytes, s.M * s.N * 4u);
            aie2_kernels_.push_back(k);
        }

        if (aie2_kernels_.empty()) return true;

        // 4. Register all loaded PDIs as CUs in the single Phoenix hardware context.
        const std::size_t cfg_bytes =
            sizeof(amdxdna_hwctx_param_config_cu) +
            aie2_kernels_.size() * sizeof(amdxdna_cu_config);
        std::vector<uint8_t> cfg_buf(cfg_bytes, 0);
        auto* cfg = reinterpret_cast<amdxdna_hwctx_param_config_cu*>(cfg_buf.data());
        cfg->num_cus = static_cast<uint16_t>(aie2_kernels_.size());
        for (std::size_t i = 0; i < aie2_kernels_.size(); ++i) {
            cfg->cu_configs[i].cu_bo = aie2_kernels_[i].pdi_bo.handle;
            cfg->cu_configs[i].cu_func = 0;
        }
        amdxdna_drm_config_hwctx creq{};
        creq.handle = hwctx_handle_;
        creq.param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU;
        creq.param_val = reinterpret_cast<uint64_t>(cfg_buf.data());
        creq.param_val_size = static_cast<uint32_t>(cfg_bytes);
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &creq) != 0) {
            free_aie2_resources();
            return true;
        }

        // 5. Allocate persistent double-buffered A/B/C SHMEM & CMD scratch BOs (zero per-GEMM allocs!).
        bool scratch_ok = true;
        for (int s = 0; s < 2 && scratch_ok; ++s) {
            scratch_ok = create_raw_bo(max_a_bytes, AMDXDNA_BO_SHMEM, scratch_a_bo_[s]) &&
                         create_raw_bo(max_b_bytes, AMDXDNA_BO_SHMEM, scratch_b_bo_[s]) &&
                         create_raw_bo(max_c_bytes, AMDXDNA_BO_SHMEM, scratch_c_bo_[s]) &&
                         create_raw_bo(4096u, AMDXDNA_BO_CMD, scratch_cmd_bo_[s]);
        }
        if (!scratch_ok) {
            free_aie2_resources();
            return true;
        }

        aie2_ready_ = true;
        return true;
    }

    void free_aie2_resources() noexcept {
        aie2_ready_ = false;
        last_cu_idx_ = -1;
        for (int s = 0; s < 2; ++s) {
            free_raw_bo(scratch_a_bo_[s]);
            free_raw_bo(scratch_b_bo_[s]);
            free_raw_bo(scratch_c_bo_[s]);
            free_raw_bo(scratch_cmd_bo_[s]);
        }
        for (auto& k : aie2_kernels_) {
            free_raw_bo(k.pdi_bo);
            free_raw_bo(k.insts_bo);
        }
        aie2_kernels_.clear();
    }

    void destroy_hwctx() noexcept {
        free_aie2_resources();
        if (hwctx_handle_ != AMDXDNA_INVALID_CTX_HANDLE && fd_ >= 0) {
            amdxdna_drm_destroy_hwctx req{};
            req.handle = hwctx_handle_;
            (void)xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &req);
            hwctx_handle_ = AMDXDNA_INVALID_CTX_HANDLE;
            syncobj_handle_ = AMDXDNA_INVALID_FENCE_HANDLE;
        }
        if (dev_heap_reserve_ && dev_heap_reserve_ != MAP_FAILED) {
            ::munmap(dev_heap_reserve_, dev_heap_reserve_size_);
            dev_heap_reserve_ = nullptr;
            dev_heap_mapped_ = nullptr;
            dev_heap_reserve_size_ = 0;
        }
        if (dev_heap_handle_ != AMDXDNA_INVALID_BO_HANDLE && fd_ >= 0) {
            drm_gem_close cl{};
            cl.handle = dev_heap_handle_;
            (void)xdna_ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &cl);
            dev_heap_handle_ = AMDXDNA_INVALID_BO_HANDLE;
        }
        dev_heap_xdna_addr_ = 0;
    }

    // Pick ONE single CU for the entire GEMM to avoid ~3.5 ms Phoenix AIE2 PDI fabric reload penalties!
    // Also accounts for sticky active CU (`last_cu_idx_`) so consecutive layers/projections reuse the same PDI.
    const Aie2Kernel* select_aie2_kernel_gemm(uint32_t total_m, uint32_t total_k, uint32_t total_n) const noexcept {
        const Aie2Kernel* best = nullptr;
        double best_ms = 1e30;
        for (const auto& k : aie2_kernels_) {
            // How many M tiles will run on AIE2 (tail < 64 goes to capped CPU fallback, zero padding waste!)
            const uint32_t m_full = total_m / k.M;
            const uint32_t m_rem  = total_m - m_full * k.M;
            const uint32_t m_tiles = m_full + ((m_rem >= 64u) ? 1u : 0u);
            if (m_tiles == 0u) continue;
            const uint32_t k_tiles = (total_k + k.K - 1u) / k.K;
            const uint32_t n_tiles = (total_n + k.N - 1u) / k.N;
            const double tile_flops = 2.0 * static_cast<double>(k.M) * static_cast<double>(k.N) * static_cast<double>(k.K);
            // Effective per-CU silicon rate: 64x64x64 (M>=256) ~1.25 TF, 32x64x64 (M=128) ~0.95 TF;
            // plus ~0.08 ms fixed ioctl/C-flush overhead per tile submission.
            const double eff_tflops = (k.M >= 256u) ? 1.25 : 0.95;
            const double total_tiles = static_cast<double>(m_tiles) * static_cast<double>(k_tiles) * static_cast<double>(n_tiles);
            double est_ms = total_tiles * ((tile_flops / (eff_tflops * 1e9)) + 0.08);
            // Include tiny CPU tail cost if m_rem < 64 (~0.25 TF on 2T AVX-512)
            if (m_rem > 0u && m_rem < 64u) {
                const double tail_flops = 2.0 * static_cast<double>(m_rem) * static_cast<double>(total_n) * static_cast<double>(total_k);
                est_ms += tail_flops / (0.25 * 1e9);
            }
            // Phoenix AIE2 PDI reload costs ~3.5 ms whenever cu_idx changes!
            if (last_cu_idx_ >= 0 && static_cast<int>(k.cu_idx) != last_cu_idx_) {
                est_ms += 3.5;
            }
            if (est_ms < best_ms) {
                best_ms = est_ms;
                best = &k;
            }
        }
        return best;
    }

    bool submit_aie2_tile(int slot, int a_slot, const Aie2Kernel& k, uint64_t& out_seq) noexcept {
        // ERT_START_CU (opcode=0, type=ERT_CU=1, state=NEW=1, count=12 u32 words):
        //   cu_mask(u32), op=3(u64), inst_xdna(u64), ninstr_words(u32), a_va(u64), b_va(u64), c_va(u64)
        struct __attribute__((packed)) StartCuTxnPkt {
            uint32_t header;
            uint32_t cu_mask;
            uint64_t txn_opcode;
            uint64_t inst_addr;
            uint32_t inst_words;
            uint64_t a_addr;
            uint64_t b_addr;
            uint64_t c_addr;
        };
        static_assert(sizeof(StartCuTxnPkt) == 52u);

        StartCuTxnPkt pkt{};
        pkt.header = (1u & 0xFu) | (1u << 5) | ((12u & 0x7FFu) << 12) | ((0u & 0x1Fu) << 23);
        pkt.cu_mask = 1u << k.cu_idx;
        pkt.txn_opcode = 3ull;
        pkt.inst_addr = k.insts_bo.xdna_addr;
        pkt.inst_words = k.insts_words;
        pkt.a_addr = reinterpret_cast<uint64_t>(scratch_a_bo_[a_slot].mapped);
        pkt.b_addr = reinterpret_cast<uint64_t>(scratch_b_bo_[slot].mapped);
        pkt.c_addr = reinterpret_cast<uint64_t>(scratch_c_bo_[slot].mapped);
        std::memcpy(scratch_cmd_bo_[slot].mapped, &pkt, sizeof(pkt));

        uint32_t arg_handles[4] = {
            k.insts_bo.handle,
            scratch_a_bo_[a_slot].handle,
            scratch_b_bo_[slot].handle,
            scratch_c_bo_[slot].handle,
        };
        amdxdna_drm_exec_cmd ecmd{};
        ecmd.hwctx = hwctx_handle_;
        ecmd.type = AMDXDNA_CMD_SUBMIT_EXEC_BUF;
        ecmd.cmd_handles = scratch_cmd_bo_[slot].handle;
        ecmd.args = reinterpret_cast<uint64_t>(arg_handles);
        ecmd.cmd_count = 1u;
        ecmd.arg_count = 4u;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_EXEC_CMD, &ecmd) != 0) {
            return false;
        }
        out_seq = ecmd.seq;
        return true;
    }


#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("clflushopt")))
static void xdna_clflushopt_range(const void* ptr, std::size_t bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    _mm_mfence();
    for (std::size_t off = 0; off < bytes; off += 64u) {
        _mm_clflushopt(const_cast<void*>(static_cast<const void*>(p + off)));
    }
    _mm_sfence();
}

void flush_shmem_range(const void* ptr, std::size_t bytes) const noexcept {
    if (has_clflushopt_) {
        xdna_clflushopt_range(ptr, bytes);
        return;
    }
    const auto* p = static_cast<const uint8_t*>(ptr);
    _mm_mfence();
    for (std::size_t off = 0; off < bytes; off += 64u) {
        _mm_clflush(p + off);
    }
    _mm_mfence();
}
#endif

    bool wait_aie2_tile(int slot, uint64_t seq) noexcept {
        struct timespec ts{};
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        const int64_t timeout_ns =
            static_cast<int64_t>(ts.tv_sec + 5) * 1000000000LL + static_cast<int64_t>(ts.tv_nsec);

        uint32_t handle = syncobj_handle_;
        uint64_t point = seq;
        drm_syncobj_timeline_wait wreq{};
        wreq.handles = reinterpret_cast<uint64_t>(&handle);
        wreq.points = reinterpret_cast<uint64_t>(&point);
        wreq.timeout_nsec = timeout_ns;
        wreq.count_handles = 1u;
        wreq.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
        if (xdna_ioctl(fd_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &wreq) != 0) {
            return false;
        }
        const uint32_t hdr = *static_cast<const volatile uint32_t*>(scratch_cmd_bo_[slot].mapped);
        return (hdr & 0xFu) == 4u; // ERT_CMD_STATE_COMPLETED
    }

    void pack_b_tile_bf16(DType b_dt, const uint8_t* bp, std::size_t b_row_bytes,
                          uint32_t n0, uint32_t n_valid, uint32_t N_blk,
                          uint32_t k0, uint32_t k_valid, uint32_t K_blk,
                          uint32_t blk_el, uint32_t blk_sz,
                          uint16_t* dst_bf16, uint32_t max_threads = 0u, uint32_t total_k = 0u) {
        const std::size_t byte_off = (k0 / blk_el) * blk_sz;
        pool_.parallel_for_capped(n_valid, max_threads, [&](std::size_t r_begin, std::size_t r_end) {
            thread_local std::vector<float> tmp_f32;
            const bool need_deq = (b_dt != DType::BF16 && b_dt != DType::F16 && b_dt != DType::F32);
            if (need_deq && tmp_f32.size() < k_valid) tmp_f32.resize(k_valid);
            for (std::size_t r = r_begin; r < r_end; ++r) {
                const uint8_t* row_src = bp + (n0 + r) * b_row_bytes + byte_off;
                uint16_t* row_dst = dst_bf16 + r * K_blk;
                if (b_dt == DType::BF16) {
                    std::memcpy(row_dst, row_src, static_cast<std::size_t>(k_valid) * sizeof(uint16_t));
                }
#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
                else if (has_avx512_bf16_ && b_dt == DType::F16) {
                    xdna_f16_to_bf16_u16_avx512(reinterpret_cast<const uint16_t*>(row_src), row_dst, k_valid);
                } else if (has_avx512_bf16_ && b_dt == DType::F32) {
                    xdna_f32_to_bf16_u16_avx512(reinterpret_cast<const float*>(row_src), row_dst, k_valid);
                } else if (has_avx512_bf16_) {
                    if (b_dt == DType::NVFP4_SPLIT) {
                        xdna_dequantize_nvfp4_split_slice_avx512(bp + (n0 + r) * b_row_bytes, total_k, k0, tmp_f32.data(), k_valid);
                    } else {
                        xdna_dequantize_row_avx512(b_dt, row_src, tmp_f32.data(), k_valid);
                    }
                    xdna_f32_to_bf16_u16_avx512(tmp_f32.data(), row_dst, k_valid);
                }
#endif
                else {
                    // Scalar fallback conversion
                    for (uint32_t j = 0; j < k_valid; ++j) {
                        float v = 0.0f;
                        if (b_dt == DType::F32) v = reinterpret_cast<const float*>(row_src)[j];
                        else if (b_dt == DType::F16) v = xdna_f16_to_f32(reinterpret_cast<const uint16_t*>(row_src)[j]);
                        uint32_t bits; std::memcpy(&bits, &v, 4);
                        bits += 0x7FFFu + ((bits >> 16) & 1u);
                        row_dst[j] = static_cast<uint16_t>(bits >> 16);
                    }
                }
                if (k_valid < K_blk) {
                    std::memset(row_dst + k_valid, 0, static_cast<std::size_t>(K_blk - k_valid) * sizeof(uint16_t));
                }
            }
        });
        if (n_valid < N_blk) {
            std::memset(dst_bf16 + static_cast<std::size_t>(n_valid) * K_blk, 0,
                        static_cast<std::size_t>(N_blk - n_valid) * K_blk * sizeof(uint16_t));
        }
    }

    void scatter_c_tile(const float* src_c, float* cp,
                        uint32_t m0, uint32_t m_valid,
                        uint32_t n0, uint32_t n_valid, uint32_t N_blk, uint32_t N_stride,
                        uint32_t c_col_offset, uint32_t max_threads,
                        float alpha, float beta, bool first_k) {
        auto do_rows = [&](std::size_t r_begin, std::size_t r_end) {
            for (std::size_t r = r_begin; r < r_end; ++r) {
                const float* sr = src_c + r * N_blk;
                float* dr = cp + static_cast<std::size_t>(m0 + r) * N_stride + c_col_offset + n0;
#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
                if (has_avx512_vnni_) {
                    xdna_accum_row_avx512(sr, dr, n_valid, alpha, beta, first_k);
                    continue;
                }
#endif
                if (first_k) {
                    if (beta == 0.0f) {
                        for (uint32_t j = 0; j < n_valid; ++j) dr[j] = alpha * sr[j];
                    } else {
                        for (uint32_t j = 0; j < n_valid; ++j) dr[j] = alpha * sr[j] + beta * dr[j];
                    }
                } else {
                    for (uint32_t j = 0; j < n_valid; ++j) dr[j] += alpha * sr[j];
                }
            }
        };
        if (m_valid >= 64u) {
            pool_.parallel_for_capped(m_valid, max_threads, do_rows);
        } else {
            do_rows(0, m_valid);
        }
    }

    void pack_a_tile_bf16(const float* ap, uint32_t K_total,
                          uint32_t m0, uint32_t m_valid, uint32_t M_blk,
                          uint32_t k0, uint32_t k_valid, uint32_t K_blk,
                          uint16_t* a_dst, uint32_t max_threads) {
        pool_.parallel_for_capped(m_valid, max_threads, [&](std::size_t r_begin, std::size_t r_end) {
            for (std::size_t r = r_begin; r < r_end; ++r) {
                const float* row_src = ap + static_cast<std::size_t>(m0 + r) * K_total + k0;
                uint16_t* row_dst = a_dst + r * K_blk;
#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
                if (has_avx512_bf16_) {
                    xdna_f32_to_bf16_u16_avx512(row_src, row_dst, k_valid);
                } else
#endif
                {
                    for (uint32_t j = 0; j < k_valid; ++j) {
                        uint32_t bits; std::memcpy(&bits, row_src + j, 4);
                        bits += 0x7FFFu + ((bits >> 16) & 1u);
                        row_dst[j] = static_cast<uint16_t>(bits >> 16);
                    }
                }
                if (k_valid < K_blk) {
                    std::memset(row_dst + k_valid, 0,
                                static_cast<std::size_t>(K_blk - k_valid) * sizeof(uint16_t));
                }
            }
        });
        if (m_valid < M_blk) {
            std::memset(a_dst + static_cast<std::size_t>(m_valid) * K_blk, 0,
                        static_cast<std::size_t>(M_blk - m_valid) * K_blk * sizeof(uint16_t));
        }
    }

    bool try_op_gemm_aie2_hw(const float* ap, const uint8_t* bp, float* cp,
                             std::size_t b_row_bytes, const GemmParams& p,
                             uint32_t& out_m_done) {
        out_m_done = 0u;
        const bool dt_ok = (p.b_dtype == DType::F32 || p.b_dtype == DType::F16 ||
                            p.b_dtype == DType::BF16 || p.b_dtype == DType::I8 || p.b_dtype == DType::Q8_0 ||
                            p.b_dtype == DType::Q4_0 || p.b_dtype == DType::Q4_K ||
                            p.b_dtype == DType::Q5_K || p.b_dtype == DType::Q6_K || p.b_dtype == DType::MXFP4 || p.b_dtype == DType::NVFP4 || p.b_dtype == DType::NVFP4_SPLIT);
        if (!dt_ok) return false;
        const uint32_t blk_el = static_cast<uint32_t>(dtype_block_elements(p.b_dtype));
        const uint32_t blk_sz = static_cast<uint32_t>(dtype_block_bytes(p.b_dtype));
        if ((p.K % blk_el) != 0u) return false;
        if (blk_el > 512u || (512u % blk_el) != 0u) return false;
        if (!has_avx512_bf16_ && p.b_dtype != DType::F32 && p.b_dtype != DType::F16 && p.b_dtype != DType::BF16) {
            return false;
        }

        // Build flat (m, k, n) tile schedule so CPU A/B pack + C scatter overlap 100% with NPU silicon
        // even when N <= K.N (num_nt == 1, e.g. hybrid N=512/768/1024 slices)!
        struct TileJob {
            const Aie2Kernel* k;
            uint32_t m0, m_valid;
            uint32_t k0, k_valid;
            uint32_t n0, n_valid;
            bool first_k;
            bool pack_a;
            int a_slot;
        };
        std::lock_guard<std::mutex> lock(hw_mu_);
        const Aie2Kernel* kptr = select_aie2_kernel_gemm(p.M, p.K, p.N);
        if (!kptr) return false;

        std::vector<TileJob> jobs;
        uint32_t m0 = 0;
        int cur_a_slot = -1;
        for (; m0 < p.M; ) {
            const uint32_t rem_m = p.M - m0;
            if (rem_m < 64u) break;
            const uint32_t m_valid = std::min(rem_m, kptr->M);
            for (uint32_t k0 = 0; k0 < p.K; k0 += kptr->K) {
                const uint32_t k_valid = std::min(p.K - k0, kptr->K);
                cur_a_slot = (cur_a_slot < 0) ? 0 : (cur_a_slot ^ 1);
                const uint32_t num_nt = (p.N + kptr->N - 1u) / kptr->N;
                for (uint32_t ti = 0u; ti < num_nt; ++ti) {
                    const uint32_t n0 = ti * kptr->N;
                    const uint32_t n_valid = std::min(kptr->N, p.N - n0);
                    jobs.push_back(TileJob{
                        .k = kptr,
                        .m0 = m0, .m_valid = m_valid,
                        .k0 = k0, .k_valid = k_valid,
                        .n0 = n0, .n_valid = n_valid,
                        .first_k = (k0 == 0u),
                        .pack_a = (ti == 0u),
                        .a_slot = cur_a_slot,
                    });
                }
            }
            m0 += m_valid;
        }
        if (jobs.empty()) return false;
        last_cu_idx_ = static_cast<int>(kptr->cu_idx);
        const uint32_t out_stride = (p.ldc > 0u) ? p.ldc : p.N;

        auto prep_job = [&](int slot, const TileJob& j) {
            const Aie2Kernel& K = *j.k;
            if (j.pack_a) {
                pack_a_tile_bf16(ap, p.K, j.m0, j.m_valid, K.M, j.k0, j.k_valid, K.K,
                                 static_cast<uint16_t*>(scratch_a_bo_[j.a_slot].mapped), p.max_threads);
                sync_bo_handle(scratch_a_bo_[j.a_slot].handle, SYNC_DIRECT_TO_DEVICE, 0,
                               align_page(static_cast<std::size_t>(K.M) * K.K * sizeof(uint16_t)));
            }
            pack_b_tile_bf16(p.b_dtype, bp, b_row_bytes, j.n0, j.n_valid, K.N,
                             j.k0, j.k_valid, K.K, blk_el, blk_sz,
                             static_cast<uint16_t*>(scratch_b_bo_[slot].mapped), p.max_threads, p.K);
            sync_bo_handle(scratch_b_bo_[slot].handle, SYNC_DIRECT_TO_DEVICE, 0,
                           align_page(static_cast<std::size_t>(K.N) * K.K * sizeof(uint16_t)));
            sync_bo_handle(scratch_c_bo_[slot].handle, SYNC_DIRECT_TO_DEVICE, 0,
                           align_page(static_cast<std::size_t>(K.M) * K.N * sizeof(float)));
        };

        // Prime job 0
        prep_job(0, jobs[0]);
        uint64_t inflight_seq = 0;
        if (!submit_aie2_tile(0, jobs[0].a_slot, *jobs[0].k, inflight_seq)) return false;

        for (std::size_t ji = 1u; ji < jobs.size(); ++ji) {
            const int cur = static_cast<int>(ji & 1u);
            const int prev = cur ^ 1;
            const TileJob& j_cur  = jobs[ji];
            const TileJob& j_prev = jobs[ji - 1u];

            // Overlapped with NPU executing job ji-1: prepare A (if new m0/k0) & B into alternate slots!
            prep_job(cur, j_cur);

            // Event-driven wait for job ji-1, then immediately launch job ji!
            if (!wait_aie2_tile(prev, inflight_seq)) return false;
            if (!submit_aie2_tile(cur, j_cur.a_slot, *j_cur.k, inflight_seq)) return false;

            // Overlapped with NPU executing job ji: invalidate & scatter job ji-1 output!
#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
            flush_shmem_range(scratch_c_bo_[prev].mapped,
                              static_cast<std::size_t>(j_prev.m_valid) * j_prev.k->N * sizeof(float));
#endif
            scatter_c_tile(static_cast<const float*>(scratch_c_bo_[prev].mapped), cp,
                           j_prev.m0, j_prev.m_valid, j_prev.n0, j_prev.n_valid,
                           j_prev.k->N, out_stride, p.c_col_offset, p.max_threads,
                           p.alpha, p.beta, j_prev.first_k);
        }

        // Wait for and scatter the final job
        const int last = static_cast<int>((jobs.size() - 1u) & 1u);
        const TileJob& j_last = jobs.back();
        if (!wait_aie2_tile(last, inflight_seq)) return false;
#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
        flush_shmem_range(scratch_c_bo_[last].mapped,
                          static_cast<std::size_t>(j_last.m_valid) * j_last.k->N * sizeof(float));
#endif
        scatter_c_tile(static_cast<const float*>(scratch_c_bo_[last].mapped), cp,
                       j_last.m0, j_last.m_valid, j_last.n0, j_last.n_valid,
                       j_last.k->N, out_stride, p.c_col_offset, p.max_threads,
                       p.alpha, p.beta, j_last.first_k);

        out_m_done = m0;
        return m0 > 0u;
    }

    std::string dev_path_;
    int fd_ = -1;
    uint32_t index_ = 0;
    uint32_t dev_heap_handle_ = AMDXDNA_INVALID_BO_HANDLE;
    void* dev_heap_reserve_ = nullptr;
    std::size_t dev_heap_reserve_size_ = 0;
    void* dev_heap_mapped_ = nullptr;
    uint64_t dev_heap_xdna_addr_ = 0;
    uint32_t hwctx_handle_ = AMDXDNA_INVALID_CTX_HANDLE;
    uint32_t syncobj_handle_ = AMDXDNA_INVALID_FENCE_HANDLE;
    bool hwctx_ready_ = false;
    bool aie2_ready_ = false;
    int last_cu_idx_ = -1;
    bool has_avx512_vnni_ = false;
    bool has_avx512_bf16_ = false;
    bool has_clflushopt_ = false;
    std::string xclbin_dir_;
    std::vector<Aie2Kernel> aie2_kernels_;
    RawBo scratch_a_bo_[2]{};
    RawBo scratch_b_bo_[2]{};
    RawBo scratch_c_bo_[2]{};
    RawBo scratch_cmd_bo_[2]{};
    std::mutex hw_mu_;
    DeviceInfo info_{};
    XdnaStream stream_;
    XdnaPool pool_{0};
};

Device& XdnaBuffer::device() const noexcept { return dev_; }
Device& XdnaStream::device() const noexcept { return dev_; }

bool is_amdxdna_device(int fd) {
    char name[64] = {};
    char date[64] = {};
    char desc[128] = {};
    drm_version ver{};
    ver.name_len = sizeof(name) - 1;
    ver.name = name;
    ver.date_len = sizeof(date) - 1;
    ver.date = date;
    ver.desc_len = sizeof(desc) - 1;
    ver.desc = desc;
    if (xdna_ioctl(fd, DRM_IOCTL_VERSION, &ver) != 0) {
        return false;
    }
    return std::strncmp(name, "amdxdna", 7) == 0;
}

class XdnaBackend final : public Backend {
public:
    std::string name() const override { return "xdna"; }
    std::string version() const override { return SI_VERSION_STRING; }

    Status initialize() override {
        const fs::path accel_dir("/dev/accel");
        std::error_code ec;
        if (!fs::exists(accel_dir, ec) || !fs::is_directory(accel_dir, ec)) {
            return Status::not_found("/dev/accel not present");
        }

        std::vector<std::string> paths;
        for (const auto& entry : fs::directory_iterator(accel_dir, ec)) {
            const std::string fname = entry.path().filename().string();
            if (fname.starts_with("accel")) {
                paths.push_back(entry.path().string());
            }
        }
        std::sort(paths.begin(), paths.end());

        uint32_t dev_idx = 0;
        for (const auto& path : paths) {
            int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
            if (fd < 0) continue;
            if (!is_amdxdna_device(fd)) {
                ::close(fd);
                continue;
            }
            auto dev = std::make_unique<XdnaDevice>(path, fd, dev_idx);
            if (dev->init()) {
                devices_.push_back(std::move(dev));
                ++dev_idx;
            }
        }

        if (devices_.empty()) {
            return Status::not_found("No AMD XDNA NPU devices found under /dev/accel");
        }
        return Status::ok();
    }

    std::vector<Device*> devices() override {
        std::vector<Device*> out;
        out.reserve(devices_.size());
        for (auto& d : devices_) out.push_back(d.get());
        return out;
    }

private:
    std::vector<std::unique_ptr<XdnaDevice>> devices_;
};

} // namespace

} // namespace si::xdna

extern "C" {

si::Backend* si_create_backend(uint32_t* out_abi_version) {
    if (out_abi_version) *out_abi_version = SI_HAL_ABI_VERSION;
    return new si::xdna::XdnaBackend();
}

void si_destroy_backend(si::Backend* backend) {
    delete backend;
}

} // extern "C"
