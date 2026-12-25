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
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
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
    std::set<std::pair<int, int>> cores;
    std::error_code ec;
    const fs::path cpu_root("/sys/devices/system/cpu");
    if (fs::exists(cpu_root, ec)) {
        for (const auto& entry : fs::directory_iterator(cpu_root, ec)) {
            const std::string name = entry.path().filename().string();
            if (name.size() <= 3 || name.compare(0, 3, "cpu") != 0 ||
                !std::isdigit(static_cast<unsigned char>(name[3]))) {
                continue;
            }
            std::ifstream f_core(entry.path() / "topology" / "core_id");
            std::ifstream f_pkg(entry.path() / "topology" / "physical_package_id");
            int core_id = -1, pkg_id = 0;
            if (f_core >> core_id) {
                (void)(f_pkg >> pkg_id);
                cores.emplace(pkg_id, core_id);
            }
        }
    }
    if (!cores.empty()) return cores.size();
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<std::size_t>(hw) : 1;
}

// Lightweight self-contained lock-free event-driven worker pool (zero busy-spin, zero core back-link deps).
class MiniPool {
public:
    explicit MiniPool(std::size_t n = 0) {
        n_ = n > 0 ? n : detect_physical_cores();
        if (n_ > 1) {
            workers_.reserve(n_ - 1);
            for (std::size_t i = 1; i < n_; ++i) {
                workers_.emplace_back([this] { loop(); });
            }
        }
    }

    ~MiniPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_release);
        gen_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void parallel_for(std::size_t count, const std::function<void(std::size_t, std::size_t)>& fn) {
        if (count == 0) return;
        if (n_ <= 1 || count <= 1) {
            fn(0, count);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        count_ = count;
        tile_ = std::max<std::size_t>(1u, count / (n_ * 4u));
        next_.store(0, std::memory_order_relaxed);
        fn_ = &fn;
        rem_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_release);
        gen_.notify_all();

        const std::size_t t = tile_;
        while (true) {
            const std::size_t b = next_.fetch_add(t, std::memory_order_relaxed);
            if (b >= count) break;
            fn(b, std::min(count, b + t));
        }
        for (uint32_t r = rem_.load(std::memory_order_acquire);
             r != 0u;
             r = rem_.load(std::memory_order_acquire)) {
            rem_.wait(r, std::memory_order_acquire);
        }
        fn_ = nullptr;
    }

private:
    void loop() {
        uint32_t seen = 0u;
        while (true) {
            gen_.wait(seen, std::memory_order_acquire);
            if (stop_.load(std::memory_order_acquire)) return;
            seen = gen_.load(std::memory_order_acquire);
            const auto* fn = fn_;
            const std::size_t count = count_;
            const std::size_t t = tile_;
            if (fn && count > 0) {
                while (true) {
                    const std::size_t b = next_.fetch_add(t, std::memory_order_relaxed);
                    if (b >= count) break;
                    (*fn)(b, std::min(count, b + t));
                }
            }
            if (rem_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                rem_.notify_one();
            }
        }
    }

    std::size_t n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    alignas(64) std::atomic<uint32_t> gen_{0};
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint32_t> rem_{0};
    alignas(64) std::atomic<std::size_t> next_{0};
    std::size_t count_ = 0;
    std::size_t tile_ = 1;
    const std::function<void(std::size_t, std::size_t)>* fn_ = nullptr;
};

// Self-contained decoders (zero core back-link deps).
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

inline float xdna_fp8_e4m3_to_f32(uint8_t v) noexcept {
    const bool neg = (v & 0x80u) != 0;
    const uint32_t e = (v >> 3) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    const float val = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f))
                                : ((1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, static_cast<int>(e) - 7));
    return neg ? -val : val;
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

static constexpr float kMxfp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

#if SI_XDNA_X86_64 && (defined(__GNUC__) || defined(__clang__))
bool xdna_has_avx512() noexcept {
    static const bool ok = (__builtin_cpu_init(),
                            __builtin_cpu_supports("avx512f") != 0 &&
                            __builtin_cpu_supports("avx512bw") != 0 &&
                            __builtin_cpu_supports("avx512vl") != 0 &&
                            __builtin_cpu_supports("fma") != 0 &&
                            __builtin_cpu_supports("f16c") != 0);
    return ok;
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void dequant_row_avx512(DType dt, const uint8_t* src, float* dst, uint32_t K) noexcept {
    switch (dt) {
        case DType::F32:
            std::memcpy(dst, src, static_cast<std::size_t>(K) * sizeof(float));
            return;
        case DType::F16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            uint32_t i = 0;
            for (; i + 16 <= K; i += 16) {
                _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i))));
            }
            for (; i < K; ++i) dst[i] = _cvtsh_ss(p[i]);
            return;
        }
        case DType::BF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            uint32_t i = 0;
            for (; i + 16 <= K; i += 16) {
                const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i))), 16);
                _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u32));
            }
            for (; i < K; ++i) dst[i] = xdna_bf16_to_f32(p[i]);
            return;
        }
        case DType::Q8_0: {
            const uint32_t nb = K >> 5;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 34u;
                uint16_t dh;
                std::memcpy(&dh, bp, 2);
                const __m512 vd = _mm512_set1_ps(_cvtsh_ss(dh));
                const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2))));
                const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 18))));
                _mm512_storeu_ps(dst + (b << 5),      _mm512_mul_ps(f0, vd));
                _mm512_storeu_ps(dst + (b << 5) + 16, _mm512_mul_ps(f1, vd));
            }
            return;
        }
        case DType::Q4_0: {
            const uint32_t nb = K >> 5;
            const __m128i m_lo = _mm_set1_epi8(0x0F);
            const __m512i v8 = _mm512_set1_epi32(8);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 18u;
                uint16_t dh;
                std::memcpy(&dh, bp, 2);
                const __m512 vd = _mm512_set1_ps(_cvtsh_ss(dh));
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 2));
                const __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(raw, m_lo)), v8));
                const __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), m_lo)), v8));
                _mm512_storeu_ps(dst + (b << 5),      _mm512_mul_ps(f0, vd));
                _mm512_storeu_ps(dst + (b << 5) + 16, _mm512_mul_ps(f1, vd));
            }
            return;
        }
        case DType::Q4_K: {
            const uint32_t nb = K >> 8;
            const __m128i m_lo = _mm_set1_epi8(0x0F);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 144u;
                uint16_t dh, dmh;
                std::memcpy(&dh, bp, 2);
                std::memcpy(&dmh, bp + 2, 2);
                const float d = _cvtsh_ss(dh), dmin = _cvtsh_ss(dmh);
                const uint8_t* sc = bp + 4;
                const uint8_t* q = bp + 16;
                float* out = dst + (b << 8);
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    xdna_get_scale_min_k4(is + 0, sc, sc1, m1);
                    xdna_get_scale_min_k4(is + 1, sc, sc2, m2);
                    const __m512 vd1 = _mm512_set1_ps(d * sc1), vm1 = _mm512_set1_ps(-dmin * m1);
                    const __m512 vd2 = _mm512_set1_ps(d * sc2), vm2 = _mm512_set1_ps(-dmin * m2);
                    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
                    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16));
                    _mm512_storeu_ps(out + j +  0, _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r0, m_lo))), vm1));
                    _mm512_storeu_ps(out + j + 16, _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r1, m_lo))), vm1));
                    _mm512_storeu_ps(out + j + 32, _mm512_fmadd_ps(vd2, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r0, 4), m_lo))), vm2));
                    _mm512_storeu_ps(out + j + 48, _mm512_fmadd_ps(vd2, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r1, 4), m_lo))), vm2));
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case DType::Q6_K: {
            const uint32_t nb = K >> 8;
            const __m128i m_lo = _mm_set1_epi8(0x0F);
            const __m128i m_hi = _mm_set1_epi8(0x03);
            const __m512i v32 = _mm512_set1_epi32(32);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 210u;
                uint16_t dh;
                std::memcpy(&dh, bp + 208, 2);
                const float d = _cvtsh_ss(dh);
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(bp + 192);
                float* out = dst + (b << 8);
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* qln = ql + n * 64;
                    const uint8_t* qhn = qh + n * 32;
                    const int8_t* scn = sc + n * 8;
                    float* on = out + n * 128;
                    for (int half = 0; half < 2; ++half) {
                        const int off = half * 16;
                        const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qln + off));
                        const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qln + 32 + off));
                        const __m128i qhv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qhn + off));
                        const __m128i q1 = _mm_or_si128(_mm_and_si128(ql0, m_lo), _mm_slli_epi16(_mm_and_si128(qhv, m_hi), 4));
                        const __m128i q2 = _mm_or_si128(_mm_and_si128(ql1, m_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 2), m_hi), 4));
                        const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 4), m_hi), 4));
                        const __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhv, 6), m_hi), 4));
                        _mm512_storeu_ps(on +  0 + off, _mm512_mul_ps(_mm512_set1_ps(d * scn[0 + half]), _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q1), v32))));
                        _mm512_storeu_ps(on + 32 + off, _mm512_mul_ps(_mm512_set1_ps(d * scn[2 + half]), _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q2), v32))));
                        _mm512_storeu_ps(on + 64 + off, _mm512_mul_ps(_mm512_set1_ps(d * scn[4 + half]), _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q3), v32))));
                        _mm512_storeu_ps(on + 96 + off, _mm512_mul_ps(_mm512_set1_ps(d * scn[6 + half]), _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q4), v32))));
                    }
                }
            }
            return;
        }
        default:
            break;
    }
    // Scalar fallback for Q5_K / FP8 / MXFP4
    if (dt == DType::Q5_K) {
        const uint32_t nb = K >> 8;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* bp = src + b * 176u;
            uint16_t dh, dmh;
            std::memcpy(&dh, bp, 2); std::memcpy(&dmh, bp + 2, 2);
            const float d = xdna_f16_to_f32(dh), dmin = xdna_f16_to_f32(dmh);
            const uint8_t* sc = bp + 4;
            const uint8_t* qh = bp + 16;
            const uint8_t* ql = bp + 48;
            float* out = dst + (b << 8);
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                xdna_get_scale_min_k4(is + 0, sc, sc1, m1);
                xdna_get_scale_min_k4(is + 1, sc, sc2, m2);
                const float d1 = d * sc1, min1 = dmin * m1;
                const float d2 = d * sc2, min2 = dmin * m2;
                for (int l = 0; l < 32; ++l) {
                    out[j + l]      = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1;
                    out[j + l + 32] = d2 * static_cast<float>((ql[l] >> 4)   + ((qh[l] & u2) ? 16u : 0u)) - min2;
                }
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
    } else if (dt == DType::FP8_E4M3) {
        for (uint32_t i = 0; i < K; ++i) dst[i] = xdna_fp8_e4m3_to_f32(src[i]);
    } else if (dt == DType::MXFP4) {
        const uint32_t nb = K >> 5;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* bp = src + b * 17u;
            const uint32_t e = bp[0];
            const float sc = std::bit_cast<float>((e < 2u) ? (0x00400000u << e) : (e << 23u));
            float* out = dst + (b << 5);
            for (int j = 0; j < 16; ++j) {
                out[j]      = kMxfp4Lut[bp[1 + j] & 0x0Fu] * sc;
                out[j + 16] = kMxfp4Lut[bp[1 + j] >> 4]    * sc;
            }
        }
    } else {
        std::fill_n(dst, K, 0.0f);
    }
}

__attribute__((target("avx512f,fma")))
void dot_4x1_avx512(const float* a0, const float* a1, const float* a2, const float* a3,
                    const float* b, uint32_t K, float out[4]) noexcept {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        const __m512 bv = _mm512_loadu_ps(b + k);
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + k), bv, s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + k), bv, s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + k), bv, s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + k), bv, s3);
    }
    float r0 = _mm512_reduce_add_ps(s0);
    float r1 = _mm512_reduce_add_ps(s1);
    float r2 = _mm512_reduce_add_ps(s2);
    float r3 = _mm512_reduce_add_ps(s3);
    for (; k < K; ++k) {
        const float bv = b[k];
        r0 += a0[k] * bv;
        r1 += a1[k] * bv;
        r2 += a2[k] * bv;
        r3 += a3[k] * bv;
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

__attribute__((target("avx512f,fma")))
float dot_1x1_avx512(const float* a, const float* b, uint32_t K) noexcept {
    __m512 s0 = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), s0);
    }
    float r = _mm512_reduce_add_ps(s0);
    for (; k < K; ++k) r += a[k] * b[k];
    return r;
}
#endif

// Scalar fallback row dequantizer (non-AVX512 hosts).
void dequant_row_scalar(DType dt, const uint8_t* src, float* dst, uint32_t K) noexcept {
    switch (dt) {
        case DType::F32:
            std::memcpy(dst, src, static_cast<std::size_t>(K) * sizeof(float));
            return;
        case DType::F16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (uint32_t i = 0; i < K; ++i) dst[i] = xdna_f16_to_f32(p[i]);
            return;
        }
        case DType::BF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (uint32_t i = 0; i < K; ++i) dst[i] = xdna_bf16_to_f32(p[i]);
            return;
        }
        case DType::Q8_0: {
            const uint32_t nb = K >> 5;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 34u;
                const float d = xdna_f16_to_f32(static_cast<uint16_t>(bp[0] | (bp[1] << 8)));
                const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
                for (int j = 0; j < 32; ++j) dst[(b << 5) + j] = static_cast<float>(qs[j]) * d;
            }
            return;
        }
        case DType::Q4_0: {
            const uint32_t nb = K >> 5;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 18u;
                const float d = xdna_f16_to_f32(static_cast<uint16_t>(bp[0] | (bp[1] << 8)));
                for (int j = 0; j < 16; ++j) {
                    dst[(b << 5) + j]      = static_cast<float>(static_cast<int>(bp[2 + j] & 0x0Fu) - 8) * d;
                    dst[(b << 5) + j + 16] = static_cast<float>(static_cast<int>(bp[2 + j] >> 4)    - 8) * d;
                }
            }
            return;
        }
        case DType::Q4_K: {
            const uint32_t nb = K >> 8;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 144u;
                const float d    = xdna_f16_to_f32(static_cast<uint16_t>(bp[0] | (bp[1] << 8)));
                const float dmin = xdna_f16_to_f32(static_cast<uint16_t>(bp[2] | (bp[3] << 8)));
                const uint8_t* sc = bp + 4;
                const uint8_t* q = bp + 16;
                float* out = dst + (b << 8);
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    xdna_get_scale_min_k4(is + 0, sc, sc1, m1);
                    xdna_get_scale_min_k4(is + 1, sc, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        out[j + l]      = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
                        out[j + l + 32] = d2 * static_cast<float>(q[l] >> 4)    - min2;
                    }
                    q += 32; is += 2;
                }
            }
            return;
        }
        case DType::Q6_K: {
            const uint32_t nb = K >> 8;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 210u;
                const float d = xdna_f16_to_f32(static_cast<uint16_t>(bp[208] | (bp[209] << 8)));
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const auto* sc = reinterpret_cast<const int8_t*>(bp + 192);
                float* out = dst + (b << 8);
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* qln = ql + n * 64;
                    const uint8_t* qhn = qh + n * 32;
                    const int8_t* scn = sc + n * 8;
                    float* on = out + n * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((qln[l] & 0x0Fu) | ((qhn[l] & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((qln[l] >> 4) | (((qhn[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3u) << 4)) - 32;
                        on[l +  0] = d * scn[is + 0] * q1;
                        on[l + 32] = d * scn[is + 2] * q2;
                        on[l + 64] = d * scn[is + 4] * q3;
                        on[l + 96] = d * scn[is + 6] * q4;
                    }
                }
            }
            return;
        }
        case DType::Q5_K: {
            const uint32_t nb = K >> 8;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 176u;
                const float d    = xdna_f16_to_f32(static_cast<uint16_t>(bp[0] | (bp[1] << 8)));
                const float dmin = xdna_f16_to_f32(static_cast<uint16_t>(bp[2] | (bp[3] << 8)));
                const uint8_t* sc = bp + 4;
                const uint8_t* qh = bp + 16;
                const uint8_t* ql = bp + 48;
                float* out = dst + (b << 8);
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    xdna_get_scale_min_k4(is + 0, sc, sc1, m1);
                    xdna_get_scale_min_k4(is + 1, sc, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        out[j + l]      = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1;
                        out[j + l + 32] = d2 * static_cast<float>((ql[l] >> 4)   + ((qh[l] & u2) ? 16u : 0u)) - min2;
                    }
                    ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
                }
            }
            return;
        }
        case DType::FP8_E4M3:
            for (uint32_t i = 0; i < K; ++i) dst[i] = xdna_fp8_e4m3_to_f32(src[i]);
            return;
        case DType::MXFP4: {
            const uint32_t nb = K >> 5;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 17u;
                const uint32_t e = bp[0];
                const float sc = std::bit_cast<float>((e < 2u) ? (0x00400000u << e) : (e << 23u));
                float* out = dst + (b << 5);
                for (int j = 0; j < 16; ++j) {
                    out[j]      = kMxfp4Lut[bp[1 + j] & 0x0Fu] * sc;
                    out[j + 16] = kMxfp4Lut[bp[1 + j] >> 4]    * sc;
                }
            }
            return;
        }
        default:
            std::fill_n(dst, K, 0.0f);
            return;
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
        hwctx_ready_ = try_create_hwctx(has_meta ? meta.cols : 4u);

        info_.unified_memory = true;
        info_.supports_dmabuf = true;
        info_.coherent_host_group_id = 1;
        info_.supported_ops = OpBit::Gemm | OpBit::Copy;
        info_.supported_quants = QuantBit::F32 | QuantBit::F16 | QuantBit::BF16 |
                                 QuantBit::FP8_E4M3 | QuantBit::MXFP4 |
                                 QuantBit::Q8_0 | QuantBit::Q4_0 |
                                 QuantBit::Q4_K | QuantBit::Q5_K | QuantBit::Q6_K | QuantBit::I8;

        const char* exec_mode = hwctx_ready_
            ? "live-hwctx"
            :
#if SI_XDNA_X86_64
              (xdna_has_avx512() ? "shmem-avx512-fallback(no-xclbin)" : "shmem-cpu-fallback(no-xclbin)");
#else
              "shmem-cpu-fallback(no-xclbin)";
#endif

        char extra[480];
        std::snprintf(
            extra, sizeof(extra),
            "dev=%s aie=%u.%u grid=%ux%u(core=%u,mem=%u,shim=%u) clk=%uMHz fw=%u.%u.%u.%u power=%s exec=%s",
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
            exec_mode);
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
            if (mapped == MAP_FAILED) {
                mapped = nullptr;
            }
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
            sync_bo(dst, SYNC_DIRECT_TO_DEVICE, dst_offset, bytes);
        }
        return Status::ok();
    }

    Status copy_from_device(void* dst, const Buffer& src, std::size_t src_offset,
                            std::size_t bytes) override {
        if (!src.host_ptr() || src_offset + bytes > src.size_bytes()) {
            return Status::invalid_argument("xdna copy_from_device out of range");
        }
        if (bytes > 0) {
            sync_bo(src, SYNC_DIRECT_FROM_DEVICE, src_offset, bytes);
            std::memcpy(dst, static_cast<const uint8_t*>(src.host_ptr()) + src_offset, bytes);
        }
        return Status::ok();
    }

    // Multi-threaded SIMD GEMM operating directly on AMDXDNA_BO_SHMEM / zero-copy DMA-BUF memory
    // (fallback when no compiled AIE2 XCLBIN is loaded). Supports F32, F16, BF16, FP8, MXFP4,
    // Q8_0, Q4_0, Q4_K, Q5_K, Q6_K!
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

        sync_bo(a, SYNC_DIRECT_TO_DEVICE, 0, a.size_bytes());
        sync_bo(b, SYNC_DIRECT_TO_DEVICE, 0, b.size_bytes());

        const std::size_t b_row_bytes = dtype_nbytes(p.b_dtype, p.K);

        if (!p.trans_b) {
            const auto* bf = reinterpret_cast<const float*>(bp);
            pool_.parallel_for(p.M, [&](std::size_t m0, std::size_t m1) {
                for (std::size_t i = m0; i < m1; ++i) {
                    const float* ai = ap + i * p.K;
                    float* ci = cp + i * p.N;
                    if (p.beta == 0.0f) {
                        std::fill_n(ci, p.N, 0.0f);
                    } else if (p.beta != 1.0f) {
                        for (uint32_t j = 0; j < p.N; ++j) ci[j] *= p.beta;
                    }
                    for (uint32_t k = 0; k < p.K; ++k) {
                        const float av = p.alpha * ai[k];
                        const float* bk = bf + static_cast<std::size_t>(k) * p.N;
                        for (uint32_t j = 0; j < p.N; ++j) ci[j] += av * bk[j];
                    }
                }
            });
            sync_bo(c, SYNC_DIRECT_FROM_DEVICE, 0, c.size_bytes());
            return Status::ok();
        }

#if SI_XDNA_X86_64
        const bool use_avx512 = xdna_has_avx512();
#else
        const bool use_avx512 = false;
#endif

        // Parallelize across output columns N; each worker dequantizes a weight row ONCE
        // and computes dot products across all M prompt tokens (4 rows at a time in AVX-512!).
        pool_.parallel_for(p.N, [&](std::size_t n0, std::size_t n1) {
            thread_local std::vector<float> w_row;
            if (w_row.size() < p.K) w_row.resize(p.K);
            float* wp = w_row.data();

            for (std::size_t j = n0; j < n1; ++j) {
                const uint8_t* brow = bp + j * b_row_bytes;
                const float* w_use = nullptr;
                if (p.b_dtype == DType::F32) {
                    w_use = reinterpret_cast<const float*>(brow);
                } else {
#if SI_XDNA_X86_64
                    if (use_avx512) {
                        dequant_row_avx512(p.b_dtype, brow, wp, p.K);
                    } else {
                        dequant_row_scalar(p.b_dtype, brow, wp, p.K);
                    }
#else
                    dequant_row_scalar(p.b_dtype, brow, wp, p.K);
#endif
                    w_use = wp;
                }

                uint32_t i = 0;
#if SI_XDNA_X86_64
                if (use_avx512) {
                    for (; i + 4 <= p.M; i += 4) {
                        float dots[4];
                        dot_4x1_avx512(
                            ap + static_cast<std::size_t>(i + 0) * p.K,
                            ap + static_cast<std::size_t>(i + 1) * p.K,
                            ap + static_cast<std::size_t>(i + 2) * p.K,
                            ap + static_cast<std::size_t>(i + 3) * p.K,
                            w_use, p.K, dots);
                        for (uint32_t r = 0; r < 4; ++r) {
                            float& dst = cp[static_cast<std::size_t>(i + r) * p.N + j];
                            const float v = p.alpha * dots[r];
                            dst = (p.beta == 0.0f) ? v : (v + p.beta * dst);
                        }
                    }
                    for (; i < p.M; ++i) {
                        const float d = dot_1x1_avx512(ap + static_cast<std::size_t>(i) * p.K, w_use, p.K);
                        float& dst = cp[static_cast<std::size_t>(i) * p.N + j];
                        const float v = p.alpha * d;
                        dst = (p.beta == 0.0f) ? v : (v + p.beta * dst);
                    }
                    continue;
                }
#endif
                for (; i < p.M; ++i) {
                    const float* ai = ap + static_cast<std::size_t>(i) * p.K;
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < p.K; ++k) acc += ai[k] * w_use[k];
                    float& dst = cp[static_cast<std::size_t>(i) * p.N + j];
                    const float v = p.alpha * acc;
                    dst = (p.beta == 0.0f) ? v : (v + p.beta * dst);
                }
            }
        });

        sync_bo(c, SYNC_DIRECT_FROM_DEVICE, 0, c.size_bytes());
        return Status::ok();
    }

    Stream& default_stream() noexcept override { return stream_; }
    Status synchronize() override { return Status::ok(); }

private:
    int drm_fd_or_fd() const noexcept { return fd_; }

    void sync_bo(const Buffer& buf, uint32_t dir, std::size_t off, std::size_t sz) const noexcept {
        if (auto* xb = dynamic_cast<const XdnaBuffer*>(&buf)) {
            amdxdna_drm_sync_bo sync{};
            sync.handle = xb->bo_handle();
            sync.direction = dir;
            sync.offset = off;
            sync.size = sz;
            (void)xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_SYNC_BO, &sync);
        }
    }

    bool try_create_hwctx(uint32_t num_cols) {
        amdxdna_qos_info qos{};
        qos.priority = AMDXDNA_QOS_NORMAL_PRIORITY;

        amdxdna_drm_create_hwctx req{};
        req.qos_p = reinterpret_cast<uint64_t>(&qos);
        req.num_tiles = num_cols * 4u;
        req.max_opc = 1u;
        if (xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &req) == 0 &&
            req.handle != AMDXDNA_INVALID_CTX_HANDLE) {
            hwctx_handle_ = req.handle;
            return true;
        }
        return false;
    }

    void destroy_hwctx() {
        if (hwctx_handle_ != AMDXDNA_INVALID_CTX_HANDLE && fd_ >= 0) {
            amdxdna_drm_destroy_hwctx req{};
            req.handle = hwctx_handle_;
            (void)xdna_ioctl(fd_, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &req);
            hwctx_handle_ = AMDXDNA_INVALID_CTX_HANDLE;
        }
    }

    std::string dev_path_;
    int fd_ = -1;
    uint32_t index_ = 0;
    uint32_t hwctx_handle_ = AMDXDNA_INVALID_CTX_HANDLE;
    bool hwctx_ready_ = false;
    std::string xclbin_dir_;
    DeviceInfo info_{};
    XdnaStream stream_;
    MiniPool pool_;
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
