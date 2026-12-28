#include "runtime/mm_ops.h"

#include <algorithm>
#include <cctype>
#include <cstring>

#include "core/thread_pool.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

ThreadPool& mm_pool() {
    static ThreadPool pool(std::max<std::size_t>(1u, std::min<std::size_t>(8u, ThreadPool::physical_core_count())));
    return pool;
}

template <typename Fn>
void mm_parallel_rows(std::size_t rows, std::size_t cols, Fn&& fn) {
    if (rows == 0u || cols == 0u) return;
    if (rows >= 8u && rows * cols >= 32768u && mm_pool().num_threads() > 1u) {
        mm_pool().parallel_for_static(rows, [&](std::size_t r0, std::size_t r1) {
            fn(r0, r1);
        });
    } else {
        fn(0u, rows);
    }
}

} // namespace

void mm_layer_norm_f32(const float* x, const std::vector<float>& w, const std::vector<float>& b,
                       float* y, uint32_t rows, uint32_t cols, float eps) noexcept {
    const float* wp = w.empty() ? nullptr : w.data();
    const float* bp = b.empty() ? nullptr : b.data();
    mm_parallel_rows(rows, cols, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
            const float* xr = x + r * cols;
            float* yr = y + r * cols;
            double mean = 0.0;
            for (uint32_t c = 0; c < cols; ++c) mean += xr[c];
            mean /= static_cast<double>(cols);
            double var = 0.0;
            for (uint32_t c = 0; c < cols; ++c) {
                const double d = static_cast<double>(xr[c]) - mean;
                var += d * d;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(cols) + static_cast<double>(eps)));
            const float mf = static_cast<float>(mean);
            for (uint32_t c = 0; c < cols; ++c) {
                float v = (xr[c] - mf) * inv;
                if (wp) v *= wp[c];
                if (bp) v += bp[c];
                yr[c] = v;
            }
        }
    });
}

template <typename Fn>
static void mm_parallel_elems(std::size_t n, Fn&& fn) noexcept {
    constexpr std::size_t kChunk = 4096u;
    if (n >= 32768u) {
        const std::size_t chunks = (n + kChunk - 1u) / kChunk;
        mm_pool().parallel_for(chunks, [&](std::size_t cb, std::size_t ce) {
            fn(cb * kChunk, std::min(n, ce * kChunk));
        });
    } else {
        fn(0u, n);
    }
}

void mm_add_inplace_f32(float* dst, const float* src, std::size_t n) noexcept {
    mm_parallel_elems(n, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) dst[i] += src[i];
    });
}

void mm_swiglu_inplace_f32(float* gate, const float* up, std::size_t n) noexcept {
    mm_parallel_elems(n, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) gate[i] = mm_silu_f32(gate[i]) * up[i];
    });
}

void mm_act_inplace_f32(float* x, std::size_t n, bool use_gelu, bool gelu_tanh) noexcept {
    mm_parallel_elems(n, [&](std::size_t b, std::size_t e) {
        if (!use_gelu) {
            for (std::size_t i = b; i < e; ++i) x[i] = mm_silu_f32(x[i]);
        } else if (gelu_tanh) {
            for (std::size_t i = b; i < e; ++i) x[i] = mm_gelu_tanh_f32(x[i]);
        } else {
            for (std::size_t i = b; i < e; ++i) x[i] = mm_gelu_exact_f32(x[i]);
        }
    });
}

void mm_rms_norm_f32(const float* x, const std::vector<float>& w,
                     float* y, uint32_t rows, uint32_t cols, float eps) noexcept {
    const float* wp = w.empty() ? nullptr : w.data();
    mm_parallel_rows(rows, cols, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
            const float* xr = x + r * cols;
            float* yr = y + r * cols;
            double ss = 0.0;
            for (uint32_t c = 0; c < cols; ++c) ss += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(cols) + static_cast<double>(eps)));
            if (wp) {
                for (uint32_t c = 0; c < cols; ++c) yr[c] = xr[c] * inv * wp[c];
            } else {
                for (uint32_t c = 0; c < cols; ++c) yr[c] = xr[c] * inv;
            }
        }
    });
}

StatusOr<std::vector<uint8_t>> mm_decode_base64_bytes(std::string_view input) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    if (input.rfind("data:", 0) == 0) {
        const std::size_t comma = input.find(',');
        if (comma == std::string_view::npos) {
            return Status::invalid_argument("Malformed base64 data URL (missing comma)");
        }
        input = input.substr(comma + 1);
    }
    std::vector<uint8_t> out;
    out.reserve((input.size() * 3u) / 4u + 4u);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : input) {
        if (std::isspace(ch)) continue;
        const int8_t v = kDec[ch];
        if (v == -2) break;
        if (v < 0) return Status::invalid_argument("Invalid base64 character in multimodal payload");
        acc = (acc << 6u) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

const WeightTensor* mm_find_any(const ModelArchive& ar, std::initializer_list<std::string> names) noexcept {
    for (const auto& n : names) {
        if (const auto* t = ar.find_tensor(n)) return t;
    }
    return nullptr;
}

std::vector<float> mm_decode_tensor_f32(const WeightTensor& wt) {
    if (wt.shape.empty() || !wt.data) return {};
    uint64_t n = 1;
    for (int64_t d : wt.shape) n *= static_cast<uint64_t>(d);
    std::vector<float> out(static_cast<std::size_t>(n));
    const uint64_t cols = static_cast<uint64_t>(wt.shape.back());
    const uint64_t rows = (cols > 0) ? (n / cols) : 0;
    const std::size_t rb = dtype_nbytes(wt.dtype, static_cast<std::size_t>(cols));
    const auto* src = static_cast<const uint8_t*>(wt.data);
    const float scale = wt.tensor_scale;
    mm_parallel_rows(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols),
                     [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
            float* dst_row = out.data() + r * static_cast<std::size_t>(cols);
            dequantize_row(wt.dtype, src + r * rb, dst_row, static_cast<uint32_t>(cols));
            if (scale != 1.0f) {
                for (uint64_t c = 0; c < cols; ++c) dst_row[c] *= scale;
            }
        }
    });
    return out;
}

Status mm_ensure_dev_buf(Device& dev, BufferPtr& slot, std::size_t bytes) {
    if (slot && slot->size_bytes() >= bytes) return Status::ok();
    auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    slot = std::move(*b_or);
    return Status::ok();
}

StatusOr<MmDevMat> mm_upload_weight(Device& dev, const WeightTensor& wt) {
    MmDevMat dm;
    if (wt.data && (wt.dtype == DType::F32 || wt.dtype == DType::F16 || wt.dtype == DType::BF16)) {
        auto b_or = dev.allocate(wt.nbytes, MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        Status st = dev.copy_to_device(**b_or, 0, wt.data, wt.nbytes);
        if (!st) return st;
        dm.buf = std::move(*b_or);
        dm.dtype = wt.dtype;
        dm.scale = wt.tensor_scale;
        return dm;
    }
    std::vector<float> f32 = mm_decode_tensor_f32(wt);
    auto b_or = dev.allocate(f32.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    Status st = dev.copy_to_device(**b_or, 0, f32.data(), f32.size() * sizeof(float));
    if (!st) return st;
    dm.buf = std::move(*b_or);
    dm.dtype = DType::F32;
    dm.scale = 1.0f;
    return dm;
}

Status mm_run_linear(Device& dev, MmScratch& sc,
                     const std::vector<float>& a_host, const MmDevMat& w,
                     const std::vector<float>& bias, std::vector<float>& c_host,
                     uint32_t M, uint32_t N, uint32_t K) {
    const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
    Status st;
    if (!(st = mm_ensure_dev_buf(dev, sc.a, a_bytes))) return st;
    if (!(st = mm_ensure_dev_buf(dev, sc.c, c_bytes))) return st;
    if (!(st = dev.copy_to_device(*sc.a, 0, a_host.data(), a_bytes))) return st;
    if (!(st = dev.op_gemm(dev.default_stream(), *sc.a, *w.buf, *sc.c,
                           GemmParams{.M = M, .N = N, .K = K, .trans_b = true,
                                      .alpha = w.scale, .b_dtype = w.dtype}))) return st;
    c_host.resize(static_cast<std::size_t>(M) * N);
    if (!(st = dev.copy_from_device(c_host.data(), *sc.c, 0, c_bytes))) return st;
    if (!bias.empty()) {
        const float* bp = bias.data();
        mm_parallel_rows(M, N, [&](std::size_t r0, std::size_t r1) {
            for (std::size_t m = r0; m < r1; ++m) {
                float* row = c_host.data() + m * N;
                for (uint32_t n = 0; n < N; ++n) row[n] += bp[n];
            }
        });
    }
    return Status::ok();
}

Status mm_run_bidirectional_attn(Device& dev, MmScratch& sc,
                                 const std::vector<float>& q, const std::vector<float>& k,
                                 const std::vector<float>& v, std::vector<float>& out,
                                 uint32_t seq, uint32_t n_heads, uint32_t head_dim) {
    const std::size_t bytes = static_cast<std::size_t>(seq) * n_heads * head_dim * sizeof(float);
    Status st;
    if (!(st = mm_ensure_dev_buf(dev, sc.q, bytes))) return st;
    if (!(st = mm_ensure_dev_buf(dev, sc.k, bytes))) return st;
    if (!(st = mm_ensure_dev_buf(dev, sc.v, bytes))) return st;
    if (!(st = mm_ensure_dev_buf(dev, sc.o, bytes))) return st;
    if (!(st = dev.copy_to_device(*sc.q, 0, q.data(), bytes))) return st;
    if (!(st = dev.copy_to_device(*sc.k, 0, k.data(), bytes))) return st;
    if (!(st = dev.copy_to_device(*sc.v, 0, v.data(), bytes))) return st;
    if (!(st = dev.op_attention(dev.default_stream(), *sc.q, *sc.k, *sc.v, *sc.o,
                                AttentionParams{
                                    .seq_q = seq, .seq_kv = seq,
                                    .n_heads = n_heads, .n_kv_heads = n_heads,
                                    .head_dim = head_dim, .pos_offset = 0,
                                    .scale = 0.0f, .causal = false,
                                    .kv_dtype = KVDType::F32,
                                }))) return st;
    out.resize(static_cast<std::size_t>(seq) * n_heads * head_dim);
    return dev.copy_from_device(out.data(), *sc.o, 0, bytes);
}

} // namespace si
