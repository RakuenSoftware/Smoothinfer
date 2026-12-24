#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace si {

enum class DType : uint32_t {
    F32 = 0,
    F16,
    BF16,
    I8,
    I32,
    FP8_E4M3,
    Q4_0,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
    MXFP4,
};

inline const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        case DType::BF16: return "bf16";
        case DType::I8: return "i8";
        case DType::I32: return "i32";
        case DType::FP8_E4M3: return "fp8_e4m3";
        case DType::Q4_0: return "q4_0";
        case DType::Q4_K: return "q4_k";
        case DType::Q5_K: return "q5_k";
        case DType::Q6_K: return "q6_k";
        case DType::Q8_0: return "q8_0";
        case DType::MXFP4: return "mxfp4";
    }
    return "unknown";
}

inline constexpr std::size_t dtype_block_elements(DType dt) noexcept {
    switch (dt) {
        case DType::F32:
        case DType::F16:
        case DType::BF16:
        case DType::I8:
        case DType::I32:
        case DType::FP8_E4M3:
            return 1;
        case DType::Q4_0:
        case DType::Q8_0:
        case DType::MXFP4:
            return 32;
        case DType::Q4_K:
        case DType::Q5_K:
        case DType::Q6_K:
            return 256;
    }
    return 1;
}

inline constexpr std::size_t dtype_block_bytes(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::BF16: return 2;
        case DType::I8: return 1;
        case DType::I32: return 4;
        case DType::FP8_E4M3: return 1;
        case DType::Q4_0: return 18;
        case DType::Q8_0: return 34;
        case DType::MXFP4: return 17;
        case DType::Q4_K: return 144;
        case DType::Q5_K: return 176;
        case DType::Q6_K: return 210;
    }
    return 0;
}

inline constexpr std::size_t dtype_nbytes(DType dt, std::size_t numel) noexcept {
    const std::size_t blk_el = dtype_block_elements(dt);
    const std::size_t blk_sz = dtype_block_bytes(dt);
    return ((numel + blk_el - 1) / blk_el) * blk_sz;
}

// Capability bitmasks advertised per device.
namespace OpBit {
inline constexpr uint64_t None      = 0;
inline constexpr uint64_t Gemm      = 1ull << 0;
inline constexpr uint64_t RmsNorm   = 1ull << 1;
inline constexpr uint64_t Rope      = 1ull << 2;
inline constexpr uint64_t SiluMul   = 1ull << 3;
inline constexpr uint64_t Softmax   = 1ull << 4;
inline constexpr uint64_t Attention = 1ull << 5;
inline constexpr uint64_t Add       = 1ull << 6;
inline constexpr uint64_t Copy      = 1ull << 7;
inline constexpr uint64_t Quantize  = 1ull << 8;
inline constexpr uint64_t MoeRoute  = 1ull << 9;

inline constexpr uint64_t CoreM0 = Gemm | RmsNorm | Rope | SiluMul | Softmax | Attention | Add | Copy;
} // namespace OpBit

namespace QuantBit {
inline constexpr uint64_t None     = 0;
inline constexpr uint64_t F32      = 1ull << 0;
inline constexpr uint64_t F16      = 1ull << 1;
inline constexpr uint64_t BF16     = 1ull << 2;
inline constexpr uint64_t FP8_E4M3 = 1ull << 3;
inline constexpr uint64_t I8       = 1ull << 4;
inline constexpr uint64_t Q4_0     = 1ull << 5;
inline constexpr uint64_t Q4_K     = 1ull << 6;
inline constexpr uint64_t Q5_K     = 1ull << 7;
inline constexpr uint64_t Q6_K     = 1ull << 8;
inline constexpr uint64_t Q8_0     = 1ull << 9;
inline constexpr uint64_t MXFP4    = 1ull << 10;
} // namespace QuantBit

struct Shape {
    static constexpr uint32_t kMaxRank = 4;

    uint32_t rank = 0;
    std::array<int64_t, kMaxRank> dims{1, 1, 1, 1};

    Shape() = default;
    Shape(int64_t d0) : rank(1), dims{d0, 1, 1, 1} {}
    Shape(int64_t d0, int64_t d1) : rank(2), dims{d0, d1, 1, 1} {}
    Shape(int64_t d0, int64_t d1, int64_t d2) : rank(3), dims{d0, d1, d2, 1} {}
    Shape(int64_t d0, int64_t d1, int64_t d2, int64_t d3) : rank(4), dims{d0, d1, d2, d3} {}

    std::size_t numel() const noexcept {
        if (rank == 0) return 0;
        std::size_t n = 1;
        for (uint32_t i = 0; i < rank; ++i) {
            n *= static_cast<std::size_t>(dims[i]);
        }
        return n;
    }
};

struct TensorDesc {
    DType dtype = DType::F32;
    Shape shape{};

    std::size_t nbytes() const noexcept {
        return dtype_nbytes(dtype, shape.numel());
    }
};

std::string format_ops_bitmask(uint64_t ops);
std::string format_quants_bitmask(uint64_t quants);

} // namespace si
