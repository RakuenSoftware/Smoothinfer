#include "model/rad.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/json.h"
#include "core/log.h"
#include "core/thread_pool.h"
#include "model/safetensors.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

constexpr uint32_t kRadMagic = 0x31444152u;  // "RAD1" little-endian
constexpr uint32_t kRadFormatVer = 2u;
constexpr int kRadMaxRank = 6;
constexpr int kRadEncMaxPlanes = 8;
constexpr int kRadEncStr = 24;

// Core RAD dtypes (abi/rad_types.h)
enum RadDType : uint32_t {
    RAD_DT_INVALID = 0,
    RAD_F32 = 1,
    RAD_F16 = 2,
    RAD_BF16 = 3,
    RAD_F8E4M3 = 4,
    RAD_F8E5M2 = 5,
    RAD_I8 = 8,
    RAD_U8 = 9,
    RAD_I16 = 10,
    RAD_I32 = 11,
    RAD_I64 = 12,
    RAD_U32 = 13,
    RAD_BOOL = 14,
    RAD_I4 = 16,
    RAD_I2 = 17,
    RAD_FP4E2M1 = 18,
    RAD_U4 = 19,
    RAD_U2 = 20,
    RAD_E8M0 = 21,
    RAD_U1 = 22,
    RAD_I3 = 23,
    RAD_U3 = 24,
    RAD_I5 = 25,
    RAD_U5 = 26,
    RAD_I6 = 27,
    RAD_U6 = 28,
    RAD_I7 = 29,
    RAD_U7 = 30,
    RAD_U9 = 31,
    RAD_U10 = 32,
    RAD_U11 = 33,
    RAD_U12 = 34,
    RAD_FP6E2M3 = 35,
    RAD_FP6E3M2 = 36,
    RAD_U16 = 37,
    RAD_I4R = 38,
    RAD_I6R = 39,
};

enum RadKvType : uint32_t {
    RAD_P_INT = 1,
    RAD_P_STR = 2,
    RAD_KV_F64 = 100,
};

enum RadPlaneKind : uint32_t {
    RAD_PLANE_TILED = 0,
    RAD_PLANE_TABLE = 1,
};

enum RadTokKind : uint32_t {
    RAD_TOK_BPE = 1,
    RAD_TOK_UNIGRAM = 2,
    RAD_TOK_WORDPIECE = 3,
    RAD_TOK_RWKV = 4,
};

constexpr uint32_t kRadPreByteLevel = 32u;

struct RadFileHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t file_bytes;
    uint64_t arch_id;
    uint64_t model_name;
    uint64_t quant;
    uint64_t recipe;
    uint64_t created_by;
    uint64_t str_off, str_bytes;
    uint64_t meta_off, meta_count;
    uint64_t dir_off, dir_count;
    uint64_t plane_off, plane_count;
    uint64_t enc_off, enc_count;
    uint64_t vocab_off, vocab_bytes;
    uint64_t prof_off, prof_count;
    uint64_t data_off, data_bytes;
    uint64_t aux_vocab_off, aux_vocab_bytes;
    uint64_t reserved[6];
};
static_assert(sizeof(RadFileHeader) == 248);

struct RadFileKV {
    uint64_t key;
    uint32_t type;
    uint32_t pad;
    union {
        int64_t i;
        double f;
        uint64_t s;
    } v;
};
static_assert(sizeof(RadFileKV) == 24);

struct RadEncPlane {
    char role[kRadEncStr];
    uint32_t dtype;
    uint32_t kind;
    int64_t block[2];
    int64_t extent[2];
};
static_assert(sizeof(RadEncPlane) == 64);

struct RadEncoding {
    char scheme[kRadEncStr];
    char transform[kRadEncStr];
    int32_t n_planes;
    int32_t reserved;
    RadEncPlane plane[kRadEncMaxPlanes];
};
static_assert(sizeof(RadEncoding) == 568);

struct RadFileEntry {
    uint64_t name;
    uint64_t quantizer;
    uint64_t options;
    uint32_t enc;
    uint32_t rank;
    int64_t shape[kRadMaxRank];
    int32_t layer;
    int32_t expert;
    int32_t slot;
    uint32_t n_planes;
    uint64_t plane_first;
    uint64_t offset;
    uint64_t bytes;
    uint64_t reserved[2];
};
static_assert(sizeof(RadFileEntry) == 136);

struct RadFilePlane {
    uint64_t offset;
    uint64_t bytes;
};
static_assert(sizeof(RadFilePlane) == 16);

struct RadVocabStep {
    uint32_t kind;
    uint32_t flags;
    uint64_t arg0;
    uint64_t arg1;
    int64_t iarg;
};
static_assert(sizeof(RadVocabStep) == 32);

struct RadVocabHeader {
    uint32_t kind;
    uint32_t n_tokens;
    uint32_t n_merges;
    uint32_t n_steps;
    uint64_t tok_text_off;
    uint64_t tok_score_off;
    uint64_t tok_type_off;
    uint64_t merge_off;
    uint64_t step_off;
    int32_t bos, eos, eot, pad_id, unk, sep;
    uint32_t add_bos, add_eos;
    uint64_t chat_template;
    uint64_t flags;
    uint64_t reserved[3];
};
static_assert(sizeof(RadVocabHeader) == 128);

int rad_dtype_bits(uint32_t dt) noexcept {
    switch (dt) {
        case RAD_F32: case RAD_I32: case RAD_U32: return 32;
        case RAD_F16: case RAD_BF16: case RAD_I16: case RAD_U16: return 16;
        case RAD_I64: return 64;
        case RAD_F8E4M3: case RAD_F8E5M2: case RAD_I8: case RAD_U8:
        case RAD_BOOL: case RAD_E8M0: case RAD_I4R: case RAD_I6R: return 8;
        case RAD_U1: return 1;
        case RAD_I2: case RAD_U2: return 2;
        case RAD_I3: case RAD_U3: return 3;
        case RAD_I4: case RAD_U4: case RAD_FP4E2M1: return 4;
        case RAD_I5: case RAD_U5: return 5;
        case RAD_I6: case RAD_U6: case RAD_FP6E2M3: case RAD_FP6E3M2: return 6;
        case RAD_I7: case RAD_U7: return 7;
        case RAD_U9: return 9;
        case RAD_U10: return 10;
        case RAD_U11: return 11;
        case RAD_U12: return 12;
        default: return 0;
    }
}

int64_t rad_dtype_row_bytes(uint32_t dt, int64_t n) noexcept {
    const int bits = rad_dtype_bits(dt);
    if (bits <= 0 || n < 0) return 0;
    return (static_cast<int64_t>(bits) * n + 7) / 8;
}

uint32_t rad_load_bits(const uint8_t* base, int bits, int64_t i) noexcept {
    const int64_t o = i * static_cast<int64_t>(bits);
    const int64_t byte = o >> 3;
    const int sh = static_cast<int>(o & 7);
    uint32_t w = base[byte];
    if (sh + bits > 8)  w |= static_cast<uint32_t>(base[byte + 1]) << 8;
    if (sh + bits > 16) w |= static_cast<uint32_t>(base[byte + 2]) << 16;
    return (w >> sh) & ((1u << bits) - 1u);
}

float rad_fp6_to_f32(uint8_t c, int ebits) noexcept {
    const int mbits = 5 - ebits;
    const int bias = (ebits == 2) ? 1 : 3;
    const int e = (c >> mbits) & ((1 << ebits) - 1);
    const int m = c & ((1 << mbits) - 1);
    const float frac = static_cast<float>(m) / static_cast<float>(1 << mbits);
    const float pow2 = (e >= bias) ? static_cast<float>(1 << (e - bias))
                                   : (1.0f / static_cast<float>(1 << (bias - e)));
    const float mag = (e == 0) ? (frac / static_cast<float>(1 << (bias - 1)))
                               : ((1.0f + frac) * pow2);
    return (c & 0x20u) ? -mag : mag;
}

float rad_load_f32(const uint8_t* base, uint32_t dt, int64_t i) noexcept {
    switch (dt) {
        case RAD_I2: case RAD_I3: case RAD_I4: case RAD_I5: case RAD_I6: case RAD_I7: {
            const int b = rad_dtype_bits(dt);
            const uint32_t c = rad_load_bits(base, b, i);
            const int32_t half = 1 << (b - 1);
            return static_cast<float>(static_cast<int32_t>(c ^ static_cast<uint32_t>(half)) - half);
        }
        case RAD_U1: case RAD_U2: case RAD_U3: case RAD_U4: case RAD_U5: case RAD_U6:
        case RAD_U7: case RAD_U9: case RAD_U10: case RAD_U11: case RAD_U12: {
            return static_cast<float>(rad_load_bits(base, rad_dtype_bits(dt), i));
        }
        case RAD_FP4E2M1: return fp4_e2m1_to_f32(static_cast<uint8_t>(rad_load_bits(base, 4, i)));
        case RAD_FP6E2M3: return rad_fp6_to_f32(static_cast<uint8_t>(rad_load_bits(base, 6, i)), 2);
        case RAD_FP6E3M2: return rad_fp6_to_f32(static_cast<uint8_t>(rad_load_bits(base, 6, i)), 3);
        case RAD_E8M0:    return ue8m0_to_f32(base[i]);
        case RAD_F32: {
            float v = 0.0f;
            std::memcpy(&v, base + i * 4, 4);
            return v;
        }
        case RAD_F16: {
            uint16_t h = 0;
            std::memcpy(&h, base + i * 2, 2);
            return f16_to_f32(h);
        }
        case RAD_BF16: {
            uint16_t h = 0;
            std::memcpy(&h, base + i * 2, 2);
            return bf16_to_f32(h);
        }
        case RAD_F8E4M3: return fp8_e4m3_to_f32(base[i]);
        case RAD_F8E5M2: return fp8_e5m2_to_f32(base[i]);
        case RAD_I8:     return static_cast<float>(reinterpret_cast<const int8_t*>(base)[i]);
        case RAD_U8:     return static_cast<float>(base[i]);
        case RAD_I16: {
            int16_t v = 0;
            std::memcpy(&v, base + i * 2, 2);
            return static_cast<float>(v);
        }
        case RAD_U16: {
            uint16_t v = 0;
            std::memcpy(&v, base + i * 2, 2);
            return static_cast<float>(v);
        }
        case RAD_I32: {
            int32_t v = 0;
            std::memcpy(&v, base + i * 4, 4);
            return static_cast<float>(v);
        }
        case RAD_U32: {
            uint32_t v = 0;
            std::memcpy(&v, base + i * 4, 4);
            return static_cast<float>(v);
        }
        case RAD_I64: {
            int64_t v = 0;
            std::memcpy(&v, base + i * 8, 8);
            return static_cast<float>(v);
        }
        case RAD_BOOL: return base[i] ? 1.0f : 0.0f;
        default: return 0.0f;
    }
}

bool try_rad_plain_to_native(uint32_t rad_dt, DType& out) noexcept {
    switch (rad_dt) {
        case RAD_F32:    out = DType::F32;      return true;
        case RAD_F16:    out = DType::F16;      return true;
        case RAD_BF16:   out = DType::BF16;     return true;
        case RAD_F8E4M3: out = DType::FP8_E4M3; return true;
        case RAD_I8:     out = DType::I8;       return true;
        case RAD_I32:    out = DType::I32;      return true;
        default:         return false;
    }
}

inline std::size_t bounded_strlen(const char* s, std::size_t max_len) noexcept {
    const void* nul = std::memchr(s, '\0', max_len);
    return nul ? static_cast<std::size_t>(static_cast<const char*>(nul) - s) : max_len;
}

int rad_enc_find_role(const RadEncoding& e, std::string_view role) noexcept {
    for (int i = 0; i < e.n_planes && i < kRadEncMaxPlanes; ++i) {
        if (std::strncmp(e.plane[i].role, role.data(), kRadEncStr) == 0 &&
            bounded_strlen(e.plane[i].role, kRadEncStr) == role.size()) {
            return i;
        }
    }
    return -1;
}

int rad_enc_find_level(const RadEncoding& e, const char* base, int level) noexcept {
    if (level == 0) return rad_enc_find_role(e, base);
    std::string r = std::string(base) + "." + std::to_string(level);
    return rad_enc_find_role(e, r);
}

int64_t rad_enc_fwht_order(const RadEncoding& e) noexcept {
    if (std::strncmp(e.transform, "fwht", 4) != 0) return 0;
    const char* s = e.transform + 4;
    if (*s < '1' || *s > '9') return -1;
    char* end = nullptr;
    const long long n = std::strtoll(s, &end, 10);
    if (!end || *end != '\0' || n < 2 || (n & (n - 1)) != 0) return -1;
    return static_cast<int64_t>(n);
}

void fwht_inplace(float* v, int64_t n) noexcept {
    for (int64_t h = 1; h < n; h <<= 1) {
        for (int64_t i = 0; i < n; i += (h << 1)) {
            for (int64_t j = i; j < i + h; ++j) {
                const float a = v[j];
                const float b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
}

struct PlaneView {
    const uint8_t* data = nullptr;
    const RadEncPlane* desc = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t row_bytes = 0;

    explicit operator bool() const noexcept { return data != nullptr && desc != nullptr; }

    float at(int64_t i, int64_t j) const noexcept {
        return rad_load_f32(data + i * row_bytes, desc->dtype, j);
    }

    float cover(int64_t r, int64_t c) const noexcept {
        const int64_t ir = (desc->block[0] > 0) ? (r / desc->block[0]) : 0;
        const int64_t ic = (desc->block[1] > 0) ? (c / desc->block[1]) : 0;
        return at(ir, ic);
    }
};

Status decode_rad_affine(const RadEncoding& e,
                         const PlaneView views[kRadEncMaxPlanes],
                         int64_t rows, int64_t cols,
                         std::vector<float>& out_f32) {
    const PlaneView& codes = views[0];
    if (!codes) return Status::invalid_argument("RAD affine encoding missing codes plane");

    const int i_grid  = rad_enc_find_role(e, "grid");
    const int i_table = rad_enc_find_role(e, "table");
    const int i_signs = rad_enc_find_role(e, "signs");
    const int i_zero  = rad_enc_find_role(e, "zero");

    std::vector<const PlaneView*> scales, mins;
    for (int lv = 0;; ++lv) {
        const int idx = rad_enc_find_level(e, "scale", lv);
        if (idx < 0) break;
        scales.push_back(&views[idx]);
    }
    for (int lv = 0;; ++lv) {
        const int idx = rad_enc_find_level(e, "min", lv);
        if (idx < 0) break;
        mins.push_back(&views[idx]);
    }

    const int64_t V = (e.plane[0].block[1] > 1) ? e.plane[0].block[1] : 1;
    const int64_t fw = rad_enc_fwht_order(e);
    if (fw < 0 || (fw > 0 && (cols % fw) != 0)) {
        return Status::invalid_argument("Invalid RAD fwht transform for column count");
    }
    const bool is_perm = (std::strncmp(e.transform, "perm", kRadEncStr) == 0);
    const bool is_giv  = (std::strncmp(e.transform, "givens", kRadEncStr) == 0);
    const int i_perm = is_perm ? rad_enc_find_role(e, "t.perm") : -1;
    if (is_perm && (i_perm < 0 || views[i_perm].cols != cols)) {
        return Status::invalid_argument("Invalid RAD perm transform table");
    }

    // Givens inverse tables
    const int i_gpairs = is_giv ? rad_enc_find_role(e, "t.pairs") : -1;
    const int i_gangle = is_giv ? rad_enc_find_role(e, "t.angle") : -1;
    const int i_gscale = is_giv ? rad_enc_find_role(e, "t.scale") : -1;
    const int i_gpart  = is_giv ? rad_enc_find_role(e, "t.part") : -1;
    if (is_giv && (i_gpairs < 0 || i_gangle < 0 || (cols & 1) != 0)) {
        return Status::invalid_argument("Invalid RAD givens transform tables");
    }

    out_f32.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    std::vector<float> tmp_perm(is_perm ? static_cast<std::size_t>(cols) : 0u);

    const bool direct = (V <= 1 && i_table < 0 && i_signs < 0 && i_zero < 0 &&
                         mins.empty() && scales.size() <= 1);

    for (int64_t r = 0; r < rows; ++r) {
        float* row_out = out_f32.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
        if (direct) {
            const uint8_t* src_row = codes.data + r * codes.row_bytes;
            for (int64_t c = 0; c < cols; ++c) {
                row_out[c] = rad_load_f32(src_row, codes.desc->dtype, c);
            }
            if (!scales.empty()) {
                const PlaneView& s = *scales[0];
                const int64_t bc = (s.desc->block[1] > 0) ? s.desc->block[1] : cols;
                const int64_t sr = (s.desc->block[0] > 0) ? (r / s.desc->block[0]) : 0;
                for (int64_t c0 = 0; c0 < cols; c0 += bc) {
                    const float k = s.at(sr, (s.desc->block[1] > 0) ? (c0 / bc) : 0);
                    const int64_t c1 = std::min(c0 + bc, cols);
                    for (int64_t c = c0; c < c1; ++c) row_out[c] *= k;
                }
            }
        } else {
            for (int64_t c = 0; c < cols; ++c) {
                float q = 0.0f;
                if (V > 1) {
                    const int64_t code = static_cast<int64_t>(codes.at(r, c / V));
                    if (i_grid < 0 || code < 0 || code >= views[i_grid].rows) {
                        return Status::invalid_argument("RAD grid code out of bounds");
                    }
                    q = views[i_grid].at(code, c % V);
                } else {
                    q = codes.at(r, c);
                    if (i_table >= 0) {
                        const int64_t code = static_cast<int64_t>(q);
                        if (code < 0 || code >= views[i_table].cols) {
                            return Status::invalid_argument("RAD table code out of bounds");
                        }
                        q = views[i_table].at(0, code);
                    }
                }
                if (i_signs >= 0 && views[i_signs].cover(r, c) != 0.0f) q = -q;
                if (i_zero >= 0) q -= views[i_zero].cover(r, c);
                for (const PlaneView* s : scales) q *= s->cover(r, c);
                if (!mins.empty()) {
                    float m = 1.0f;
                    for (const PlaneView* mn : mins) m *= mn->cover(r, c);
                    q -= m;
                }
                row_out[c] = q;
            }
        }

        if (fw > 0) {
            for (int64_t g = 0; g < cols; g += fw) fwht_inplace(row_out + g, fw);
        } else if (is_perm) {
            for (int64_t c = 0; c < cols; ++c) {
                const int64_t to = static_cast<int64_t>(views[i_perm].at(0, c));
                if (to < 0 || to >= cols) return Status::invalid_argument("RAD perm index out of bounds");
                tmp_perm[static_cast<std::size_t>(to)] = row_out[c];
            }
            std::memcpy(row_out, tmp_perm.data(), static_cast<std::size_t>(cols) * sizeof(float));
        } else if (is_giv) {
            const int64_t P = (i_gpart >= 0) ? views[i_gpart].cols : 1;
            const int64_t S = views[i_gpairs].rows / std::max<int64_t>(1, P);
            int64_t part = 0;
            while (i_gpart >= 0 && part + 1 < P && r >= static_cast<int64_t>(views[i_gpart].at(0, part))) {
                ++part;
            }
            for (int64_t s = S - 1; s >= 0; --s) {
                for (int64_t p = 0; p < cols / 2; ++p) {
                    const int64_t a = static_cast<int64_t>(views[i_gpairs].at(part * S + s, 2 * p));
                    const int64_t b = static_cast<int64_t>(views[i_gpairs].at(part * S + s, 2 * p + 1));
                    if (a < 0 || a >= cols || b < 0 || b >= cols) {
                        return Status::invalid_argument("RAD givens pair index out of bounds");
                    }
                    const double ang = views[i_gangle].at(part * S + s, p);
                    const double cs = std::cos(ang), sn = std::sin(ang);
                    const double x = row_out[a], y = row_out[b];
                    row_out[a] = static_cast<float>(cs * x - sn * y);
                    row_out[b] = static_cast<float>(sn * x + cs * y);
                }
            }
            if (i_gscale >= 0) {
                for (int64_t c = 0; c < cols; ++c) {
                    const float sc = views[i_gscale].at(part, c);
                    if (sc != 0.0f) row_out[c] /= sc;
                }
            }
        }
    }
    return Status::ok();
}

} // namespace

namespace {
StatusOr<std::unique_ptr<ModelArchive>> load_rad_impl(const std::string& path, bool vision_only) {
    auto mm_or = MmapFile::open(path);
    if (!mm_or) return mm_or.status();

    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::Rad;
    archive->source_path = path;
    archive->mapped_files.push_back(std::move(*mm_or));
    const MmapFile& mm = archive->mapped_files.back();

    if (mm.size() < sizeof(RadFileHeader)) {
        return Status::invalid_argument("Truncated .rad file header: " + path);
    }

    RadFileHeader hdr{};
    std::memcpy(&hdr, mm.data(), sizeof(hdr));
    if (hdr.magic != kRadMagic) {
        return Status::invalid_argument("Invalid .rad magic (expected RAD1): " + path);
    }
    if (hdr.version != kRadFormatVer) {
        return Status::unimplemented("Unsupported .rad format version " + std::to_string(hdr.version));
    }
    if (hdr.file_bytes > mm.size()) {
        return Status::invalid_argument("Truncated .rad file (header file_bytes exceeds actual size): " + path);
    }

    auto range_ok = [&](uint64_t off, uint64_t bytes) -> bool {
        return off <= mm.size() && bytes <= mm.size() - off;
    };
    auto table_range_ok = [&](uint64_t off, uint64_t count, uint64_t elem_bytes) -> bool {
        return elem_bytes > 0 && count <= mm.size() / elem_bytes && range_ok(off, count * elem_bytes);
    };
    if (hdr.str_bytes == 0 || !range_ok(hdr.str_off, hdr.str_bytes) ||
        mm.data()[hdr.str_off + hdr.str_bytes - 1] != 0) {
        return Status::invalid_argument("Invalid or non-NUL-terminated .rad string table");
    }
    auto get_str = [&](uint64_t off) -> StatusOr<std::string> {
        if (off >= hdr.str_bytes) {
            return Status::invalid_argument("Out-of-bounds .rad string offset");
        }
        return std::string(reinterpret_cast<const char*>(mm.data() + hdr.str_off + off));
    };

    if (!table_range_ok(hdr.meta_off, hdr.meta_count, sizeof(RadFileKV)) ||
        !table_range_ok(hdr.dir_off, hdr.dir_count, sizeof(RadFileEntry)) ||
        !table_range_ok(hdr.plane_off, hdr.plane_count, sizeof(RadFilePlane)) ||
        !table_range_ok(hdr.enc_off, hdr.enc_count, sizeof(RadEncoding))) {
        return Status::invalid_argument("Corrupt .rad table bounds in " + path);
    }

    // ------------------------------------------------------------------
    // 1. Metadata -> ModelConfig
    // ------------------------------------------------------------------
    ModelConfig& cfg = archive->config;
    if (auto s = get_str(hdr.arch_id); s && !s->empty()) cfg.arch = *s;
    if (auto s = get_str(hdr.model_name); s && !s->empty()) cfg.name = *s;

    std::unordered_map<std::string, int64_t> kv_i;
    std::unordered_map<std::string, double> kv_f;
    std::unordered_map<std::string, std::string> kv_s;

    for (uint64_t i = 0; i < hdr.meta_count; ++i) {
        RadFileKV kv{};
        std::memcpy(&kv, mm.data() + hdr.meta_off + i * sizeof(RadFileKV), sizeof(kv));
        auto k_or = get_str(kv.key);
        if (!k_or) return k_or.status();
        if (kv.type == RAD_P_INT) {
            kv_i[*k_or] = kv.v.i;
        } else if (kv.type == RAD_KV_F64) {
            kv_f[*k_or] = kv.v.f;
        } else if (kv.type == RAD_P_STR) {
            auto vs = get_str(kv.v.s);
            if (!vs) return vs.status();
            kv_s[*k_or] = *vs;
        }
    }

    auto read_i = [&](std::initializer_list<const char*> keys, uint32_t& dst) {
        for (const char* k : keys) {
            if (auto it = kv_i.find(k); it != kv_i.end()) {
                dst = static_cast<uint32_t>(it->second);
                return;
            }
            if (auto it = kv_s.find(k); it != kv_s.end()) {
                try { dst = static_cast<uint32_t>(std::stoll(it->second)); return; } catch (...) {}
            }
        }
    };
    auto read_f = [&](std::initializer_list<const char*> keys, float& dst) {
        for (const char* k : keys) {
            if (auto it = kv_f.find(k); it != kv_f.end()) {
                dst = static_cast<float>(it->second);
                return;
            }
            if (auto it = kv_s.find(k); it != kv_s.end()) {
                try { dst = std::stof(it->second); return; } catch (...) {}
            }
        }
    };

    read_i({"n_layers", "num_hidden_layers", "block_count"}, cfg.num_layers);
    read_i({"n_embd", "hidden_size", "embedding_length"}, cfg.hidden_size);
    read_i({"n_head", "num_attention_heads"}, cfg.num_heads);
    read_i({"n_head_kv", "num_key_value_heads"}, cfg.num_kv_heads);
    read_i({"head_dim"}, cfg.head_dim);
    read_i({"n_ff", "intermediate_size"}, cfg.intermediate_size);
    read_i({"n_vocab", "vocab_size"}, cfg.vocab_size);
    read_i({"n_ctx_train", "max_position_embeddings"}, cfg.max_seq_len);
    read_i({"n_expert", "num_experts", "num_local_experts", "n_routed_experts"}, cfg.num_experts);
    read_i({"n_expert_used", "num_experts_per_tok"}, cfg.num_experts_per_tok);
    read_i({"moe_intermediate_size"}, cfg.moe_intermediate_size);
    read_i({"shared_expert_intermediate_size"}, cfg.shared_expert_intermediate_size);
    read_i({"sliding_window"}, cfg.sliding_window);
    read_i({"sliding_window_pattern"}, cfg.sliding_window_pattern);
    read_i({"kv_lora_rank"}, cfg.kv_lora_rank);
    read_i({"q_lora_rank"}, cfg.q_lora_rank);
    read_i({"qk_nope_head_dim"}, cfg.qk_nope_head_dim);
    read_i({"qk_rope_head_dim"}, cfg.qk_rope_head_dim);
    read_i({"v_head_dim"}, cfg.v_head_dim);
    read_i({"rope_dim", "rope.dimension_count"}, cfg.rope_dim);
    read_f({"rms_eps", "rms_norm_eps", "norm_eps"}, cfg.rms_norm_eps);
    read_f({"rope_theta", "rope_parameters.rope_theta"}, cfg.rope_theta);
    read_f({"attn_logit_softcapping"}, cfg.attn_logit_softcapping);
    read_f({"final_logit_softcapping"}, cfg.final_logit_softcapping);
    read_f({"expert_weights_scale", "routed_scaling_factor"}, cfg.expert_weights_scale);
    read_f({"residual_multiplier", "residual_scale"}, cfg.residual_multiplier);
    read_f({"output_multiplier", "logit_scale"}, cfg.output_multiplier);
    read_f({"embedding_multiplier", "embedding_scale"}, cfg.embedding_scale);
    read_f({"attention_multiplier", "attention.scale"}, cfg.attn_scale);
    {
        float qpas = 0.0f;
        read_f({"query_pre_attn_scalar"}, qpas);
        if (qpas > 0.0f && cfg.attn_scale == 0.0f) cfg.attn_scale = 1.0f / std::sqrt(qpas);
        float prf = 0.0f;
        read_f({"partial_rotary_factor"}, prf);
        if (prf > 0.0f && prf < 1.0f && cfg.rope_dim == 0 && cfg.head_dim > 0) {
            cfg.rope_dim = static_cast<uint32_t>(std::lround(cfg.head_dim * prf));
        }
    }
    if (auto it = kv_s.find("scoring_func"); it != kv_s.end() && it->second == "sigmoid") {
        cfg.expert_gating_sigmoid = true;
    }
    if (auto it = kv_i.find("expert_gating_func"); it != kv_i.end() && it->second == 2) {
        cfg.expert_gating_sigmoid = true;
    }
    if (auto it = kv_i.find("norm_topk_prob"); it != kv_i.end()) {
        cfg.norm_topk_prob = (it->second != 0);
    } else if (auto it2 = kv_i.find("expert_weights_norm"); it2 != kv_i.end()) {
        cfg.norm_topk_prob = (it2->second != 0);
    }

    auto read_s = [&](std::initializer_list<const char*> keys) -> std::string {
        for (const char* k : keys) {
            if (auto it = kv_s.find(k); it != kv_s.end() && !it->second.empty()) return it->second;
        }
        return {};
    };
    auto read_bool = [&](std::initializer_list<const char*> keys, bool& dst) {
        for (const char* k : keys) {
            if (auto it = kv_i.find(k); it != kv_i.end()) { dst = (it->second != 0); return; }
            if (auto it = kv_s.find(k); it != kv_s.end()) {
                if (it->second == "1" || it->second == "true") { dst = true; return; }
                if (it->second == "0" || it->second == "false") { dst = false; return; }
            }
        }
    };

    if (const std::string ha = read_s({"hidden_act", "hidden_activation", "text_config.hidden_activation"});
        ha.find("gelu") != std::string::npos) {
        cfg.use_gelu = true;
    }

    // Parse per-layer types (e.g. Gemma 4 "sliding_attention ... full_attention", Qwen3.5/Qwen4 "linear_attention ...")
    if (const std::string lt = read_s({"layer_types", "text_config.layer_types"}); !lt.empty()) {
        std::istringstream iss(lt);
        std::string tok_s;
        std::vector<uint8_t> lin_vec, full_vec;
        bool any_lin = false, any_win = false;
        while (iss >> tok_s) {
            const bool is_lin = (tok_s == "linear_attention" || tok_s.find("gdn") != std::string::npos ||
                                 tok_s.find("mamba") != std::string::npos || tok_s.find("ssm") != std::string::npos);
            const bool is_full = (tok_s == "full_attention");
            if (is_lin) any_lin = true;
            if (tok_s == "sliding_attention") any_win = true;
            lin_vec.push_back(is_lin ? 1u : 0u);
            full_vec.push_back(is_full ? 1u : 0u);
        }
        if (any_lin) cfg.layer_is_gdn = std::move(lin_vec);
        if (any_win) cfg.layer_is_full_attn = std::move(full_vec);
    }

    read_bool({"attention_k_eq_v", "text_config.attention_k_eq_v"}, cfg.attn_k_eq_v);
    bool use_double_wide_mlp = false;
    read_bool({"use_double_wide_mlp", "text_config.use_double_wide_mlp"}, use_double_wide_mlp);
    uint32_t global_head_dim = 0u, num_global_kv_heads = 0u, num_kv_shared = 0u, g4_ple_dim = 0u;
    read_i({"global_head_dim", "text_config.global_head_dim"}, global_head_dim);
    read_i({"num_global_key_value_heads", "text_config.num_global_key_value_heads"}, num_global_kv_heads);
    read_i({"num_kv_shared_layers", "text_config.num_kv_shared_layers"}, num_kv_shared);
    read_i({"hidden_size_per_layer_input", "text_config.hidden_size_per_layer_input"}, g4_ple_dim);
    bool enable_moe_block = false;
    read_bool({"enable_moe_block", "text_config.enable_moe_block"}, enable_moe_block);

    float slide_rope_theta = 0.0f, full_rope_theta = 0.0f;
    float slide_partial_rotary = 0.0f, full_partial_rotary = 0.0f;
    read_f({"rope_parameters.sliding_attention.rope_theta", "text_config.rope_parameters.sliding_attention.rope_theta"}, slide_rope_theta);
    read_f({"rope_parameters.full_attention.rope_theta", "text_config.rope_parameters.full_attention.rope_theta"}, full_rope_theta);
    read_f({"rope_parameters.sliding_attention.partial_rotary_factor", "text_config.rope_parameters.sliding_attention.partial_rotary_factor"}, slide_partial_rotary);
    read_f({"rope_parameters.full_attention.partial_rotary_factor", "text_config.rope_parameters.full_attention.partial_rotary_factor"}, full_partial_rotary);
    const bool slide_rope_prop = (read_s({"rope_parameters.sliding_attention.rope_type", "text_config.rope_parameters.sliding_attention.rope_type"}) == "proportional");
    const bool full_rope_prop  = (read_s({"rope_parameters.full_attention.rope_type", "text_config.rope_parameters.full_attention.rope_type"}) == "proportional");

    // Multi-EOS token IDs (space-separated strings like "1 106" or "1 106 50")
    for (const char* ek : {"eos_token_id", "text_config.eos_token_id", "generation.eos_token_id"}) {
        if (auto it = kv_s.find(ek); it != kv_s.end()) {
            std::istringstream iss(it->second);
            int32_t eid = -1;
            while (iss >> eid) {
                if (eid >= 0 && !cfg.is_eos_token(eid)) cfg.eos_token_ids.push_back(eid);
            }
        }
    }

    if (cfg.arch == "gemma4") {
        cfg.use_gelu = true;
        cfg.rms_norm_add_one = false;
        cfg.final_norm_add_one = false;
        cfg.qk_norm_add_one = false;
        cfg.has_v_norm = true;
        cfg.attn_scale = 1.0f;
        if (cfg.hidden_size > 0 && cfg.embedding_scale == 1.0f) {
            cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.hidden_size));
        }
        if (cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0 && cfg.layer_is_full_attn.empty()) {
            cfg.sliding_window_pattern = 6;
        }
        if (enable_moe_block || cfg.is_moe()) {
            cfg.parallel_dense_and_moe = true;
            cfg.gemma4_router = true;
            cfg.norm_topk_prob = true;
        }
        if (cfg.num_layers > 0u) {
            const uint32_t sl_hd = (cfg.head_dim > 0u) ? cfg.head_dim : 256u;
            const uint32_t gl_hd = (global_head_dim > 0u) ? global_head_dim : sl_hd;
            const uint32_t sl_kv = (cfg.num_kv_heads > 0u) ? cfg.num_kv_heads : cfg.num_heads;
            const uint32_t gl_kv = (num_global_kv_heads > 0u) ? num_global_kv_heads : sl_kv;
            const float sl_th = (slide_rope_theta > 0.0f) ? slide_rope_theta : ((cfg.rope_theta > 0.0f) ? cfg.rope_theta : 10000.0f);
            const float gl_th = (full_rope_theta > 0.0f) ? full_rope_theta : 1000000.0f;
            const uint32_t sl_rdim = (slide_partial_rotary > 0.0f && slide_partial_rotary < 1.0f)
                ? static_cast<uint32_t>(std::lround(sl_hd * slide_partial_rotary)) : sl_hd;
            const uint32_t gl_rdim = (full_partial_rotary > 0.0f && full_partial_rotary < 1.0f)
                ? static_cast<uint32_t>(std::lround(gl_hd * full_partial_rotary)) : gl_hd;
            cfg.layer_head_dim.resize(cfg.num_layers);
            cfg.layer_kv_heads.resize(cfg.num_layers);
            cfg.layer_rope_theta.resize(cfg.num_layers);
            cfg.layer_rope_dim.resize(cfg.num_layers);
            cfg.layer_rope_proportional.resize(cfg.num_layers);
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                const bool full = cfg.is_full_attn_layer(l);
                cfg.layer_head_dim[l] = full ? gl_hd : sl_hd;
                cfg.layer_kv_heads[l] = full ? gl_kv : sl_kv;
                cfg.layer_rope_theta[l] = full ? gl_th : sl_th;
                cfg.layer_rope_dim[l] = full ? gl_rdim : sl_rdim;
                cfg.layer_rope_proportional[l] = (full ? (full_rope_prop || gl_rdim < gl_hd) : slide_rope_prop) ? 1u : 0u;
            }
            if (g4_ple_dim > 0u) cfg.gemma4_ple_dim = g4_ple_dim;
            if (num_kv_shared > 0u && num_kv_shared < cfg.num_layers) {
                cfg.num_kv_shared_layers = num_kv_shared;
                const uint32_t n_own = cfg.num_layers - num_kv_shared;
                cfg.layer_kv_source.resize(cfg.num_layers);
                for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                    if (l < n_own) {
                        cfg.layer_kv_source[l] = l;
                    } else {
                        const bool want_full = cfg.is_full_attn_layer(l);
                        uint32_t src = n_own - 1u;
                        for (int64_t k = static_cast<int64_t>(n_own) - 1; k >= 0; --k) {
                            if (cfg.is_full_attn_layer(static_cast<uint32_t>(k)) == want_full) {
                                src = static_cast<uint32_t>(k);
                                break;
                            }
                        }
                        cfg.layer_kv_source[l] = src;
                    }
                }
                if (use_double_wide_mlp && cfg.intermediate_size > 0u) {
                    cfg.layer_ffn_len.resize(cfg.num_layers, cfg.intermediate_size);
                    for (uint32_t l = n_own; l < cfg.num_layers; ++l) {
                        cfg.layer_ffn_len[l] = cfg.intermediate_size * 2u;
                    }
                }
            }
        }
    } else if (cfg.arch.rfind("gemma", 0) == 0) {
        cfg.use_gelu = true;
        cfg.rms_norm_add_one = true;
        cfg.final_norm_add_one = true;
        cfg.qk_norm_add_one = true;
        if (cfg.hidden_size > 0 && cfg.embedding_scale == 1.0f) {
            cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.hidden_size));
        }
        if (cfg.arch == "gemma2" && cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 2;
        } else if (cfg.arch == "gemma3" && cfg.sliding_window > 0 && cfg.sliding_window_pattern == 0) {
            cfg.sliding_window_pattern = 6;
        }
    }
    if (cfg.num_layers == 0) {
        const std::filesystem::path cfg_p = std::filesystem::path(path).parent_path() / "config.json";
        if (std::filesystem::exists(cfg_p)) {
            std::ifstream cf(cfg_p);
            std::ostringstream ss;
            ss << cf.rdbuf();
            if (auto j = parse_json(ss.str()); j && j->is_object()) {
                parse_hf_config_json(*j, cfg);
            }
        }
    }
    if (cfg.num_kv_heads == 0) cfg.num_kv_heads = cfg.num_heads;
    if (cfg.head_dim == 0 && cfg.num_heads > 0) cfg.head_dim = cfg.hidden_size / cfg.num_heads;
    if (cfg.moe_intermediate_size == 0) cfg.moe_intermediate_size = cfg.intermediate_size;

    // Parse embedded Vision Tower metadata (Qwen4-35B / Qwen3-VL / NemoChonk-Pixtral / Gemma-SigLIP)
    {
        auto& vc = cfg.vision;
        uint32_t v_depth = 0u, v_hidden = 0u;
        read_i({"vision_config.depth", "vision_config.num_hidden_layers",
                "vision_encoder.num_hidden_layers", "vision_encoder.depth"}, v_depth);
        read_i({"vision_config.hidden_size", "vision_encoder.hidden_size"}, v_hidden);
        if (v_depth > 0u && v_hidden > 0u) {
            vc.depth = v_depth;
            vc.hidden_size = v_hidden;
            read_i({"vision_config.intermediate_size", "vision_encoder.intermediate_size"}, vc.intermediate_size);
            read_i({"vision_config.num_heads", "vision_config.num_attention_heads",
                    "vision_encoder.num_attention_heads", "vision_encoder.num_heads"}, vc.num_heads);
            read_i({"vision_config.patch_size", "vision_encoder.patch_size"}, vc.patch_size);
            read_i({"vision_config.temporal_patch_size"}, vc.temporal_patch_size);
            read_i({"vision_config.in_channels", "vision_encoder.num_channels"}, vc.num_channels);
            read_i({"vision_config.spatial_merge_size", "vision_encoder.spatial_merge_size"}, vc.spatial_merge_size);
            read_i({"vision_config.image_size", "vision_encoder.image_size"}, vc.image_size);
            read_i({"vision_encoder.max_image_size", "vision_config.max_image_size"}, vc.max_image_size);
            read_i({"vision_config.out_hidden_size", "vision_encoder.out_hidden_size"}, vc.out_hidden_size);
            if (vc.out_hidden_size == 0u) vc.out_hidden_size = cfg.hidden_size;
            read_i({"vision_config.num_position_embeddings"}, vc.num_position_embeddings);
            read_f({"vision_config.rope_parameters.rope_theta", "vision_config.rope_theta",
                    "vision_encoder.rope_theta"}, vc.rope_theta);
            read_f({"vision_config.layer_norm_eps", "vision_config.rms_norm_eps"}, vc.eps);

            const bool has_pixtral_meta =
                (kv_i.count("vision_encoder.num_hidden_layers") > 0 ||
                 kv_s.count("vision_encoder.mm_projector_id") > 0 ||
                 cfg.arch == "nemochonk" || cfg.arch == "mistrallarge5" || cfg.arch == "mistral3");
            const bool has_qwen_vl_meta =
                (vc.temporal_patch_size > 1u || vc.num_position_embeddings > 0u ||
                 cfg.arch == "qwen4exp" || cfg.arch == "qwen35" || cfg.arch == "qwen35moe" ||
                 cfg.arch == "qwen3vl" || cfg.arch == "qwen2vl");
            if (has_pixtral_meta) {
                vc.family = ModelConfig::VisionFamily::Pixtral;
                vc.use_rmsnorm = true;
                vc.eps = (cfg.rms_norm_eps > 0.0f) ? cfg.rms_norm_eps : 1e-5f;
                vc.pixtral_rope_neox = true; // RAD v.blk.*.qkv is pre-permuted to rotate-half
                vc.image_mean[0] = 0.48145466f; vc.image_mean[1] = 0.4578275f; vc.image_mean[2] = 0.40821073f;
                vc.image_std[0]  = 0.26862954f; vc.image_std[1]  = 0.26130258f; vc.image_std[2]  = 0.27577711f;
            } else if (has_qwen_vl_meta) {
                vc.family = ModelConfig::VisionFamily::QwenVL;
                vc.use_rmsnorm = false;
                vc.eps = 1e-6f;
                if (vc.temporal_patch_size == 0u) vc.temporal_patch_size = 2u;
                if (vc.spatial_merge_size == 0u) vc.spatial_merge_size = 2u;
                vc.image_mean[0] = 0.5f; vc.image_mean[1] = 0.5f; vc.image_mean[2] = 0.5f;
                vc.image_std[0]  = 0.5f; vc.image_std[1]  = 0.5f; vc.image_std[2]  = 0.5f;
                const std::string vact = read_s({"vision_config.hidden_act"});
                vc.gelu_tanh = (vact != "gelu");
            } else if (cfg.arch == "gemma3" || cfg.arch == "gemma4") {
                vc.family = ModelConfig::VisionFamily::Siglip;
                vc.image_mean[0] = 0.5f; vc.image_mean[1] = 0.5f; vc.image_mean[2] = 0.5f;
                vc.image_std[0]  = 0.5f; vc.image_std[1]  = 0.5f; vc.image_std[2]  = 0.5f;
            } else {
                vc.family = ModelConfig::VisionFamily::Clip;
            }

            auto parse_f3 = [&](const char* key, float dst[3]) {
                const std::string s = read_s({key});
                if (s.empty()) return;
                std::istringstream iss(s);
                float a = 0, b = 0, c = 0;
                if (iss >> a >> b >> c) { dst[0] = a; dst[1] = b; dst[2] = c; }
            };
            parse_f3("preprocessor.image_mean", vc.image_mean);
            parse_f3("preprocessor.image_std", vc.image_std);

            auto read_i32 = [&](std::initializer_list<const char*> keys, int32_t& dst) {
                for (const char* k : keys) {
                    if (auto it = kv_i.find(k); it != kv_i.end()) {
                        dst = static_cast<int32_t>(it->second);
                        return;
                    }
                }
            };
            read_i32({"image_token_id", "vision_encoder.image_token_id", "image_token_index"}, vc.image_token_id);
            read_i32({"image_break_token_id", "vision_encoder.image_break_token_id"}, vc.image_break_token_id);
            read_i32({"image_end_token_id", "vision_encoder.image_end_token_id"}, vc.image_end_token_id);
            read_i32({"vision_start_token_id", "boi_token_index"}, vc.vision_start_token_id);
            read_i32({"vision_end_token_id", "eoi_token_index"}, vc.vision_end_token_id);

            const std::string ds = read_s({"vision_config.deepstack_visual_indexes"});
            if (!ds.empty()) {
                std::istringstream iss(ds);
                uint32_t idx = 0u;
                while (iss >> idx) vc.deepstack_layers.push_back(idx);
            }
        }
    }

    // ------------------------------------------------------------------
    // 2. Vocab section -> TokenizerSpec
    // ------------------------------------------------------------------
    if (hdr.vocab_bytes >= sizeof(RadVocabHeader)) {
        if (!range_ok(hdr.vocab_off, hdr.vocab_bytes)) {
            return Status::invalid_argument("Corrupt .rad vocab section bounds");
        }
        RadVocabHeader vh{};
        std::memcpy(&vh, mm.data() + hdr.vocab_off, sizeof(vh));
        TokenizerSpec& tok = archive->tokenizer;
        tok.model_type = (vh.kind == RAD_TOK_UNIGRAM) ? "unigram" : "bpe";
        tok.bos_id = vh.bos;
        tok.eos_id = vh.eos;
        tok.add_bos = (vh.add_bos != 0u);
        if (vh.chat_template != 0u) {
            auto ct = get_str(vh.chat_template);
            if (!ct) return ct.status();
            tok.chat_template = *ct;
        }

        if (vh.n_tokens > 0 && vh.tok_text_off != 0u) {
            if (!table_range_ok(vh.tok_text_off, vh.n_tokens, sizeof(uint64_t))) {
                return Status::invalid_argument("Corrupt .rad vocab tok_text array");
            }
            tok.vocab.reserve(vh.n_tokens);
            for (uint32_t i = 0; i < vh.n_tokens; ++i) {
                uint64_t soff = 0;
                std::memcpy(&soff, mm.data() + vh.tok_text_off + i * sizeof(uint64_t), sizeof(uint64_t));
                auto ts = get_str(soff);
                if (!ts) return ts.status();
                tok.vocab.push_back(std::move(*ts));
            }
        }
        if (vh.n_tokens > 0 && vh.tok_score_off != 0u) {
            if (!table_range_ok(vh.tok_score_off, vh.n_tokens, sizeof(float))) {
                return Status::invalid_argument("Corrupt .rad vocab tok_score array");
            }
            tok.scores.resize(vh.n_tokens);
            std::memcpy(tok.scores.data(), mm.data() + vh.tok_score_off, vh.n_tokens * sizeof(float));
        }
        if (vh.n_tokens > 0 && vh.tok_type_off != 0u &&
            table_range_ok(vh.tok_type_off, vh.n_tokens, sizeof(int32_t))) {
            for (uint32_t i = 0; i < vh.n_tokens; ++i) {
                int32_t tt = 0;
                std::memcpy(&tt, mm.data() + vh.tok_type_off + i * sizeof(int32_t), sizeof(int32_t));
                if (tt == 3) tok.special_token_ids.push_back(static_cast<int32_t>(i));
            }
        }
        if (vh.n_merges > 0 && vh.merge_off != 0u) {
            if (!table_range_ok(vh.merge_off, vh.n_merges, 2u * sizeof(uint32_t))) {
                return Status::invalid_argument("Corrupt .rad vocab merges array");
            }
            tok.merges.reserve(vh.n_merges);
            for (uint32_t i = 0; i < vh.n_merges; ++i) {
                uint32_t pair[2] = {0, 0};
                std::memcpy(pair, mm.data() + vh.merge_off + i * 2u * sizeof(uint32_t), sizeof(pair));
                if (pair[0] < tok.vocab.size() && pair[1] < tok.vocab.size()) {
                    tok.merges.push_back(tok.vocab[pair[0]] + " " + tok.vocab[pair[1]]);
                }
            }
        }
        if (vh.n_steps > 0 && vh.step_off != 0u) {
            if (!table_range_ok(vh.step_off, vh.n_steps, sizeof(RadVocabStep))) {
                return Status::invalid_argument("Corrupt .rad vocab steps array");
            }
            for (uint32_t i = 0; i < vh.n_steps; ++i) {
                RadVocabStep st{};
                std::memcpy(&st, mm.data() + vh.step_off + i * sizeof(RadVocabStep), sizeof(st));
                if (st.kind == kRadPreByteLevel) tok.byte_level_bpe = true;
            }
        }
        if (cfg.arch == "gemma4" && !tok.byte_level_bpe) {
            tok.spm_space_bpe = true;
        }
        cfg.bos_token_id = tok.bos_id;
        cfg.eos_token_id = tok.eos_id;
        if (vh.eot >= 0 && !cfg.is_eos_token(vh.eot)) {
            cfg.eos_token_ids.push_back(vh.eot);
        }
        if (cfg.vocab_size == 0) cfg.vocab_size = static_cast<uint32_t>(tok.vocab.size());
    }

    // ------------------------------------------------------------------
    // 3. Load encodings & weight directory
    // ------------------------------------------------------------------
    std::vector<RadEncoding> encs(static_cast<std::size_t>(hdr.enc_count));
    if (hdr.enc_count > 0) {
        std::memcpy(encs.data(), mm.data() + hdr.enc_off, encs.size() * sizeof(RadEncoding));
    }

    std::size_t n_plain = 0, n_mxfp4 = 0, n_affine = 0;

    for (uint64_t i = 0; i < hdr.dir_count; ++i) {
        RadFileEntry ent{};
        std::memcpy(&ent, mm.data() + hdr.dir_off + i * sizeof(RadFileEntry), sizeof(ent));
        auto name_or = get_str(ent.name);
        if (!name_or) return name_or.status();
        if (vision_only && !is_vision_tensor_name(*name_or)) {
            continue;
        }
        if (ent.enc >= encs.size()) {
            return Status::invalid_argument("RAD weight '" + *name_or + "' references invalid encoding index");
        }
        if (ent.rank == 0 || ent.rank > kRadMaxRank) {
            return Status::invalid_argument("RAD weight '" + *name_or + "' has invalid rank");
        }
        const RadEncoding& enc = encs[ent.enc];
        if (ent.n_planes != static_cast<uint32_t>(enc.n_planes) ||
            ent.plane_first > hdr.plane_count || ent.n_planes > hdr.plane_count - ent.plane_first) {
            return Status::invalid_argument("RAD weight '" + *name_or + "' has invalid plane range");
        }

        std::vector<int64_t> shape;
        shape.reserve(ent.rank);
        int64_t rows = 1;
        for (uint32_t d = 0; d < ent.rank; ++d) {
            if (ent.shape[d] <= 0) {
                return Status::invalid_argument("RAD weight '" + *name_or + "' has non-positive dimension");
            }
            shape.push_back(ent.shape[d]);
            if (d + 1 < ent.rank) {
                if (rows > std::numeric_limits<int64_t>::max() / ent.shape[d]) {
                    return Status::invalid_argument("RAD weight '" + *name_or + "' shape overflow");
                }
                rows *= ent.shape[d];
            }
        }
        const int64_t cols = ent.shape[ent.rank - 1];

        PlaneView views[kRadEncMaxPlanes];
        for (uint32_t k = 0; k < ent.n_planes; ++k) {
            RadFilePlane pl{};
            std::memcpy(&pl, mm.data() + hdr.plane_off + (ent.plane_first + k) * sizeof(RadFilePlane), sizeof(pl));
            if (!range_ok(pl.offset, pl.bytes)) {
                return Status::invalid_argument("RAD plane out of bounds for weight '" + *name_or + "'");
            }
            const RadEncPlane& ep = enc.plane[k];
            int64_t pr = 0, pc = 0;
            if (ep.kind == RAD_PLANE_TABLE) {
                pr = ep.extent[0];
                pc = ep.extent[1];
            } else {
                pr = (ep.block[0] > 0) ? ((rows + ep.block[0] - 1) / ep.block[0]) : 1;
                pc = (ep.block[1] > 0) ? ((cols + ep.block[1] - 1) / ep.block[1]) : 1;
            }
            if (pr <= 0 || pc <= 0) {
                return Status::invalid_argument("RAD plane has non-positive extent for weight '" + *name_or + "'");
            }
            const int64_t rb = rad_dtype_row_bytes(ep.dtype, pc);
            if (rb < 0 || (rb > 0 && static_cast<uint64_t>(pr) > pl.bytes / static_cast<uint64_t>(rb))) {
                return Status::invalid_argument("RAD plane too small for weight '" + *name_or + "'");
            }
            views[k].data = mm.data() + pl.offset;
            views[k].desc = &ep;
            views[k].rows = pr;
            views[k].cols = pc;
            views[k].row_bytes = rb;
        }

        const bool is_plain  = (std::strncmp(enc.scheme, "plain", kRadEncStr) == 0);
        const bool is_affine = (std::strncmp(enc.scheme, "affine", kRadEncStr) == 0);

        // Fast Path A: Plain native Smoothinfer dtype -> ZERO-COPY mmap (owned copy if unaligned)!
        DType native_dt = DType::F32;
        if (is_plain && ent.n_planes == 1 && try_rad_plain_to_native(enc.plane[0].dtype, native_dt)) {
            const std::size_t nb = static_cast<std::size_t>(views[0].rows * views[0].row_bytes);
            const std::size_t req_align = (native_dt == DType::F32 || native_dt == DType::I32) ? 4u
                                        : (native_dt == DType::F16 || native_dt == DType::BF16) ? 2u : 1u;
            WeightTensor wt;
            wt.name = *name_or;
            wt.dtype = native_dt;
            wt.shape = std::move(shape);
            if ((reinterpret_cast<std::uintptr_t>(views[0].data) & (req_align - 1u)) != 0u && nb > 0u) {
                archive->owned_buffers.push_back(
                    std::make_shared<std::vector<uint8_t>>(views[0].data, views[0].data + nb));
                wt.data = archive->owned_buffers.back()->data();
            } else {
                wt.data = views[0].data;
            }
            wt.nbytes = nb;
            archive->tensors.emplace(wt.name, std::move(wt));
            ++n_plain;
            continue;
        }

        // Fast Path B2: Affine MXFP8 (codes=F8E4M3 [1x1], scale=E8M0 [1x32], no transform) -> ZERO-LOSS native MXFP8!
        if (is_affine && enc.n_planes == 2 && enc.transform[0] == '\0' &&
            enc.plane[0].kind != RAD_PLANE_TABLE && enc.plane[1].kind != RAD_PLANE_TABLE && views[0].rows >= rows && views[0].cols >= cols && enc.plane[0].dtype == RAD_F8E4M3 && enc.plane[0].block[0] == 1 && enc.plane[0].block[1] == 1 &&
            std::strncmp(enc.plane[1].role, "scale", kRadEncStr) == 0 &&
            enc.plane[1].dtype == RAD_E8M0 && enc.plane[1].block[0] == 1 && enc.plane[1].block[1] == 32 &&
            cols > 0 && (cols % 32) == 0) {
            const std::size_t sc_cols = static_cast<std::size_t>(cols / 32);
            const std::size_t row_bytes = static_cast<std::size_t>(cols) + sc_cols;
            std::vector<uint8_t> mx8_buf(static_cast<std::size_t>(rows) * row_bytes);
            for (int64_t r = 0; r < rows; ++r) {
                uint8_t* drow = mx8_buf.data() + static_cast<std::size_t>(r) * row_bytes;
                std::memcpy(drow, views[0].data + r * views[0].row_bytes, static_cast<std::size_t>(cols));
                std::memcpy(drow + cols, views[1].data + r * views[1].row_bytes, sc_cols);
            }
            archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(mx8_buf)));
            WeightTensor wt;
            wt.name = *name_or;
            wt.dtype = DType::MXFP8;
            wt.shape = std::move(shape);
            wt.data = archive->owned_buffers.back()->data();
            wt.nbytes = archive->owned_buffers.back()->size();
            archive->tensors.emplace(wt.name, std::move(wt));
            ++n_mxfp4;
            continue;
        }

        // Fast Path B: Affine MXFP4 (codes=FP4E2M1 [1x1], scale=E8M0 [1x32], no transform) -> ZERO-LOSS native MXFP4!
        if (is_affine && enc.n_planes == 2 && enc.transform[0] == '\0' &&
            enc.plane[0].kind != RAD_PLANE_TABLE && enc.plane[1].kind != RAD_PLANE_TABLE && views[0].rows >= rows && views[0].cols >= cols && enc.plane[0].dtype == RAD_FP4E2M1 && enc.plane[0].block[0] == 1 && enc.plane[0].block[1] == 1 &&
            std::strncmp(enc.plane[1].role, "scale", kRadEncStr) == 0 &&
            enc.plane[1].dtype == RAD_E8M0 && enc.plane[1].block[0] == 1 && enc.plane[1].block[1] == 32 &&
            cols > 0 && (cols % 32) == 0) {
            const std::size_t row_bytes = dtype_nbytes(DType::MXFP4, static_cast<std::size_t>(cols));
            std::vector<uint8_t> mx_buf(static_cast<std::size_t>(rows) * row_bytes);
            for (int64_t r = 0; r < rows; ++r) {
                repack_mxfp4_interleaved_to_ggml(views[0].data + r * views[0].row_bytes,
                                                 views[1].data + r * views[1].row_bytes,
                                                 mx_buf.data() + static_cast<std::size_t>(r) * row_bytes,
                                                 static_cast<uint32_t>(cols));
            }
            archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(mx_buf)));
            WeightTensor wt;
            wt.name = *name_or;
            wt.dtype = DType::MXFP4;
            wt.shape = std::move(shape);
            wt.data = archive->owned_buffers.back()->data();
            wt.nbytes = archive->owned_buffers.back()->size();
            archive->tensors.emplace(wt.name, std::move(wt));
            ++n_mxfp4;
            continue;
        }

        // Fast Path B3: Affine symmetric INT8 (codes=I8 [1x1], scale=BF16/F16/F32 [br, bc] with bc%32==0, no transform)
        // -> LOSSLESS parallel repack directly to native Q8_0 (1.06 B/elem, zero requant error, 2x smaller than F16)!
        if (is_affine && enc.n_planes == 2 && enc.transform[0] == '\0' && shape.size() >= 2 &&
            enc.plane[0].kind != RAD_PLANE_TABLE && enc.plane[1].kind != RAD_PLANE_TABLE && views[0].rows >= rows && views[0].cols >= cols && enc.plane[0].dtype == RAD_I8 && enc.plane[0].block[0] == 1 && enc.plane[0].block[1] == 1 &&
            std::strncmp(enc.plane[1].role, "scale", kRadEncStr) == 0 &&
            (enc.plane[1].dtype == RAD_BF16 || enc.plane[1].dtype == RAD_F16 || enc.plane[1].dtype == RAD_F32) &&
            (enc.plane[1].block[1] == 0 || (enc.plane[1].block[1] >= 32 && (enc.plane[1].block[1] % 32) == 0)) &&
            cols > 0 && (cols % 32) == 0) {
            const std::size_t nb = static_cast<std::size_t>(cols) >> 5u;
            const std::size_t row_q8_bytes = nb * sizeof(BlockQ8_0);
            std::vector<uint8_t> q8_buf(static_cast<std::size_t>(rows) * row_q8_bytes);
            const PlaneView& codes = views[0];
            const PlaneView& sc = views[1];
            const int64_t sbr = sc.desc->block[0];
            const int64_t sbc = sc.desc->block[1];
            auto pack_rows = [&](std::size_t rb_i, std::size_t re_i) {
                for (std::size_t r = rb_i; r < re_i; ++r) {
                    const int64_t sr = (sbr > 0) ? (static_cast<int64_t>(r) / sbr) : 0;
                    const uint8_t* src_row = codes.data + static_cast<int64_t>(r) * codes.row_bytes;
                    auto* dst_b = reinterpret_cast<BlockQ8_0*>(q8_buf.data() + r * row_q8_bytes);
                    for (std::size_t b = 0; b < nb; ++b) {
                        const int64_t sc_col = (sbc > 0) ? (static_cast<int64_t>(b * 32u) / sbc) : 0;
                        dst_b[b].d = f32_to_f16(sc.at(sr, sc_col));
                        std::memcpy(dst_b[b].qs, src_row + b * 32u, 32u);
                    }
                }
            };
            if (static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) >= 65536u) {
                static ThreadPool rad_pool;
                rad_pool.parallel_for(static_cast<std::size_t>(rows), pack_rows);
            } else {
                pack_rows(0u, static_cast<std::size_t>(rows));
            }
            archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(q8_buf)));
            WeightTensor wt;
            wt.name = *name_or;
            wt.dtype = DType::Q8_0;
            wt.shape = std::move(shape);
            wt.data = archive->owned_buffers.back()->data();
            wt.nbytes = archive->owned_buffers.back()->size();
            archive->tensors.emplace(wt.name, std::move(wt));
            ++n_affine;
            continue;
        }

        // Fast Path B4: Affine block-scaled FP8 E4M3 (codes=F8E4M3 [1x1], scale=BF16/F16/F32 [br, bc] with bc%32==0)
        // -> Parallel repack directly to native Q8_0 (1.06 B/elem, 7-bit mantissa > FP8 3-bit, 2x smaller than F16)!
        if (is_affine && enc.n_planes == 2 && enc.transform[0] == '\0' && shape.size() >= 2 &&
            enc.plane[0].kind != RAD_PLANE_TABLE && enc.plane[1].kind != RAD_PLANE_TABLE && views[0].rows >= rows && views[0].cols >= cols && enc.plane[0].dtype == RAD_F8E4M3 && enc.plane[0].block[0] == 1 && enc.plane[0].block[1] == 1 &&
            std::strncmp(enc.plane[1].role, "scale", kRadEncStr) == 0 &&
            (enc.plane[1].dtype == RAD_BF16 || enc.plane[1].dtype == RAD_F16 || enc.plane[1].dtype == RAD_F32) &&
            (enc.plane[1].block[1] == 0 || (enc.plane[1].block[1] >= 32 && (enc.plane[1].block[1] % 32) == 0)) &&
            cols > 0 && (cols % 32) == 0) {
            static const std::array<float, 256> fp8_lut = []() {
                std::array<float, 256> lut{};
                for (int v = 0; v < 256; ++v) lut[static_cast<std::size_t>(v)] = fp8_e4m3_to_f32(static_cast<uint8_t>(v));
                return lut;
            }();
            const std::size_t nb = static_cast<std::size_t>(cols) >> 5u;
            const std::size_t row_q8_bytes = nb * sizeof(BlockQ8_0);
            std::vector<uint8_t> q8_buf(static_cast<std::size_t>(rows) * row_q8_bytes);
            const PlaneView& codes = views[0];
            const PlaneView& sc = views[1];
            const int64_t sbr = sc.desc->block[0];
            const int64_t sbc = sc.desc->block[1];
            auto pack_rows = [&](std::size_t rb_i, std::size_t re_i) {
                for (std::size_t r = rb_i; r < re_i; ++r) {
                    const int64_t sr = (sbr > 0) ? (static_cast<int64_t>(r) / sbr) : 0;
                    const uint8_t* src_row = codes.data + static_cast<int64_t>(r) * codes.row_bytes;
                    auto* dst_b = reinterpret_cast<BlockQ8_0*>(q8_buf.data() + r * row_q8_bytes);
                    for (std::size_t b = 0; b < nb; ++b) {
                        const int64_t sc_col = (sbc > 0) ? (static_cast<int64_t>(b * 32u) / sbc) : 0;
                        const float k = sc.at(sr, sc_col);
                        const uint8_t* sb = src_row + b * 32u;
                        float fv[32];
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            const float v = fp8_lut[sb[j]] * k;
                            fv[j] = v;
                            const float av = std::fabs(v);
                            if (av > amax) amax = av;
                        }
                        const float d = amax / 127.0f;
                        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        dst_b[b].d = f32_to_f16(d);
                        for (int j = 0; j < 32; ++j) {
                            const int q = std::clamp<int>(static_cast<int>(std::lround(fv[j] * id)), -127, 127);
                            dst_b[b].qs[j] = static_cast<int8_t>(q);
                        }
                    }
                }
            };
            if (static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) >= 65536u) {
                static ThreadPool rad_pool;
                rad_pool.parallel_for(static_cast<std::size_t>(rows), pack_rows);
            } else {
                pack_rows(0u, static_cast<std::size_t>(rows));
            }
            archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(q8_buf)));
            WeightTensor wt;
            wt.name = *name_or;
            wt.dtype = DType::Q8_0;
            wt.shape = std::move(shape);
            wt.data = archive->owned_buffers.back()->data();
            wt.nbytes = archive->owned_buffers.back()->size();
            archive->tensors.emplace(wt.name, std::move(wt));
            ++n_affine;
            continue;
        }

        // General Path: Plain non-native or Affine encoding -> decode via exact RAD affine decoder!
        if (!is_plain && !is_affine) {
            return Status::unimplemented("Unsupported custom .rad scheme '" +
                                         std::string(enc.scheme, bounded_strlen(enc.scheme, kRadEncStr)) +
                                         "' on weight '" + *name_or + "'");
        }
        std::vector<float> f32;
        Status st = decode_rad_affine(enc, views, rows, cols, f32);
        if (!st) return st;

        // Keep 1D vectors (norms, biases) in F32 for full accuracy; store >=2D matrices in F16.
        if (shape.size() <= 1) {
            std::vector<uint8_t> buf(f32.size() * sizeof(float));
            std::memcpy(buf.data(), f32.data(), buf.size());
            archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
            WeightTensor wt;
            wt.name = *name_or;
            wt.dtype = DType::F32;
            wt.shape = std::move(shape);
            wt.data = archive->owned_buffers.back()->data();
            wt.nbytes = archive->owned_buffers.back()->size();
            archive->tensors.emplace(wt.name, std::move(wt));
        } else {
            std::vector<uint8_t> buf(f32.size() * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(buf.data());
            for (std::size_t j = 0; j < f32.size(); ++j) dst16[j] = f32_to_f16(f32[j]);
            archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
            WeightTensor wt;
            wt.name = *name_or;
            wt.dtype = DType::F16;
            wt.shape = std::move(shape);
            wt.data = archive->owned_buffers.back()->data();
            wt.nbytes = archive->owned_buffers.back()->size();
            archive->tensors.emplace(wt.name, std::move(wt));
        }
        ++n_affine;
    }

    // Match GGUF interleaved RoPE convention when a .rad file stores GGUF-converted blk.* weights.
    if (archive->find_tensor("blk.0.attn_q.weight") != nullptr &&
        (cfg.arch == "llama" || cfg.arch == "mistral" || cfg.arch == "deepseek2" ||
         cfg.arch == "baichuan" || cfg.arch == "internlm2")) {
        cfg.rope_neox = false;
    }

    // Detect QK-norm, QKV-bias, tied embeddings across HF and GGUF naming conventions.
    cfg.has_qk_norm =
        (archive->find_tensor("model.layers.0.self_attn.q_norm.weight") != nullptr) ||
        (archive->find_tensor("blk.0.attn_q_norm.weight") != nullptr);
    cfg.has_qkv_bias =
        (archive->find_tensor("model.layers.0.self_attn.q_proj.bias") != nullptr) ||
        (archive->find_tensor("blk.0.attn_q.bias") != nullptr);
    if (archive->find_tensor("lm_head.weight") == nullptr &&
        archive->find_tensor("output.weight") == nullptr &&
        archive->find_tensor("language_model.lm_head.weight") == nullptr) {
        cfg.tie_word_embeddings = true;
    }
    if (cfg.vocab_size == 0) {
        if (const auto* emb = archive->find_tensor("model.embed_tokens.weight"); emb && !emb->shape.empty()) {
            cfg.vocab_size = static_cast<uint32_t>(emb->shape[0]);
        } else if (const auto* emb = archive->find_tensor("token_embd.weight"); emb && !emb->shape.empty()) {
            cfg.vocab_size = static_cast<uint32_t>(emb->shape[0]);
        }
    }

    if (archive->tokenizer.vocab.empty()) {
        load_sibling_tokenizer(std::filesystem::path(path).parent_path().string(),
                               archive->tokenizer, cfg);
    }

    {
        uint64_t layer_b = 0;
        for (const auto& [tn, wt] : archive->tensors) {
            if (tn.rfind("blk.", 0) == 0 || tn.rfind("model.layers.", 0) == 0 ||
                tn.rfind("model.language_model.layers.", 0) == 0) {
                layer_b += wt.nbytes;
            }
        }
        cfg.total_layer_bytes = layer_b;
        if (const auto* lm = archive->find_tensor("output.weight")) cfg.lm_head_bytes = lm->nbytes;
        else if (const auto* lm2 = archive->find_tensor("lm_head.weight")) cfg.lm_head_bytes = lm2->nbytes;
        else if (const auto* em = archive->find_tensor("token_embd.weight")) cfg.lm_head_bytes = em->nbytes;
        else if (const auto* em2 = archive->find_tensor("model.embed_tokens.weight")) cfg.lm_head_bytes = em2->nbytes;
    }

    SI_LOG_INFO("Loaded RAD '%s': arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (plain=%zu mxfp4=%zu affine=%zu, %.1f MiB)",
                path.c_str(), cfg.arch.c_str(), cfg.num_layers, cfg.hidden_size, cfg.vocab_size,
                archive->tensors.size(), n_plain, n_mxfp4, n_affine,
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

} // namespace

StatusOr<std::unique_ptr<ModelArchive>> load_rad(const std::string& path) {
    return load_rad_impl(path, /*vision_only=*/false);
}

StatusOr<std::unique_ptr<ModelArchive>> load_rad_vision_only(const std::string& path) {
    return load_rad_impl(path, /*vision_only=*/true);
}

} // namespace si
