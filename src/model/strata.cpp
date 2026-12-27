#include "model/strata.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(SI_HAVE_ZSTD)
#include <zstd.h>
#endif

#include "core/json.h"
#include "core/log.h"
#include "model/gguf.h"
#include "model/basalt.h"
#include "model/safetensors.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

namespace fs = std::filesystem;

constexpr uint8_t kStrataMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
constexpr std::size_t kStrataPage4K = 4096;
constexpr std::size_t kStrataPage16K = 16384;
constexpr std::size_t kStrataTableOff4K = 0x10;
constexpr std::size_t kStrataTableOff16K = 0x20;
constexpr uint16_t kStrataNumSections = 6;

enum class StrataLayout : uint8_t {
    Page4K = 0,
    Page16K = 1,
};

#pragma pack(push, 1)
struct StrataSectionEntry {
    uint64_t file_offset;
    uint64_t byte_length;
    uint8_t sha256[32];
    uint32_t section_id;
    uint32_t flags;
    uint64_t reserved;
};
static_assert(sizeof(StrataSectionEntry) == 64);

struct StrataExpertEntry {
    uint16_t expert_id;
    uint8_t gu_code_id;
    uint8_t dn_code_id;
    uint16_t cluster_id;
    uint16_t flags;
    uint64_t body_offset;
    uint32_t body_bytes;
    uint32_t dn_offset;
    uint32_t aux_offsets[2];
};
static_assert(sizeof(StrataExpertEntry) == 32);

struct GgufExpertHeader {
    uint32_t magic;       // 0x47475546u ("GGUF")
    uint32_t gu_type;
    uint32_t dn_type;
    uint32_t flags;       // bit 0: 1 = interleaved (even=gate, odd=up), 0 = split
    float gate_scale;
    float up_scale;
    float dn_scale;
    uint32_t reserved;
};
static_assert(sizeof(GgufExpertHeader) == 32);
#pragma pack(pop)

constexpr std::size_t kStrataHeaderNeed =
    kStrataTableOff16K + kStrataNumSections * sizeof(StrataSectionEntry) + 32;

struct StrataHeader {
    uint32_t flags = 0;
    uint16_t profile = 0;
    uint16_t num_sections = 0;
    StrataLayout layout = StrataLayout::Page4K;
    uint32_t page_size = static_cast<uint32_t>(kStrataPage4K);
    uint32_t section_table_offset = static_cast<uint32_t>(kStrataTableOff4K);
    uint16_t tile_layout_id = 0;
    StrataSectionEntry sections[kStrataNumSections]{};
    uint8_t engram_shard_sha256[32]{};
};

// Exact S1.25 4D lattice codebook from Strata engine/src/quant/sk_codecs.cpp
constexpr int8_t kS125Codebook[32][4] = {
    {-1, -1, -1, -1}, {-1, -1, -1,  1}, {-1, -1,  1, -1}, {-1, -1,  1,  1},
    {-1,  1, -1, -1}, {-1,  1, -1,  1}, {-1,  1,  1, -1}, {-1,  1,  1,  1},
    { 1, -1, -1, -1}, { 1, -1, -1,  1}, { 1, -1,  1, -1}, { 1, -1,  1,  1},
    { 1,  1, -1, -1}, { 1,  1, -1,  1}, { 1,  1,  1, -1}, { 1,  1,  1,  1},
    { 2,  0,  0,  0}, {-2,  0,  0,  0}, { 0,  2,  0,  0}, { 0, -2,  0,  0},
    { 0,  0,  2,  0}, { 0,  0, -2,  0}, { 0,  0,  0,  2}, { 0,  0,  0, -2},
    { 0,  0,  0,  0}, { 2,  2,  0,  0}, {-2, -2,  0,  0}, { 0,  0,  2,  2},
    { 0,  0, -2, -2}, { 2, -2,  0,  0}, { 0,  0,  2, -2}, { 2,  0,  2,  0},
};

struct Trit5Table {
    int8_t v[256][5]{};
    constexpr Trit5Table() {
        for (int b = 0; b < 243; ++b) {
            int x = b;
            for (int j = 0; j < 5; ++j) {
                v[b][j] = static_cast<int8_t>((x % 3) - 1);
                x /= 3;
            }
        }
    }
};
constexpr Trit5Table kTrit5{};

enum class SkCode : uint8_t {
    S1_25 = 0,
    S1_5 = 1,
    S2_K = 2,
    S3_K = 3,
    S4_K = 4,
    S5_K = 5,
    S6_K = 6,
    S8_K = 8,
    SF4 = 15,
    MX8 = 16,
    GGUF_RAW = 20,
    Unknown = 255,
};

std::size_t sk_superblock_bytes(SkCode code) noexcept {
    switch (code) {
        case SkCode::S1_25: return 48;
        case SkCode::S1_5:  return 58;
        case SkCode::S2_K:  return 70;
        case SkCode::S3_K:  return 102;
        case SkCode::S4_K:  return 134;
        case SkCode::S5_K:  return 166;
        case SkCode::S6_K:  return 198;
        case SkCode::S8_K:  return 262;
        default:            return 0;
    }
}

SkCode sk_code_from_string(const std::string& s) noexcept {
    if (s == "S1_25") return SkCode::S1_25;
    if (s == "S1_5")  return SkCode::S1_5;
    if (s == "S2_K")  return SkCode::S2_K;
    if (s == "S3_K")  return SkCode::S3_K;
    if (s == "S4_K")  return SkCode::S4_K;
    if (s == "S5_K")  return SkCode::S5_K;
    if (s == "S6_K")  return SkCode::S6_K;
    if (s == "S8_K")  return SkCode::S8_K;
    if (s == "SF4")   return SkCode::SF4;
    if (s == "MX8")   return SkCode::MX8;
    return SkCode::Unknown;
}

void dequant_sk_row(const uint8_t* raw, SkCode code, float* out, std::size_t n) noexcept {
    const std::size_t n_sb = n / 256u;
    const std::size_t sb_b = sk_superblock_bytes(code);
    if (sb_b == 0) return;

    for (std::size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float D = f16_to_f32(d_bits);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        float* dst = out + s * 256u;

        if (code == SkCode::S8_K) {
            const auto* q = reinterpret_cast<const int8_t*>(pl);
            for (int g = 0; g < 4; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                for (int i = 0; i < 64; ++i) {
                    dst[g * 64 + i] = static_cast<float>(q[g * 64 + i]) * eff;
                }
            }
        } else if (code == SkCode::S1_5) {
            int8_t q[256];
            for (int i = 0; i < 51; ++i) {
                const int8_t* t = kTrit5.v[pl[i]];
                q[5 * i + 0] = t[0];
                q[5 * i + 1] = t[1];
                q[5 * i + 2] = t[2];
                q[5 * i + 3] = t[3];
                q[5 * i + 4] = t[4];
            }
            q[255] = kTrit5.v[pl[51]][0];
            for (int g = 0; g < 4; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                for (int i = 0; i < 64; ++i) {
                    dst[g * 64 + i] = static_cast<float>(q[g * 64 + i]) * eff;
                }
            }
        } else if (code == SkCode::S1_25) {
            int8_t q[256];
            for (int g = 0; g < 8; ++g) {
                const uint8_t* p = pl + g * 5;
                const uint64_t bits40 =
                    static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8) |
                    (static_cast<uint64_t>(p[2]) << 16) | (static_cast<uint64_t>(p[3]) << 24) |
                    (static_cast<uint64_t>(p[4]) << 32);
                for (int j = 0; j < 8; ++j) {
                    const uint32_t idx = static_cast<uint32_t>((bits40 >> (5 * j)) & 0x1Fu);
                    const int base = (g * 8 + j) * 4;
                    q[base + 0] = kS125Codebook[idx][0];
                    q[base + 1] = kS125Codebook[idx][1];
                    q[base + 2] = kS125Codebook[idx][2];
                    q[base + 3] = kS125Codebook[idx][3];
                }
            }
            const float fine[4] = {
                0.5f + static_cast<float>(pl[40] & 0x0Fu) / 15.0f,
                0.5f + static_cast<float>((pl[40] >> 4) & 0x0Fu) / 15.0f,
                0.5f + static_cast<float>(pl[41] & 0x0Fu) / 15.0f,
                0.5f + static_cast<float>((pl[41] >> 4) & 0x0Fu) / 15.0f,
            };
            for (int g = 0; g < 4; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                for (int i = 0; i < 64; ++i) {
                    dst[g * 64 + i] = static_cast<float>(q[g * 64 + i]) * eff;
                }
            }
        } else {
            uint8_t q[256]{};
            float half = 0.0f;
            if (code == SkCode::S2_K) {
                half = 1.5f;
                for (int i = 0; i < 64; ++i) {
                    const uint8_t b = pl[i];
                    q[4 * i + 0] = b & 0x03u;
                    q[4 * i + 1] = (b >> 2) & 0x03u;
                    q[4 * i + 2] = (b >> 4) & 0x03u;
                    q[4 * i + 3] = (b >> 6) & 0x03u;
                }
            } else if (code == SkCode::S3_K) {
                half = 3.5f;
                for (int i = 0; i < 64; ++i) {
                    const uint8_t b = pl[i];
                    q[4 * i + 0] = b & 0x03u;
                    q[4 * i + 1] = (b >> 2) & 0x03u;
                    q[4 * i + 2] = (b >> 4) & 0x03u;
                    q[4 * i + 3] = (b >> 6) & 0x03u;
                }
                for (int i = 0; i < 32; ++i) {
                    const uint8_t h = pl[64 + i];
                    for (int bit = 0; bit < 8; ++bit) {
                        q[8 * i + bit] |= static_cast<uint8_t>(((h >> bit) & 1u) << 2);
                    }
                }
            } else if (code == SkCode::S4_K) {
                half = 7.5f;
                for (int i = 0; i < 128; ++i) {
                    const uint8_t b = pl[i];
                    q[2 * i + 0] = b & 0x0Fu;
                    q[2 * i + 1] = (b >> 4) & 0x0Fu;
                }
            } else if (code == SkCode::S5_K) {
                half = 15.5f;
                for (int i = 0; i < 128; ++i) {
                    const uint8_t b = pl[i];
                    q[2 * i + 0] = b & 0x0Fu;
                    q[2 * i + 1] = (b >> 4) & 0x0Fu;
                }
                for (int i = 0; i < 32; ++i) {
                    const uint8_t h = pl[128 + i];
                    for (int bit = 0; bit < 8; ++bit) {
                        q[8 * i + bit] |= static_cast<uint8_t>(((h >> bit) & 1u) << 4);
                    }
                }
            } else if (code == SkCode::S6_K) {
                half = 31.5f;
                for (int i = 0; i < 128; ++i) {
                    const uint8_t b = pl[i];
                    q[2 * i + 0] = b & 0x0Fu;
                    q[2 * i + 1] = (b >> 4) & 0x0Fu;
                }
                for (int i = 0; i < 64; ++i) {
                    const uint8_t h = pl[128 + i];
                    q[4 * i + 0] |= static_cast<uint8_t>((h & 0x03u) << 4);
                    q[4 * i + 1] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
                    q[4 * i + 2] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
                    q[4 * i + 3] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
                }
            }
            for (int g = 0; g < 4; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                for (int i = 0; i < 64; ++i) {
                    dst[g * 64 + i] = (static_cast<float>(q[g * 64 + i]) - half) * eff;
                }
            }
        }
    }
}

void fwht64_inplace(float* row, std::size_t n) noexcept {
    constexpr float kInv8 = 0.125f;
    const std::size_t nb = n / 64u;
    for (std::size_t b = 0; b < nb; ++b) {
        float* v = row + b * 64u;
        for (int len = 1; len < 64; len <<= 1) {
            for (int i = 0; i < 64; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float a = v[i + j];
                    const float c = v[i + j + len];
                    v[i + j] = a + c;
                    v[i + j + len] = a - c;
                }
            }
        }
        for (int i = 0; i < 64; ++i) v[i] *= kInv8;
    }
}

struct LayoutProbe {
    StrataSectionEntry sec[kStrataNumSections]{};
    bool aligned = true;
    bool ids = true;
    bool ranges = true;
    bool any_section = false;
    std::string why;
    bool strict() const noexcept { return aligned && ids && ranges && any_section; }
};

LayoutProbe probe_strata_table(const uint8_t* frame, std::size_t table_off,
                               uint64_t page, uint64_t file_size) {
    LayoutProbe p;
    for (int i = 0; i < kStrataNumSections; ++i) {
        std::memcpy(&p.sec[i], frame + table_off + i * sizeof(StrataSectionEntry),
                    sizeof(StrataSectionEntry));
    }
    auto fail = [&](bool& flag, const std::string& msg) {
        flag = false;
        if (p.why.empty()) p.why = msg;
    };
    for (int i = 0; i < kStrataNumSections; ++i) {
        const auto& s = p.sec[i];
        if (s.section_id != static_cast<uint32_t>(i)) {
            fail(p.ids, "entry " + std::to_string(i) + " has section_id " + std::to_string(s.section_id));
        }
        if (s.byte_length == 0) continue;
        p.any_section = true;
        if ((s.file_offset % page) != 0) {
            fail(p.aligned, "Section " + std::to_string(i) + " not aligned to " + std::to_string(page));
        }
        if (s.file_offset < kStrataPage4K || s.file_offset + s.byte_length < s.file_offset) {
            fail(p.ranges, "Section " + std::to_string(i) + " has impossible offset");
        } else if (file_size != 0 && s.file_offset + s.byte_length > file_size) {
            fail(p.ranges, "Section " + std::to_string(i) + " extends past EOF");
        }
    }
    if (p.ranges) {
        const StrataSectionEntry* v[kStrataNumSections];
        std::size_t n = 0;
        for (int i = 0; i < kStrataNumSections; ++i) {
            if (p.sec[i].byte_length != 0) v[n++] = &p.sec[i];
        }
        for (std::size_t i = 1; i < n; ++i) {
            const StrataSectionEntry* key = v[i];
            std::size_t j = i;
            while (j > 0 && key->file_offset < v[j - 1]->file_offset) {
                v[j] = v[j - 1];
                --j;
            }
            v[j] = key;
        }
        for (std::size_t k = 1; k < n; ++k) {
            if (v[k]->file_offset < v[k - 1]->file_offset + v[k - 1]->byte_length) {
                fail(p.ranges, "Overlapping .strata sections");
                break;
            }
        }
    }
    return p;
}

Status parse_strata_header(const uint8_t* frame, std::size_t frame_len,
                           uint64_t file_size, StrataHeader& out) {
    if (frame_len < kStrataHeaderNeed) {
        return Status::invalid_argument("Short .strata header frame");
    }
    if (std::memcmp(frame, kStrataMagic, sizeof(kStrataMagic)) != 0) {
        return Status::invalid_argument("Invalid .strata magic (expected STRATA\\x00\\x01)");
    }
    StrataHeader h{};
    std::memcpy(&h.flags, frame + 8, 4);
    std::memcpy(&h.profile, frame + 12, 2);
    std::memcpy(&h.num_sections, frame + 14, 2);
    if (h.num_sections != kStrataNumSections) {
        return Status::invalid_argument("Unexpected .strata num_sections: " + std::to_string(h.num_sections));
    }
    const LayoutProbe a = probe_strata_table(frame, kStrataTableOff4K, kStrataPage4K, file_size);
    const LayoutProbe b = probe_strata_table(frame, kStrataTableOff16K, kStrataPage16K, file_size);
    const LayoutProbe* pick = nullptr;
    if (a.strict() && b.strict()) {
        return Status::invalid_argument("Ambiguous .strata header (matches both 4 KiB and 16 KiB layouts)");
    }
    if (b.strict()) {
        pick = &b;
        h.layout = StrataLayout::Page16K;
    } else if (a.aligned && a.ids && a.any_section) {
        pick = &a;
        h.layout = StrataLayout::Page4K;
    }
    if (!pick) {
        return Status::invalid_argument("Invalid .strata header: neither 4 KiB (" + a.why +
                                        ") nor 16 KiB (" + b.why + ")");
    }
    h.page_size = static_cast<uint32_t>(h.layout == StrataLayout::Page16K ? kStrataPage16K : kStrataPage4K);
    h.section_table_offset = static_cast<uint32_t>(h.layout == StrataLayout::Page16K ? kStrataTableOff16K : kStrataTableOff4K);
    if (h.layout == StrataLayout::Page16K) {
        std::memcpy(&h.tile_layout_id, frame + 0x10, sizeof(uint16_t));
    }
    for (int i = 0; i < kStrataNumSections; ++i) h.sections[i] = pick->sec[i];
    std::memcpy(h.engram_shard_sha256,
                frame + h.section_table_offset + kStrataNumSections * sizeof(StrataSectionEntry), 32);
    out = h;
    return Status::ok();
}

StatusOr<std::string> decompress_strata_manifest(const uint8_t* data, std::size_t size) {
    if (size == 0) return std::string{};
    // Detect ZSTD frame magic 0xFD2FB528 little-endian (28 B5 2F FD).
    const bool is_zstd = (size >= 4 && data[0] == 0x28u && data[1] == 0xB5u &&
                          data[2] == 0x2Fu && data[3] == 0xFDu);
    if (!is_zstd) {
        // Trim trailing NUL padding if stored uncompressed.
        std::size_t end = size;
        while (end > 0 && data[end - 1] == 0) --end;
        return std::string(reinterpret_cast<const char*>(data), end);
    }

#if defined(SI_HAVE_ZSTD)
    // Decode only the first frame (skipping trailing skippable alignment frames in 16 KiB packs).
    std::size_t first_frame = ZSTD_findFrameCompressedSize(data, size);
    if (ZSTD_isError(first_frame) || first_frame == 0 || first_frame > size) first_frame = size;

    const unsigned long long rsize = ZSTD_getFrameContentSize(data, first_frame);
    if (rsize == ZSTD_CONTENTSIZE_ERROR) {
        return Status::invalid_argument(".strata Section 0 manifest is not valid ZSTD");
    }
    constexpr uint64_t kMaxManifestBytes = 256ULL << 20;
    if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
        if (rsize > kMaxManifestBytes) {
            return Status::invalid_argument(".strata ZSTD manifest exceeds 256 MiB safety limit");
        }
        std::string out(static_cast<std::size_t>(rsize), '\0');
        const std::size_t dsize = ZSTD_decompress(out.data(), out.size(), data, first_frame);
        if (ZSTD_isError(dsize)) {
            return Status::invalid_argument(std::string(".strata ZSTD decompress failed: ") +
                                            ZSTD_getErrorName(dsize));
        }
        out.resize(dsize);
        return out;
    }

    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    if (!dctx) return Status::internal("Failed to create ZSTD_DCtx");
    ZSTD_inBuffer in_b{data, first_frame, 0};
    std::string out;
    std::vector<char> chunk(1u << 20);
    while (in_b.pos < in_b.size) {
        ZSTD_outBuffer out_b{chunk.data(), chunk.size(), 0};
        const std::size_t ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
        if (ZSTD_isError(ret)) {
            ZSTD_freeDCtx(dctx);
            return Status::invalid_argument(std::string(".strata ZSTD stream decompress failed: ") +
                                            ZSTD_getErrorName(ret));
        }
        if (out_b.pos > kMaxManifestBytes || out.size() > kMaxManifestBytes - out_b.pos) {
            ZSTD_freeDCtx(dctx);
            return Status::invalid_argument(".strata ZSTD stream manifest exceeds 256 MiB safety limit");
        }
        out.append(chunk.data(), out_b.pos);
    }
    ZSTD_freeDCtx(dctx);
    return out;
#else
    return Status::unimplemented("Smoothinfer was built without libzstd; cannot decompress .strata ZSTD manifest");
#endif
}

std::string normalize_strata_tensor_name(const std::string& name) {
    // Qwen4 / VLM .strata files prefix text weights with "model.language_model."; map to "model."
    constexpr std::string_view kPrefix = "model.language_model.";
    if (name.starts_with(kPrefix)) {
        return "model." + name.substr(kPrefix.size());
    }
    return name;
}

Status load_strata_section_table(const JsonValue* arr,
                                 const uint8_t* sec_base,
                                 std::size_t sec_bytes,
                                 bool global_hadamard64,
                                 ModelArchive& archive,
                                 std::size_t& n_zero_copy,
                                 std::size_t& n_decoded) {
    if (!arr || !arr->is_array()) return Status::ok();
    for (const auto& t : arr->as_array()) {
        if (!t.is_object()) continue;
        const auto* nv = t.find("name");
        const auto* fv = t.find("format");
        const auto* sv = t.find("shape");
        const auto* ov = t.find("offset");
        const auto* bv = t.find("bytes");
        if (!nv || !nv->is_string() || !ov || !bv || !fv || !fv->is_string() || !sv || !sv->is_array()) {
            continue;
        }
        const std::string raw_name = nv->as_string();
        const std::string name = normalize_strata_tensor_name(raw_name);
        const std::string fmt = fv->as_string();
        const uint64_t off = static_cast<uint64_t>(ov->as_int());
        const uint64_t bytes = static_cast<uint64_t>(bv->as_int());
        if (off > sec_bytes || bytes > sec_bytes - off) {
            return Status::invalid_argument(".strata tensor '" + raw_name + "' extends past section bounds");
        }

        std::vector<int64_t> shape;
        std::size_t numel = 1;
        for (const auto& d : sv->as_array()) {
            shape.push_back(d.as_int());
            numel *= static_cast<std::size_t>(d.as_int());
        }
        if (shape.empty()) continue;

        const uint8_t* ptr = sec_base + off;

        // Zero-copy native dtypes (standard + GGML quants + MXFP4 + FP8)
        DType native_dt = DType::F32;
        bool is_native = false;
        if (fmt == "F32")                         { native_dt = DType::F32; is_native = true; }
        else if (fmt == "BF16")                   { native_dt = DType::BF16; is_native = true; }
        else if (fmt == "F16")                    { native_dt = DType::F16; is_native = true; }
        else if (fmt == "I8")                     { native_dt = DType::I8; is_native = true; }
        else if (fmt == "I32")                    { native_dt = DType::I32; is_native = true; }
        else if (fmt == "FP8_E4M3" || fmt == "F8_E4M3") { native_dt = DType::FP8_E4M3; is_native = true; }
        else if (fmt == "MXFP4")                  { native_dt = DType::MXFP4; is_native = true; }
        else if (fmt == "Q4_0")                   { native_dt = DType::Q4_0; is_native = true; }
        else if (fmt == "Q4_1")                   { native_dt = DType::Q4_1; is_native = true; }
        else if (fmt == "Q5_0")                   { native_dt = DType::Q5_0; is_native = true; }
        else if (fmt == "Q5_1")                   { native_dt = DType::Q5_1; is_native = true; }
        else if (fmt == "Q8_0")                   { native_dt = DType::Q8_0; is_native = true; }
        else if (fmt == "Q2_K")                   { native_dt = DType::Q2_K; is_native = true; }
        else if (fmt == "Q3_K")                   { native_dt = DType::Q3_K; is_native = true; }
        else if (fmt == "Q4_K")                   { native_dt = DType::Q4_K; is_native = true; }
        else if (fmt == "Q5_K")                   { native_dt = DType::Q5_K; is_native = true; }
        else if (fmt == "Q6_K")                   { native_dt = DType::Q6_K; is_native = true; }
        else if (fmt == "IQ4_NL")                 { native_dt = DType::IQ4_NL; is_native = true; }
        else if (fmt == "IQ4_XS")                 { native_dt = DType::IQ4_XS; is_native = true; }
        else if (fmt == "IQ2_XXS")                { native_dt = DType::IQ2_XXS; is_native = true; }
        else if (fmt == "IQ2_XS")                 { native_dt = DType::IQ2_XS; is_native = true; }
        else if (fmt == "IQ2_S")                  { native_dt = DType::IQ2_S; is_native = true; }
        else if (fmt == "IQ3_XXS")                { native_dt = DType::IQ3_XXS; is_native = true; }
        else if (fmt == "IQ3_S")                  { native_dt = DType::IQ3_S; is_native = true; }
        else if (fmt == "IQ1_S")                  { native_dt = DType::IQ1_S; is_native = true; }
        else if (fmt == "IQ1_M")                  { native_dt = DType::IQ1_M; is_native = true; }

        if (is_native) {
            const std::size_t nb = static_cast<std::size_t>(bytes);
            const std::size_t req_align = (native_dt == DType::F32 || native_dt == DType::I32) ? 4u
                                        : (native_dt == DType::F16 || native_dt == DType::BF16) ? 2u : 1u;
            WeightTensor wt;
            wt.name = name;
            wt.dtype = native_dt;
            wt.shape = std::move(shape);
            if ((reinterpret_cast<std::uintptr_t>(ptr) & (req_align - 1u)) != 0u && nb > 0u) {
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(ptr, ptr + nb));
                wt.data = archive.owned_buffers.back()->data();
            } else {
                wt.data = ptr;
            }
            wt.nbytes = nb;
            archive.tensors.emplace(wt.name, std::move(wt));
            ++n_zero_copy;
            continue;
        }

        // Strata S_K superblock codecs (S1_25 .. S8_K)
        const SkCode sk = sk_code_from_string(fmt);
        const std::size_t sb_b = sk_superblock_bytes(sk);
        if (sb_b > 0) {
            if ((numel % 256u) != 0u || bytes < (numel / 256u) * sb_b) {
                return Status::invalid_argument(".strata S_K tensor '" + raw_name + "' has invalid byte count");
            }
            std::vector<float> f32(numel);
            dequant_sk_row(ptr, sk, f32.data(), numel);
            bool use_fwht = global_hadamard64;
            if (const auto* xf = t.find("s_xform"); xf && xf->is_number()) use_fwht = (xf->as_int() == 2);
            if (const auto* hd = t.find("hadamard"); hd && hd->is_bool()) use_fwht = hd->as_bool();
            if (use_fwht && shape.size() >= 2) {
                const std::size_t cols = static_cast<std::size_t>(shape.back());
                if ((cols % 64u) == 0u) {
                    const std::size_t rows = numel / cols;
                    for (std::size_t r = 0; r < rows; ++r) fwht64_inplace(f32.data() + r * cols, cols);
                }
            }
            if (shape.size() <= 1) {
                std::vector<uint8_t> buf(numel * sizeof(float));
                std::memcpy(buf.data(), f32.data(), buf.size());
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
                WeightTensor wt;
                wt.name = name;
                wt.dtype = DType::F32;
                wt.shape = std::move(shape);
                wt.data = archive.owned_buffers.back()->data();
                wt.nbytes = archive.owned_buffers.back()->size();
                archive.tensors.emplace(wt.name, std::move(wt));
            } else {
                std::vector<uint8_t> buf(numel * sizeof(uint16_t));
                auto* dst16 = reinterpret_cast<uint16_t*>(buf.data());
                for (std::size_t i = 0; i < numel; ++i) dst16[i] = f32_to_f16(f32[i]);
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
                WeightTensor wt;
                wt.name = name;
                wt.dtype = DType::F16;
                wt.shape = std::move(shape);
                wt.data = archive.owned_buffers.back()->data();
                wt.nbytes = archive.owned_buffers.back()->size();
                archive.tensors.emplace(wt.name, std::move(wt));
            }
            ++n_decoded;
            continue;
        }

        // Strata SF4 (planar NVFP4: [numel/2] codes + [numel/16] E4M3 scales + 4B F32 outer)
        if ((fmt == "SF4" || fmt == "NVFP4") && (numel % 16u) == 0u) {
            const std::size_t pk_b = numel / 2u;
            const std::size_t sc_b = numel / 16u;
            if (bytes >= pk_b + sc_b) {
                float outer = 1.0f;
                if (bytes >= pk_b + sc_b + 4u) std::memcpy(&outer, ptr + pk_b + sc_b, 4);
                const uint32_t cols = shape.empty() ? static_cast<uint32_t>(numel) : static_cast<uint32_t>(shape.back());
                const uint32_t rows = (cols > 0u) ? static_cast<uint32_t>(numel / cols) : 1u;
                std::vector<uint8_t> buf;
                DType out_dt = DType::F16;
                if (cols >= 64u && (cols % 64u) == 0u) {
                    buf.resize(static_cast<std::size_t>(rows) * (cols / 64u) * sizeof(BlockNVFP4));
                    pack_modelopt_nvfp4(ptr, ptr + pk_b, outer, buf.data(), rows, cols);
                    out_dt = DType::NVFP4;
                } else {
                    std::vector<float> f32(numel);
                    dequantize_nvfp4_planar_row(ptr, ptr + pk_b, outer, f32.data(), static_cast<uint32_t>(numel));
                    buf.resize(numel * sizeof(uint16_t));
                    auto* dst16 = reinterpret_cast<uint16_t*>(buf.data());
                    for (std::size_t i = 0; i < numel; ++i) dst16[i] = f32_to_f16(f32[i]);
                }
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
                WeightTensor wt;
                wt.name = name;
                wt.dtype = out_dt;
                wt.shape = std::move(shape);
                wt.data = archive.owned_buffers.back()->data();
                wt.nbytes = archive.owned_buffers.back()->size();
                archive.tensors.emplace(wt.name, std::move(wt));
                ++n_decoded;
                continue;
            }
        }

        // Extended GGML formats (Q8_1 / Q8_K / TQ1_0 / TQ2_0 / Q1_0 / Q2_0) & FP8_E5M2
        uint32_t ext_ggml = 0u;
        if (fmt == "Q8_1")       ext_ggml = 9u;
        else if (fmt == "Q8_K")  ext_ggml = 15u;
        else if (fmt == "TQ1_0") ext_ggml = 34u;
        else if (fmt == "TQ2_0") ext_ggml = 35u;
        else if (fmt == "Q1_0")  ext_ggml = 41u;
        else if (fmt == "Q2_0")  ext_ggml = 42u;
        if (ext_ggml != 0u) {
            std::vector<uint8_t> dec_buf;
            DType out_dt = DType::F16;
            Status st = decode_ggml_extended_tensor(ext_ggml, ptr, shape, dec_buf, out_dt);
            if (!st) return st;
            archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(dec_buf)));
            WeightTensor wt;
            wt.name = name;
            wt.dtype = out_dt;
            wt.shape = std::move(shape);
            wt.data = archive.owned_buffers.back()->data();
            wt.nbytes = archive.owned_buffers.back()->size();
            archive.tensors.emplace(wt.name, std::move(wt));
            ++n_decoded;
            continue;
        }
        if ((fmt == "FP8_E5M2" || fmt == "F8_E5M2") && bytes >= numel) {
            std::vector<uint8_t> f16_buf(numel * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            for (std::size_t i = 0; i < numel; ++i) dst16[i] = f32_to_f16(fp8_e5m2_to_f32(ptr[i]));
            archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(f16_buf)));
            WeightTensor wt;
            wt.name = name;
            wt.dtype = DType::F16;
            wt.shape = std::move(shape);
            wt.data = archive.owned_buffers.back()->data();
            wt.nbytes = archive.owned_buffers.back()->size();
            archive.tensors.emplace(wt.name, std::move(wt));
            ++n_decoded;
            continue;
        }

        // Strata MX8 (planar MXFP8: [numel] E4M3 codes + [numel/32] E8M0 scales)
        if ((fmt == "MX8" || fmt == "MXFP8") && (numel % 32u) == 0u) {
            const std::size_t sc_b = numel / 32u;
            if (bytes >= numel + sc_b) {
                const uint32_t cols = shape.empty() ? static_cast<uint32_t>(numel) : static_cast<uint32_t>(shape.back());
                const uint32_t rows = (cols > 0u) ? static_cast<uint32_t>(numel / cols) : 1u;
                std::vector<uint8_t> buf;
                DType out_dt = DType::F16;
                if (cols >= 32u && (cols % 32u) == 0u) {
                    const std::size_t sc_cols = cols / 32u;
                    const std::size_t rb = static_cast<std::size_t>(cols) + sc_cols;
                    buf.resize(static_cast<std::size_t>(rows) * rb);
                    for (uint32_t r = 0; r < rows; ++r) {
                        uint8_t* drow = buf.data() + static_cast<std::size_t>(r) * rb;
                        std::memcpy(drow, ptr + static_cast<std::size_t>(r) * cols, cols);
                        std::memcpy(drow + cols, ptr + numel + static_cast<std::size_t>(r) * sc_cols, sc_cols);
                    }
                    out_dt = DType::MXFP8;
                } else {
                    std::vector<float> f32(numel);
                    dequantize_mxfp8_planar_row(ptr, ptr + numel, f32.data(), static_cast<uint32_t>(numel));
                    buf.resize(numel * sizeof(uint16_t));
                    auto* dst16 = reinterpret_cast<uint16_t*>(buf.data());
                    for (std::size_t i = 0; i < numel; ++i) dst16[i] = f32_to_f16(f32[i]);
                }
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
                WeightTensor wt;
                wt.name = name;
                wt.dtype = out_dt;
                wt.shape = std::move(shape);
                wt.data = archive.owned_buffers.back()->data();
                wt.nbytes = archive.owned_buffers.back()->size();
                archive.tensors.emplace(wt.name, std::move(wt));
                ++n_decoded;
                continue;
            }
        }

        SI_LOG_WARN("Skipping .strata tensor '%s' with unrecognized format '%s'", raw_name.c_str(), fmt.c_str());
    }
    return Status::ok();
}

Status load_strata_experts(const MmapFile& mm,
                           const StrataHeader& hdr,
                           const JsonValue& manifest,
                           ModelArchive& archive,
                           std::size_t& n_expert_tensors) {
    const auto& s3 = hdr.sections[3];
    const auto& s4 = hdr.sections[4];
    if (s3.byte_length == 0 || s4.byte_length == 0) return Status::ok();
    if (s3.file_offset > mm.size() || s3.byte_length > mm.size() - s3.file_offset || s4.file_offset > mm.size() || s4.byte_length > mm.size() - s4.file_offset) {
        return Status::invalid_argument(".strata Section 3/4 extends past EOF");
    }

    const ModelConfig& cfg = archive.config;
    uint32_t first_k_dense = 0;
    uint32_t n_moe_layers = cfg.num_layers;
    uint32_t n_exp = cfg.num_experts;

    if (const auto* cfgv = manifest.find("config"); cfgv && cfgv->is_object()) {
        const JsonValue* tc = cfgv->find("text_config");
        const JsonValue& src = (tc && tc->is_object()) ? *tc : *cfgv;
        if (const auto* fkd = src.find("first_k_dense_replace"); fkd && fkd->is_number()) {
            first_k_dense = static_cast<uint32_t>(fkd->as_int());
            if (cfg.num_layers > first_k_dense) n_moe_layers = cfg.num_layers - first_k_dense;
        }
    }
    if (const auto* nm = manifest.find("n_moe_layers"); nm && nm->is_number()) {
        n_moe_layers = static_cast<uint32_t>(nm->as_int());
    }
    if (const auto* npl = manifest.find("num_physical_layers"); npl && npl->is_number()) {
        n_moe_layers = static_cast<uint32_t>(npl->as_int());
    }
    if (const auto* ne = manifest.find("n_experts_per_layer"); ne && ne->is_number()) {
        n_exp = static_cast<uint32_t>(ne->as_int());
    }
    if (const auto* ne = manifest.find("num_experts_per_layer"); ne && ne->is_number()) {
        n_exp = static_cast<uint32_t>(ne->as_int());
    }
    if (n_moe_layers == 0 || n_exp == 0 || cfg.hidden_size == 0 || cfg.moe_intermediate_size == 0) {
        return Status::ok();
    }

    const bool has_order = ((s3.flags & 1u) != 0u);
    const std::size_t entry_stride = has_order ? (sizeof(StrataExpertEntry) + sizeof(uint16_t))
                                               : sizeof(StrataExpertEntry);
    const uint64_t manifest_n = static_cast<uint64_t>(n_moe_layers) * n_exp;
    const uint64_t max_entries = s3.byte_length / entry_stride;
    std::size_t n_entries = 0;

    if (hdr.layout == StrataLayout::Page16K) {
        if (manifest_n > max_entries || s3.byte_length - manifest_n * entry_stride >= hdr.page_size) {
            return Status::invalid_argument(".strata Section 3 size does not match manifest expert count");
        }
        n_entries = static_cast<std::size_t>(manifest_n);
    } else {
        if ((s3.byte_length % entry_stride) != 0u) {
            return Status::invalid_argument(".strata 4 KiB Section 3 size not a multiple of entry size");
        }
        n_entries = static_cast<std::size_t>(max_entries);
        if (n_entries != manifest_n) {
            return Status::invalid_argument(".strata Section 3 entry count mismatch");
        }
    }

    std::vector<StrataExpertEntry> dir(n_entries);
    std::memcpy(dir.data(), mm.data() + s3.file_offset, n_entries * sizeof(StrataExpertEntry));

    const uint32_t hidden = cfg.hidden_size;
    const uint8_t* sec4_base = mm.data() + s4.file_offset;

    for (uint32_t m = 0; m < n_moe_layers; ++m) {
        const uint32_t layer_id = first_k_dense + m;
        const uint32_t moe_ff = (cfg.layer_moe_ffn(layer_id) > 0u) ? cfg.layer_moe_ffn(layer_id) : cfg.moe_intermediate_size;
        if (moe_ff == 0u) continue;
        const std::size_t layer_base_idx = static_cast<std::size_t>(m) * n_exp;

        // Allocate F16 stacked buffers for gate [E, moe_ff, hidden], up [E, moe_ff, hidden], down [E, hidden, moe_ff]
        const std::size_t gu_elems = static_cast<std::size_t>(moe_ff) * hidden;
        const std::size_t dn_elems = static_cast<std::size_t>(hidden) * moe_ff;
        std::vector<uint8_t> gate_buf(static_cast<std::size_t>(n_exp) * gu_elems * sizeof(uint16_t));
        std::vector<uint8_t> up_buf(static_cast<std::size_t>(n_exp) * gu_elems * sizeof(uint16_t));
        std::vector<uint8_t> down_buf(static_cast<std::size_t>(n_exp) * dn_elems * sizeof(uint16_t));
        auto* gate_f16 = reinterpret_cast<uint16_t*>(gate_buf.data());
        auto* up_f16   = reinterpret_cast<uint16_t*>(up_buf.data());
        auto* down_f16 = reinterpret_cast<uint16_t*>(down_buf.data());

        std::vector<float> tmp_gu(2u * gu_elems);
        std::vector<float> tmp_dn(dn_elems);

        for (uint32_t e = 0; e < n_exp; ++e) {
            const StrataExpertEntry& ent = dir[layer_base_idx + e];
            if (ent.body_offset > s4.byte_length || ent.body_bytes > s4.byte_length - ent.body_offset) {
                return Status::invalid_argument(".strata expert slab out of Section 4 bounds");
            }
            const uint8_t* slab = sec4_base + ent.body_offset;
            const auto gu_code = static_cast<SkCode>(ent.gu_code_id);
            const auto dn_code = static_cast<SkCode>(ent.dn_code_id);
            const bool interleaved = ((ent.flags & 1u) != 0u);

            if (gu_code == SkCode::GGUF_RAW) {
                if (ent.body_bytes < sizeof(GgufExpertHeader)) {
                    return Status::invalid_argument(".strata GGUF_RAW expert slab truncated");
                }
                GgufExpertHeader gh{};
                std::memcpy(&gh, slab, sizeof(gh));
                if (gh.magic != 0x47475546u) {
                    return Status::invalid_argument(".strata GGUF_RAW expert has invalid magic");
                }
                const bool g_inter = ((gh.flags & 1u) != 0u);
                const std::size_t gu_row_b = ggml_type_nbytes(gh.gu_type, hidden);
                const std::size_t dn_row_b = ggml_type_nbytes(gh.dn_type, moe_ff);
                const std::size_t gu_total_b = 2u * moe_ff * gu_row_b;
                const std::size_t dn_total_b = hidden * dn_row_b;
                const std::size_t dn_off = (ent.dn_offset >= sizeof(GgufExpertHeader) + gu_total_b)
                    ? static_cast<std::size_t>(ent.dn_offset)
                    : (sizeof(GgufExpertHeader) + gu_total_b);
                if (dn_off + dn_total_b > ent.body_bytes) {
                    return Status::invalid_argument(".strata GGUF_RAW expert payload exceeds body_bytes");
                }

                auto decode_gguf_mat = [&](uint32_t gtype, const uint8_t* ptr,
                                           uint32_t rows, uint32_t cols, float scale,
                                           std::vector<float>& dst) -> Status {
                    if (ggml_type_is_extended(gtype)) {
                        std::vector<uint8_t> dec_tmp;
                        DType out_dt = DType::F16;
                        Status st = decode_ggml_extended_tensor(
                            gtype, ptr, {static_cast<int64_t>(rows), static_cast<int64_t>(cols)},
                            dec_tmp, out_dt, scale);
                        if (!st) return st;
                        const std::size_t out_rb = dtype_nbytes(out_dt, cols);
                        if (dec_tmp.size() < static_cast<std::size_t>(rows) * out_rb) {
                            return Status::invalid_argument(".strata GGUF_RAW extended decode size mismatch");
                        }
                        for (uint32_t r = 0; r < rows; ++r) {
                            if (!dequantize_row(out_dt, dec_tmp.data() + static_cast<std::size_t>(r) * out_rb,
                                                dst.data() + static_cast<std::size_t>(r) * cols, cols)) {
                                return Status::unimplemented("Cannot dequantize extended GGUF_RAW expert dtype");
                            }
                        }
                        // decode_ggml_extended_tensor only folds tensor_scale for type 40 (NVFP4).
                        if (gtype != 40u && scale != 1.0f) {
                            for (float& v : dst) v *= scale;
                        }
                        return Status::ok();
                    }
                    auto dt_or = ggml_type_to_dtype(gtype);
                    if (!dt_or) return dt_or.status();
                    const std::size_t rb = dtype_nbytes(*dt_or, cols);
                    for (uint32_t r = 0; r < rows; ++r) {
                        if (!dequantize_row(*dt_or, ptr + r * rb, dst.data() + static_cast<std::size_t>(r) * cols, cols)) {
                            return Status::unimplemented("Cannot dequantize GGUF_RAW expert dtype");
                        }
                        if (scale != 1.0f) {
                            for (uint32_t c = 0; c < cols; ++c) dst[static_cast<std::size_t>(r) * cols + c] *= scale;
                        }
                    }
                    return Status::ok();
                };

                Status st = decode_gguf_mat(gh.gu_type, slab + sizeof(GgufExpertHeader), 2u * moe_ff, hidden, 1.0f, tmp_gu);
                if (!st) return st;
                st = decode_gguf_mat(gh.dn_type, slab + dn_off, hidden, moe_ff, gh.dn_scale, tmp_dn);
                if (!st) return st;

                uint16_t* g_dst = gate_f16 + static_cast<std::size_t>(e) * gu_elems;
                uint16_t* u_dst = up_f16   + static_cast<std::size_t>(e) * gu_elems;
                uint16_t* d_dst = down_f16 + static_cast<std::size_t>(e) * dn_elems;
                for (uint32_t r = 0; r < moe_ff; ++r) {
                    const float* grow = g_inter ? (tmp_gu.data() + (2u * r) * hidden) : (tmp_gu.data() + r * hidden);
                    const float* urow = g_inter ? (tmp_gu.data() + (2u * r + 1u) * hidden) : (tmp_gu.data() + (moe_ff + r) * hidden);
                    for (uint32_t c = 0; c < hidden; ++c) {
                        g_dst[static_cast<std::size_t>(r) * hidden + c] = f32_to_f16(grow[c] * gh.gate_scale);
                        u_dst[static_cast<std::size_t>(r) * hidden + c] = f32_to_f16(urow[c] * gh.up_scale);
                    }
                }
                for (std::size_t i = 0; i < dn_elems; ++i) d_dst[i] = f32_to_f16(tmp_dn[i]);
                continue;
            }

            // Independently decode gate_up [0..dn_offset) and down [dn_offset..body_bytes) so mixed-precision
            // slabs (e.g. SF4 gate_up + MX8 down, or SF4 + S6_K) work cleanly alongside homogeneous slabs!
            const std::size_t dn_off = ent.dn_offset;
            if (dn_off > ent.body_bytes) {
                return Status::invalid_argument(".strata expert dn_offset exceeds body_bytes");
            }
            bool exp_hadamard = false;
            if (const auto* xf = manifest.find("s_xform"); xf && xf->is_number() && xf->as_int() == 2) exp_hadamard = true;
            if (const auto* hd = manifest.find("hadamard"); hd && hd->is_bool() && hd->as_bool()) exp_hadamard = true;

            auto decode_half = [&](SkCode code, const uint8_t* base, std::size_t avail_bytes,
                                   uint32_t rows, uint32_t cols, bool allow_leading_meta,
                                   std::vector<float>& dst) -> Status {
                const std::size_t elems = static_cast<std::size_t>(rows) * cols;
                if (code == SkCode::SF4) {
                    if ((cols % 16u) != 0u) return Status::invalid_argument(".strata SF4 expert cols not divisible by 16");
                    const std::size_t pk = elems / 2u;
                    const std::size_t sc = elems / 16u;
                    if (pk + sc + 4u > avail_bytes) {
                        return Status::invalid_argument(".strata SF4 expert slab out of bounds");
                    }
                    float outer = 1.0f;
                    std::memcpy(&outer, base + pk + sc, 4);
                    for (uint32_t r = 0; r < rows; ++r) {
                        dequantize_nvfp4_planar_row(base + static_cast<std::size_t>(r) * (cols / 2u),
                                                    base + pk + static_cast<std::size_t>(r) * (cols / 16u),
                                                    outer, dst.data() + static_cast<std::size_t>(r) * cols, cols);
                    }
                    return Status::ok();
                }
                if (code == SkCode::MX8) {
                    if ((cols % 32u) != 0u) return Status::invalid_argument(".strata MX8 expert cols not divisible by 32");
                    const std::size_t sc = elems / 32u;
                    if (elems + sc > avail_bytes) {
                        return Status::invalid_argument(".strata MX8 expert slab out of bounds");
                    }
                    for (uint32_t r = 0; r < rows; ++r) {
                        dequantize_mxfp8_planar_row(base + static_cast<std::size_t>(r) * cols,
                                                    base + elems + static_cast<std::size_t>(r) * (cols / 32u),
                                                    dst.data() + static_cast<std::size_t>(r) * cols, cols);
                    }
                    return Status::ok();
                }
                const std::size_t sb = sk_superblock_bytes(code);
                if (sb == 0 || (elems % 256u) != 0u) {
                    return Status::unimplemented("Unsupported .strata expert codec id: " +
                                                 std::to_string(static_cast<uint32_t>(code)));
                }
                const std::size_t need = (elems / 256u) * sb;
                if (need > avail_bytes) {
                    return Status::invalid_argument(".strata S_K expert slab offsets out of bounds");
                }
                // Ling-3.2 prepends 2*moe_ff bytes of per-row metadata before gate_up; detect cleanly via avail_bytes!
                const std::size_t start_off = allow_leading_meta ? (avail_bytes - need) : 0u;
                dequant_sk_row(base + start_off, code, dst.data(), elems);
                if (exp_hadamard && (cols % 64u) == 0u) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        fwht64_inplace(dst.data() + static_cast<std::size_t>(r) * cols, cols);
                    }
                }
                return Status::ok();
            };

            Status st_gu = decode_half(gu_code, slab, dn_off, 2u * moe_ff, hidden, true, tmp_gu);
            if (!st_gu) return st_gu;
            Status st_dn = decode_half(dn_code, slab + dn_off, static_cast<std::size_t>(ent.body_bytes) - dn_off,
                                       hidden, moe_ff, false, tmp_dn);
            if (!st_dn) return st_dn;

            uint16_t* g_dst = gate_f16 + static_cast<std::size_t>(e) * gu_elems;
            uint16_t* u_dst = up_f16   + static_cast<std::size_t>(e) * gu_elems;
            uint16_t* d_dst = down_f16 + static_cast<std::size_t>(e) * dn_elems;
            for (uint32_t r = 0; r < moe_ff; ++r) {
                const float* grow = interleaved ? (tmp_gu.data() + (2u * r) * hidden) : (tmp_gu.data() + r * hidden);
                const float* urow = interleaved ? (tmp_gu.data() + (2u * r + 1u) * hidden) : (tmp_gu.data() + (moe_ff + r) * hidden);
                for (uint32_t c = 0; c < hidden; ++c) {
                    g_dst[static_cast<std::size_t>(r) * hidden + c] = f32_to_f16(grow[c]);
                    u_dst[static_cast<std::size_t>(r) * hidden + c] = f32_to_f16(urow[c]);
                }
            }
            for (std::size_t i = 0; i < dn_elems; ++i) d_dst[i] = f32_to_f16(tmp_dn[i]);
        }

        const std::string bp = "blk." + std::to_string(layer_id) + ".";
        auto push_exp = [&](const std::string& tname, std::vector<int64_t> shp, std::vector<uint8_t>&& buf) {
            archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
            WeightTensor wt;
            wt.name = tname;
            wt.dtype = DType::F16;
            wt.shape = std::move(shp);
            wt.data = archive.owned_buffers.back()->data();
            wt.nbytes = archive.owned_buffers.back()->size();
            archive.tensors[tname] = std::move(wt);
            ++n_expert_tensors;
        };
        push_exp(bp + "ffn_gate_exps.weight", {static_cast<int64_t>(n_exp), static_cast<int64_t>(moe_ff), static_cast<int64_t>(hidden)}, std::move(gate_buf));
        push_exp(bp + "ffn_up_exps.weight",   {static_cast<int64_t>(n_exp), static_cast<int64_t>(moe_ff), static_cast<int64_t>(hidden)}, std::move(up_buf));
        push_exp(bp + "ffn_down_exps.weight", {static_cast<int64_t>(n_exp), static_cast<int64_t>(hidden), static_cast<int64_t>(moe_ff)}, std::move(down_buf));
    }

    return Status::ok();
}

} // namespace

StatusOr<std::unique_ptr<ModelArchive>> load_strata(const std::string& path) {
    auto mm_or = MmapFile::open(path);
    if (!mm_or) return mm_or.status();

    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::Strata;
    archive->source_path = path;
    archive->mapped_files.push_back(std::move(*mm_or));
    const MmapFile& mm = archive->mapped_files.back();

    StrataHeader hdr{};
    Status hst = parse_strata_header(mm.data(), mm.size(), mm.size(), hdr);
    if (!hst) return hst;

    // ------------------------------------------------------------------
    // 1. Decompress & parse Section 0 manifest JSON
    // ------------------------------------------------------------------
    const auto& s0 = hdr.sections[0];
    if (s0.byte_length == 0 || s0.file_offset > mm.size() || s0.byte_length > mm.size() - s0.file_offset) {
        return Status::invalid_argument(".strata missing or truncated Section 0 manifest");
    }
    auto man_txt_or = decompress_strata_manifest(mm.data() + s0.file_offset,
                                                 static_cast<std::size_t>(s0.byte_length));
    if (!man_txt_or) return man_txt_or.status();
    auto man_json_or = parse_json(*man_txt_or);
    if (!man_json_or) return man_json_or.status();
    if (!man_json_or->is_object()) {
        return Status::invalid_argument(".strata Section 0 manifest is not a JSON object");
    }
    const JsonValue& manifest = *man_json_or;

    if (const auto* cfgv = manifest.find("config"); cfgv && cfgv->is_object()) {
        parse_hf_config_json(*cfgv, archive->config);
    } else {
        parse_hf_config_json(manifest, archive->config);
    }
    if (const auto* mn = manifest.find("model_name"); mn && mn->is_string()) {
        archive->config.name = mn->as_string();
    }
    if (const auto* ar = manifest.find("arch"); ar && ar->is_string() && archive->config.arch == "llama") {
        archive->config.arch = ar->as_string();
    }

    // Embedded tokenizer_json & chat_template
    if (const auto* tj = manifest.find("tokenizer_json")) {
        if (tj->is_string() && !tj->as_string().empty()) {
            auto tjson = parse_json(tj->as_string());
            if (tjson) parse_hf_tokenizer_json(*tjson, archive->tokenizer);
        } else if (tj->is_object()) {
            parse_hf_tokenizer_json(*tj, archive->tokenizer);
        }
    }
    if (const auto* ct = manifest.find("chat_template"); ct && ct->is_string()) {
        archive->tokenizer.chat_template = ct->as_string();
    }
    archive->tokenizer.bos_id = archive->config.bos_token_id;
    archive->tokenizer.eos_id = archive->config.eos_token_id;

    // ------------------------------------------------------------------
    // 2. Load Section 1 trunk tensors & Section 2 auxiliary tensors
    // ------------------------------------------------------------------
    bool global_hadamard64 = false;
    if (const auto* xf = manifest.find("s_xform"); xf && xf->is_number() && xf->as_int() == 2) global_hadamard64 = true;
    if (const auto* hd = manifest.find("hadamard"); hd && hd->is_bool() && hd->as_bool()) global_hadamard64 = true;

    std::size_t n_zc = 0, n_dec = 0, n_exps = 0;
    const auto& s1 = hdr.sections[1];
    if (s1.byte_length > 0) {
        if (s1.file_offset > mm.size() || s1.byte_length > mm.size() - s1.file_offset) {
            return Status::invalid_argument(".strata Section 1 extends past EOF");
        }
        const JsonValue* s1_tbl = manifest.find("trunk_tensors");
        if (!s1_tbl) s1_tbl = manifest.find("tensors");
        Status st = load_strata_section_table(s1_tbl, mm.data() + s1.file_offset,
                                              static_cast<std::size_t>(s1.byte_length),
                                              global_hadamard64, *archive, n_zc, n_dec);
        if (!st) return st;
    }

    const auto& s2 = hdr.sections[2];
    if (s2.byte_length > 0) {
        if (s2.file_offset > mm.size() || s2.byte_length > mm.size() - s2.file_offset) {
            return Status::invalid_argument(".strata Section 2 extends past EOF");
        }
        const JsonValue* s2_tbl = manifest.find("section2_tensors");
        Status st = load_strata_section_table(s2_tbl, mm.data() + s2.file_offset,
                                              static_cast<std::size_t>(s2.byte_length),
                                              global_hadamard64, *archive, n_zc, n_dec);
        if (!st) return st;
    }

    // ------------------------------------------------------------------
    // 3. Load Section 3 / Section 4 MoE expert slabs
    // ------------------------------------------------------------------
    Status exp_st = load_strata_experts(mm, hdr, manifest, *archive, n_exps);
    if (!exp_st) return exp_st;

    if (archive->tokenizer.vocab.empty()) {
        load_sibling_tokenizer(fs::path(path).parent_path().string(), archive->tokenizer, archive->config);
    }

    // Finalize config flags
    ModelConfig& cfg = archive->config;
    cfg.has_qk_norm = (archive->find_tensor("model.layers.0.self_attn.q_norm.weight") != nullptr) ||
                      (archive->find_tensor("blk.0.attn_q_norm.weight") != nullptr);
    cfg.has_qkv_bias = (archive->find_tensor("model.layers.0.self_attn.q_proj.bias") != nullptr) ||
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
    if (cfg.name.empty()) cfg.name = fs::path(path).stem().string();

    SI_LOG_INFO("Loaded Strata (%s layout) '%s': arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (zc=%zu sk_dec=%zu exps=%zu, %.1f MiB)",
                hdr.layout == StrataLayout::Page16K ? "16 KiB" : "4 KiB",
                path.c_str(), cfg.arch.c_str(), cfg.num_layers, cfg.hidden_size, cfg.vocab_size,
                archive->tensors.size(), n_zc, n_dec, n_exps,
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

namespace {

StatusOr<std::vector<uint8_t>> materialize_strata_pack_file(const fs::path& file_path) {
    auto mm_or = MmapFile::open(file_path.string());
    if (!mm_or) return mm_or.status();
    const MmapFile& mm = *mm_or;

    constexpr std::string_view kMapMagic = "strata pack map v1\n";
    if (mm.size() < kMapMagic.size() ||
        std::memcmp(mm.data(), kMapMagic.data(), kMapMagic.size()) != 0) {
        std::vector<uint8_t> raw(mm.size());
        std::memcpy(raw.data(), mm.data(), mm.size());
        return raw;
    }

    // Parse `strata pack map v1` (engine/include/strata/artifact/pack_file.hpp)
    std::istringstream iss(std::string(reinterpret_cast<const char*>(mm.data()), mm.size()));
    std::string line;
    std::getline(iss, line);  // header
    uint64_t total_size = 0;
    std::vector<MmapFile> srcs;
    struct Seg {
        uint64_t dst_off = 0, dst_bytes = 0, src_idx = 0, src_off = 0;
        std::string conv;
    };
    std::vector<Seg> segs;

    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string cmd;
        ls >> cmd;
        if (cmd == "size") {
            ls >> total_size;
        } else if (cmd == "src") {
            uint64_t expected_sz = 0;
            ls >> expected_sz;
            std::string rel;
            std::getline(ls >> std::ws, rel);
            fs::path sp(rel);
            if (sp.is_relative()) sp = file_path.parent_path() / sp;
            auto smm = MmapFile::open(sp.string());
            if (!smm) return smm.status();
            if (expected_sz > 0 && smm->size() != expected_sz) {
                return Status::invalid_argument("strata pack map src size mismatch for " + sp.string());
            }
            srcs.push_back(std::move(*smm));
        } else if (cmd == "seg") {
            Seg s{};
            ls >> s.dst_off >> s.dst_bytes >> s.src_idx >> s.src_off >> s.conv;
            segs.push_back(std::move(s));
        }
    }

    std::vector<uint8_t> out(static_cast<std::size_t>(total_size), 0);
    for (const auto& s : segs) {
        if (s.src_idx >= srcs.size() || s.dst_off + s.dst_bytes > out.size()) {
            return Status::invalid_argument("strata pack map seg out of bounds");
        }
        const MmapFile& sm = srcs[static_cast<std::size_t>(s.src_idx)];
        uint8_t* dst = out.data() + s.dst_off;
        if (s.conv == "copy") {
            if (s.src_off + s.dst_bytes > sm.size()) return Status::invalid_argument("strata pack map copy past EOF");
            std::memcpy(dst, sm.data() + s.src_off, static_cast<std::size_t>(s.dst_bytes));
        } else if (s.conv == "f32-bf16") {
            const std::size_t n = static_cast<std::size_t>(s.dst_bytes / 2u);
            if (s.src_off + n * 4u > sm.size()) return Status::invalid_argument("strata pack map f32-bf16 past EOF");
            const uint8_t* src = sm.data() + s.src_off;
            for (std::size_t i = 0; i < n; ++i) std::memcpy(dst + i * 2u, src + i * 4u + 2u, 2);
        } else if (s.conv == "bf16-f16") {
            const std::size_t n = static_cast<std::size_t>(s.dst_bytes / 2u);
            if (s.src_off + n * 2u > sm.size()) return Status::invalid_argument("strata pack map bf16-f16 past EOF");
            const uint8_t* src = sm.data() + s.src_off;
            auto* d16 = reinterpret_cast<uint16_t*>(dst);
            for (std::size_t i = 0; i < n; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, src + i * 2u, 2);
                d16[i] = f32_to_f16(bf16_to_f32(b));
            }
        } else if (s.conv == "f32-f16") {
            const std::size_t n = static_cast<std::size_t>(s.dst_bytes / 2u);
            if (s.src_off + n * 4u > sm.size()) return Status::invalid_argument("strata pack map f32-f16 past EOF");
            const uint8_t* src = sm.data() + s.src_off;
            auto* d16 = reinterpret_cast<uint16_t*>(dst);
            for (std::size_t i = 0; i < n; ++i) {
                float v = 0.0f;
                std::memcpy(&v, src + i * 4u, 4);
                d16[i] = f32_to_f16(v);
            }
        } else if (s.conv == "f16-bf16") {
            const std::size_t n = static_cast<std::size_t>(s.dst_bytes / 2u);
            if (s.src_off + n * 2u > sm.size()) return Status::invalid_argument("strata pack map f16-bf16 past EOF");
            const uint8_t* src = sm.data() + s.src_off;
            auto* d16 = reinterpret_cast<uint16_t*>(dst);
            for (std::size_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, src + i * 2u, 2);
                d16[i] = f32_to_bf16(f16_to_f32(h));
            }
        } else if (s.conv == "f16-f32" || s.conv == "bf16-f32") {
            const std::size_t n = static_cast<std::size_t>(s.dst_bytes / 4u);
            if (s.src_off + n * 2u > sm.size()) return Status::invalid_argument("strata pack map " + s.conv + " past EOF");
            const uint8_t* src = sm.data() + s.src_off;
            auto* d32 = reinterpret_cast<float*>(dst);
            const bool is_bf16 = (s.conv == "bf16-f32");
            for (std::size_t i = 0; i < n; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, src + i * 2u, 2);
                d32[i] = is_bf16 ? bf16_to_f32(h) : f16_to_f32(h);
            }
        } else if (s.conv == "q8_0-bf16" || s.conv == "q8_0-f16" || s.conv == "q8_0-f32") {
            const std::size_t elem_b = (s.conv == "q8_0-f32") ? 4u : 2u;
            const std::size_t nb = static_cast<std::size_t>(s.dst_bytes / (32u * elem_b));
            if (s.src_off + nb * 34u > sm.size()) return Status::invalid_argument("strata pack map " + s.conv + " past EOF");
            const uint8_t* src = sm.data() + s.src_off;
            float tmp[32];
            for (std::size_t b = 0; b < nb; ++b) {
                dequantize_row(DType::Q8_0, src + b * 34u, tmp, 32u);
                if (s.conv == "q8_0-f32") {
                    std::memcpy(dst + b * 32u * 4u, tmp, sizeof(tmp));
                } else if (s.conv == "q8_0-f16") {
                    auto* d16 = reinterpret_cast<uint16_t*>(dst);
                    for (int j = 0; j < 32; ++j) d16[b * 32u + j] = f32_to_f16(tmp[j]);
                } else {
                    auto* d16 = reinterpret_cast<uint16_t*>(dst);
                    for (int j = 0; j < 32; ++j) d16[b * 32u + j] = f32_to_bf16(tmp[j]);
                }
            }
        } else {
            return Status::unimplemented("Unsupported strata pack map conv: " + s.conv);
        }
    }
    return out;
}

} // namespace

StatusOr<std::unique_ptr<ModelArchive>> load_strata_pack_dir(const std::string& dir_path) {
    const fs::path dir(dir_path);
    const fs::path dense_bin = dir / "dense.bin";
    const fs::path dense_idx = dir / "dense.index";
    if (!fs::exists(dense_bin) || !fs::exists(dense_idx)) {
        return Status::not_found("Not a Strata pack directory (missing dense.bin / dense.index): " + dir_path);
    }

    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::Strata;
    archive->source_path = dir_path;

    auto read_txt = [](const fs::path& fp) -> std::string {
        std::ifstream f(fp);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    if (fs::exists(dir / "config.json")) {
        auto j = parse_json(read_txt(dir / "config.json"));
        if (j) parse_hf_config_json(*j, archive->config);
    }


    auto dense_or = materialize_strata_pack_file(dense_bin);
    if (!dense_or) return dense_or.status();
    archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(*dense_or)));
    const auto& dbuf = *archive->owned_buffers.back();

    std::istringstream iss(read_txt(dense_idx));
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string name;
        int col1 = 0, kind = 0;
        uint64_t off = 0, bytes = 0, dst_off = 0, dst_bytes = 0;
        int64_t ne0 = 0, ne1 = 0;
        if (!(ls >> name >> col1 >> kind >> off >> bytes >> dst_off >> dst_bytes >> ne0 >> ne1)) continue;
        if (kind == 0) continue;
        DType dt = DType::F32;
        if (kind == 2 || kind == 3) dt = DType::F32;
        else if (kind == 4) dt = DType::BF16;
        else if (kind == 5) dt = DType::F16;
        else continue;
        if (off > dbuf.size() || bytes > dbuf.size() - off) {
            return Status::invalid_argument("Strata pack tensor '" + name + "' exceeds dense.bin size");
        }
        WeightTensor wt;
        wt.name = name;
        wt.dtype = dt;
        wt.shape = (ne1 <= 0) ? std::vector<int64_t>{ne0} : std::vector<int64_t>{ne1, ne0};
        wt.data = dbuf.data() + off;
        wt.nbytes = static_cast<std::size_t>(bytes);
        archive->tensors.emplace(wt.name, std::move(wt));
    }

    // Load optional MoE experts.bin (raw or strata pack map v1) + experts.layout
    if (fs::exists(dir / "experts.bin") && fs::exists(dir / "experts.layout")) {
        auto exp_or = materialize_strata_pack_file(dir / "experts.bin");
        if (!exp_or) return exp_or.status();
        std::size_t n_exp_loaded = 0;
        Status est = load_packed_experts_layout(exp_or->data(), exp_or->size(),
                                                read_txt(dir / "experts.layout"),
                                                *archive, n_exp_loaded);
        if (!est) return est;
    }

    load_sibling_tokenizer(dir.string(), archive->tokenizer, archive->config);
    if (archive->config.name.empty()) archive->config.name = dir.filename().string();
    SI_LOG_INFO("Loaded Strata pack directory '%s': arch=%s layers=%u hidden=%u tensors=%zu",
                dir_path.c_str(), archive->config.arch.c_str(), archive->config.num_layers,
                archive->config.hidden_size, archive->tensors.size());
    return archive;
}

} // namespace si
