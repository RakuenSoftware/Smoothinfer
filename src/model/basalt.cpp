#include "model/basalt.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/json.h"
#include "core/log.h"
#include "model/gguf.h"
#include "model/safetensors.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

namespace fs = std::filesystem;

constexpr char kBasaltMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'M', 'F'};
constexpr uint32_t kBasaltVersionV2 = 2u;
constexpr uint32_t kBasaltVersionV3 = 3u;
constexpr uint64_t kBasaltHeaderBytes = 64ull << 10;
constexpr uint32_t kBasaltMaxParts = 99u;

struct BasaltFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_sections;
    uint64_t file_bytes;
    uint8_t part;
    uint8_t extra_parts;
    uint8_t reserved[6];
    uint8_t pack_id[32];
};
static_assert(sizeof(BasaltFileHeader) == 64);

struct BasaltSectionEntry {
    char name[64];
    uint64_t offset;
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t part;
    uint8_t reserved[15];
};
static_assert(sizeof(BasaltSectionEntry) == 128);

struct BasaltPartEntry {
    uint64_t bytes;
    uint8_t pack_id[32];
};
static_assert(sizeof(BasaltPartEntry) == 40);

constexpr uint32_t kBasaltMaxSections =
    static_cast<uint32_t>((kBasaltHeaderBytes - sizeof(BasaltFileHeader)) / sizeof(BasaltSectionEntry));

struct SectionSlice {
    const uint8_t* data = nullptr;
    std::size_t bytes = 0;
};

StatusOr<std::string> basalt_part_path(const std::string& first_path, uint32_t part_idx) {
    const std::string suffix = "-01.basalt";
    if (!first_path.ends_with(suffix)) {
        return Status::invalid_argument("Multi-part .basalt part 1 must end with -01.basalt: " + first_path);
    }
    char num[16];
    std::snprintf(num, sizeof(num), "-%02u.basalt", part_idx + 1u);
    return first_path.substr(0, first_path.size() - suffix.size()) + num;
}

Status load_basalt_dense(const SectionSlice& dense_sec,
                         const SectionSlice& index_sec,
                         ModelArchive& archive,
                         std::size_t& n_loaded) {
    const std::string text(reinterpret_cast<const char*>(index_sec.data), index_sec.bytes);
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string name;
        int col1 = 0;
        int kind = 0;
        uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
        int64_t ne0 = 0, ne1 = 0;
        if (!(ls >> name >> col1 >> kind >> src_off >> src_bytes >> dst_off >> dst_bytes >> ne0 >> ne1)) {
            continue;
        }
        if (kind == 0) continue;  // Served from `gguf` section
        if (archive.find_tensor(name) != nullptr) continue;

        DType dt = DType::F32;
        if (kind == 2 || kind == 3) dt = DType::F32;  // kind 3 is stored as F32 in `dense`
        else if (kind == 4) dt = DType::BF16;
        else if (kind == 5) dt = DType::F16;
        else continue;

        if (ne0 <= 0) {
            return Status::invalid_argument("Basalt dense tensor '" + name + "' has non-positive dimension");
        }
        if (src_off > dense_sec.bytes || src_bytes > dense_sec.bytes - src_off) {
            return Status::invalid_argument("Basalt dense tensor '" + name + "' extends past `dense` section");
        }
        WeightTensor wt;
        wt.name = name;
        wt.dtype = dt;
        if (ne1 <= 0) {
            wt.shape = {ne0};
        } else {
            wt.shape = {ne1, ne0};  // Reverse GGML (ne0=cols, ne1=rows) -> row-major [rows, cols]
        }
        const uint8_t* raw_p = dense_sec.data + src_off;
        const std::size_t nbs = static_cast<std::size_t>(src_bytes);
        const std::size_t req_align = (dt == DType::F32 || dt == DType::I32) ? 4u
                                    : (dt == DType::F16 || dt == DType::BF16) ? 2u : 1u;
        if ((reinterpret_cast<std::uintptr_t>(raw_p) & (req_align - 1u)) != 0u && nbs > 0u) {
            archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(raw_p, raw_p + nbs));
            wt.data = archive.owned_buffers.back()->data();
        } else {
            wt.data = raw_p;
        }
        wt.nbytes = nbs;
        archive.tensors.emplace(wt.name, std::move(wt));
        ++n_loaded;
    }
    return Status::ok();
}

Status load_basalt_experts(const SectionSlice& exp_sec,
                           const SectionSlice& layout_sec,
                           ModelArchive& archive,
                           std::size_t& n_loaded) {
    const std::string text(reinterpret_cast<const char*>(layout_sec.data), layout_sec.bytes);
    return load_packed_experts_layout(exp_sec.data, exp_sec.bytes, text, archive, n_loaded);
}

} // namespace


// ===========================================================================
// Basalt STQ-Trellis (PAIR1 W16 & W18, type IDs 192..227)
// ===========================================================================
bool basalt_is_pair1_type(uint32_t tid, uint32_t& n_out, uint32_t& win_out) noexcept {
    if (tid >= 192u && tid <= 212u) {
        n_out = 24u + 2u * (tid - 192u);
        win_out = 16u;
        return true;
    }
    if (tid >= 213u && tid <= 216u) {
        n_out = 16u + 2u * (tid - 213u);
        win_out = 16u;
        return true;
    }
    if (tid >= 217u && tid <= 227u) {
        n_out = 44u + 2u * (tid - 217u);
        win_out = 18u;
        return true;
    }
    return false;
}

std::size_t basalt_pair1_matrix_bytes(uint32_t n_in, uint32_t n_out, uint32_t n) noexcept {
    return (static_cast<std::size_t>(n_in) * n_out * n) / 128u;
}

double basalt_half_sum_scaled(uint32_t h) noexcept {
    const float lo = f16_to_f32(static_cast<uint16_t>(h & 0xFFFFu));
    const float hi = f16_to_f32(static_cast<uint16_t>(h >> 16));
    const float sum_f16 = f16_to_f32(f32_to_f16(lo + hi));
    return static_cast<double>(f16_to_f32(f32_to_f16(sum_f16 * 4096.0f)));
}

void basalt_fwht128_double(double* x) noexcept {
    for (uint32_t len = 1; len < 128u; len <<= 1) {
        for (uint32_t i = 0; i < 128u; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    static const double kInv = 1.0 / std::sqrt(128.0);
    for (uint32_t i = 0; i < 128u; ++i) x[i] *= kInv;
}

// Decodes one pair-major STQ-Trellis PAIR1 matrix [OT/2][IT][2][n] + suh[n_in] + svh[n_out]
// into Smoothinfer row-major F16 [n_out, n_in].
Status decode_basalt_pair1_matrix(const uint8_t* tiles_pm,
                                  const uint8_t* suh_f16,
                                  const uint8_t* svh_f16,
                                  uint32_t n_in,
                                  uint32_t n_out,
                                  uint32_t n_rate,
                                  uint32_t window,
                                  uint16_t* dst_f16) {
    if ((n_in % 128u) != 0 || (n_out % 128u) != 0 || (n_rate % 2u) != 0 || n_rate < 16u || n_rate > 64u) {
        return Status::invalid_argument("Invalid Basalt STQ-Trellis PAIR1 geometry or rate");
    }
    struct PairRow { uint32_t mult; uint32_t rot; uint32_t mask0; uint32_t mask1; };
    static constexpr std::array<PairRow, 21> kPairRows = {{
        {0x58F41BF3u,  3u, 0x8ED78C13u, 0x8EEE8C03u}, // 24 (and 16..22)
        {0x58F41BF3u,  3u, 0x8ED78C13u, 0x8EEE8C03u}, // 26
        {0x7AA2BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u}, // 28
        {0x7B229E11u,  3u, 0x8ED78C13u, 0x8ECE8C03u}, // 30
        {0x3B22BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u}, // 32
        {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu}, // 34
        {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu}, // 36
        {0x46C63E17u, 19u, 0x8E6E8F9Au, 0x8E258FFEu}, // 38
        {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu}, // 40
        {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu}, // 42
        {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu}, // 44
        {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu}, // 46
        {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu}, // 48
        {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu}, // 50
        {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu}, // 52
        {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu}, // 54
        {0x82439F67u, 19u, 0x8E6E8F9Au, 0x8E258FAEu}, // 56
        {0xE2C7FC0Du, 19u, 0x8F408FB0u, 0x8F918F89u}, // 58
        {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u}, // 60
        {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u}, // 62
        {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u}, // 64
    }};
    const PairRow pr = kPairRows[(n_rate < 24u) ? 0u : ((n_rate - 24u) / 2u)];

    std::array<uint16_t, 256> perm{};
    static constexpr uint32_t dr[8] = {0, 1, 8, 9, 0, 1, 8, 9};
    static constexpr uint32_t dc[8] = {0, 0, 0, 0, 8, 8, 8, 8};
    for (uint32_t t = 0; t < 32u; ++t) {
        const uint32_t r0 = (t % 4u) * 2u;
        const uint32_t c0 = t / 4u;
        for (uint32_t j = 0; j < 8u; ++j) {
            perm[t * 8u + j] = static_cast<uint16_t>((r0 + dr[j]) * 16u + (c0 + dc[j]));
        }
    }

    const uint32_t it = n_in / 16u;
    const uint32_t ot = n_out / 16u;
    const uint32_t nw = n_rate / 2u;  // uint32 words per tile
    const uint64_t cw_mask = (1ULL << window) - 1ULL;
    std::vector<double> w(static_cast<std::size_t>(n_in) * n_out, 0.0);

    for (uint32_t pair = 0; pair < ot / 2u; ++pair) {
        for (uint32_t tk = 0; tk < it; ++tk) {
            for (uint32_t o = 0; o < 2u; ++o) {
                const uint32_t tn = pair * 2u + o;
                const std::size_t tile_idx = (static_cast<std::size_t>(pair) * it + tk) * 2u + o;
                const uint8_t* tbase = tiles_pm + tile_idx * (static_cast<std::size_t>(n_rate) * 2u);
                for (uint32_t j = 0; j < 128u; ++j) {
                    const uint32_t e = ((2u * j + 2u) * n_rate) >> 4;
                    const uint32_t hi = (e - 1u) / 32u;
                    const uint32_t lo = (hi + nw - 1u) % nw;
                    uint32_t w_lo = 0, w_hi = 0;
                    std::memcpy(&w_lo, tbase + static_cast<std::size_t>(lo) * 4u, 4u);
                    std::memcpy(&w_hi, tbase + static_cast<std::size_t>(hi) * 4u, 4u);
                    const uint64_t v = (static_cast<uint64_t>(w_lo) << 32) | static_cast<uint64_t>(w_hi);
                    const uint32_t sh = (hi + 1u) * 32u - e;
                    const uint32_t cw = static_cast<uint32_t>((v >> sh) & cw_mask);
                    const uint32_t prod = cw * pr.mult;
                    const uint32_t rotl = (prod << pr.rot) | (prod >> (32u - pr.rot));
                    const uint16_t rc0 = perm[2u * j];
                    const uint16_t rc1 = perm[2u * j + 1u];
                    w[(static_cast<std::size_t>(tk) * 16u + (rc0 >> 4)) * n_out +
                      (static_cast<std::size_t>(tn) * 16u + (rc0 & 15u))] = basalt_half_sum_scaled(prod & pr.mask0);
                    w[(static_cast<std::size_t>(tk) * 16u + (rc1 >> 4)) * n_out +
                      (static_cast<std::size_t>(tn) * 16u + (rc1 & 15u))] = basalt_half_sum_scaled(rotl & pr.mask1);
                }
            }
        }
    }

    std::vector<double> suh_d(n_in), svh_d(n_out);
    for (uint32_t k = 0; k < n_in; ++k) {
        uint16_t h = 0;
        std::memcpy(&h, suh_f16 + static_cast<std::size_t>(k) * 2u, 2u);
        suh_d[k] = static_cast<double>(f16_to_f32(h));
    }
    for (uint32_t n = 0; n < n_out; ++n) {
        uint16_t h = 0;
        std::memcpy(&h, svh_f16 + static_cast<std::size_t>(n) * 2u, 2u);
        svh_d[n] = static_cast<double>(f16_to_f32(h));
    }

    std::array<double, 128> col{};
    for (uint32_t kb = 0; kb < n_in; kb += 128u) {
        for (uint32_t n = 0; n < n_out; ++n) {
            for (uint32_t i = 0; i < 128u; ++i) col[i] = w[static_cast<std::size_t>(kb + i) * n_out + n];
            basalt_fwht128_double(col.data());
            for (uint32_t i = 0; i < 128u; ++i) {
                w[static_cast<std::size_t>(kb + i) * n_out + n] = col[i] * suh_d[kb + i];
            }
        }
    }
    for (uint32_t k = 0; k < n_in; ++k) {
        double* row = w.data() + static_cast<std::size_t>(k) * n_out;
        for (uint32_t nb = 0; nb < n_out; nb += 128u) basalt_fwht128_double(row + nb);
        for (uint32_t n = 0; n < n_out; ++n) row[n] *= svh_d[n];
    }

    // Transpose [n_in, n_out] -> Smoothinfer [n_out, n_in] F16
    for (uint32_t n = 0; n < n_out; ++n) {
        for (uint32_t k = 0; k < n_in; ++k) {
            dst_f16[static_cast<std::size_t>(n) * n_in + k] =
                f32_to_f16(static_cast<float>(w[static_cast<std::size_t>(k) * n_out + n]));
        }
    }
    return Status::ok();
}

Status load_packed_experts_layout(const uint8_t* exp_data,
                                  std::size_t exp_bytes,
                                  const std::string& text,
                                  ModelArchive& archive,
                                  std::size_t& n_loaded) {
    std::istringstream iss(text);
    std::string line;

    uint32_t n_expert = archive.config.num_experts;
    bool is_v6 = false;
    bool is_v7 = false;

    struct ExpRec {
        uint32_t expert = 0;
        uint32_t gate_type = 0;
        uint32_t up_type = 0;
        uint32_t down_type = 0;
        uint64_t blob_bytes = 0;
    };
    struct LayerRec {
        uint32_t layer = 0;
        uint32_t gate_type = 0;
        uint32_t up_type = 0;
        uint32_t down_type = 0;
        uint64_t offset = 0;
        uint64_t blob_bytes = 0;
        std::vector<ExpRec> per_exp;  // populated by v8 `e` lines
    };
    std::vector<LayerRec> layers;

    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (line.find("experts v6") != std::string::npos) is_v6 = true;
            if (line.find("experts v7") != std::string::npos || line.find("experts v8") != std::string::npos) is_v7 = true;
            const auto pos = line.find("n_expert ");
            if (pos != std::string::npos) {
                const uint32_t parsed = static_cast<uint32_t>(std::strtoul(line.c_str() + pos + 9, nullptr, 10));
                if (parsed > 0) n_expert = parsed;
            }
            continue;
        }
        if (line.size() >= 2 && line[0] == 'e' && line[1] == ' ') {
            std::istringstream ls(line.substr(2));
            uint32_t lay = 0;
            ExpRec er{};
            if (ls >> lay >> er.expert >> er.gate_type >> er.down_type >> er.up_type >> er.blob_bytes) {
                for (auto& lr : layers) {
                    if (lr.layer == lay) {
                        lr.per_exp.push_back(er);
                        break;
                    }
                }
            }
            continue;
        }
        std::istringstream ls(line);
        LayerRec lr{};
        if (!(ls >> lr.layer >> lr.gate_type >> lr.down_type >> lr.offset >> lr.blob_bytes)) {
            continue;
        }
        if (is_v7) {
            if (!(ls >> lr.up_type)) lr.up_type = lr.gate_type;
        } else {
            lr.up_type = lr.gate_type;
        }
        layers.push_back(std::move(lr));
    }

    if (layers.empty() || n_expert == 0) return Status::ok();
    if (archive.config.num_experts == 0) archive.config.num_experts = n_expert;

    const uint32_t hidden = archive.config.hidden_size;
    if (hidden == 0) return Status::ok();

    for (const auto& lr : layers) {
        const uint32_t moe_ff = archive.config.layer_moe_ffn(lr.layer);
        if (moe_ff == 0) continue;

        // Basalt EXL3 experts (experts.layout v5 types 160 + 2*K: K=1..8, 1.5, 2.5, 3.5)
        // Blob layout: [gate trellis | up trellis | down trellis | suh_g svh_g suh_u svh_u suh_d svh_d]
        auto basalt_exl3_k2 = [](uint32_t tid, uint32_t& k2_out) noexcept -> bool {
            if (tid < 162u || tid > 176u) return false;
            const uint32_t k2 = tid - 160u;
            if ((k2 >= 2u && k2 <= 16u && (k2 % 2u == 0u)) || k2 == 3u || k2 == 5u || k2 == 7u) {
                k2_out = k2;
                return true;
            }
            return false;
        };
        uint32_t exl3_k2_g = 0, exl3_k2_u = 0, exl3_k2_d = 0;
        if (basalt_exl3_k2(lr.gate_type, exl3_k2_g) &&
            basalt_exl3_k2(lr.up_type, exl3_k2_u) &&
            basalt_exl3_k2(lr.down_type, exl3_k2_d)) {
            const std::size_t gu_f16_bytes = static_cast<std::size_t>(moe_ff) * hidden * sizeof(uint16_t);
            const std::size_t dn_f16_bytes = static_cast<std::size_t>(hidden) * moe_ff * sizeof(uint16_t);
            std::vector<uint8_t> g_buf(static_cast<std::size_t>(n_expert) * gu_f16_bytes);
            std::vector<uint8_t> u_buf(static_cast<std::size_t>(n_expert) * gu_f16_bytes);
            std::vector<uint8_t> d_buf(static_cast<std::size_t>(n_expert) * dn_f16_bytes);

            const std::size_t gb = (static_cast<std::size_t>(hidden) / 16u) * (static_cast<std::size_t>(moe_ff) / 16u) * (static_cast<std::size_t>(exl3_k2_g) * 16u);
            const std::size_t ub = (static_cast<std::size_t>(hidden) / 16u) * (static_cast<std::size_t>(moe_ff) / 16u) * (static_cast<std::size_t>(exl3_k2_u) * 16u);
            const std::size_t db = (static_cast<std::size_t>(moe_ff) / 16u) * (static_cast<std::size_t>(hidden) / 16u) * (static_cast<std::size_t>(exl3_k2_d) * 16u);
            const std::size_t ne2 = static_cast<std::size_t>(hidden) * 2u;
            const std::size_t nf2 = static_cast<std::size_t>(moe_ff) * 2u;
            const std::size_t need = gb + ub + db + 3u * (ne2 + nf2);
            if (lr.blob_bytes < need) {
                return Status::invalid_argument("Basalt EXL3 expert blob too small");
            }
            auto f16_vec_to_f32 = [](const uint8_t* p, uint32_t n) {
                std::vector<float> out(n);
                for (uint32_t i = 0; i < n; ++i) {
                    uint16_t h = 0;
                    std::memcpy(&h, p + static_cast<std::size_t>(i) * 2u, 2u);
                    out[i] = f16_to_f32(h);
                }
                return out;
            };
            uint64_t cur_off = lr.offset;
            for (uint32_t e = 0; e < n_expert; ++e) {
                if (cur_off > exp_bytes || lr.blob_bytes > exp_bytes - cur_off) {
                    return Status::invalid_argument("Basalt EXL3 expert blob out of bounds");
                }
                const uint8_t* p0 = exp_data + cur_off;
                const uint8_t* p_g = p0;
                const uint8_t* p_u = p_g + gb;
                const uint8_t* p_d = p_u + ub;
                const uint8_t* suh_g = p_d + db;
                const uint8_t* svh_g = suh_g + ne2;
                const uint8_t* suh_u = svh_g + nf2;
                const uint8_t* svh_u = suh_u + ne2;
                const uint8_t* suh_d = svh_u + nf2;
                const uint8_t* svh_d = suh_d + nf2;

                auto sg = f16_vec_to_f32(suh_g, hidden), vg = f16_vec_to_f32(svh_g, moe_ff);
                auto su = f16_vec_to_f32(suh_u, hidden), vu = f16_vec_to_f32(svh_u, moe_ff);
                auto sd = f16_vec_to_f32(suh_d, moe_ff), vd = f16_vec_to_f32(svh_d, hidden);
                Status st = decode_exl3_trellis_f16(
                    p_g, sg.data(), vg.data(), hidden, moe_ff, exl3_k2_g, /*output_major_tiles=*/true,
                    reinterpret_cast<uint16_t*>(g_buf.data() + static_cast<std::size_t>(e) * gu_f16_bytes));
                if (!st) return st;
                st = decode_exl3_trellis_f16(
                    p_u, su.data(), vu.data(), hidden, moe_ff, exl3_k2_u, /*output_major_tiles=*/true,
                    reinterpret_cast<uint16_t*>(u_buf.data() + static_cast<std::size_t>(e) * gu_f16_bytes));
                if (!st) return st;
                st = decode_exl3_trellis_f16(
                    p_d, sd.data(), vd.data(), moe_ff, hidden, exl3_k2_d, /*output_major_tiles=*/true,
                    reinterpret_cast<uint16_t*>(d_buf.data() + static_cast<std::size_t>(e) * dn_f16_bytes));
                if (!st) return st;
                cur_off += lr.blob_bytes;
            }
            const std::string bp = "blk." + std::to_string(lr.layer) + ".";
            auto push_exp = [&](const std::string& name, std::vector<int64_t> shape, std::vector<uint8_t>&& buf) {
                if (archive.find_tensor(name) != nullptr) return;
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
                WeightTensor wt;
                wt.name = name;
                wt.dtype = DType::F16;
                wt.shape = std::move(shape);
                wt.data = archive.owned_buffers.back()->data();
                wt.nbytes = archive.owned_buffers.back()->size();
                archive.tensors.emplace(wt.name, std::move(wt));
                ++n_loaded;
            };
            push_exp(bp + "ffn_gate_exps.weight", {static_cast<int64_t>(n_expert), static_cast<int64_t>(moe_ff), static_cast<int64_t>(hidden)}, std::move(g_buf));
            push_exp(bp + "ffn_up_exps.weight",   {static_cast<int64_t>(n_expert), static_cast<int64_t>(moe_ff), static_cast<int64_t>(hidden)}, std::move(u_buf));
            push_exp(bp + "ffn_down_exps.weight", {static_cast<int64_t>(n_expert), static_cast<int64_t>(hidden), static_cast<int64_t>(moe_ff)}, std::move(d_buf));
            continue;
        }

        // Basalt v8 STQ-Trellis (PAIR1 W16/W18, type IDs 192..227) per-expert variable-rate path
        uint32_t tmp_n = 0, tmp_w = 0;
        const bool is_stq_layer = basalt_is_pair1_type(lr.gate_type, tmp_n, tmp_w) ||
                                  basalt_is_pair1_type(lr.down_type, tmp_n, tmp_w);
        if (is_stq_layer) {
            const std::size_t gu_f16_bytes = static_cast<std::size_t>(moe_ff) * hidden * sizeof(uint16_t);
            const std::size_t dn_f16_bytes = static_cast<std::size_t>(hidden) * moe_ff * sizeof(uint16_t);
            std::vector<uint8_t> g_buf(static_cast<std::size_t>(n_expert) * gu_f16_bytes);
            std::vector<uint8_t> u_buf(static_cast<std::size_t>(n_expert) * gu_f16_bytes);
            std::vector<uint8_t> d_buf(static_cast<std::size_t>(n_expert) * dn_f16_bytes);

            uint64_t cur_off = lr.offset;
            for (uint32_t e = 0; e < n_expert; ++e) {
                uint32_t gt = lr.gate_type, ut = lr.up_type, dt = lr.down_type;
                uint64_t bb = lr.blob_bytes;
                if (e < lr.per_exp.size()) {
                    gt = lr.per_exp[e].gate_type;
                    ut = lr.per_exp[e].up_type;
                    dt = lr.per_exp[e].down_type;
                    bb = lr.per_exp[e].blob_bytes;
                }
                uint32_t ng = 0, wg = 16, nu = 0, wu = 16, nd = 0, wd = 16;
                if (!basalt_is_pair1_type(gt, ng, wg) ||
                    !basalt_is_pair1_type(ut, nu, wu) ||
                    !basalt_is_pair1_type(dt, nd, wd)) {
                    return Status::invalid_argument("Unsupported Basalt STQ expert type id");
                }
                const std::size_t gb = basalt_pair1_matrix_bytes(hidden, moe_ff, ng);
                const std::size_t ub = basalt_pair1_matrix_bytes(hidden, moe_ff, nu);
                const std::size_t db = basalt_pair1_matrix_bytes(moe_ff, hidden, nd);
                const std::size_t ne2 = static_cast<std::size_t>(hidden) * 2u;
                const std::size_t nf2 = static_cast<std::size_t>(moe_ff) * 2u;
                const std::size_t need = gb + ub + db + 3u * (ne2 + nf2);
                if (bb < need || cur_off > exp_bytes || bb > exp_bytes - cur_off) {
                    return Status::invalid_argument("Basalt STQ expert blob out of bounds");
                }
                const uint8_t* p0 = exp_data + cur_off;
                const uint8_t* p_g = p0;
                const uint8_t* p_u = p_g + gb;
                const uint8_t* p_d = p_u + ub;
                const uint8_t* suh_g = p_d + db;
                const uint8_t* svh_g = suh_g + ne2;
                const uint8_t* suh_u = svh_g + nf2;
                const uint8_t* svh_u = suh_u + ne2;
                const uint8_t* suh_d = svh_u + nf2;
                const uint8_t* svh_d = suh_d + nf2;

                Status st = decode_basalt_pair1_matrix(
                    p_g, suh_g, svh_g, hidden, moe_ff, ng, wg,
                    reinterpret_cast<uint16_t*>(g_buf.data() + static_cast<std::size_t>(e) * gu_f16_bytes));
                if (!st) return st;
                st = decode_basalt_pair1_matrix(
                    p_u, suh_u, svh_u, hidden, moe_ff, nu, wu,
                    reinterpret_cast<uint16_t*>(u_buf.data() + static_cast<std::size_t>(e) * gu_f16_bytes));
                if (!st) return st;
                st = decode_basalt_pair1_matrix(
                    p_d, suh_d, svh_d, moe_ff, hidden, nd, wd,
                    reinterpret_cast<uint16_t*>(d_buf.data() + static_cast<std::size_t>(e) * dn_f16_bytes));
                if (!st) return st;

                cur_off += bb;
            }

            const std::string bp = "blk." + std::to_string(lr.layer) + ".";
            auto push_exp = [&](const std::string& name, std::vector<int64_t> shape, std::vector<uint8_t>&& buf) {
                if (archive.find_tensor(name) != nullptr) return;
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
                WeightTensor wt;
                wt.name = name;
                wt.dtype = DType::F16;
                wt.shape = std::move(shape);
                wt.data = archive.owned_buffers.back()->data();
                wt.nbytes = archive.owned_buffers.back()->size();
                archive.tensors.emplace(wt.name, std::move(wt));
                ++n_loaded;
            };
            push_exp(bp + "ffn_gate_exps.weight", {static_cast<int64_t>(n_expert), static_cast<int64_t>(moe_ff), static_cast<int64_t>(hidden)}, std::move(g_buf));
            push_exp(bp + "ffn_up_exps.weight",   {static_cast<int64_t>(n_expert), static_cast<int64_t>(moe_ff), static_cast<int64_t>(hidden)}, std::move(u_buf));
            push_exp(bp + "ffn_down_exps.weight", {static_cast<int64_t>(n_expert), static_cast<int64_t>(hidden), static_cast<int64_t>(moe_ff)}, std::move(d_buf));
            continue;
        }

        const std::size_t gate_bytes = static_cast<std::size_t>(moe_ff) * ggml_type_nbytes(lr.gate_type, hidden);
        const std::size_t up_bytes   = static_cast<std::size_t>(moe_ff) * ggml_type_nbytes(lr.up_type, hidden);
        const std::size_t down_bytes = static_cast<std::size_t>(hidden) * ggml_type_nbytes(lr.down_type, moe_ff);
        const bool has_nvfp4_tail = is_v6 && (lr.gate_type == 40u || lr.up_type == 40u || lr.down_type == 40u) &&
                                    (lr.blob_bytes >= gate_bytes + up_bytes + down_bytes + 16u);

        if (gate_bytes + up_bytes + down_bytes > lr.blob_bytes) {
            return Status::invalid_argument("Basalt experts.layout blob_bytes smaller than gate+up+down at layer " +
                                            std::to_string(lr.layer));
        }
        const uint64_t total_layer_bytes = static_cast<uint64_t>(n_expert) * lr.blob_bytes;
        if (lr.offset > exp_bytes || total_layer_bytes > exp_bytes - lr.offset) {
            return Status::invalid_argument("Basalt experts layer " + std::to_string(lr.layer) + " extends past section");
        }

        auto extract_role = [&](const std::string& tname, uint32_t gtype,
                                std::size_t role_off, std::size_t role_bytes,
                                uint32_t rows, uint32_t cols, int tail_scale_idx) -> Status {
            if (archive.find_tensor(tname) != nullptr) return Status::ok();
            const std::vector<int64_t> shape = {
                static_cast<int64_t>(n_expert), static_cast<int64_t>(rows), static_cast<int64_t>(cols)
            };

            if (ggml_type_is_extended(gtype)) {
                DType out_dt = DType::F16;
                std::size_t per_exp_out = 0u;
                std::vector<uint8_t> stacked;
                std::vector<uint8_t> tmp_exp;
                for (uint32_t e = 0; e < n_expert; ++e) {
                    const uint8_t* blob = exp_data + lr.offset + static_cast<std::size_t>(e) * lr.blob_bytes;
                    float scale = 1.0f;
                    if (has_nvfp4_tail && gtype == 40u) {
                        float tail[4] = {1.0f, 1.0f, 1.0f, 0.0f};
                        std::memcpy(tail, blob + gate_bytes + up_bytes + down_bytes, 16);
                        scale = tail[tail_scale_idx];
                    }
                    Status st = decode_ggml_extended_tensor(
                        gtype, blob + role_off, {static_cast<int64_t>(rows), static_cast<int64_t>(cols)},
                        tmp_exp, out_dt, scale);
                    if (!st) return st;
                    if (e == 0u) {
                        per_exp_out = tmp_exp.size();
                        stacked.resize(static_cast<std::size_t>(n_expert) * per_exp_out);
                    }
                    if (tmp_exp.size() != per_exp_out) {
                        return Status::invalid_argument("Inconsistent extended expert decoded size");
                    }
                    std::memcpy(stacked.data() + static_cast<std::size_t>(e) * per_exp_out,
                                tmp_exp.data(), tmp_exp.size());
                }
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(stacked)));
                WeightTensor wt;
                wt.name = tname;
                wt.dtype = out_dt;
                wt.shape = shape;
                wt.data = archive.owned_buffers.back()->data();
                wt.nbytes = archive.owned_buffers.back()->size();
                archive.tensors.emplace(wt.name, std::move(wt));
                ++n_loaded;
                return Status::ok();
            }

            auto dt_or = ggml_type_to_dtype(gtype);
            if (!dt_or) return dt_or.status();
            std::vector<uint8_t> stacked(static_cast<std::size_t>(n_expert) * role_bytes);
            for (uint32_t e = 0; e < n_expert; ++e) {
                const uint8_t* blob = exp_data + lr.offset + static_cast<std::size_t>(e) * lr.blob_bytes;
                std::memcpy(stacked.data() + static_cast<std::size_t>(e) * role_bytes,
                            blob + role_off, role_bytes);
            }
            archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(stacked)));
            WeightTensor wt;
            wt.name = tname;
            wt.dtype = *dt_or;
            wt.shape = shape;
            wt.data = archive.owned_buffers.back()->data();
            wt.nbytes = archive.owned_buffers.back()->size();
            archive.tensors.emplace(wt.name, std::move(wt));
            ++n_loaded;
            return Status::ok();
        };

        const std::string bp = "blk." + std::to_string(lr.layer) + ".";
        Status st = extract_role(bp + "ffn_gate_exps.weight", lr.gate_type, 0, gate_bytes, moe_ff, hidden, 0);
        if (!st) return st;
        st = extract_role(bp + "ffn_up_exps.weight", lr.up_type, gate_bytes, up_bytes, moe_ff, hidden, 1);
        if (!st) return st;
        st = extract_role(bp + "ffn_down_exps.weight", lr.down_type, gate_bytes + up_bytes, down_bytes, hidden, moe_ff, 2);
        if (!st) return st;
    }
    return Status::ok();
}

// Loads Basalt dense STQ-Trellis (`stq` + `stq.layout`) section (`# stq dense pair1 v1`).
// Each non-comment line: <name> <type_id> <rows> <K> <rate_n> <trellis_bytes> <vec_bytes> <blob_bytes> <offset>
Status load_basalt_stq_dense(const SectionSlice& stq_sec,
                             const SectionSlice& lay_sec,
                             ModelArchive& archive,
                             std::size_t& out_count) {
    const std::string text(reinterpret_cast<const char*>(lay_sec.data), lay_sec.bytes);
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;

        std::istringstream ls(line);
        std::string name;
        uint32_t tid = 0, rows = 0, k = 0, rate_n = 0;
        uint64_t tb = 0, vb = 0, bb = 0, off = 0;
        if (!(ls >> name >> tid >> rows >> k >> rate_n >> tb >> vb >> bb >> off)) {
            return Status::invalid_argument("Malformed Basalt stq.layout entry: " + line);
        }
        uint32_t dec_n = 0, win = 0;
        if (!basalt_is_pair1_type(tid, dec_n, win) || dec_n != rate_n) {
            return Status::invalid_argument("Basalt stq.layout invalid PAIR1 type/rate for " + name);
        }
        const uint64_t exp_tb = basalt_pair1_matrix_bytes(k, rows, rate_n);
        const uint64_t exp_vb = 2ULL * (static_cast<uint64_t>(k) + static_cast<uint64_t>(rows));
        if (tb != exp_tb || vb != exp_vb || bb != tb + vb ||
            off > stq_sec.bytes || bb > stq_sec.bytes - off) {
            return Status::invalid_argument("Basalt stq.layout bounds/size mismatch for " + name);
        }
        const uint8_t* blob = stq_sec.data + off;
        std::vector<uint8_t> f16_buf(static_cast<std::size_t>(rows) * k * sizeof(uint16_t));
        Status dst = decode_basalt_pair1_matrix(
            blob,
            blob + tb,
            blob + tb + static_cast<std::size_t>(k) * 2u,
            k, rows, rate_n, win,
            reinterpret_cast<uint16_t*>(f16_buf.data()));
        if (!dst) return dst;

        archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(f16_buf)));
        WeightTensor wt;
        wt.name = name;
        wt.dtype = DType::F16;
        wt.shape = {static_cast<int64_t>(rows), static_cast<int64_t>(k)};
        wt.data = archive.owned_buffers.back()->data();
        wt.nbytes = archive.owned_buffers.back()->size();
        archive.tensors[name] = std::move(wt);
        ++out_count;
    }
    return Status::ok();
}

StatusOr<std::unique_ptr<ModelArchive>> load_basalt(const std::string& path) {
    auto mm0_or = MmapFile::open(path);
    if (!mm0_or) return mm0_or.status();

    auto archive = std::make_unique<ModelArchive>();
    archive->format = ModelFormat::Basalt;
    archive->source_path = path;
    archive->mapped_files.push_back(std::move(*mm0_or));

    const MmapFile& part0 = archive->mapped_files[0];
    if (part0.size() < kBasaltHeaderBytes) {
        return Status::invalid_argument("Truncated .basalt 64 KiB header: " + path);
    }

    BasaltFileHeader hdr{};
    std::memcpy(&hdr, part0.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, kBasaltMagic, sizeof(kBasaltMagic)) != 0) {
        return Status::invalid_argument("Invalid .basalt magic (expected BASALTMF): " + path);
    }
    if (hdr.version != kBasaltVersionV2 && hdr.version != kBasaltVersionV3) {
        return Status::unimplemented("Unsupported .basalt format version " + std::to_string(hdr.version));
    }
    if (hdr.part != 0u) {
        return Status::invalid_argument(path + ": not part 1 (pass the -01.basalt file)");
    }
    if (hdr.file_bytes != part0.size()) {
        return Status::invalid_argument("Truncated or mismatched .basalt file size: " + path);
    }
    if (hdr.n_sections > kBasaltMaxSections) {
        return Status::invalid_argument("Corrupt .basalt section count");
    }
    if (hdr.extra_parts >= kBasaltMaxParts) {
        return Status::invalid_argument("Corrupt .basalt extra_parts count");
    }
    const std::size_t table_end = sizeof(BasaltFileHeader) +
                                  static_cast<std::size_t>(hdr.n_sections) * sizeof(BasaltSectionEntry) +
                                  static_cast<std::size_t>(hdr.extra_parts) * sizeof(BasaltPartEntry);
    if (table_end > kBasaltHeaderBytes) {
        return Status::invalid_argument("Corrupt .basalt header table overflow");
    }

    std::vector<BasaltSectionEntry> entries(hdr.n_sections);
    if (hdr.n_sections > 0) {
        std::memcpy(entries.data(), part0.data() + sizeof(BasaltFileHeader),
                    entries.size() * sizeof(BasaltSectionEntry));
    }

    // Open and validate multi-part files (version 3 packs)
    const std::size_t parts_off = sizeof(BasaltFileHeader) + entries.size() * sizeof(BasaltSectionEntry);
    for (uint32_t p = 0; p < hdr.extra_parts; ++p) {
        BasaltPartEntry pe{};
        std::memcpy(&pe, part0.data() + parts_off + p * sizeof(BasaltPartEntry), sizeof(pe));
        auto ppath_or = basalt_part_path(path, p + 1u);
        if (!ppath_or) return ppath_or.status();
        if (!fs::exists(*ppath_or)) {
            return Status::not_found(*ppath_or + ": missing");
        }
        auto mmp_or = MmapFile::open(*ppath_or);
        if (!mmp_or) return mmp_or.status();
        if (mmp_or->size() < kBasaltHeaderBytes || mmp_or->size() != pe.bytes) {
            return Status::invalid_argument(*ppath_or + ": truncated");
        }
        BasaltFileHeader ph{};
        std::memcpy(&ph, mmp_or->data(), sizeof(ph));
        if (std::memcmp(ph.magic, kBasaltMagic, sizeof(kBasaltMagic)) != 0 ||
            ph.version != kBasaltVersionV3 || ph.part != static_cast<uint8_t>(p + 1u) ||
            std::memcmp(ph.pack_id, pe.pack_id, sizeof(pe.pack_id)) != 0) {
            return Status::invalid_argument(*ppath_or + ": not this pack");
        }
        archive->mapped_files.push_back(std::move(*mmp_or));
    }

    // Index all sections across mapped parts
    std::unordered_map<std::string, SectionSlice> sections;
    for (const auto& se : entries) {
        if (se.part >= archive->mapped_files.size()) {
            return Status::invalid_argument("Basalt section references missing part " + std::to_string(se.part));
        }
        const MmapFile& pm = archive->mapped_files[se.part];
        if (se.offset > pm.size() || se.bytes > pm.size() - se.offset) {
            return Status::invalid_argument("Basalt section extends past EOF");
        }
        const void* nul = std::memchr(se.name, '\0', sizeof(se.name));
        const std::size_t nlen = nul ? static_cast<std::size_t>(static_cast<const char*>(nul) - se.name) : sizeof(se.name);
        std::string sname(se.name, nlen);
        sections.emplace(std::move(sname), SectionSlice{pm.data() + se.offset, static_cast<std::size_t>(se.bytes)});
    }

    auto find_sec = [&](const std::string& name) -> const SectionSlice* {
        auto it = sections.find(name);
        return it == sections.end() ? nullptr : &it->second;
    };

    // ------------------------------------------------------------------
    // 1. Parse `meta` section (gguf_kv + gguf tensors)
    // ------------------------------------------------------------------
    const SectionSlice* meta_sec = find_sec("meta");
    if (!meta_sec || meta_sec->bytes == 0) {
        return Status::invalid_argument("Basalt pack missing required `meta` section: " + path);
    }
    auto meta_json_or = parse_json(std::string_view(reinterpret_cast<const char*>(meta_sec->data), meta_sec->bytes));
    if (!meta_json_or) return meta_json_or.status();
    if (!meta_json_or->is_object()) {
        return Status::invalid_argument("Basalt `meta` section is not a JSON object");
    }

    if (const auto* nm = meta_json_or->find("name"); nm && nm->is_string()) {
        archive->config.name = nm->as_string();
    }
    if (const auto* kv = meta_json_or->find("gguf_kv"); kv && kv->is_object()) {
        populate_config_from_gguf_json(*kv, archive->config, archive->tokenizer);
    }

    std::size_t n_gguf = 0, n_dense = 0, n_experts = 0;

    // ------------------------------------------------------------------
    // 2. Load `gguf` section tensors from `meta.tensors`
    //    (including Basalt-specific type 44 F8_E4M3 & type 45 NVFP4_PLANES!)
    // ------------------------------------------------------------------
    const SectionSlice* gguf_sec = find_sec("gguf");
    if (const auto* tensors_obj = meta_json_or->find("tensors"); tensors_obj && tensors_obj->is_object() && gguf_sec) {
        struct PendingBasaltTensor {
            std::string name;
            uint32_t gtype = 0;
            uint64_t off = 0;
            uint64_t nb = 0;
            std::vector<int64_t> shape;
        };
        std::vector<PendingBasaltTensor> deferred_planes;
        std::unordered_map<std::string, std::pair<const uint8_t*, std::size_t>> scale_tensors;

        for (const auto& [tname, tval] : tensors_obj->as_object()) {
            if (!tval.is_object()) continue;
            const auto* tid_v = tval.find("type_id");
            const auto* shp_v = tval.find("shape");
            const auto* off_v = tval.find("offset");
            const auto* byt_v = tval.find("bytes");
            if (!tid_v || !shp_v || !off_v || !byt_v || !shp_v->is_array()) continue;

            const uint32_t gtype = static_cast<uint32_t>(tid_v->as_int());
            const uint64_t off = static_cast<uint64_t>(off_v->as_int());
            const uint64_t nb  = static_cast<uint64_t>(byt_v->as_int());
            if (off > gguf_sec->bytes || nb > gguf_sec->bytes - off) {
                return Status::invalid_argument("Basalt gguf tensor '" + tname + "' extends past `gguf` section");
            }

            std::vector<int64_t> ggml_dims;
            for (const auto& dv : shp_v->as_array()) ggml_dims.push_back(dv.as_int());
            while (ggml_dims.size() > 1 && ggml_dims.back() == 1) ggml_dims.pop_back();
            std::vector<int64_t> shape(ggml_dims.rbegin(), ggml_dims.rend());

            if (gtype == 0u && tname.ends_with(".scale")) {
                scale_tensors.emplace(tname, std::make_pair(gguf_sec->data + off, static_cast<std::size_t>(nb)));
            }
            if (gtype == 44u || gtype == 45u) {
                deferred_planes.push_back({tname, gtype, off, nb, std::move(shape)});
                continue;
            }

            WeightTensor wt;
            wt.name = tname;
            wt.shape = std::move(shape);
            if (ggml_type_is_extended(gtype)) {
                std::vector<uint8_t> decoded;
                DType out_dt = DType::F16;
                Status st = decode_ggml_extended_tensor(gtype, gguf_sec->data + off, wt.shape, decoded, out_dt);
                if (!st) return st;
                archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(decoded)));
                wt.dtype = out_dt;
                wt.data = archive->owned_buffers.back()->data();
                wt.nbytes = archive->owned_buffers.back()->size();
            } else {
                auto dt_or = ggml_type_to_dtype(gtype);
                if (!dt_or) return dt_or.status();
                wt.dtype = *dt_or;
                const uint8_t* raw_p = gguf_sec->data + off;
                const std::size_t nbs = static_cast<std::size_t>(nb);
                const std::size_t req_align = (wt.dtype == DType::F32 || wt.dtype == DType::I32) ? 4u
                                            : (wt.dtype == DType::F16 || wt.dtype == DType::BF16) ? 2u : 1u;
                if ((reinterpret_cast<std::uintptr_t>(raw_p) & (req_align - 1u)) != 0u && nbs > 0u) {
                    archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(raw_p, raw_p + nbs));
                    wt.data = archive->owned_buffers.back()->data();
                } else {
                    wt.data = raw_p;
                }
                wt.nbytes = nbs;
            }
            archive->tensors.emplace(wt.name, std::move(wt));
            ++n_gguf;
        }

        auto find_scale = [&](const std::string& tname) -> const std::pair<const uint8_t*, std::size_t>* {
            if (auto it = scale_tensors.find(tname + ".scale"); it != scale_tensors.end()) return &it->second;
            if (tname.ends_with(".weight")) {
                const std::string alt = tname.substr(0, tname.size() - 7) + ".scale";
                if (auto it = scale_tensors.find(alt); it != scale_tensors.end()) return &it->second;
            }
            return nullptr;
        };

        for (auto& pt : deferred_planes) {
            if (pt.shape.size() < 2) {
                return Status::invalid_argument("Basalt type 44/45 tensor requires rank >= 2: " + pt.name);
            }
            const std::size_t cols = static_cast<std::size_t>(pt.shape.back());
            std::size_t rows = 1;
            for (std::size_t i = 0; i + 1 < pt.shape.size(); ++i) rows *= static_cast<std::size_t>(pt.shape[i]);
            const auto* sc_pair = find_scale(pt.name);

            std::vector<uint8_t> f16_buf(rows * cols * sizeof(uint16_t));
            auto* dst16 = reinterpret_cast<uint16_t*>(f16_buf.data());
            const uint8_t* raw = gguf_sec->data + pt.off;

            if (pt.gtype == 44u) {
                // Basalt F8_E4M3 (type 44): 1B E4M3 codes * companion F32 scalar or per-row scale
                if (pt.nb < rows * cols) {
                    return Status::invalid_argument("Basalt F8_E4M3 tensor truncated: " + pt.name);
                }
                const bool per_row = (sc_pair != nullptr && sc_pair->second >= rows * sizeof(float));
                float scalar_sc = 1.0f;
                if (sc_pair != nullptr && !per_row && sc_pair->second >= sizeof(float)) {
                    std::memcpy(&scalar_sc, sc_pair->first, sizeof(float));
                }
                for (std::size_t r = 0; r < rows; ++r) {
                    float rs = scalar_sc;
                    if (per_row) std::memcpy(&rs, sc_pair->first + r * sizeof(float), sizeof(float));
                    for (std::size_t c = 0; c < cols; ++c) {
                        const uint8_t q = raw[r * cols + c];
                        const float v = ((q & 0x7Fu) == 0x7Fu) ? 0.0f : fp8_e4m3_to_f32(q);
                        dst16[r * cols + c] = f32_to_f16(v * rs);
                    }
                }
            } else {
                // Basalt NVFP4_PLANES (type 45):
                //   codes: [rows * cols / 2] interleaved E2M1 nibbles
                //   scales: [rows * cols / 16] 512B-tiled (128 rows x 4 groups) UE4M3 scales
                //   scale_idx = ((r / 128) * (cols / 64) + g / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + g % 4
                if ((rows % 128u) != 0u || (cols % 64u) != 0u) {
                    return Status::invalid_argument("Basalt NVFP4_PLANES requires rows%128==0 and cols%64==0: " + pt.name);
                }
                const std::size_t code_bytes = rows * (cols / 2u);
                const std::size_t scale_bytes = rows * (cols / 16u);
                if (pt.nb < code_bytes + scale_bytes) {
                    return Status::invalid_argument("Basalt NVFP4_PLANES tensor truncated: " + pt.name);
                }
                float tscale = 1.0f;
                if (sc_pair != nullptr && sc_pair->second >= sizeof(float)) {
                    std::memcpy(&tscale, sc_pair->first, sizeof(float));
                }
                const uint8_t* codes = raw;
                const uint8_t* scales = raw + code_bytes;
                const std::size_t col_tiles = cols / 64u;
                for (std::size_t r = 0; r < rows; ++r) {
                    const std::size_t rt = r / 128u;
                    const std::size_t r128 = r % 128u;
                    const std::size_t tile_row_off = (r128 % 32u) * 16u + (r128 / 32u) * 4u;
                    const uint8_t* crow = codes + r * (cols / 2u);
                    for (std::size_t g = 0; g < cols / 16u; ++g) {
                        const std::size_t s_idx = (rt * col_tiles + (g / 4u)) * 512u + tile_row_off + (g % 4u);
                        const uint8_t sb = scales[s_idx] & 0x7Fu;
                        const float sc = (sb == 0u || sb == 0x7Fu) ? 0.0f : (fp8_e4m3_to_f32(sb) * tscale);
                        for (std::size_t j = 0; j < 8u; ++j) {
                            const uint8_t pk = crow[g * 8u + j];
                            dst16[r * cols + g * 16u + 2u * j]     = f32_to_f16(fp4_e2m1_to_f32(pk & 0x0Fu) * sc);
                            dst16[r * cols + g * 16u + 2u * j + 1u] = f32_to_f16(fp4_e2m1_to_f32(pk >> 4) * sc);
                        }
                    }
                }
            }

            archive->owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(f16_buf)));
            WeightTensor wt;
            wt.name = pt.name;
            wt.dtype = DType::F16;
            wt.shape = std::move(pt.shape);
            wt.data = archive->owned_buffers.back()->data();
            wt.nbytes = archive->owned_buffers.back()->size();
            archive->tensors[wt.name] = std::move(wt);
            archive->tensors.erase(pt.name + ".scale");
            if (pt.name.ends_with(".weight")) {
                archive->tensors.erase(pt.name.substr(0, pt.name.size() - 7) + ".scale");
            }
            ++n_gguf;
        }
    }

    // ------------------------------------------------------------------
    // 3. Load `dense` + `dense.index` section
    // ------------------------------------------------------------------
    if (const SectionSlice* dense_sec = find_sec("dense"), *idx_sec = find_sec("dense.index");
        dense_sec && idx_sec) {
        Status st = load_basalt_dense(*dense_sec, *idx_sec, *archive, n_dense);
        if (!st) return st;
    }

    // ------------------------------------------------------------------
    // 3b. Load dense STQ-Trellis (`stq` + `stq.layout`) section
    // ------------------------------------------------------------------
    if (const SectionSlice* stq_sec = find_sec("stq"), *stq_lay = find_sec("stq.layout");
        stq_sec && stq_lay) {
        Status st = load_basalt_stq_dense(*stq_sec, *stq_lay, *archive, n_dense);
        if (!st) return st;
    }

    // ------------------------------------------------------------------
    // 4. Load `experts` + `experts.layout` section
    // ------------------------------------------------------------------
    if (const SectionSlice* exp_sec = find_sec("experts"), *lay_sec = find_sec("experts.layout");
        exp_sec && lay_sec) {
        Status st = load_basalt_experts(*exp_sec, *lay_sec, *archive, n_experts);
        if (!st) return st;
    }

    // ------------------------------------------------------------------
    // 4b. Load embedded `vision/mmproj` GGUF section if present (enables --mmproj model.basalt)
    // ------------------------------------------------------------------
    if (const SectionSlice* vsec = find_sec("vision/mmproj"); vsec && vsec->bytes >= 24u) {
        Status vst = load_gguf_section_into_archive(vsec->data, vsec->bytes, path + "#vision/mmproj", *archive);
        if (!vst) {
            SI_LOG_WARN("Basalt embedded vision/mmproj GGUF parse skipped: %s", vst.to_string().c_str());
        }
    }

    // ------------------------------------------------------------------
    // 5. Load embedded `tokenizer/*` sections (fallback / override chat template)
    // ------------------------------------------------------------------
    if (const SectionSlice* tj = find_sec("tokenizer/tokenizer.json"); tj && tj->bytes > 0) {
        if (archive->tokenizer.vocab.empty()) {
            auto j = parse_json(std::string_view(reinterpret_cast<const char*>(tj->data), tj->bytes));
            if (j) parse_hf_tokenizer_json(*j, archive->tokenizer);
        }
    }
    if (const SectionSlice* tk = find_sec("tokenizer/tekken.json"); tk && tk->bytes > 0) {
        if (archive->tokenizer.vocab.empty()) {
            auto j = parse_json(std::string_view(reinterpret_cast<const char*>(tk->data), tk->bytes));
            if (j) parse_tekken_json(*j, archive->tokenizer);
        }
    }
    if (const SectionSlice* tm = find_sec("tokenizer/tokenizer.model"); tm && tm->bytes > 0) {
        if (archive->tokenizer.vocab.empty()) {
            parse_sentencepiece_model(tm->data, tm->bytes, archive->tokenizer);
        }
    }
    if (const SectionSlice* vj_sec = find_sec("tokenizer/vocab.json"); vj_sec && vj_sec->bytes > 0) {
        if (archive->tokenizer.vocab.empty()) {
            auto vj = parse_json(std::string_view(reinterpret_cast<const char*>(vj_sec->data), vj_sec->bytes));
            std::string_view msv;
            if (const SectionSlice* m_sec = find_sec("tokenizer/merges.txt"); m_sec && m_sec->bytes > 0) {
                msv = std::string_view(reinterpret_cast<const char*>(m_sec->data), m_sec->bytes);
            }
            if (vj) parse_vocab_merges(*vj, msv, archive->tokenizer);
        }
    }
    if (const SectionSlice* ct = find_sec("tokenizer/chat_template.jinja"); ct && ct->bytes > 0) {
        archive->tokenizer.chat_template.assign(reinterpret_cast<const char*>(ct->data), ct->bytes);
    } else if (const SectionSlice* tc = find_sec("tokenizer/tokenizer_config.json"); tc && tc->bytes > 0) {
        auto j = parse_json(std::string_view(reinterpret_cast<const char*>(tc->data), tc->bytes));
        if (j && j->is_object()) {
            if (const auto* cts = j->find("chat_template")) {
                if (cts->is_string()) {
                    archive->tokenizer.chat_template = cts->as_string();
                } else if (cts->is_array()) {
                    std::string first_tmpl;
                    for (const auto& ent : cts->as_array()) {
                        if (!ent.is_object()) continue;
                        const auto* tv = ent.find("template");
                        if (!tv || !tv->is_string()) continue;
                        if (first_tmpl.empty()) first_tmpl = tv->as_string();
                        const auto* nv = ent.find("name");
                        if (nv && nv->is_string() && nv->as_string() == "default") {
                            archive->tokenizer.chat_template = tv->as_string();
                            break;
                        }
                    }
                    if (archive->tokenizer.chat_template.empty() && !first_tmpl.empty()) {
                        archive->tokenizer.chat_template = std::move(first_tmpl);
                    }
                }
            }
            if (const auto* ab = j->find("add_bos_token"); ab && ab->is_bool()) {
                archive->tokenizer.add_bos = ab->as_bool();
            }
        }
    }

    if (archive->tokenizer.vocab.empty()) {
        load_sibling_tokenizer(fs::path(path).parent_path().string(), archive->tokenizer, archive->config);
    }

    // Finalize flags from loaded tensors
    ModelConfig& cfg = archive->config;
    cfg.has_qk_norm = (archive->find_tensor("blk.0.attn_q_norm.weight") != nullptr) ||
                      (archive->find_tensor("model.layers.0.self_attn.q_norm.weight") != nullptr);
    cfg.has_qkv_bias = (archive->find_tensor("blk.0.attn_q.bias") != nullptr) ||
                       (archive->find_tensor("model.layers.0.self_attn.q_proj.bias") != nullptr);
    cfg.tie_word_embeddings = (archive->find_tensor("output.weight") == nullptr &&
                               archive->find_tensor("lm_head.weight") == nullptr &&
                               archive->find_tensor("language_model.lm_head.weight") == nullptr);
    if (cfg.vocab_size == 0) {
        if (const auto* emb = archive->find_tensor("token_embd.weight"); emb && !emb->shape.empty()) {
            cfg.vocab_size = static_cast<uint32_t>(emb->shape[0]);
        } else if (!archive->tokenizer.vocab.empty()) {
            cfg.vocab_size = static_cast<uint32_t>(archive->tokenizer.vocab.size());
        }
    }
    if (cfg.name.empty()) cfg.name = fs::path(path).stem().string();

    SI_LOG_INFO("Loaded Basalt v%u '%s' (%zu part%s): arch=%s layers=%u hidden=%u vocab=%u tensors=%zu (gguf=%zu dense=%zu exps=%zu, %.1f MiB)",
                hdr.version, path.c_str(), archive->mapped_files.size(),
                archive->mapped_files.size() == 1 ? "" : "s",
                cfg.arch.c_str(), cfg.num_layers, cfg.hidden_size, cfg.vocab_size,
                archive->tensors.size(), n_gguf, n_dense, n_experts,
                static_cast<double>(archive->total_weight_bytes()) / (1024.0 * 1024.0));
    return archive;
}

} // namespace si
