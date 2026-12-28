#include "runtime/vision.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef SI_HAVE_ZLIB
#include <zlib.h>
#endif

#include "core/log.h"
#include "model/gguf.h"
#include "model/rad.h"
#include "model/safetensors.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

constexpr float kSqrt2OverPi = 0.7978845608028654f;
constexpr float kInvSqrt2 = 0.7071067811865475244f;

inline float gelu_tanh_f32(float x) noexcept {
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float gelu_exact_f32(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

void layer_norm_f32(const float* x, const std::vector<float>& w, const std::vector<float>& b,
                    float* y, uint32_t rows, uint32_t cols, float eps) noexcept {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * cols;
        float* yr = y + static_cast<std::size_t>(r) * cols;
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
            if (!w.empty()) v *= w[c];
            if (!b.empty()) v += b[c];
            yr[c] = v;
        }
    }
}

void rms_norm_f32(const float* x, const std::vector<float>& w,
                  float* y, uint32_t rows, uint32_t cols, float eps) noexcept {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * cols;
        float* yr = y + static_cast<std::size_t>(r) * cols;
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) ss += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(cols) + static_cast<double>(eps)));
        for (uint32_t c = 0; c < cols; ++c) {
            yr[c] = xr[c] * inv * (w.empty() ? 1.0f : w[c]);
        }
    }
}

// ============================================================================
// Dependency-free Base64 + PNG (zlib) + Baseline JPEG + BMP + PPM Decoders
// ============================================================================

StatusOr<std::vector<uint8_t>> decode_base64_bytes(std::string_view input) {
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
    std::vector<uint8_t> out;
    out.reserve((input.size() * 3u) / 4u + 4u);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : input) {
        if (std::isspace(ch)) continue;
        const int8_t v = kDec[ch];
        if (v == -2) break;  // '=' padding
        if (v < 0) return Status::invalid_argument("Invalid base64 character in image payload");
        acc = (acc << 6u) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

inline uint32_t rd_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |  static_cast<uint32_t>(p[3]);
}
inline uint16_t rd_be16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint32_t>(p[0]) << 8) | p[1]);
}
inline uint16_t rd_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0] | (static_cast<uint32_t>(p[1]) << 8));
}
inline uint32_t rd_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

StatusOr<RgbImage> decode_ppm_memory(std::span<const uint8_t> bytes) {
    std::size_t pos = 0;
    auto next_tok = [&]() -> std::string {
        std::string tok;
        while (pos < bytes.size()) {
            const char c = static_cast<char>(bytes[pos++]);
            if (c == '#') {
                while (pos < bytes.size() && bytes[pos] != '\n') ++pos;
                continue;
            }
            if (std::isspace(static_cast<unsigned char>(c))) {
                if (!tok.empty()) break;
                continue;
            }
            tok.push_back(c);
        }
        return tok;
    };
    const std::string magic = next_tok();
    if (magic != "P6" && magic != "P3") {
        return Status::invalid_argument("Unsupported PPM format '" + magic + "'");
    }
    const std::string ws = next_tok(), hs = next_tok(), ms = next_tok();
    if (ws.empty() || hs.empty() || ms.empty()) return Status::invalid_argument("Truncated PPM header");
    const uint32_t w = static_cast<uint32_t>(std::stoul(ws));
    const uint32_t h = static_cast<uint32_t>(std::stoul(hs));
    const uint32_t maxv = static_cast<uint32_t>(std::stoul(ms));
    if (w == 0 || h == 0 || w > 16384 || h > 16384 || maxv == 0) {
        return Status::invalid_argument("Invalid PPM dimensions");
    }
    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<std::size_t>(w) * h * 3u);
    const float inv_max = 1.0f / static_cast<float>(maxv);
    if (magic == "P6") {
        if (bytes.size() - pos < img.rgb.size()) return Status::invalid_argument("Truncated P6 PPM pixel data");
        for (std::size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = static_cast<float>(bytes[pos + i]) * inv_max;
    } else {
        for (std::size_t i = 0; i < img.rgb.size(); ++i) {
            const std::string v = next_tok();
            if (v.empty()) return Status::invalid_argument("Truncated P3 PPM pixel data");
            img.rgb[i] = static_cast<float>(std::stoul(v)) * inv_max;
        }
    }
    return img;
}

StatusOr<RgbImage> decode_bmp_memory(std::span<const uint8_t> buf) {
    if (buf.size() < 54 || buf[0] != 'B' || buf[1] != 'M') {
        return Status::invalid_argument("Invalid or truncated BMP data");
    }
    const uint32_t pixel_off = rd_le32(buf.data() + 10);
    const uint32_t dib_size = rd_le32(buf.data() + 14);
    if (dib_size < 40 || pixel_off > buf.size()) return Status::invalid_argument("Unsupported BMP DIB header");
    const int32_t raw_w = static_cast<int32_t>(rd_le32(buf.data() + 18));
    const int32_t raw_h = static_cast<int32_t>(rd_le32(buf.data() + 22));
    const uint16_t planes = rd_le16(buf.data() + 26);
    const uint16_t bpp = rd_le16(buf.data() + 28);
    const uint32_t compression = rd_le32(buf.data() + 30);
    if (planes != 1 || raw_w <= 0 || raw_h == 0 || raw_w > 16384 ||
        std::abs(static_cast<int64_t>(raw_h)) > 16384) {
        return Status::invalid_argument("Invalid BMP dimensions");
    }
    if ((bpp != 24 && bpp != 32) || (compression != 0 && !(compression == 3 && bpp == 32))) {
        return Status::invalid_argument("Unsupported BMP format (only uncompressed 24/32-bit supported)");
    }
    uint32_t r_shift = 16u, g_shift = 8u, b_shift = 0u;
    if (compression == 3) {
        if (buf.size() < 66) return Status::invalid_argument("Truncated BITFIELDS BMP header");
        auto mask_to_shift = [](uint32_t m, uint32_t& shift) -> bool {
            if (m == 0x000000FFu) { shift = 0u; return true; }
            if (m == 0x0000FF00u) { shift = 8u; return true; }
            if (m == 0x00FF0000u) { shift = 16u; return true; }
            if (m == 0xFF000000u) { shift = 24u; return true; }
            return false;
        };
        if (!mask_to_shift(rd_le32(buf.data() + 54), r_shift) ||
            !mask_to_shift(rd_le32(buf.data() + 58), g_shift) ||
            !mask_to_shift(rd_le32(buf.data() + 62), b_shift)) {
            return Status::invalid_argument("Unsupported BMP BITFIELDS channel masks");
        }
    }
    const uint32_t w = static_cast<uint32_t>(raw_w);
    const bool top_down = (raw_h < 0);
    const uint32_t h = static_cast<uint32_t>(top_down ? -static_cast<int64_t>(raw_h) : raw_h);
    const std::size_t bytes_per_px = bpp / 8u;
    const std::size_t row_stride = (static_cast<std::size_t>(w) * bytes_per_px + 3u) & ~static_cast<std::size_t>(3u);
    if (static_cast<std::size_t>(pixel_off) + row_stride * h > buf.size()) {
        return Status::invalid_argument("Truncated BMP pixel data");
    }
    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<std::size_t>(w) * h * 3u);
    constexpr float inv255 = 1.0f / 255.0f;
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t src_y = top_down ? y : (h - 1u - y);
        const uint8_t* row = buf.data() + pixel_off + static_cast<std::size_t>(src_y) * row_stride;
        float* dst = img.rgb.data() + static_cast<std::size_t>(y) * w * 3u;
        if (bpp == 24) {
            for (uint32_t x = 0; x < w; ++x) {
                const uint8_t* px = row + static_cast<std::size_t>(x) * 3u;
                dst[static_cast<std::size_t>(x) * 3u + 0u] = static_cast<float>(px[2]) * inv255;
                dst[static_cast<std::size_t>(x) * 3u + 1u] = static_cast<float>(px[1]) * inv255;
                dst[static_cast<std::size_t>(x) * 3u + 2u] = static_cast<float>(px[0]) * inv255;
            }
        } else {
            for (uint32_t x = 0; x < w; ++x) {
                const uint32_t v = rd_le32(row + static_cast<std::size_t>(x) * 4u);
                dst[static_cast<std::size_t>(x) * 3u + 0u] = static_cast<float>((v >> r_shift) & 0xFFu) * inv255;
                dst[static_cast<std::size_t>(x) * 3u + 1u] = static_cast<float>((v >> g_shift) & 0xFFu) * inv255;
                dst[static_cast<std::size_t>(x) * 3u + 2u] = static_cast<float>((v >> b_shift) & 0xFFu) * inv255;
            }
        }
    }
    return img;
}

StatusOr<RgbImage> decode_png_memory(std::span<const uint8_t> buf) {
#ifndef SI_HAVE_ZLIB
    (void)buf;
    return Status::unimplemented("PNG decoding requires zlib (SI_HAVE_ZLIB=1)");
#else
    static constexpr uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (buf.size() < 33 || std::memcmp(buf.data(), kSig, 8) != 0) {
        return Status::invalid_argument("Invalid PNG signature");
    }
    uint32_t w = 0, h = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    bool have_ihdr = false;
    std::vector<uint8_t> palette;
    std::vector<uint8_t> trns;
    std::vector<uint8_t> idat;

    std::size_t pos = 8;
    while (pos + 12 <= buf.size()) {
        const uint32_t clen = rd_be32(buf.data() + pos);
        const char* ctype = reinterpret_cast<const char*>(buf.data() + pos + 4);
        pos += 8;
        if (pos + clen + 4 > buf.size()) return Status::invalid_argument("Truncated PNG chunk");
        const uint8_t* cdata = buf.data() + pos;
        if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
            w = rd_be32(cdata);
            h = rd_be32(cdata + 4);
            bit_depth = cdata[8];
            color_type = cdata[9];
            interlace = cdata[12];
            have_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            palette.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "tRNS", 4) == 0) {
            trns.assign(cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += clen + 4;
    }
    if (!have_ihdr || w == 0 || h == 0 || w > 16384 || h > 16384) {
        return Status::invalid_argument("Invalid or missing PNG IHDR");
    }
    if (interlace != 0) return Status::unimplemented("Interlaced (Adam7) PNG is not supported");
    if (bit_depth != 8 && bit_depth != 16) {
        return Status::unimplemented("Unsupported PNG bit depth (expected 8 or 16)");
    }
    uint32_t spp = 0;
    if (color_type == 0) spp = 1;       // Gray
    else if (color_type == 2) spp = 3;  // RGB
    else if (color_type == 3) spp = 1;  // Indexed
    else if (color_type == 4) spp = 2;  // Gray+Alpha
    else if (color_type == 6) spp = 4;  // RGBA
    else return Status::invalid_argument("Unsupported PNG color type");
    if (color_type == 3 && (bit_depth != 8 || palette.empty())) {
        return Status::invalid_argument("Invalid indexed PNG palette");
    }

    const std::size_t bpp = static_cast<std::size_t>(spp) * (bit_depth / 8u);
    const std::size_t stride = static_cast<std::size_t>(w) * bpp;
    const std::size_t raw_size = (stride + 1u) * h;
    std::vector<uint8_t> raw(raw_size);

    z_stream zs{};
    zs.next_in = idat.data();
    zs.avail_in = static_cast<uInt>(idat.size());
    zs.next_out = raw.data();
    zs.avail_out = static_cast<uInt>(raw.size());
    if (inflateInit(&zs) != Z_OK) return Status::internal("zlib inflateInit failed for PNG");
    const int zret = inflate(&zs, Z_FINISH);
    inflateEnd(&zs);
    if (zret != Z_STREAM_END && zs.total_out < raw_size) {
        return Status::invalid_argument("Corrupt or truncated PNG IDAT zlib stream");
    }

    auto paeth = [](int a, int b, int c) noexcept -> int {
        const int p = a + b - c;
        const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
        if (pa <= pb && pa <= pc) return a;
        return (pb <= pc) ? b : c;
    };

    std::vector<uint8_t> recon(stride * h, 0);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* src = raw.data() + static_cast<std::size_t>(y) * (stride + 1u);
        const uint8_t filter = src[0];
        const uint8_t* in = src + 1u;
        uint8_t* cur = recon.data() + static_cast<std::size_t>(y) * stride;
        const uint8_t* prev = (y > 0) ? (recon.data() + static_cast<std::size_t>(y - 1u) * stride) : nullptr;
        for (std::size_t i = 0; i < stride; ++i) {
            const int a = (i >= bpp) ? cur[i - bpp] : 0;
            const int b = prev ? prev[i] : 0;
            const int c = (prev && i >= bpp) ? prev[i - bpp] : 0;
            int val = in[i];
            if (filter == 1) val += a;
            else if (filter == 2) val += b;
            else if (filter == 3) val += (a + b) >> 1;
            else if (filter == 4) val += paeth(a, b, c);
            else if (filter != 0) return Status::invalid_argument("Invalid PNG scanline filter");
            cur[i] = static_cast<uint8_t>(val & 0xFF);
        }
    }

    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<std::size_t>(w) * h * 3u);
    const float inv = (bit_depth == 16) ? (1.0f / 65535.0f) : (1.0f / 255.0f);
    auto sample = [&](const uint8_t* p, uint32_t ch) noexcept -> float {
        if (bit_depth == 16) return static_cast<float>(rd_be16(p + ch * 2u)) * inv;
        return static_cast<float>(p[ch]) * inv;
    };
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = recon.data() + static_cast<std::size_t>(y) * stride;
        float* dst = img.rgb.data() + static_cast<std::size_t>(y) * w * 3u;
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t* px = row + static_cast<std::size_t>(x) * bpp;
            float r = 0, g = 0, b = 0;
            if (color_type == 0) {
                r = g = b = sample(px, 0);
            } else if (color_type == 2) {
                r = sample(px, 0); g = sample(px, 1); b = sample(px, 2);
            } else if (color_type == 3) {
                const std::size_t idx = px[0];
                if (idx * 3u + 2u < palette.size()) {
                    r = static_cast<float>(palette[idx * 3u + 0u]) / 255.0f;
                    g = static_cast<float>(palette[idx * 3u + 1u]) / 255.0f;
                    b = static_cast<float>(palette[idx * 3u + 2u]) / 255.0f;
                    if (idx < trns.size()) {
                        const float a = static_cast<float>(trns[idx]) / 255.0f;
                        r = r * a + (1.0f - a); g = g * a + (1.0f - a); b = b * a + (1.0f - a);
                    }
                }
            } else if (color_type == 4) {
                const float lum = sample(px, 0), a = sample(px, 1);
                r = g = b = lum * a + (1.0f - a);
            } else if (color_type == 6) {
                const float a = sample(px, 3);
                r = sample(px, 0) * a + (1.0f - a);
                g = sample(px, 1) * a + (1.0f - a);
                b = sample(px, 2) * a + (1.0f - a);
            }
            dst[static_cast<std::size_t>(x) * 3u + 0u] = r;
            dst[static_cast<std::size_t>(x) * 3u + 1u] = g;
            dst[static_cast<std::size_t>(x) * 3u + 2u] = b;
        }
    }
    return img;
#endif
}

// Self-contained baseline JPEG decoder (SOF0/SOF1, DQT, DHT, DRI, SOS, 4:4:4/4:2:2/4:2:0/Gray, 8x8 IDCT).
StatusOr<RgbImage> decode_jpeg_memory(std::span<const uint8_t> buf) {
    if (buf.size() < 4 || buf[0] != 0xFF || buf[1] != 0xD8) {
        return Status::invalid_argument("Invalid JPEG SOI marker");
    }
    static constexpr uint8_t kZigzag[64] = {
         0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    };

    struct HuffTable {
        bool valid = false;
        int max_code[17]{};
        int val_offset[17]{};
        uint8_t vals[256]{};
        int total = 0;
    };
    struct CompInfo {
        uint8_t id = 0, h_samp = 1, v_samp = 1, q_id = 0;
        uint8_t dc_id = 0, ac_id = 0;
        int dc_pred = 0;
        std::vector<float> plane;  // [plane_h * plane_w]
        uint32_t plane_w = 0, plane_h = 0;
    };

    uint16_t qtab[4][64]{};
    bool qtab_ok[4]{};
    HuffTable huff_dc[4]{}, huff_ac[4]{};
    CompInfo comps[4]{};
    uint32_t width = 0, height = 0, n_comp = 0;
    uint32_t max_h = 1, max_v = 1, restart_interval = 0;
    bool have_sof = false;

    std::size_t pos = 2;
    while (pos + 2 <= buf.size()) {
        if (buf[pos] != 0xFF) { ++pos; continue; }
        while (pos < buf.size() && buf[pos] == 0xFF) ++pos;
        if (pos >= buf.size()) break;
        const uint8_t marker = buf[pos++];
        if (marker == 0xD9) break;  // EOI
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > buf.size()) return Status::invalid_argument("Truncated JPEG marker length");
        const uint16_t seg_len = rd_be16(buf.data() + pos);
        if (seg_len < 2 || pos + seg_len > buf.size()) return Status::invalid_argument("Invalid JPEG segment length");
        const uint8_t* seg = buf.data() + pos + 2;
        const std::size_t slen = seg_len - 2;
        pos += seg_len;

        if (marker == 0xDB) {  // DQT
            std::size_t qoff = 0;
            while (qoff < slen) {
                const uint8_t pq_tq = seg[qoff++];
                const uint8_t pq = pq_tq >> 4;
                const uint8_t tq = pq_tq & 0x0F;
                if (tq >= 4 || (pq != 0 && pq != 1)) return Status::invalid_argument("Invalid JPEG DQT table");
                const std::size_t need = (pq == 0) ? 64u : 128u;
                if (qoff + need > slen) return Status::invalid_argument("Truncated JPEG DQT");
                for (int k = 0; k < 64; ++k) {
                    qtab[tq][kZigzag[k]] = (pq == 0) ? seg[qoff + k] : rd_be16(seg + qoff + k * 2);
                }
                qtab_ok[tq] = true;
                qoff += need;
            }
        } else if (marker == 0xC4) {  // DHT
            std::size_t hoff = 0;
            while (hoff + 17 <= slen) {
                const uint8_t tc_th = seg[hoff++];
                const uint8_t tc = tc_th >> 4;
                const uint8_t th = tc_th & 0x0F;
                if (tc > 1 || th >= 4) return Status::invalid_argument("Invalid JPEG DHT header");
                HuffTable& ht = (tc == 0) ? huff_dc[th] : huff_ac[th];
                int counts[17]{};
                int total = 0;
                for (int l = 1; l <= 16; ++l) { counts[l] = seg[hoff++]; total += counts[l]; }
                if (total > 256 || hoff + static_cast<std::size_t>(total) > slen) {
                    return Status::invalid_argument("Truncated JPEG DHT symbols");
                }
                std::memcpy(ht.vals, seg + hoff, static_cast<std::size_t>(total));
                hoff += static_cast<std::size_t>(total);
                int code = 0, idx = 0;
                for (int l = 1; l <= 16; ++l) {
                    if (counts[l] == 0) {
                        ht.max_code[l] = -1;
                        ht.val_offset[l] = 0;
                    } else {
                        ht.val_offset[l] = idx - code;
                        code += counts[l];
                        ht.max_code[l] = code - 1;
                        idx += counts[l];
                    }
                    code <<= 1;
                }
                ht.total = total;
                ht.valid = true;
            }
        } else if (marker == 0xDD) {  // DRI
            if (slen >= 2) restart_interval = rd_be16(seg);
        } else if (marker == 0xC0 || marker == 0xC1) {  // SOF0 / SOF1 baseline/extended sequential
            if (slen < 6) return Status::invalid_argument("Truncated JPEG SOF");
            const uint8_t precision = seg[0];
            if (precision != 8) return Status::unimplemented("Only 8-bit baseline JPEG is supported");
            height = rd_be16(seg + 1);
            width = rd_be16(seg + 3);
            n_comp = seg[5];
            if (width == 0 || height == 0 || width > 16384 || height > 16384 ||
                (n_comp != 1 && n_comp != 3) || slen < 6u + n_comp * 3u) {
                return Status::invalid_argument("Unsupported JPEG dimensions or component count");
            }
            max_h = max_v = 1;
            for (uint32_t c = 0; c < n_comp; ++c) {
                comps[c].id = seg[6 + c * 3];
                comps[c].h_samp = seg[7 + c * 3] >> 4;
                comps[c].v_samp = seg[7 + c * 3] & 0x0F;
                comps[c].q_id = seg[8 + c * 3];
                if (comps[c].h_samp == 0 || comps[c].h_samp > 2 ||
                    comps[c].v_samp == 0 || comps[c].v_samp > 2 || comps[c].q_id >= 4) {
                    return Status::unimplemented("Unsupported JPEG chroma subsampling or Q table");
                }
                max_h = std::max<uint32_t>(max_h, comps[c].h_samp);
                max_v = std::max<uint32_t>(max_v, comps[c].v_samp);
            }
            have_sof = true;
        } else if (marker == 0xC2) {
            return Status::unimplemented("Progressive JPEG (SOF2) is not supported; use baseline JPEG or PNG");
        } else if (marker == 0xDA) {  // SOS
            if (!have_sof) return Status::invalid_argument("JPEG SOS before SOF");
            if (slen < 1u + n_comp * 2u + 3u || seg[0] != n_comp) {
                return Status::unimplemented("Multi-scan JPEG is not supported");
            }
            uint32_t scan_order[4]{};
            for (uint32_t s = 0; s < n_comp; ++s) {
                const uint8_t cid = seg[1 + s * 2];
                const uint8_t td_ta = seg[2 + s * 2];
                uint32_t found = n_comp;
                for (uint32_t c = 0; c < n_comp; ++c) {
                    if (comps[c].id == cid) { found = c; break; }
                }
                if (found >= n_comp) return Status::invalid_argument("JPEG SOS references unknown component");
                comps[found].dc_id = td_ta >> 4;
                comps[found].ac_id = td_ta & 0x0F;
                if (comps[found].dc_id >= 4 || comps[found].ac_id >= 4 ||
                    !huff_dc[comps[found].dc_id].valid || !huff_ac[comps[found].ac_id].valid ||
                    !qtab_ok[comps[found].q_id]) {
                    return Status::invalid_argument("JPEG missing Huffman or quantization table");
                }
                scan_order[s] = found;
            }

            // Precompute 8x8 cosine basis for exact separable IDCT
            float cos_t[8][8];
            constexpr double kPi = 3.14159265358979323846;
            for (int u = 0; u < 8; ++u) {
                const double alpha = (u == 0) ? (1.0 / std::sqrt(2.0)) : 1.0;
                for (int x = 0; x < 8; ++x) {
                    cos_t[u][x] = static_cast<float>(0.5 * alpha * std::cos((2.0 * x + 1.0) * u * kPi / 16.0));
                }
            }

            const uint32_t mcu_w = max_h * 8u;
            const uint32_t mcu_h = max_v * 8u;
            const uint32_t mcu_cols = (width + mcu_w - 1u) / mcu_w;
            const uint32_t mcu_rows = (height + mcu_h - 1u) / mcu_h;
            for (uint32_t c = 0; c < n_comp; ++c) {
                comps[c].plane_w = mcu_cols * comps[c].h_samp * 8u;
                comps[c].plane_h = mcu_rows * comps[c].v_samp * 8u;
                comps[c].plane.assign(static_cast<std::size_t>(comps[c].plane_w) * comps[c].plane_h, 0.0f);
                comps[c].dc_pred = 0;
            }

            // Bitstream reader with 0xFF 0x00 byte-stuffing handling
            std::size_t bpos = pos;
            uint32_t bitbuf = 0;
            int bitcnt = 0;
            auto refill = [&]() -> bool {
                while (bitcnt <= 24 && bpos < buf.size()) {
                    uint8_t b = buf[bpos++];
                    if (b == 0xFF) {
                        if (bpos >= buf.size()) return false;
                        const uint8_t next = buf[bpos];
                        if (next == 0x00) {
                            ++bpos;  // stuffed 0xFF byte
                        } else {
                            --bpos;  // hit marker; stop feeding entropy bits
                            break;
                        }
                    }
                    bitbuf = (bitbuf << 8u) | b;
                    bitcnt += 8;
                }
                return true;
            };
            auto get_bits = [&](int n) -> int {
                if (n == 0) return 0;
                if (bitcnt < n) refill();
                if (bitcnt < n) {
                    const int pad = n - bitcnt;
                    const int v = static_cast<int>(bitbuf << pad) & ((1 << n) - 1);
                    bitcnt = 0;
                    return v;
                }
                bitcnt -= n;
                return static_cast<int>((bitbuf >> bitcnt) & ((1u << n) - 1u));
            };
            auto decode_huff = [&](const HuffTable& ht) -> int {
                int code = 0;
                for (int l = 1; l <= 16; ++l) {
                    code = (code << 1) | get_bits(1);
                    if (ht.max_code[l] >= 0 && code <= ht.max_code[l]) {
                        const int idx = code + ht.val_offset[l];
                        if (idx >= 0 && idx < ht.total) return ht.vals[idx];
                        return -1;
                    }
                }
                return -1;
            };
            auto extend_sign = [](int v, int bits) noexcept -> int {
                if (bits <= 0) return 0;
                const int thresh = 1 << (bits - 1);
                return (v < thresh) ? (v + (-1 << bits) + 1) : v;
            };

            uint32_t mcu_done = 0;
            for (uint32_t my = 0; my < mcu_rows; ++my) {
                for (uint32_t mx = 0; mx < mcu_cols; ++mx) {
                    if (restart_interval > 0 && mcu_done > 0 && (mcu_done % restart_interval) == 0) {
                        bitbuf = 0; bitcnt = 0;
                        while (bpos + 1 < buf.size() && buf[bpos] == 0xFF && buf[bpos + 1] == 0xFF) ++bpos;
                        if (bpos + 1 < buf.size() && buf[bpos] == 0xFF &&
                            buf[bpos + 1] >= 0xD0 && buf[bpos + 1] <= 0xD7) {
                            bpos += 2;
                        }
                        for (uint32_t c = 0; c < n_comp; ++c) comps[c].dc_pred = 0;
                    }
                    for (uint32_t s = 0; s < n_comp; ++s) {
                        CompInfo& ci = comps[scan_order[s]];
                        const HuffTable& hdc = huff_dc[ci.dc_id];
                        const HuffTable& hac = huff_ac[ci.ac_id];
                        const uint16_t* qt = qtab[ci.q_id];
                        for (uint32_t bv = 0; bv < ci.v_samp; ++bv) {
                            for (uint32_t bh = 0; bh < ci.h_samp; ++bh) {
                                float blk[64]{};
                                const int dc_cat = decode_huff(hdc);
                                if (dc_cat < 0 || dc_cat > 11) {
                                    return Status::invalid_argument("Corrupt JPEG DC Huffman symbol");
                                }
                                const int dc_diff = extend_sign(get_bits(dc_cat), dc_cat);
                                ci.dc_pred += dc_diff;
                                blk[0] = static_cast<float>(ci.dc_pred * static_cast<int>(qt[0]));

                                for (int k = 1; k < 64; ) {
                                    const int rs = decode_huff(hac);
                                    if (rs < 0) return Status::invalid_argument("Corrupt JPEG AC Huffman symbol");
                                    if (rs == 0x00) break;  // EOB
                                    const int run = rs >> 4;
                                    const int sz = rs & 0x0F;
                                    k += run;
                                    if (k >= 64) break;
                                    if (sz > 0) {
                                        const int ac = extend_sign(get_bits(sz), sz);
                                        const uint8_t z = kZigzag[k];
                                        blk[z] = static_cast<float>(ac * static_cast<int>(qt[z]));
                                    }
                                    ++k;
                                }

                                // 2D separable 8x8 IDCT
                                float tmp[64]{};
                                for (int r = 0; r < 8; ++r) {
                                    for (int x = 0; x < 8; ++x) {
                                        float acc = 0.0f;
                                        for (int u = 0; u < 8; ++u) acc += blk[r * 8 + u] * cos_t[u][x];
                                        tmp[r * 8 + x] = acc;
                                    }
                                }
                                const uint32_t bx0 = (mx * ci.h_samp + bh) * 8u;
                                const uint32_t by0 = (my * ci.v_samp + bv) * 8u;
                                for (int y = 0; y < 8; ++y) {
                                    float* dst = ci.plane.data() + static_cast<std::size_t>(by0 + y) * ci.plane_w + bx0;
                                    for (int x = 0; x < 8; ++x) {
                                        float acc = 0.0f;
                                        for (int v = 0; v < 8; ++v) acc += tmp[v * 8 + x] * cos_t[v][y];
                                        dst[x] = acc + 128.0f;
                                    }
                                }
                            }
                        }
                    }
                    ++mcu_done;
                }
            }

            // Upsample chroma + YCbCr -> RGB [0, 1]
            RgbImage img;
            img.width = width;
            img.height = height;
            img.rgb.resize(static_cast<std::size_t>(width) * height * 3u);
            constexpr float inv255 = 1.0f / 255.0f;
            for (uint32_t y = 0; y < height; ++y) {
                float* dst = img.rgb.data() + static_cast<std::size_t>(y) * width * 3u;
                for (uint32_t x = 0; x < width; ++x) {
                    auto sample_comp = [&](uint32_t c) noexcept -> float {
                        const uint32_t sy = (y * comps[c].v_samp) / max_v;
                        const uint32_t sx = (x * comps[c].h_samp) / max_h;
                        return comps[c].plane[static_cast<std::size_t>(sy) * comps[c].plane_w + sx];
                    };
                    if (n_comp == 1) {
                        const float g = std::clamp(sample_comp(0) * inv255, 0.0f, 1.0f);
                        dst[x * 3u + 0u] = g; dst[x * 3u + 1u] = g; dst[x * 3u + 2u] = g;
                    } else {
                        const float Y  = sample_comp(0);
                        const float Cb = sample_comp(1) - 128.0f;
                        const float Cr = sample_comp(2) - 128.0f;
                        dst[x * 3u + 0u] = std::clamp((Y + 1.402f * Cr) * inv255, 0.0f, 1.0f);
                        dst[x * 3u + 1u] = std::clamp((Y - 0.344136f * Cb - 0.714136f * Cr) * inv255, 0.0f, 1.0f);
                        dst[x * 3u + 2u] = std::clamp((Y + 1.772f * Cb) * inv255, 0.0f, 1.0f);
                    }
                }
            }
            return img;
        }
    }
    return Status::invalid_argument("JPEG missing Start-Of-Scan (SOS) marker");
}

// ============================================================================
// VisionEncoder Weight Helpers & 2D RoPE
// ============================================================================

const WeightTensor* find_any_vis(const ModelArchive& ar, std::initializer_list<std::string> names) {
    for (const auto& n : names) {
        if (const auto* t = ar.find_tensor(n)) return t;
    }
    return nullptr;
}

std::vector<float> decode_tensor_f32(const WeightTensor& wt) {
    if (wt.shape.empty() || !wt.data) return {};
    uint64_t n = 1;
    for (int64_t d : wt.shape) n *= static_cast<uint64_t>(d);
    std::vector<float> out(static_cast<std::size_t>(n));
    const uint64_t cols = static_cast<uint64_t>(wt.shape.back());
    const uint64_t rows = (cols > 0) ? (n / cols) : 0;
    const std::size_t rb = dtype_nbytes(wt.dtype, static_cast<std::size_t>(cols));
    const auto* src = static_cast<const uint8_t*>(wt.data);
    for (uint64_t r = 0; r < rows; ++r) {
        dequantize_row(wt.dtype, src + static_cast<std::size_t>(r) * rb,
                       out.data() + static_cast<std::size_t>(r) * cols, static_cast<uint32_t>(cols));
    }
    if (wt.tensor_scale != 1.0f) {
        for (float& v : out) v *= wt.tensor_scale;
    }
    return out;
}

Status ensure_dev_buf(Device& dev, BufferPtr& slot, std::size_t bytes) {
    if (slot && slot->size_bytes() >= bytes) return Status::ok();
    auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    slot = std::move(*b_or);
    return Status::ok();
}

// 2D Pixtral RoPE (NemoChonk-Nano / Mistral-Large-5 / Pixtral-12B):
//   axis = (i < hd/4) ? row : col, j = i % (hd/4), inv_freq = theta^(-(4*j + 2*axis) / hd).
//   interleaved (neox=false): pairs (2*i, 2*i + 1) [raw Safetensors wq/wk]
//   rotate-half (neox=true):  pairs (i, i + hd/2)  [pre-permuted RAD v.blk.*.qkv]
void apply_pixtral_rope_2d(std::vector<float>& x, uint32_t gh, uint32_t gw,
                           uint32_t n_heads, uint32_t hd, float theta, bool neox) noexcept {
    const uint32_t half = hd / 2u;
    const uint32_t quarter = hd / 4u;
    std::vector<float> inv_freq(half);
    for (uint32_t i = 0; i < half; ++i) {
        const uint32_t axis = (i < quarter) ? 0u : 1u;
        const uint32_t j = i % quarter;
        inv_freq[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta),
                                                        static_cast<double>(4u * j + 2u * axis) / static_cast<double>(hd)));
    }
    const uint32_t P = gh * gw;
    for (uint32_t p = 0; p < P; ++p) {
        const float r = static_cast<float>(p / gw);
        const float c = static_cast<float>(p % gw);
        float* row_base = x.data() + static_cast<std::size_t>(p) * n_heads * hd;
        for (uint32_t i = 0; i < half; ++i) {
            const float pos = (i < quarter) ? r : c;
            const float ang = pos * inv_freq[i];
            const float cs = std::cos(ang);
            const float sn = std::sin(ang);
            const uint32_t i0 = neox ? i : (2u * i);
            const uint32_t i1 = neox ? (i + half) : (2u * i + 1u);
            for (uint32_t h = 0; h < n_heads; ++h) {
                float* hp = row_base + static_cast<std::size_t>(h) * hd;
                const float x0 = hp[i0], x1 = hp[i1];
                hp[i0] = x0 * cs - x1 * sn;
                hp[i1] = x0 * sn + x1 * cs;
            }
        }
    }
}

// 2D Axial RoPE (Qwen2.5-VL / Qwen3-VL / Qwen3.5 / Qwen4-35B / Glm4V / DeepSeek4V / MuseGlimmer / Llama4):
//   sections = [hd/4, hd/4], each axis on its own ladder pow(theta, 2*j / (hd/2)).
//   neox=true: rotate-half (i, i + hd/2); neox=false: interleaved (2*i, 2*i + 1).
//   swap_xy=false: first half = row, second half = col; swap_xy=true: first half = col, second half = row.
void apply_axial_rope_2d(std::vector<float>& x, const std::vector<uint32_t>& rows,
                         const std::vector<uint32_t>& cols,
                         uint32_t n_heads, uint32_t hd, float theta,
                         bool neox = true, bool swap_xy = false) noexcept {
    const uint32_t half = hd / 2u;
    const uint32_t quarter = hd / 4u;
    if (quarter == 0u) return;
    std::vector<float> inv_freq(quarter);
    for (uint32_t j = 0; j < quarter; ++j) {
        inv_freq[j] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta),
                                                        static_cast<double>(2u * j) / static_cast<double>(half)));
    }
    const uint32_t P = static_cast<uint32_t>(rows.size());
    for (uint32_t p = 0; p < P; ++p) {
        const float a0 = static_cast<float>(swap_xy ? cols[p] : rows[p]);
        const float a1 = static_cast<float>(swap_xy ? rows[p] : cols[p]);
        float* row_base = x.data() + static_cast<std::size_t>(p) * n_heads * hd;
        for (uint32_t i = 0; i < half; ++i) {
            const bool second = (i >= quarter);
            const float pos = second ? a1 : a0;
            const float ang = pos * inv_freq[second ? (i - quarter) : i];
            const float cs = std::cos(ang);
            const float sn = std::sin(ang);
            const uint32_t i0 = neox ? i : (2u * i);
            const uint32_t i1 = neox ? (i + half) : (2u * i + 1u);
            for (uint32_t h = 0; h < n_heads; ++h) {
                float* hp = row_base + static_cast<std::size_t>(h) * hd;
                const float x0 = hp[i0], x1 = hp[i1];
                hp[i0] = x0 * cs - x1 * sn;
                hp[i1] = x0 * sn + x1 * cs;
            }
        }
    }
}

// 3-Axis NeoX RoPE (MiniMax-M3-VL): sections [t, h, w] inside rotate-half pairs (i, i + hd/2).
// Each axis gets ax_pairs = ((hd / 2) / 3) rounded down to even (matching minimax-m3.cpp).
void apply_minimax_rope_3d(std::vector<float>& x,
                           const std::vector<uint32_t>& ts,
                           const std::vector<uint32_t>& rows,
                           const std::vector<uint32_t>& cols,
                           uint32_t n_heads, uint32_t hd, float theta) noexcept {
    const uint32_t half = hd / 2u;
    const uint32_t axd = 2u * ((half / 3u) / 2u);  // pairs per axis (each rotates 2 dims: i and i + half)
    const uint32_t ax_pairs = (axd > 0u) ? axd : std::max<uint32_t>(1u, half / 3u);
    const uint32_t ax_dim = ax_pairs * 2u;
    std::vector<float> inv_freq(ax_pairs);
    for (uint32_t j = 0; j < ax_pairs; ++j) {
        inv_freq[j] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta),
                                                        static_cast<double>(2u * j) / static_cast<double>(ax_dim)));
    }
    const uint32_t P = static_cast<uint32_t>(rows.size());
    for (uint32_t p = 0; p < P; ++p) {
        const float coords[3] = {
            static_cast<float>(p < ts.size() ? ts[p] : 0u),
            static_cast<float>(rows[p]),
            static_cast<float>(cols[p]),
        };
        float* row_base = x.data() + static_cast<std::size_t>(p) * n_heads * hd;
        for (uint32_t ax = 0; ax < 3u; ++ax) {
            const uint32_t base_i = ax * ax_pairs;
            if (base_i + ax_pairs > half) break;
            const float pos = coords[ax];
            for (uint32_t j = 0; j < ax_pairs; ++j) {
                const float ang = pos * inv_freq[j];
                const float cs = std::cos(ang);
                const float sn = std::sin(ang);
                const uint32_t i0 = base_i + j;
                const uint32_t i1 = i0 + half;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    float* hp = row_base + static_cast<std::size_t>(h) * hd;
                    const float x0 = hp[i0], x1 = hp[i1];
                    hp[i0] = x0 * cs - x1 * sn;
                    hp[i1] = x0 * sn + x1 * cs;
                }
            }
        }
    }
}

// Corner-aligned bilinear positional embedding interpolation from square [side x side, H] grid.
void add_bilinear_pos_embed(std::vector<float>& h, uint32_t tok_offset,
                            const std::vector<float>& pos_table, uint32_t pos_offset_rows,
                            uint32_t pos_spatial_count, uint32_t H,
                            const std::vector<uint32_t>& patch_rows,
                            const std::vector<uint32_t>& patch_cols,
                            uint32_t gh, uint32_t gw) noexcept {
    if (pos_table.empty() || pos_spatial_count == 0u) return;
    const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(pos_spatial_count))));
    if (side == 0u || side * side != pos_spatial_count) return;
    if (pos_table.size() < static_cast<std::size_t>(pos_offset_rows + pos_spatial_count) * H) return;
    const float* base = pos_table.data() + static_cast<std::size_t>(pos_offset_rows) * H;
    const uint32_t P = static_cast<uint32_t>(patch_rows.size());
    for (uint32_t p = 0; p < P; ++p) {
        const float fy = (gh > 1u) ? (static_cast<float>(patch_rows[p]) * static_cast<float>(side - 1u) / static_cast<float>(gh - 1u)) : 0.0f;
        const float fx = (gw > 1u) ? (static_cast<float>(patch_cols[p]) * static_cast<float>(side - 1u) / static_cast<float>(gw - 1u)) : 0.0f;
        const uint32_t y0 = std::min<uint32_t>(static_cast<uint32_t>(std::floor(fy)), side - 1u);
        const uint32_t y1 = std::min<uint32_t>(y0 + 1u, side - 1u);
        const uint32_t x0 = std::min<uint32_t>(static_cast<uint32_t>(std::floor(fx)), side - 1u);
        const uint32_t x1 = std::min<uint32_t>(x0 + 1u, side - 1u);
        const float wy = fy - static_cast<float>(y0);
        const float wx = fx - static_cast<float>(x0);
        const float w00 = (1.0f - wy) * (1.0f - wx);
        const float w01 = (1.0f - wy) * wx;
        const float w10 = wy * (1.0f - wx);
        const float w11 = wy * wx;
        const float* p00 = base + static_cast<std::size_t>(y0 * side + x0) * H;
        const float* p01 = base + static_cast<std::size_t>(y0 * side + x1) * H;
        const float* p10 = base + static_cast<std::size_t>(y1 * side + x0) * H;
        const float* p11 = base + static_cast<std::size_t>(y1 * side + x1) * H;
        float* dst = h.data() + static_cast<std::size_t>(tok_offset + p) * H;
        for (uint32_t d = 0; d < H; ++d) {
            dst[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
        }
    }
}

// Packs raster [gh, gw, H] into [mh*mw, H*M*M] in F.unfold (ch, dy, dx) order (with optional zero-padding).
std::vector<float> pack_unfold_ch_yx(const std::vector<float>& h, uint32_t gh, uint32_t gw,
                                     uint32_t H, uint32_t M, uint32_t& out_mh, uint32_t& out_mw) {
    out_mh = (gh + M - 1u) / M;
    out_mw = (gw + M - 1u) / M;
    const uint32_t R = out_mh * out_mw;
    const uint32_t merged_dim = H * M * M;
    std::vector<float> packed(static_cast<std::size_t>(R) * merged_dim, 0.0f);
    for (uint32_t r = 0; r < out_mh; ++r) {
        for (uint32_t c = 0; c < out_mw; ++c) {
            float* dst = packed.data() + static_cast<std::size_t>(r * out_mw + c) * merged_dim;
            for (uint32_t ch = 0; ch < H; ++ch) {
                for (uint32_t dy = 0; dy < M; ++dy) {
                    const uint32_t sy = r * M + dy;
                    if (sy >= gh) continue;
                    for (uint32_t dx = 0; dx < M; ++dx) {
                        const uint32_t sx = c * M + dx;
                        if (sx >= gw) continue;
                        const std::size_t src_p = static_cast<std::size_t>(sy) * gw + sx;
                        dst[(static_cast<std::size_t>(ch) * M + dy) * M + dx] = h[src_p * H + ch];
                    }
                }
            }
        }
    }
    return packed;
}

// Packs raster [gh, gw, H] into [mh*mw, M*M*H] in pixel-shuffle (dy, dx, ch) order.
std::vector<float> pack_pixel_shuffle_yxc(const std::vector<float>& h, uint32_t gh, uint32_t gw,
                                          uint32_t H, uint32_t M, uint32_t& out_mh, uint32_t& out_mw) {
    out_mh = gh / M;
    out_mw = gw / M;
    const uint32_t R = out_mh * out_mw;
    const uint32_t merged_dim = M * M * H;
    std::vector<float> packed(static_cast<std::size_t>(R) * merged_dim, 0.0f);
    for (uint32_t r = 0; r < out_mh; ++r) {
        for (uint32_t c = 0; c < out_mw; ++c) {
            float* dst = packed.data() + static_cast<std::size_t>(r * out_mw + c) * merged_dim;
            for (uint32_t dy = 0; dy < M; ++dy) {
                for (uint32_t dx = 0; dx < M; ++dx) {
                    const std::size_t src_p = static_cast<std::size_t>(r * M + dy) * gw + (c * M + dx);
                    std::memcpy(dst + static_cast<std::size_t>(dy * M + dx) * H,
                                h.data() + src_p * H, H * sizeof(float));
                }
            }
        }
    }
    return packed;
}

// Extracts normalized raster-order patches [gh*gw, C*P*P] in (c, dy, dx) order.
std::vector<float> extract_raster_patches(const RgbImage& img, uint32_t Psz, uint32_t C,
                                          const float mean[3], const float stdv[3],
                                          uint32_t patch_in_dim) {
    const uint32_t gh = img.height / Psz;
    const uint32_t gw = img.width / Psz;
    const uint32_t P = gh * gw;
    std::vector<float> patches(static_cast<std::size_t>(P) * patch_in_dim, 0.0f);
    for (uint32_t py = 0; py < gh; ++py) {
        for (uint32_t px = 0; px < gw; ++px) {
            float* dst = patches.data() + static_cast<std::size_t>(py * gw + px) * patch_in_dim;
            uint32_t idx = 0;
            for (uint32_t c = 0; c < C; ++c) {
                const float m = mean[c];
                const float inv_s = 1.0f / stdv[c];
                for (uint32_t dy = 0; dy < Psz; ++dy) {
                    const uint32_t iy = py * Psz + dy;
                    for (uint32_t dx = 0; dx < Psz; ++dx) {
                        const uint32_t ix = px * Psz + dx;
                        const float pix = img.rgb[(static_cast<std::size_t>(iy) * img.width + ix) * 3u + c];
                        dst[idx++] = (pix - m) * inv_s;
                    }
                }
            }
        }
    }
    return patches;
}

// Extracts merge-block-order temporal Conv3D patches across frame pairs (frames[0], frames[1], ...)
// flattened in PyTorch Conv3D (c, t, dy, dx) order, populating (ts, rows, cols) per patch.
std::vector<float> extract_temporal_merge_patches(
    const std::vector<RgbImage>& resized_frames,
    uint32_t Psz, uint32_t Tsz, uint32_t Msz, uint32_t C,
    const float mean[3], const float stdv[3], uint32_t patch_in_dim,
    std::vector<uint32_t>& out_ts, std::vector<uint32_t>& out_rows, std::vector<uint32_t>& out_cols) {
    const uint32_t dst_w = resized_frames[0].width;
    const uint32_t dst_h = resized_frames[0].height;
    const uint32_t gh = dst_h / Psz;
    const uint32_t gw = dst_w / Psz;
    const uint32_t mh = gh / Msz;
    const uint32_t mw = gw / Msz;
    const uint32_t n_frames = static_cast<uint32_t>(resized_frames.size());
    const uint32_t n_pairs = (n_frames + Tsz - 1u) / Tsz;
    const uint32_t P_frame = gh * gw;
    const uint32_t P_total = n_pairs * P_frame;

    std::vector<float> patches(static_cast<std::size_t>(P_total) * patch_in_dim, 0.0f);
    out_ts.resize(P_total);
    out_rows.resize(P_total);
    out_cols.resize(P_total);

    uint32_t p_idx = 0;
    for (uint32_t tp = 0; tp < n_pairs; ++tp) {
        for (uint32_t bh = 0; bh < mh; ++bh) {
            for (uint32_t bw = 0; bw < mw; ++bw) {
                for (uint32_t dy = 0; dy < Msz; ++dy) {
                    for (uint32_t dx = 0; dx < Msz; ++dx) {
                        const uint32_t py = bh * Msz + dy;
                        const uint32_t px = bw * Msz + dx;
                        out_ts[p_idx]   = tp;
                        out_rows[p_idx] = py;
                        out_cols[p_idx] = px;
                        float* dst = patches.data() + static_cast<std::size_t>(p_idx) * patch_in_dim;
                        uint32_t k = 0;
                        for (uint32_t c = 0; c < C; ++c) {
                            const float m = mean[c];
                            const float inv_s = 1.0f / stdv[c];
                            for (uint32_t t = 0; t < Tsz; ++t) {
                                const uint32_t fi = std::min<uint32_t>(tp * Tsz + t, n_frames - 1u);
                                const auto& fr = resized_frames[fi];
                                for (uint32_t iy = 0; iy < Psz; ++iy) {
                                    const uint32_t y = py * Psz + iy;
                                    for (uint32_t ix = 0; ix < Psz; ++ix) {
                                        const uint32_t x = px * Psz + ix;
                                        const float pix = fr.rgb[(static_cast<std::size_t>(y) * dst_w + x) * 3u + c];
                                        dst[k++] = (pix - m) * inv_s;
                                    }
                                }
                            }
                        }
                        ++p_idx;
                    }
                }
            }
        }
    }
    return patches;
}

uint32_t read_env_u32(const char* name, uint32_t fallback) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    const unsigned long parsed = std::strtoul(v, nullptr, 10);
    return parsed > 0 ? static_cast<uint32_t>(parsed) : fallback;
}

} // namespace

// ============================================================================
// VisionConfig
// ============================================================================

VisionConfig VisionConfig::from_model_config(const ModelConfig::VisionTowerConfig& vc, uint32_t llm_hidden) {
    VisionConfig out{};
    out.family = (vc.family != ModelConfig::VisionFamily::None) ? vc.family : ModelConfig::VisionFamily::Clip;
    out.num_layers = vc.depth;
    out.hidden_size = vc.hidden_size;
    out.intermediate_size = vc.intermediate_size;
    out.num_heads = vc.num_heads;
    out.patch_size = (vc.patch_size > 0u) ? vc.patch_size : 14u;
    out.temporal_patch_size = (vc.temporal_patch_size > 0u) ? vc.temporal_patch_size : 1u;
    out.spatial_merge_size = (vc.spatial_merge_size > 0u) ? vc.spatial_merge_size : 1u;
    out.num_channels = (vc.num_channels > 0u) ? vc.num_channels : 3u;
    out.image_size = (vc.image_size > 0u) ? vc.image_size : 224u;
    out.max_image_size = (vc.max_image_size > 0u) ? vc.max_image_size : 1540u;
    out.projection_dim = (vc.out_hidden_size > 0u) ? vc.out_hidden_size : llm_hidden;
    out.num_position_embeddings = vc.num_position_embeddings;
    out.max_soft_tokens = (vc.max_soft_tokens > 0u) ? vc.max_soft_tokens : 280u;
    out.sparse_factor = (vc.sparse_factor > 0u) ? vc.sparse_factor : 4u;
    out.window_size = (vc.window_size > 0u) ? vc.window_size : 8u;
    out.use_gelu = vc.use_gelu;
    out.gelu_tanh = vc.gelu_tanh;
    out.use_rmsnorm = vc.use_rmsnorm;
    out.has_class_embedding = vc.has_class_embedding;
    out.pixtral_rope_neox = vc.pixtral_rope_neox;
    out.layer_norm_eps = (vc.eps > 0.0f) ? vc.eps : 1e-6f;
    out.rope_theta = (vc.rope_theta > 0.0f) ? vc.rope_theta : 10000.0f;
    for (int i = 0; i < 3; ++i) {
        out.image_mean[i] = vc.image_mean[i];
        out.image_std[i]  = vc.image_std[i];
    }
    out.image_token_id = vc.image_token_id;
    out.image_break_token_id = vc.image_break_token_id;
    out.image_end_token_id = vc.image_end_token_id;
    out.vision_start_token_id = vc.vision_start_token_id;
    out.vision_end_token_id = vc.vision_end_token_id;
    return out;
}

// ============================================================================
// RgbImage
// ============================================================================

RgbImage RgbImage::from_rgb_u8(uint32_t w, uint32_t h, const uint8_t* data) {
    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<std::size_t>(w) * h * 3u);
    constexpr float inv255 = 1.0f / 255.0f;
    for (std::size_t i = 0; i < img.rgb.size(); ++i) {
        img.rgb[i] = static_cast<float>(data[i]) * inv255;
    }
    return img;
}

StatusOr<RgbImage> RgbImage::load_memory(std::span<const uint8_t> bytes) {
    if (bytes.size() < 4) return Status::invalid_argument("Empty or truncated image payload");
    if (bytes.size() >= 8 && bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G') {
        return decode_png_memory(bytes);
    }
    if (bytes[0] == 0xFF && bytes[1] == 0xD8) {
        return decode_jpeg_memory(bytes);
    }
    if (bytes[0] == 'B' && bytes[1] == 'M') {
        return decode_bmp_memory(bytes);
    }
    if (bytes[0] == 'P' && (bytes[1] == '3' || bytes[1] == '6')) {
        return decode_ppm_memory(bytes);
    }
    return Status::invalid_argument("Unsupported image format (expected PNG, baseline JPEG, BMP, or PPM)");
}

StatusOr<RgbImage> RgbImage::load_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return Status::not_found("Cannot open image: " + path);
    const std::streamoff sz = f.tellg();
    if (sz <= 0) return Status::invalid_argument("Empty image file: " + path);
    if (sz > 128 * 1024 * 1024) return Status::invalid_argument("Image file exceeds 128 MiB limit: " + path);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    if (f.gcount() != sz) return Status::io_error("Failed reading image file: " + path);
    return load_memory(buf);
}

StatusOr<RgbImage> RgbImage::load_ppm(const std::string& path) { return load_file(path); }
StatusOr<RgbImage> RgbImage::load_bmp(const std::string& path) { return load_file(path); }

StatusOr<RgbImage> RgbImage::load_data_url(std::string_view url) {
    while (!url.empty() && std::isspace(static_cast<unsigned char>(url.front()))) url.remove_prefix(1);
    while (!url.empty() && std::isspace(static_cast<unsigned char>(url.back()))) url.remove_suffix(1);
    if (url.empty()) return Status::invalid_argument("Empty image URL");

    if (url.rfind("data:", 0) == 0) {
        const auto comma = url.find(',');
        if (comma == std::string_view::npos) {
            return Status::invalid_argument("Malformed data: image URL (missing comma)");
        }
        auto raw_or = decode_base64_bytes(url.substr(comma + 1));
        if (!raw_or) return raw_or.status();
        return load_memory(*raw_or);
    }
    if (url.rfind("file://", 0) == 0) {
        return load_file(std::string(url.substr(7)));
    }
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        return Status::unimplemented("Remote HTTP(S) image URLs are not fetched automatically; pass a base64 data:image/... URL or local file path");
    }
    if (std::filesystem::exists(std::string(url))) {
        return load_file(std::string(url));
    }
    auto raw_or = decode_base64_bytes(url);
    if (!raw_or) return raw_or.status();
    return load_memory(*raw_or);
}

RgbImage RgbImage::resize_bilinear(uint32_t dst_w, uint32_t dst_h) const {
    if (width == dst_w && height == dst_h) return *this;
    RgbImage out;
    out.width = dst_w;
    out.height = dst_h;
    out.rgb.resize(static_cast<std::size_t>(dst_w) * dst_h * 3u, 0.0f);
    if (width == 0 || height == 0 || dst_w == 0 || dst_h == 0) return out;

    const float sx = static_cast<float>(width) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(height) / static_cast<float>(dst_h);
    for (uint32_t y = 0; y < dst_h; ++y) {
        const float fy = std::clamp((static_cast<float>(y) + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(height - 1u));
        const uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
        const uint32_t y1 = std::min(y0 + 1u, height - 1u);
        const float wy = fy - static_cast<float>(y0);
        for (uint32_t x = 0; x < dst_w; ++x) {
            const float fx = std::clamp((static_cast<float>(x) + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(width - 1u));
            const uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
            const uint32_t x1 = std::min(x0 + 1u, width - 1u);
            const float wx = fx - static_cast<float>(x0);
            for (uint32_t c = 0; c < 3u; ++c) {
                const float p00 = rgb[(static_cast<std::size_t>(y0) * width + x0) * 3u + c];
                const float p01 = rgb[(static_cast<std::size_t>(y0) * width + x1) * 3u + c];
                const float p10 = rgb[(static_cast<std::size_t>(y1) * width + x0) * 3u + c];
                const float p11 = rgb[(static_cast<std::size_t>(y1) * width + x1) * 3u + c];
                const float top = p00 * (1.0f - wx) + p01 * wx;
                const float bot = p10 * (1.0f - wx) + p11 * wx;
                out.rgb[(static_cast<std::size_t>(y) * dst_w + x) * 3u + c] = top * (1.0f - wy) + bot * wy;
            }
        }
    }
    return out;
}

// ============================================================================
// VisionEncoder Core Device Primitives & Shared ViT Block
// ============================================================================

Status VisionEncoder::run_linear(const std::vector<float>& a_host, const DevMat& w,
                                 const std::vector<float>& bias, std::vector<float>& c_host,
                                 uint32_t M, uint32_t N, uint32_t K) {
    const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
    Status st;
    if (!(st = ensure_dev_buf(*dev_, sc_a_, a_bytes))) return st;
    if (!(st = ensure_dev_buf(*dev_, sc_c_, c_bytes))) return st;
    if (!(st = dev_->copy_to_device(*sc_a_, 0, a_host.data(), a_bytes))) return st;
    if (!(st = dev_->op_gemm(dev_->default_stream(), *sc_a_, *w.buf, *sc_c_,
                             GemmParams{.M = M, .N = N, .K = K, .trans_b = true,
                                        .alpha = w.scale, .b_dtype = w.dtype}))) return st;
    if (!(st = dev_->synchronize())) return st;
    c_host.resize(static_cast<std::size_t>(M) * N);
    if (!(st = dev_->copy_from_device(c_host.data(), *sc_c_, 0, c_bytes))) return st;
    if (!bias.empty()) {
        for (uint32_t m = 0; m < M; ++m) {
            float* row = c_host.data() + static_cast<std::size_t>(m) * N;
            for (uint32_t n = 0; n < N; ++n) row[n] += bias[n];
        }
    }
    return Status::ok();
}

Status VisionEncoder::run_bidirectional_attn(const std::vector<float>& q, const std::vector<float>& k,
                                             const std::vector<float>& v, std::vector<float>& out,
                                             uint32_t seq, uint32_t n_heads, uint32_t head_dim) {
    const std::size_t bytes = static_cast<std::size_t>(seq) * n_heads * head_dim * sizeof(float);
    Status st;
    if (!(st = ensure_dev_buf(*dev_, sc_q_, bytes))) return st;
    if (!(st = ensure_dev_buf(*dev_, sc_k_, bytes))) return st;
    if (!(st = ensure_dev_buf(*dev_, sc_v_, bytes))) return st;
    if (!(st = ensure_dev_buf(*dev_, sc_o_, bytes))) return st;
    if (!(st = dev_->copy_to_device(*sc_q_, 0, q.data(), bytes))) return st;
    if (!(st = dev_->copy_to_device(*sc_k_, 0, k.data(), bytes))) return st;
    if (!(st = dev_->copy_to_device(*sc_v_, 0, v.data(), bytes))) return st;
    if (!(st = dev_->op_attention(dev_->default_stream(), *sc_q_, *sc_k_, *sc_v_, *sc_o_,
                                  AttentionParams{
                                      .seq_q = seq, .seq_kv = seq,
                                      .n_heads = n_heads, .n_kv_heads = n_heads,
                                      .head_dim = head_dim, .pos_offset = 0,
                                      .scale = 0.0f, .causal = false,
                                      .kv_dtype = KVDType::F32,
                                  }))) return st;
    if (!(st = dev_->synchronize())) return st;
    out.resize(static_cast<std::size_t>(seq) * n_heads * head_dim);
    return dev_->copy_from_device(out.data(), *sc_o_, 0, bytes);
}

Status VisionEncoder::run_vit_block(uint32_t layer_idx, std::vector<float>& h, uint32_t seq,
                                    bool use_rmsnorm, bool gelu_tanh,
                                    const std::function<void(std::vector<float>&)>& apply_rope,
                                    const std::vector<std::vector<uint32_t>>* windows) {
    const auto& vl = layers_[layer_idx];
    const uint32_t H = cfg_.hidden_size;
    const uint32_t FF = cfg_.intermediate_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    std::vector<float> norm(h.size());
    if (use_rmsnorm) {
        rms_norm_f32(h.data(), vl.ln1_w, norm.data(), seq, H, cfg_.layer_norm_eps);
    } else {
        layer_norm_f32(h.data(), vl.ln1_w, vl.ln1_b, norm.data(), seq, H, cfg_.layer_norm_eps);
    }

    std::vector<float> q, k, v, qkv;
    Status st;
    if (vl.wqkv.valid()) {
        if (!(st = run_linear(norm, vl.wqkv, vl.bqkv, qkv, seq, 3u * H, H))) return st;
        q.resize(static_cast<std::size_t>(seq) * H);
        k.resize(static_cast<std::size_t>(seq) * H);
        v.resize(static_cast<std::size_t>(seq) * H);
        for (uint32_t t = 0; t < seq; ++t) {
            const float* row = qkv.data() + static_cast<std::size_t>(t) * 3u * H;
            std::memcpy(q.data() + static_cast<std::size_t>(t) * H, row, H * sizeof(float));
            std::memcpy(k.data() + static_cast<std::size_t>(t) * H, row + H, H * sizeof(float));
            std::memcpy(v.data() + static_cast<std::size_t>(t) * H, row + 2u * H, H * sizeof(float));
        }
    } else {
        if (!(st = run_linear(norm, vl.wq, vl.bq, q, seq, H, H))) return st;
        if (!(st = run_linear(norm, vl.wk, vl.bk, k, seq, H, H))) return st;
        if (!(st = run_linear(norm, vl.wv, vl.bv, v, seq, H, H))) return st;
    }

    if (apply_rope) {
        apply_rope(q);
        apply_rope(k);
    }

    std::vector<float> attn_out;
    if (windows && !windows->empty()) {
        attn_out.assign(static_cast<std::size_t>(seq) * H, 0.0f);
        std::vector<float> wq, wk, wv, wo;
        for (const auto& win : *windows) {
            if (win.empty()) continue;
            const uint32_t wseq = static_cast<uint32_t>(win.size());
            wq.resize(static_cast<std::size_t>(wseq) * H);
            wk.resize(static_cast<std::size_t>(wseq) * H);
            wv.resize(static_cast<std::size_t>(wseq) * H);
            for (uint32_t i = 0; i < wseq; ++i) {
                const uint32_t src_i = win[i];
                std::memcpy(wq.data() + static_cast<std::size_t>(i) * H, q.data() + static_cast<std::size_t>(src_i) * H, H * sizeof(float));
                std::memcpy(wk.data() + static_cast<std::size_t>(i) * H, k.data() + static_cast<std::size_t>(src_i) * H, H * sizeof(float));
                std::memcpy(wv.data() + static_cast<std::size_t>(i) * H, v.data() + static_cast<std::size_t>(src_i) * H, H * sizeof(float));
            }
            if (!(st = run_bidirectional_attn(wq, wk, wv, wo, wseq, n_heads, hd))) return st;
            for (uint32_t i = 0; i < wseq; ++i) {
                std::memcpy(attn_out.data() + static_cast<std::size_t>(win[i]) * H,
                            wo.data() + static_cast<std::size_t>(i) * H, H * sizeof(float));
            }
        }
    } else {
        if (!(st = run_bidirectional_attn(q, k, v, attn_out, seq, n_heads, hd))) return st;
    }

    std::vector<float> proj;
    if (!(st = run_linear(attn_out, vl.wo, vl.bo, proj, seq, H, H))) return st;
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += proj[i];

    if (use_rmsnorm) {
        rms_norm_f32(h.data(), vl.ln2_w, norm.data(), seq, H, cfg_.layer_norm_eps);
    } else {
        layer_norm_f32(h.data(), vl.ln2_w, vl.ln2_b, norm.data(), seq, H, cfg_.layer_norm_eps);
    }

    std::vector<float> g_buf, u_buf, ffn_o;
    if (vl.ffn_gate.valid()) {
        if (!(st = run_linear(norm, vl.ffn_gate, vl.ffn_gate_b, g_buf, seq, FF, H))) return st;
        if (!(st = run_linear(norm, vl.ffn_up, vl.ffn_up_b, u_buf, seq, FF, H))) return st;
        for (std::size_t i = 0; i < g_buf.size(); ++i) g_buf[i] = silu_f32(g_buf[i]) * u_buf[i];
        if (!(st = run_linear(g_buf, vl.ffn_down, vl.ffn_down_b, ffn_o, seq, H, FF))) return st;
    } else {
        if (!(st = run_linear(norm, vl.ffn_up, vl.ffn_up_b, u_buf, seq, FF, H))) return st;
        for (float& x : u_buf) {
            if (!cfg_.use_gelu) x = silu_f32(x);
            else x = gelu_tanh ? gelu_tanh_f32(x) : gelu_exact_f32(x);
        }
        if (!(st = run_linear(u_buf, vl.ffn_down, vl.ffn_down_b, ffn_o, seq, H, FF))) return st;
    }
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += ffn_o[i];
    return Status::ok();
}

// ============================================================================
// VisionEncoder Loading (Standalone & Embedded, All 10 Families)
// ============================================================================

bool VisionEncoder::archive_has_vision_tower(const ModelArchive& ar) noexcept {
    return find_any_vis(ar, {
        "vision_encoder.patch_conv.weight",
        "v.patch.weight",
        "model.visual.patch_embed.proj.weight",
        "visual.patch_embed.proj.weight",
        "v.patch_embd.weight",
        "vision_model.embeddings.patch_embedding.weight",
        "vision_tower.vision_model.embeddings.patch_embedding.weight",
        "model.vision_tower.vision_model.embeddings.patch_embedding.weight",
        "model.vision_embedder.patch_dense.weight",
        "model.vision_tower.patch_embedder.patch_embedding.weight",
        "vision_model.patch_embedding.linear.weight",
        "vision.patch_embed.weight",
        "vision_tower.patch_embed.proj.weight",
    }) != nullptr;
}

StatusOr<std::unique_ptr<VisionEncoder>> VisionEncoder::load(const std::string& path, Device& dev) {
    std::unique_ptr<ModelArchive> ar;
    {
        std::ifstream f(path, std::ios::binary);
        char magic[4]{};
        if (f && f.read(magic, 4) && std::memcmp(magic, "RAD1", 4) == 0) {
            auto r = load_rad_vision_only(path);
            if (!r) return r.status();
            ar = std::move(*r);
        }
    }
    if (!ar) {
        auto r = load_model_archive(path);
        if (!r) return r.status();
        ar = std::move(*r);
    }
    return load_embedded(*ar, dev);
}

StatusOr<std::unique_ptr<VisionEncoder>> VisionEncoder::load_embedded(const ModelArchive& ar, Device& dev) {
    if (!archive_has_vision_tower(ar)) {
        return Status::not_found("ModelArchive does not contain a vision tower");
    }

    VisionConfig cfg = ar.config.vision.enabled()
        ? VisionConfig::from_model_config(ar.config.vision, ar.config.hidden_size)
        : VisionConfig{};

    const bool has_pixtral_st = (ar.find_tensor("vision_encoder.patch_conv.weight") != nullptr);
    const bool has_pixtral_rad = (ar.find_tensor("v.ln_pre.weight") != nullptr ||
                                  ar.find_tensor("v.patch_merger.weight") != nullptr ||
                                  ar.find_tensor("v.adapter.in.weight") != nullptr);
    const bool has_gemma4_unified = (ar.find_tensor("model.vision_embedder.patch_dense.weight") != nullptr);
    const bool has_muse_glimmer = (ar.find_tensor("model.vision_tower.patch_embedder.patch_embedding.weight") != nullptr ||
                                   ar.find_tensor("model.vision_adapter.fc1.weight") != nullptr);
    const bool has_llama4 = (ar.find_tensor("vision_model.patch_embedding.linear.weight") != nullptr ||
                             ar.find_tensor("vision_model.vision_adapter.mlp.fc1.weight") != nullptr ||
                             ar.find_tensor("mm.model.mlp.1.weight") != nullptr);
    const bool has_glm4v = (ar.find_tensor("model.visual.downsample.weight") != nullptr ||
                            ar.find_tensor("model.visual.merger.gate_proj.weight") != nullptr ||
                            ar.find_tensor("mm.gate.weight") != nullptr);
    const bool has_deepseek4v = (ar.find_tensor("aligner.layers.0.weight") != nullptr ||
                                 ar.find_tensor("vision.patch_embed.weight") != nullptr ||
                                 ar.find_tensor("v.img_start_emb") != nullptr ||
                                 ar.find_tensor("mm.img_start_emb") != nullptr);
    const bool has_minimax_m3v = (ar.find_tensor("mm.merger.fc1.weight") != nullptr ||
                                  ar.find_tensor("vision_tower.patch_embed.proj.weight") != nullptr);
    const bool has_internvl = (ar.find_tensor("mlp1.1.weight") != nullptr ||
                               ar.find_tensor("mlp1.0.weight") != nullptr);
    const bool has_qwenvl = (find_any_vis(ar, {
        "v.merger.fc1.weight", "model.visual.merger.linear_fc1.weight",
        "visual.merger.linear_fc1.weight", "v.pos.weight", "model.visual.pos_embed.weight"
    }) != nullptr);

    if (!ar.config.vision.enabled()) {
        if (has_gemma4_unified) {
            cfg.family = ModelConfig::VisionFamily::Gemma4Unified;
            cfg.num_layers = 0u;
            cfg.patch_size = 16u;
            cfg.spatial_merge_size = 3u;
            cfg.max_soft_tokens = 280u;
            cfg.layer_norm_eps = 1e-6f;
            cfg.image_mean[0] = 0.0f; cfg.image_mean[1] = 0.0f; cfg.image_mean[2] = 0.0f;
            cfg.image_std[0]  = 1.0f; cfg.image_std[1]  = 1.0f; cfg.image_std[2]  = 1.0f;
        } else if (has_muse_glimmer) {
            cfg.family = ModelConfig::VisionFamily::MuseGlimmer;
            cfg.patch_size = 14u;
            cfg.spatial_merge_size = 2u;
            cfg.sparse_factor = 4u;
            cfg.window_size = 8u;
            cfg.gelu_tanh = false;
            cfg.layer_norm_eps = 1e-6f;
            cfg.rope_theta = 10000.0f;
            cfg.image_mean[0] = 0.5f; cfg.image_mean[1] = 0.5f; cfg.image_mean[2] = 0.5f;
            cfg.image_std[0]  = 0.5f; cfg.image_std[1]  = 0.5f; cfg.image_std[2]  = 0.5f;
        } else if (has_llama4) {
            cfg.family = ModelConfig::VisionFamily::Llama4;
            cfg.patch_size = 14u;
            cfg.spatial_merge_size = 2u;
            cfg.has_class_embedding = true;
            cfg.gelu_tanh = false;
            cfg.layer_norm_eps = 1e-5f;
            cfg.rope_theta = 10000.0f;
            cfg.image_mean[0] = 0.5f; cfg.image_mean[1] = 0.5f; cfg.image_mean[2] = 0.5f;
            cfg.image_std[0]  = 0.5f; cfg.image_std[1]  = 0.5f; cfg.image_std[2]  = 0.5f;
        } else if (has_glm4v) {
            cfg.family = ModelConfig::VisionFamily::Glm4V;
            cfg.use_rmsnorm = true;
            cfg.patch_size = 14u;
            cfg.temporal_patch_size = 2u;
            cfg.spatial_merge_size = 2u;
            cfg.gelu_tanh = false;
            cfg.layer_norm_eps = 1e-5f;
            cfg.rope_theta = 10000.0f;
        } else if (has_deepseek4v) {
            cfg.family = ModelConfig::VisionFamily::DeepSeek4V;
            cfg.use_rmsnorm = true;
            cfg.patch_size = 14u;
            cfg.spatial_merge_size = 3u;
            cfg.gelu_tanh = false;
            cfg.layer_norm_eps = 1e-6f;
            cfg.rope_theta = 10000.0f;
        } else if (has_minimax_m3v) {
            cfg.family = ModelConfig::VisionFamily::MiniMaxM3V;
            cfg.use_rmsnorm = false;
            cfg.patch_size = 14u;
            cfg.temporal_patch_size = 2u;
            cfg.spatial_merge_size = 2u;
            cfg.gelu_tanh = false;
            cfg.layer_norm_eps = 1e-6f;
            cfg.rope_theta = 10000.0f;
        } else if (has_internvl) {
            cfg.family = ModelConfig::VisionFamily::InternVL;
            cfg.patch_size = 14u;
            cfg.spatial_merge_size = 2u;
            cfg.has_class_embedding = true;
            cfg.gelu_tanh = false;
            cfg.layer_norm_eps = 1e-6f;
        } else if (has_pixtral_st || has_pixtral_rad) {
            cfg.family = ModelConfig::VisionFamily::Pixtral;
            cfg.use_rmsnorm = true;
            cfg.spatial_merge_size = 2u;
            cfg.temporal_patch_size = 1u;
            cfg.patch_size = 14u;
            cfg.layer_norm_eps = 1e-5f;
            cfg.rope_theta = 10000.0f;
            cfg.pixtral_rope_neox = has_pixtral_rad && !has_pixtral_st;
            cfg.image_mean[0] = 0.48145466f; cfg.image_mean[1] = 0.4578275f; cfg.image_mean[2] = 0.40821073f;
            cfg.image_std[0]  = 0.26862954f; cfg.image_std[1]  = 0.26130258f; cfg.image_std[2]  = 0.27577711f;
        } else if (has_qwenvl) {
            cfg.family = ModelConfig::VisionFamily::QwenVL;
            cfg.use_rmsnorm = false;
            cfg.spatial_merge_size = 2u;
            cfg.temporal_patch_size = 2u;
            cfg.patch_size = 16u;
            cfg.layer_norm_eps = 1e-6f;
            cfg.rope_theta = 10000.0f;
            cfg.gelu_tanh = true;
            cfg.image_mean[0] = 0.5f; cfg.image_mean[1] = 0.5f; cfg.image_mean[2] = 0.5f;
            cfg.image_std[0]  = 0.5f; cfg.image_std[1]  = 0.5f; cfg.image_std[2]  = 0.5f;
        } else {
            cfg.family = ModelConfig::VisionFamily::Clip;
        }
    }

    if (const auto* pw = find_any_vis(ar, {
            "vision_encoder.patch_conv.weight", "v.patch.weight",
            "model.visual.patch_embed.proj.weight", "visual.patch_embed.proj.weight",
            "model.vision_tower.patch_embedder.patch_embedding.weight",
            "vision_model.patch_embedding.linear.weight",
            "vision.patch_embed.weight", "vision_tower.patch_embed.proj.weight",
            "v.patch_embd.weight", "vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "model.vision_tower.vision_model.embeddings.patch_embedding.weight"})) {
        if (!pw->shape.empty()) cfg.hidden_size = static_cast<uint32_t>(pw->shape[0]);
        if (pw->shape.size() == 4) {
            cfg.num_channels = static_cast<uint32_t>(pw->shape[1]);
            cfg.patch_size = static_cast<uint32_t>(pw->shape[2]);
        } else if (pw->shape.size() == 5) {
            cfg.num_channels = static_cast<uint32_t>(pw->shape[1]);
            cfg.temporal_patch_size = static_cast<uint32_t>(pw->shape[2]);
            cfg.patch_size = static_cast<uint32_t>(pw->shape[3]);
        }
    }
    if (const auto* pos = find_any_vis(ar, {
            "v.pos.weight", "model.visual.pos_embed.weight", "visual.pos_embed.weight",
            "model.visual.embeddings.position_embedding.weight",
            "model.vision_tower.patch_embedder.position_embedding_table.weight",
            "vision_model.positional_embedding_vlm",
            "v.position_embd.weight", "vision_model.embeddings.position_embedding.weight",
            "vision_model.embeddings.position_embedding",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "model.vision_tower.vision_model.embeddings.position_embedding.weight"})) {
        if (pos->shape.size() >= 2) {
            const uint32_t n_tok = static_cast<uint32_t>(pos->shape[pos->shape.size() - 2]);
            cfg.num_position_embeddings = n_tok;
            if (cfg.family == ModelConfig::VisionFamily::Clip || cfg.family == ModelConfig::VisionFamily::Siglip ||
                cfg.family == ModelConfig::VisionFamily::InternVL || cfg.family == ModelConfig::VisionFamily::Llama4) {
                cfg.has_class_embedding = (find_any_vis(ar, {
                    "v.class_embd", "vision_model.class_embedding",
                    "vision_model.embeddings.class_embedding",
                    "vision_tower.vision_model.embeddings.class_embedding"
                }) != nullptr);
                const uint32_t n_patches = n_tok - (cfg.has_class_embedding ? 1u : 0u);
                const uint32_t grid = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(n_patches))));
                if (grid * grid == n_patches) cfg.image_size = grid * cfg.patch_size;
            }
        }
    }

    // Count layers across all naming conventions
    uint32_t n_layers = 0;
    for (uint32_t l = 0; l < 128; ++l) {
        const std::string ls = std::to_string(l);
        if (find_any_vis(ar, {
                "vision_encoder.transformer.layers." + ls + ".attention.wq.weight",
                "v.blk." + ls + ".qkv.weight",
                "v.blk." + ls + ".attn_q.weight",
                "v.blk." + ls + ".attn_qkv.weight",
                "model.visual.blocks." + ls + ".attn.qkv.weight",
                "visual.blocks." + ls + ".attn.qkv.weight",
                "vision.blocks." + ls + ".attn.qkv.weight",
                "vision_tower.blocks." + ls + ".attn.qkv.weight",
                "model.vision_tower.layers." + ls + ".attn.q_proj.weight",
                "model.vision_tower.layers." + ls + ".attn.qkv.weight",
                "vision_model.model.layers." + ls + ".self_attn.q_proj.weight",
                "vision_model.encoder.layers." + ls + ".self_attn.q_proj.weight",
                "vision_model.encoder.layers." + ls + ".attn.qkv.weight",
                "vision_tower.vision_model.encoder.layers." + ls + ".self_attn.q_proj.weight",
                "model.vision_tower.vision_model.encoder.layers." + ls + ".self_attn.q_proj.weight"})) {
            n_layers = l + 1u;
        } else {
            break;
        }
    }
    if (n_layers > 0u) cfg.num_layers = n_layers;

    if (const auto* up = find_any_vis(ar, {
            "vision_encoder.transformer.layers.0.feed_forward.w1.weight",
            "v.blk.0.fc1.weight", "v.blk.0.w1.weight", "v.blk.0.ffn_up.weight", "v.blk.0.ffn_gate.weight",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.gate_proj.weight",
            "visual.blocks.0.mlp.linear_fc1.weight",
            "vision.blocks.0.mlp.gate_proj.weight",
            "vision_tower.blocks.0.mlp.fc1.weight",
            "model.vision_tower.layers.0.mlp.fc1.weight",
            "vision_model.model.layers.0.mlp.fc1.weight",
            "vision_model.encoder.layers.0.mlp.fc1.weight",
            "vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight",
            "model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight"})) {
        if (up->shape.size() == 2) cfg.intermediate_size = static_cast<uint32_t>(up->shape[0]);
    }
    if (has_gemma4_unified) {
        if (const auto* pd = ar.find_tensor("model.vision_embedder.patch_dense.weight"); pd && pd->shape.size() == 2) {
            cfg.hidden_size = static_cast<uint32_t>(pd->shape[0]);
            const uint32_t mps = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(pd->shape[1]) / 3.0)));
            if (cfg.patch_size > 0u && mps > 0u && (mps % cfg.patch_size) == 0u) {
                cfg.spatial_merge_size = mps / cfg.patch_size;
            }
        }
        if (const auto* pe = ar.find_tensor("model.vision_embedder.pos_embedding"); pe && !pe->shape.empty()) {
            cfg.num_position_embeddings = static_cast<uint32_t>(pe->shape[0]);
        }
        if (const auto* ep = ar.find_tensor("model.embed_vision.embedding_projection.weight"); ep && ep->shape.size() == 2) {
            cfg.projection_dim = static_cast<uint32_t>(ep->shape[0]);
        }
        if (cfg.num_heads == 0u) cfg.num_heads = 1u;
    }
    if (const auto* proj = find_any_vis(ar, {
            "model.vision_projection.weight",
            "model.visual.merger.down_proj.weight", "mm.down.weight",
            "mm.merger.fc2.weight", "multi_modal_projector.post_fc2.weight",
            "aligner.layers.2.weight", "mlp1.3.weight",
            "vision_language_adapter.w_out.weight", "v.adapter.out.weight",
            "v.merger.fc2.weight", "model.visual.merger.linear_fc2.weight", "visual.merger.linear_fc2.weight",
            "mm.2.weight", "mm.b.weight", "multi_modal_projector.linear_2.weight",
            "model.multi_modal_projector.linear_2.weight",
            "mm.0.weight", "mm.a.weight", "multi_modal_projector.linear_1.weight"})) {
        if (proj->shape.size() == 2) cfg.projection_dim = static_cast<uint32_t>(proj->shape[0]);
    }
    if (cfg.num_heads == 0u || (cfg.hidden_size % cfg.num_heads) != 0u) {
        if (cfg.family == ModelConfig::VisionFamily::QwenVL && (cfg.hidden_size % 16u) == 0u) {
            cfg.num_heads = 16u;
        } else if (cfg.family == ModelConfig::VisionFamily::Pixtral && (cfg.hidden_size % 128u) == 0u) {
            cfg.num_heads = cfg.hidden_size / 128u;
        } else if (cfg.family == ModelConfig::VisionFamily::MuseGlimmer && (cfg.hidden_size % 24u) == 0u) {
            cfg.num_heads = 24u;
        } else {
            cfg.num_heads = std::max<uint32_t>(1u, cfg.hidden_size / 64u);
        }
    }

    return load_from_archive(ar, cfg, dev);
}

StatusOr<std::unique_ptr<VisionEncoder>> VisionEncoder::load_from_archive(
    const ModelArchive& ar, const VisionConfig& cfg, Device& dev) {
    const bool is_g4u = (cfg.family == ModelConfig::VisionFamily::Gemma4Unified);
    if (cfg.hidden_size == 0 || cfg.patch_size == 0 ||
        (!is_g4u && (cfg.num_layers == 0 || cfg.num_heads == 0 || (cfg.hidden_size % cfg.num_heads) != 0))) {
        return Status::invalid_argument("Invalid VisionConfig dimensions");
    }

    auto enc = std::make_unique<VisionEncoder>();
    enc->cfg_ = cfg;
    enc->dev_ = &dev;

    auto upload_wt = [&](const WeightTensor& wt) -> StatusOr<DevMat> {
        DevMat dm;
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
        std::vector<float> f32 = decode_tensor_f32(wt);
        auto b_or = dev.allocate(f32.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        Status st = dev.copy_to_device(**b_or, 0, f32.data(), f32.size() * sizeof(float));
        if (!st) return st;
        dm.buf = std::move(*b_or);
        dm.dtype = DType::F32;
        dm.scale = 1.0f;
        return dm;
    };

    // Special path: Gemma 4 Unified encoder-free patch embedder
    if (is_g4u) {
        const auto* pd = ar.find_tensor("model.vision_embedder.patch_dense.weight");
        const auto* ep = ar.find_tensor("model.embed_vision.embedding_projection.weight");
        const auto* pe = ar.find_tensor("model.vision_embedder.pos_embedding");
        if (!pd || !ep || !pe) {
            return Status::not_found("Gemma4Unified VisionEncoder missing required patch_dense / pos_embedding / embedding_projection");
        }
        enc->patch_in_dim_ = static_cast<uint32_t>(pd->shape.size() >= 2 ? pd->shape[1] : 0);
        auto up = upload_wt(*pd); if (!up) return up.status();
        enc->patch_w_dev_ = std::move(*up);
        if (const auto* t = ar.find_tensor("model.vision_embedder.patch_dense.bias")) enc->patch_b_ = decode_tensor_f32(*t);
        if (const auto* t = ar.find_tensor("model.vision_embedder.patch_ln1.weight")) enc->patch_ln1_w_ = decode_tensor_f32(*t);
        if (const auto* t = ar.find_tensor("model.vision_embedder.patch_ln1.bias"))   enc->patch_ln1_b_ = decode_tensor_f32(*t);
        if (const auto* t = ar.find_tensor("model.vision_embedder.patch_ln2.weight")) enc->patch_ln2_w_ = decode_tensor_f32(*t);
        if (const auto* t = ar.find_tensor("model.vision_embedder.patch_ln2.bias"))   enc->patch_ln2_b_ = decode_tensor_f32(*t);
        if (const auto* t = ar.find_tensor("model.vision_embedder.pos_norm.weight"))  enc->pos_norm_w_  = decode_tensor_f32(*t);
        if (const auto* t = ar.find_tensor("model.vision_embedder.pos_norm.bias"))    enc->pos_norm_b_  = decode_tensor_f32(*t);
        enc->pos_embd_ = decode_tensor_f32(*pe);
        enc->pos_embd_size_ = !pe->shape.empty() ? static_cast<uint32_t>(pe->shape[0]) : 0u;
        enc->mm0_out_dim_ = static_cast<uint32_t>(ep->shape[0]);
        enc->mm0_in_dim_  = static_cast<uint32_t>(ep->shape[1]);
        enc->cfg_.projection_dim = enc->mm0_out_dim_;
        auto ue = upload_wt(*ep); if (!ue) return ue.status();
        enc->mm0_w_ = std::move(*ue);
        SI_LOG_INFO("Loaded VisionEncoder (Gemma4Unified) on %s: dim=%u patch=%ux%u=%u max_soft=%u -> proj=%u",
                    dev.info().id.c_str(), enc->cfg_.hidden_size, enc->cfg_.patch_size,
                    enc->cfg_.spatial_merge_size, enc->cfg_.patch_size * enc->cfg_.spatial_merge_size,
                    enc->cfg_.max_soft_tokens, enc->cfg_.projection_dim);
        return enc;
    }

    const auto* pw = find_any_vis(ar, {
        "vision_encoder.patch_conv.weight", "v.patch.weight",
        "model.visual.patch_embed.proj.weight", "visual.patch_embed.proj.weight",
        "model.vision_tower.patch_embedder.patch_embedding.weight",
        "vision_model.patch_embedding.linear.weight",
        "vision.patch_embed.weight", "vision_tower.patch_embed.proj.weight",
        "v.patch_embd.weight", "vision_model.embeddings.patch_embedding.weight",
        "vision_tower.vision_model.embeddings.patch_embedding.weight",
        "model.vision_tower.vision_model.embeddings.patch_embedding.weight"});
    if (!pw) return Status::not_found("VisionEncoder missing patch embedding weight");
    {
        uint64_t total_elems = 1;
        for (int64_t d : pw->shape) total_elems *= static_cast<uint64_t>(d);
        enc->patch_in_dim_ = static_cast<uint32_t>(total_elems / cfg.hidden_size);
        if (const auto* pw1 = ar.find_tensor("v.patch_embd.weight.1");
            pw1 && pw->name == "v.patch_embd.weight") {
            // Interleave GGUF split temporal Conv3D [H, C, P, P] + [H, C, P, P] -> [H, C, 2, P, P]
            // so BOTH static images (f0==f1) AND true 2-frame videos (f0!=f1) use exact Conv3D!
            std::vector<float> w0 = decode_tensor_f32(*pw);
            std::vector<float> w1 = decode_tensor_f32(*pw1);
            const uint32_t C = std::max<uint32_t>(1u, enc->cfg_.num_channels);
            const std::size_t ch_stride = enc->patch_in_dim_ / C;
            if (w0.size() == w1.size() && ch_stride * C == enc->patch_in_dim_) {
                std::vector<float> merged(w0.size() * 2u);
                for (uint32_t h = 0; h < cfg.hidden_size; ++h) {
                    for (uint32_t c = 0; c < C; ++c) {
                        const std::size_t src_off = (static_cast<std::size_t>(h) * C + c) * ch_stride;
                        const std::size_t dst_off = (static_cast<std::size_t>(h) * C + c) * (2u * ch_stride);
                        std::memcpy(merged.data() + dst_off, w0.data() + src_off, ch_stride * sizeof(float));
                        std::memcpy(merged.data() + dst_off + ch_stride, w1.data() + src_off, ch_stride * sizeof(float));
                    }
                }
                auto b_or = dev.allocate(merged.size() * sizeof(float), MemDomain::DeviceLocal);
                if (!b_or) return b_or.status();
                Status st = dev.copy_to_device(**b_or, 0, merged.data(), merged.size() * sizeof(float));
                if (!st) return st;
                enc->patch_w_dev_.buf = std::move(*b_or);
                enc->patch_w_dev_.dtype = DType::F32;
                enc->patch_w_dev_.scale = 1.0f;
                enc->patch_in_dim_ *= 2u;
                enc->cfg_.temporal_patch_size = 2u;
            }
        }
        if (!enc->patch_w_dev_.valid()) {
            auto upw = upload_wt(*pw);
            if (!upw) return upw.status();
            enc->patch_w_dev_ = std::move(*upw);
        }
    }

    if (const auto* pb = find_any_vis(ar, {
            "vision_encoder.patch_conv.bias", "v.patch.bias",
            "model.visual.patch_embed.proj.bias", "visual.patch_embed.proj.bias",
            "model.vision_tower.patch_embedder.patch_embedding.bias",
            "vision_model.patch_embedding.linear.bias",
            "vision.patch_embed.bias", "vision_tower.patch_embed.proj.bias",
            "v.patch_embd.bias", "vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "model.vision_tower.vision_model.embeddings.patch_embedding.bias"})) {
        enc->patch_b_ = decode_tensor_f32(*pb);
    }
    if (const auto* ce = find_any_vis(ar, {
            "v.class_embd", "vision_model.class_embedding",
            "vision_model.embeddings.class_embedding",
            "vision_tower.vision_model.embeddings.class_embedding"})) {
        enc->class_embd_ = decode_tensor_f32(*ce);
        enc->cfg_.has_class_embedding = true;
    }
    if (const auto* pe = find_any_vis(ar, {
            "v.pos.weight", "model.visual.pos_embed.weight", "visual.pos_embed.weight",
            "model.visual.embeddings.position_embedding.weight",
            "model.vision_tower.patch_embedder.position_embedding_table.weight",
            "vision_model.positional_embedding_vlm",
            "v.position_embd.weight", "vision_model.embeddings.position_embedding.weight",
            "vision_model.embeddings.position_embedding",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "model.vision_tower.vision_model.embeddings.position_embedding.weight"})) {
        enc->pos_embd_ = decode_tensor_f32(*pe);
        if (pe->shape.size() >= 2) enc->cfg_.num_position_embeddings = static_cast<uint32_t>(pe->shape[pe->shape.size() - 2]);
    }
    if (const auto* pre_w = find_any_vis(ar, {
            "vision_encoder.ln_pre.weight", "model.vision_tower.ln_pre.weight",
            "vision_model.layernorm_pre.weight",
            "v.ln_pre.weight", "v.pre_ln.weight",
            "vision_model.pre_layrnorm.weight", "vision_tower.vision_model.pre_layrnorm.weight"})) {
        enc->pre_ln_w_ = decode_tensor_f32(*pre_w);
    }
    if (const auto* pre_b = find_any_vis(ar, {
            "model.vision_tower.ln_pre.bias", "vision_model.layernorm_pre.bias",
            "v.pre_ln.bias", "vision_model.pre_layrnorm.bias", "vision_tower.vision_model.pre_layrnorm.bias"})) {
        enc->pre_ln_b_ = decode_tensor_f32(*pre_b);
    }
    if (const auto* post_w = find_any_vis(ar, {
            "pre_mm_projector_norm.weight", "v.pre_mm_norm.weight",
            "model.vision_tower.ln_post.weight", "vision_model.layernorm_post.weight",
            "model.visual.post_layernorm.weight",
            "v.merger.norm.weight", "model.visual.merger.norm.weight", "visual.merger.norm.weight",
            "v.post_ln.weight", "vision_model.post_layernorm.weight",
            "vision_tower.vision_model.post_layernorm.weight",
            "model.vision_tower.vision_model.post_layernorm.weight"})) {
        enc->post_ln_w_ = decode_tensor_f32(*post_w);
    }
    if (const auto* post_b = find_any_vis(ar, {
            "model.vision_tower.ln_post.bias", "vision_model.layernorm_post.bias",
            "model.visual.post_layernorm.bias",
            "v.merger.norm.bias", "model.visual.merger.norm.bias", "visual.merger.norm.bias",
            "v.post_ln.bias", "vision_model.post_layernorm.bias",
            "vision_tower.vision_model.post_layernorm.bias",
            "model.vision_tower.vision_model.post_layernorm.bias"})) {
        enc->post_ln_b_ = decode_tensor_f32(*post_b);
    }

    enc->layers_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        auto& vl = enc->layers_[l];
        const std::string ls = std::to_string(l);
        const std::string p   = "v.blk." + ls + ".";
        const std::string px  = "vision_encoder.transformer.layers." + ls + ".";
        const std::string qv1 = "model.visual.blocks." + ls + ".";
        const std::string qv2 = "visual.blocks." + ls + ".";
        const std::string mg  = "model.vision_tower.layers." + ls + ".";
        const std::string l4  = "vision_model.model.layers." + ls + ".";
        const std::string ds  = "vision.blocks." + ls + ".";
        const std::string mm  = "vision_tower.blocks." + ls + ".";
        const std::string hp1 = "vision_model.encoder.layers." + ls + ".";
        const std::string hp2 = "vision_tower.vision_model.encoder.layers." + ls + ".";
        const std::string hp3 = "model.vision_tower.vision_model.encoder.layers." + ls + ".";

        if (const auto* t = find_any_vis(ar, {px + "attention_norm.weight", p + "norm1.weight", p + "ln1.weight",
                qv1 + "norm1.weight", qv2 + "norm1.weight", mg + "norm1.weight", l4 + "input_layernorm.weight",
                ds + "norm1.weight", mm + "norm1.weight", hp1 + "norm1.weight",
                hp1 + "layer_norm1.weight", hp2 + "layer_norm1.weight", hp3 + "layer_norm1.weight"})) vl.ln1_w = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "norm1.bias", p + "ln1.bias",
                qv1 + "norm1.bias", qv2 + "norm1.bias", mg + "norm1.bias", l4 + "input_layernorm.bias",
                ds + "norm1.bias", mm + "norm1.bias", hp1 + "norm1.bias",
                hp1 + "layer_norm1.bias", hp2 + "layer_norm1.bias", hp3 + "layer_norm1.bias"})) vl.ln1_b = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {px + "ffn_norm.weight", p + "norm2.weight", p + "ln2.weight",
                qv1 + "norm2.weight", qv2 + "norm2.weight", mg + "norm2.weight", l4 + "post_attention_layernorm.weight",
                ds + "norm2.weight", mm + "norm2.weight", hp1 + "norm2.weight",
                hp1 + "layer_norm2.weight", hp2 + "layer_norm2.weight", hp3 + "layer_norm2.weight"})) vl.ln2_w = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "norm2.bias", p + "ln2.bias",
                qv1 + "norm2.bias", qv2 + "norm2.bias", mg + "norm2.bias", l4 + "post_attention_layernorm.bias",
                ds + "norm2.bias", mm + "norm2.bias", hp1 + "norm2.bias",
                hp1 + "layer_norm2.bias", hp2 + "layer_norm2.bias", hp3 + "layer_norm2.bias"})) vl.ln2_b = decode_tensor_f32(*t);

        const auto* tqkv = find_any_vis(ar, {p + "qkv.weight", p + "attn_qkv.weight",
                qv1 + "attn.qkv.weight", qv2 + "attn.qkv.weight", mg + "attn.qkv.weight",
                ds + "attn.qkv.weight", mm + "attn.qkv.weight", hp1 + "attn.qkv.weight"});
        if (tqkv) {
            auto u = upload_wt(*tqkv); if (!u) return u.status(); vl.wqkv = std::move(*u);
            if (const auto* b = find_any_vis(ar, {p + "qkv.bias", p + "attn_qkv.bias",
                    qv1 + "attn.qkv.bias", qv2 + "attn.qkv.bias", mg + "attn.qkv.bias",
                    ds + "attn.qkv.bias", mm + "attn.qkv.bias", hp1 + "attn.qkv.bias"})) vl.bqkv = decode_tensor_f32(*b);
        } else {
            const auto* tq = find_any_vis(ar, {px + "attention.wq.weight", p + "attn_q.weight",
                    mg + "attn.q_proj.weight", l4 + "self_attn.q_proj.weight",
                    hp1 + "self_attn.q_proj.weight", hp2 + "self_attn.q_proj.weight", hp3 + "self_attn.q_proj.weight"});
            const auto* tk = find_any_vis(ar, {px + "attention.wk.weight", p + "attn_k.weight",
                    mg + "attn.k_proj.weight", l4 + "self_attn.k_proj.weight",
                    hp1 + "self_attn.k_proj.weight", hp2 + "self_attn.k_proj.weight", hp3 + "self_attn.k_proj.weight"});
            const auto* tv = find_any_vis(ar, {px + "attention.wv.weight", p + "attn_v.weight",
                    mg + "attn.v_proj.weight", l4 + "self_attn.v_proj.weight",
                    hp1 + "self_attn.v_proj.weight", hp2 + "self_attn.v_proj.weight", hp3 + "self_attn.v_proj.weight"});
            if (!tq || !tk || !tv) {
                return Status::not_found("VisionEncoder missing Q/K/V weights at layer " + ls);
            }
            auto uq = upload_wt(*tq); if (!uq) return uq.status(); vl.wq = std::move(*uq);
            auto uk = upload_wt(*tk); if (!uk) return uk.status(); vl.wk = std::move(*uk);
            auto uv = upload_wt(*tv); if (!uv) return uv.status(); vl.wv = std::move(*uv);
            if (const auto* t = find_any_vis(ar, {p + "attn_q.bias", mg + "attn.q_proj.bias", l4 + "self_attn.q_proj.bias",
                    hp1 + "self_attn.q_proj.bias", hp2 + "self_attn.q_proj.bias", hp3 + "self_attn.q_proj.bias"})) vl.bq = decode_tensor_f32(*t);
            if (const auto* t = find_any_vis(ar, {p + "attn_k.bias", mg + "attn.k_proj.bias", l4 + "self_attn.k_proj.bias",
                    hp1 + "self_attn.k_proj.bias", hp2 + "self_attn.k_proj.bias", hp3 + "self_attn.k_proj.bias"})) vl.bk = decode_tensor_f32(*t);
            if (const auto* t = find_any_vis(ar, {p + "attn_v.bias", mg + "attn.v_proj.bias", l4 + "self_attn.v_proj.bias",
                    hp1 + "self_attn.v_proj.bias", hp2 + "self_attn.v_proj.bias", hp3 + "self_attn.v_proj.bias"})) vl.bv = decode_tensor_f32(*t);
        }

        const auto* to = find_any_vis(ar, {px + "attention.wo.weight", p + "proj.weight", p + "attn_out.weight",
                qv1 + "attn.proj.weight", qv2 + "attn.proj.weight", mg + "attn.proj.weight",
                l4 + "self_attn.o_proj.weight", ds + "attn.proj.weight", mm + "attn.proj.weight", hp1 + "attn.proj.weight",
                hp1 + "self_attn.out_proj.weight", hp2 + "self_attn.out_proj.weight", hp3 + "self_attn.out_proj.weight"});
        if (!to) return Status::not_found("VisionEncoder missing attention output weight at layer " + ls);
        auto uo = upload_wt(*to); if (!uo) return uo.status(); vl.wo = std::move(*uo);
        if (const auto* t = find_any_vis(ar, {p + "proj.bias", p + "attn_out.bias", qv1 + "attn.proj.bias",
                qv2 + "attn.proj.bias", mg + "attn.proj.bias", l4 + "self_attn.o_proj.bias",
                ds + "attn.proj.bias", mm + "attn.proj.bias", hp1 + "attn.proj.bias",
                hp1 + "self_attn.out_proj.bias", hp2 + "self_attn.out_proj.bias",
                hp3 + "self_attn.out_proj.bias"})) vl.bo = decode_tensor_f32(*t);

        // FFN: SwiGLU (gate+up+down) OR standard 2-layer MLP (fc1/ffn_up, fc2/ffn_down)
        const auto* tw1 = find_any_vis(ar, {px + "feed_forward.w1.weight", p + "w1.weight", p + "ffn_gate.weight",
                qv1 + "mlp.gate_proj.weight", ds + "mlp.gate_proj.weight"});
        const auto* tw3 = find_any_vis(ar, {px + "feed_forward.w3.weight", p + "w3.weight", p + "ffn_up.weight",
                qv1 + "mlp.up_proj.weight", ds + "mlp.up_proj.weight"});
        const auto* tw2 = find_any_vis(ar, {px + "feed_forward.w2.weight", p + "w2.weight", p + "ffn_down.weight",
                qv1 + "mlp.down_proj.weight", ds + "mlp.down_proj.weight"});
        if (tw1 && tw3 && tw2) {
            auto ug = upload_wt(*tw1); if (!ug) return ug.status(); vl.ffn_gate = std::move(*ug);
            auto uu = upload_wt(*tw3); if (!uu) return uu.status(); vl.ffn_up = std::move(*uu);
            auto ud = upload_wt(*tw2); if (!ud) return ud.status(); vl.ffn_down = std::move(*ud);
            if (const auto* t = find_any_vis(ar, {p + "ffn_gate.bias", qv1 + "mlp.gate_proj.bias", ds + "mlp.gate_proj.bias"})) vl.ffn_gate_b = decode_tensor_f32(*t);
            if (const auto* t = find_any_vis(ar, {p + "ffn_up.bias", qv1 + "mlp.up_proj.bias", ds + "mlp.up_proj.bias"})) vl.ffn_up_b = decode_tensor_f32(*t);
            if (const auto* t = find_any_vis(ar, {p + "ffn_down.bias", qv1 + "mlp.down_proj.bias", ds + "mlp.down_proj.bias"})) vl.ffn_down_b = decode_tensor_f32(*t);
        } else {
            const auto* tup = find_any_vis(ar, {p + "fc1.weight", p + "ffn_up.weight",
                    qv1 + "mlp.linear_fc1.weight", qv2 + "mlp.linear_fc1.weight",
                    mg + "mlp.fc1.weight", l4 + "mlp.fc1.weight", mm + "mlp.fc1.weight",
                    hp1 + "mlp.fc1.weight", hp2 + "mlp.fc1.weight", hp3 + "mlp.fc1.weight"});
            const auto* tdn = find_any_vis(ar, {p + "fc2.weight", p + "ffn_down.weight",
                    qv1 + "mlp.linear_fc2.weight", qv2 + "mlp.linear_fc2.weight",
                    mg + "mlp.fc2.weight", l4 + "mlp.fc2.weight", mm + "mlp.fc2.weight",
                    hp1 + "mlp.fc2.weight", hp2 + "mlp.fc2.weight", hp3 + "mlp.fc2.weight"});
            if (!tup || !tdn) return Status::not_found("VisionEncoder missing FFN weights at layer " + ls);
            auto uu = upload_wt(*tup); if (!uu) return uu.status(); vl.ffn_up = std::move(*uu);
            auto ud = upload_wt(*tdn); if (!ud) return ud.status(); vl.ffn_down = std::move(*ud);
            if (const auto* t = find_any_vis(ar, {p + "fc1.bias", p + "ffn_up.bias", qv1 + "mlp.linear_fc1.bias",
                    qv2 + "mlp.linear_fc1.bias", mg + "mlp.fc1.bias", l4 + "mlp.fc1.bias", mm + "mlp.fc1.bias",
                    hp1 + "mlp.fc1.bias", hp2 + "mlp.fc1.bias", hp3 + "mlp.fc1.bias"})) vl.ffn_up_b = decode_tensor_f32(*t);
            if (const auto* t = find_any_vis(ar, {p + "fc2.bias", p + "ffn_down.bias", qv1 + "mlp.linear_fc2.bias",
                    qv2 + "mlp.linear_fc2.bias", mg + "mlp.fc2.bias", l4 + "mlp.fc2.bias", mm + "mlp.fc2.bias",
                    hp1 + "mlp.fc2.bias", hp2 + "mlp.fc2.bias", hp3 + "mlp.fc2.bias"})) vl.ffn_down_b = decode_tensor_f32(*t);
        }
    }

    // Optional spatial patch merger [out, in] (Pixtral patch_merger / Glm4V downsample Conv2d)
    if (const auto* pm = find_any_vis(ar, {
            "patch_merger.merging_layer.weight", "v.patch_merger.weight",
            "model.visual.downsample.weight", "mm.patch_merger.weight"})) {
        uint64_t total_elems = 1;
        for (int64_t d : pm->shape) total_elems *= static_cast<uint64_t>(d);
        if (!pm->shape.empty()) {
            enc->patch_merger_out_dim_ = static_cast<uint32_t>(pm->shape[0]);
            enc->patch_merger_in_dim_  = static_cast<uint32_t>(total_elems / enc->patch_merger_out_dim_);
        }
        auto upm = upload_wt(*pm);
        if (!upm) return upm.status();
        enc->patch_merger_w_ = std::move(*upm);
        if (const auto* pmb = find_any_vis(ar, {
                "patch_merger.merging_layer.bias", "v.patch_merger.bias",
                "model.visual.downsample.bias", "mm.patch_merger.bias"})) {
            enc->patch_merger_b_ = decode_tensor_f32(*pmb);
        }
    }

    // Optional projector norm (Glm4V post_projection_norm / InternVL mlp1.0)
    if (const auto* mn = find_any_vis(ar, {
            "model.visual.merger.post_projection_norm.weight", "mm.post_norm.weight", "mlp1.0.weight"})) {
        enc->mm_norm_w_ = decode_tensor_f32(*mn);
    }
    if (const auto* mnb = find_any_vis(ar, {
            "model.visual.merger.post_projection_norm.bias", "mm.post_norm.bias", "mlp1.0.bias"})) {
        enc->mm_norm_b_ = decode_tensor_f32(*mnb);
    }

    // Multimodal projector weights (mm0, optional mm1, optional mm2, optional mm3)
    const bool is_three_layer = (enc->cfg_.family == ModelConfig::VisionFamily::MuseGlimmer ||
                                 enc->cfg_.family == ModelConfig::VisionFamily::Llama4);
    const bool is_four_layer  = (enc->cfg_.family == ModelConfig::VisionFamily::MiniMaxM3V);

    if (const auto* m0 = find_any_vis(ar, {
            "model.vision_adapter.fc1.weight", "vision_model.vision_adapter.mlp.fc1.weight",
            "mm.model.mlp.1.weight", "model.visual.merger.proj.weight", "mm.fc.weight",
            "aligner.layers.0.weight", "mlp1.1.weight", "multi_modal_projector.pre_fc1.weight",
            "vision_language_adapter.w_in.weight", "v.adapter.in.weight",
            "v.merger.fc1.weight", "model.visual.merger.linear_fc1.weight", "visual.merger.linear_fc1.weight",
            "mm.0.weight", "mm.a.weight", "multi_modal_projector.linear_1.weight",
            "model.multi_modal_projector.linear_1.weight"})) {
        if (m0->shape.size() == 2) {
            enc->mm0_out_dim_ = static_cast<uint32_t>(m0->shape[0]);
            enc->mm0_in_dim_  = static_cast<uint32_t>(m0->shape[1]);
        }
        auto u0 = upload_wt(*m0);
        if (!u0) return u0.status();
        enc->mm0_w_ = std::move(*u0);
        if (const auto* b0 = find_any_vis(ar, {
                "model.vision_adapter.fc1.bias", "vision_model.vision_adapter.mlp.fc1.bias",
                "mm.model.mlp.1.bias", "model.visual.merger.proj.bias", "mm.fc.bias",
                "aligner.layers.0.bias", "mlp1.1.bias", "multi_modal_projector.pre_fc1.bias",
                "vision_language_adapter.w_in.bias", "v.adapter.in.bias",
                "v.merger.fc1.bias", "model.visual.merger.linear_fc1.bias", "visual.merger.linear_fc1.bias",
                "mm.0.bias", "mm.a.bias", "multi_modal_projector.linear_1.bias",
                "model.multi_modal_projector.linear_1.bias"})) {
            enc->mm0_b_ = decode_tensor_f32(*b0);
        }
    }

    if (is_three_layer || is_four_layer) {
        if (const auto* m1 = find_any_vis(ar, {
                "model.vision_adapter.fc2.weight", "vision_model.vision_adapter.mlp.fc2.weight",
                "mm.model.mlp.2.weight", "multi_modal_projector.pre_fc2.weight", "mm.1.weight"})) {
            if (m1->shape.size() == 2) enc->mm1_out_dim_ = static_cast<uint32_t>(m1->shape[0]);
            auto u1 = upload_wt(*m1);
            if (!u1) return u1.status();
            enc->mm1_w_ = std::move(*u1);
            if (const auto* b1 = find_any_vis(ar, {
                    "model.vision_adapter.fc2.bias", "vision_model.vision_adapter.mlp.fc2.bias",
                    "mm.model.mlp.2.bias", "multi_modal_projector.pre_fc2.bias", "mm.1.bias"})) {
                enc->mm1_b_ = decode_tensor_f32(*b1);
            }
        }
    }

    if (const auto* m2 = find_any_vis(ar, {
            "model.vision_projection.weight", "mm.merger.fc1.weight", "multi_modal_projector.post_fc1.weight",
            "aligner.layers.2.weight", "mlp1.3.weight",
            "vision_language_adapter.w_out.weight", "v.adapter.out.weight",
            "v.merger.fc2.weight", "model.visual.merger.linear_fc2.weight", "visual.merger.linear_fc2.weight",
            "mm.2.weight", "mm.b.weight", "multi_modal_projector.linear_2.weight",
            "model.multi_modal_projector.linear_2.weight"})) {
        if (m2->shape.size() == 2) {
            enc->mm2_out_dim_ = static_cast<uint32_t>(m2->shape[0]);
            enc->mm2_in_dim_  = static_cast<uint32_t>(m2->shape[1]);
        }
        auto u2 = upload_wt(*m2);
        if (!u2) return u2.status();
        enc->mm2_w_ = std::move(*u2);
        if (const auto* b2 = find_any_vis(ar, {
                "model.vision_projection.bias", "mm.merger.fc1.bias", "multi_modal_projector.post_fc1.bias",
                "aligner.layers.2.bias", "mlp1.3.bias",
                "vision_language_adapter.w_out.bias", "v.adapter.out.bias",
                "v.merger.fc2.bias", "model.visual.merger.linear_fc2.bias", "visual.merger.linear_fc2.bias",
                "mm.2.bias", "mm.b.bias", "multi_modal_projector.linear_2.bias",
                "model.multi_modal_projector.linear_2.bias"})) {
            enc->mm2_b_ = decode_tensor_f32(*b2);
        }
    }

    if (is_four_layer) {
        if (const auto* m3 = find_any_vis(ar, {
                "mm.merger.fc2.weight", "multi_modal_projector.post_fc2.weight", "mm.3.weight"})) {
            if (m3->shape.size() == 2) enc->mm3_out_dim_ = static_cast<uint32_t>(m3->shape[0]);
            auto u3 = upload_wt(*m3);
            if (!u3) return u3.status();
            enc->mm3_w_ = std::move(*u3);
            if (const auto* b3 = find_any_vis(ar, {
                    "mm.merger.fc2.bias", "multi_modal_projector.post_fc2.bias", "mm.3.bias"})) {
                enc->mm3_b_ = decode_tensor_f32(*b3);
            }
        }
    }

    // Glm4V SwiGLU projector (gate_proj, up_proj, down_proj)
    if (const auto* mgw = find_any_vis(ar, {"model.visual.merger.gate_proj.weight", "mm.gate.weight"})) {
        const auto* muw = find_any_vis(ar, {"model.visual.merger.up_proj.weight", "mm.up.weight"});
        const auto* mdw = find_any_vis(ar, {"model.visual.merger.down_proj.weight", "mm.down.weight"});
        if (muw && mdw && mgw->shape.size() == 2 && mdw->shape.size() == 2) {
            enc->mm_ffn_dim_ = static_cast<uint32_t>(mgw->shape[0]);
            enc->mm_down_out_dim_ = static_cast<uint32_t>(mdw->shape[0]);
            auto ug = upload_wt(*mgw); if (!ug) return ug.status(); enc->mm_gate_w_ = std::move(*ug);
            auto uu = upload_wt(*muw); if (!uu) return uu.status(); enc->mm_up_w_   = std::move(*uu);
            auto ud = upload_wt(*mdw); if (!ud) return ud.status(); enc->mm_down_w_ = std::move(*ud);
            if (const auto* t = find_any_vis(ar, {"model.visual.merger.gate_proj.bias", "mm.gate.bias"})) enc->mm_gate_b_ = decode_tensor_f32(*t);
            if (const auto* t = find_any_vis(ar, {"model.visual.merger.up_proj.bias", "mm.up.bias"}))     enc->mm_up_b_   = decode_tensor_f32(*t);
            if (const auto* t = find_any_vis(ar, {"model.visual.merger.down_proj.bias", "mm.down.bias"})) enc->mm_down_b_ = decode_tensor_f32(*t);
        }
    }

    // DeepSeek4V sentinel embeddings
    if (const auto* t = find_any_vis(ar, {"v.img_start_emb", "mm.img_start_emb", "aligner.img_start"}))     enc->img_start_emb_ = decode_tensor_f32(*t);
    if (const auto* t = find_any_vis(ar, {"v.img_newline_emb", "mm.img_newline_emb", "aligner.img_newline"})) enc->img_newline_emb_ = decode_tensor_f32(*t);
    if (const auto* t = find_any_vis(ar, {"v.img_end_emb", "mm.img_end_emb", "aligner.img_end"}))           enc->img_end_emb_ = decode_tensor_f32(*t);

    const char* fam_str = "CLIP";
    switch (enc->cfg_.family) {
        case ModelConfig::VisionFamily::Siglip:      fam_str = "SigLIP"; break;
        case ModelConfig::VisionFamily::Pixtral:     fam_str = "Pixtral"; break;
        case ModelConfig::VisionFamily::QwenVL:      fam_str = "QwenVL"; break;
        case ModelConfig::VisionFamily::MuseGlimmer: fam_str = "MuseGlimmer"; break;
        case ModelConfig::VisionFamily::Llama4:      fam_str = "Llama4"; break;
        case ModelConfig::VisionFamily::Glm4V:       fam_str = "Glm4V"; break;
        case ModelConfig::VisionFamily::DeepSeek4V:  fam_str = "DeepSeek4V"; break;
        case ModelConfig::VisionFamily::MiniMaxM3V:  fam_str = "MiniMaxM3V"; break;
        case ModelConfig::VisionFamily::InternVL:    fam_str = "InternVL"; break;
        default: break;
    }

    SI_LOG_INFO("Loaded VisionEncoder (%s) on %s: layers=%u dim=%u heads=%u patch=%u merge=%u -> proj=%u",
                fam_str, dev.info().id.c_str(), enc->cfg_.num_layers, enc->cfg_.hidden_size,
                enc->cfg_.num_heads, enc->cfg_.patch_size, enc->cfg_.spatial_merge_size,
                enc->cfg_.projection_dim);
    return enc;
}

// ============================================================================
// VisionEncoder Forward Passes (All 10 Families + Multi-Frame Video)
// ============================================================================

StatusOr<EncodedImage> VisionEncoder::encode_clip_siglip(const RgbImage& image) {
    const uint32_t S = cfg_.image_size;
    const uint32_t P = cfg_.patch_size;
    const uint32_t G = cfg_.grid_size();
    const uint32_t n_patches = cfg_.num_patches();
    const uint32_t seq = cfg_.num_tokens();
    const uint32_t H = cfg_.hidden_size;

    RgbImage resized = image.resize_bilinear(S, S);
    auto patches = extract_raster_patches(resized, P, cfg_.num_channels, cfg_.image_mean, cfg_.image_std, patch_in_dim_);

    std::vector<float> patch_emb;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, patch_emb, n_patches, H, patch_in_dim_);
    if (!st) return st;

    std::vector<float> h(static_cast<std::size_t>(seq) * H, 0.0f);
    uint32_t tok_off = 0;
    if (cfg_.has_class_embedding && class_embd_.size() == H) {
        std::memcpy(h.data(), class_embd_.data(), H * sizeof(float));
        tok_off = 1;
    }
    std::memcpy(h.data() + static_cast<std::size_t>(tok_off) * H, patch_emb.data(), patch_emb.size() * sizeof(float));

    if (pos_embd_.size() >= static_cast<std::size_t>(seq) * H) {
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += pos_embd_[i];
    }
    if (!pre_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), pre_ln_w_, pre_ln_b_, tmp.data(), seq, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!(st = run_vit_block(l, h, seq, false, cfg_.gelu_tanh, nullptr))) return st;
    }

    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), post_ln_w_, post_ln_b_, tmp.data(), seq, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    std::vector<float> projected(static_cast<std::size_t>(n_patches) * H);
    std::memcpy(projected.data(), h.data() + static_cast<std::size_t>(tok_off) * H, projected.size() * sizeof(float));
    if (mm0_w_.valid()) {
        std::vector<float> p0;
        if (!(st = run_linear(projected, mm0_w_, mm0_b_, p0, n_patches, mm0_out_dim_, H))) return st;
        if (mm2_w_.valid()) {
            for (float& x : p0) x = gelu_tanh_f32(x);
            std::vector<float> p2;
            if (!(st = run_linear(p0, mm2_w_, mm2_b_, p2, n_patches, mm2_out_dim_, mm0_out_dim_))) return st;
            projected = std::move(p2);
        } else {
            projected = std::move(p0);
        }
    }
    return EncodedImage{std::move(projected), n_patches, G, G};
}

StatusOr<EncodedImage> VisionEncoder::encode_pixtral(const RgbImage& image) {
    const uint32_t Psz = cfg_.patch_size;
    const uint32_t Msz = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t factor = Psz * Msz;
    const uint32_t max_edge = read_env_u32("SI_VISION_MAX_EDGE", cfg_.max_image_size > 0 ? cfg_.max_image_size : 1540u);

    uint32_t dst_w = image.width;
    uint32_t dst_h = image.height;
    const uint32_t longest = std::max(dst_w, dst_h);
    if (longest > max_edge) {
        const double sc = static_cast<double>(max_edge) / static_cast<double>(longest);
        dst_w = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(dst_w * sc)));
        dst_h = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(dst_h * sc)));
    }
    dst_w = std::clamp<uint32_t>(((dst_w + factor - 1u) / factor) * factor, factor, (max_edge / factor) * factor);
    dst_h = std::clamp<uint32_t>(((dst_h + factor - 1u) / factor) * factor, factor, (max_edge / factor) * factor);

    RgbImage resized = image.resize_bilinear(dst_w, dst_h);
    const uint32_t gh = dst_h / Psz;
    const uint32_t gw = dst_w / Psz;
    const uint32_t P = gh * gw;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    auto patches = extract_raster_patches(resized, Psz, cfg_.num_channels, cfg_.image_mean, cfg_.image_std, patch_in_dim_);
    std::vector<float> h;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, h, P, H, patch_in_dim_);
    if (!st) return st;

    if (!pre_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        rms_norm_f32(h.data(), pre_ln_w_, tmp.data(), P, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    auto rope_fn = [&](std::vector<float>& t) {
        apply_pixtral_rope_2d(t, gh, gw, n_heads, hd, cfg_.rope_theta, cfg_.pixtral_rope_neox);
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!(st = run_vit_block(l, h, P, true, cfg_.gelu_tanh, rope_fn))) return st;
    }

    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        rms_norm_f32(h.data(), post_ln_w_, tmp.data(), P, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    uint32_t mh = gh / Msz, mw = gw / Msz;
    uint32_t R = mh * mw;
    std::vector<float> cur;
    uint32_t cur_dim = H;
    if (Msz > 1u && patch_merger_w_.valid()) {
        auto packed = pack_unfold_ch_yx(h, gh, gw, H, Msz, mh, mw);
        R = mh * mw;
        if (!(st = run_linear(packed, patch_merger_w_, patch_merger_b_, cur, R, patch_merger_out_dim_, H * Msz * Msz))) {
            return st;
        }
        cur_dim = patch_merger_out_dim_;
    } else {
        cur = std::move(h);
    }

    if (mm0_w_.valid()) {
        std::vector<float> a0;
        if (!(st = run_linear(cur, mm0_w_, mm0_b_, a0, R, mm0_out_dim_, cur_dim))) return st;
        if (mm2_w_.valid()) {
            for (float& x : a0) x = cfg_.gelu_tanh ? gelu_tanh_f32(x) : gelu_exact_f32(x);
            std::vector<float> a2;
            if (!(st = run_linear(a0, mm2_w_, mm2_b_, a2, R, mm2_out_dim_, mm0_out_dim_))) return st;
            cur = std::move(a2);
        } else {
            cur = std::move(a0);
        }
    }
    return EncodedImage{std::move(cur), R, mh, mw};
}

StatusOr<EncodedImage> VisionEncoder::encode_qwen_vl_frames(const std::vector<RgbImage>& frames) {
    const uint32_t Psz = cfg_.patch_size;
    const uint32_t Tsz = std::max<uint32_t>(1u, cfg_.temporal_patch_size);
    const uint32_t Msz = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t factor = Psz * Msz;
    const uint32_t max_pixels = read_env_u32("SI_VISION_MAX_PIXELS", 784u * 784u);
    const uint32_t min_pixels = factor * factor;

    double rw = static_cast<double>(frames[0].width);
    double rh = static_cast<double>(frames[0].height);
    if (rw * rh > static_cast<double>(max_pixels)) {
        const double sc = std::sqrt(static_cast<double>(max_pixels) / (rw * rh));
        rw *= sc; rh *= sc;
    } else if (rw * rh < static_cast<double>(min_pixels)) {
        const double sc = std::sqrt(static_cast<double>(min_pixels) / (rw * rh));
        rw *= sc; rh *= sc;
    }
    const uint32_t dst_w = std::max<uint32_t>(factor, static_cast<uint32_t>(std::lround(rw / factor)) * factor);
    const uint32_t dst_h = std::max<uint32_t>(factor, static_cast<uint32_t>(std::lround(rh / factor)) * factor);

    std::vector<RgbImage> resized;
    resized.reserve(frames.size());
    for (const auto& f : frames) resized.push_back(f.resize_bilinear(dst_w, dst_h));

    const uint32_t gh = dst_h / Psz;
    const uint32_t gw = dst_w / Psz;
    const uint32_t mh = gh / Msz;
    const uint32_t mw = gw / Msz;
    const uint32_t n_pairs = (static_cast<uint32_t>(resized.size()) + Tsz - 1u) / Tsz;
    const uint32_t P = n_pairs * gh * gw;
    const uint32_t R = n_pairs * mh * mw;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    std::vector<uint32_t> patch_ts, patch_rows, patch_cols;
    auto patches = extract_temporal_merge_patches(
        resized, Psz, Tsz, Msz, cfg_.num_channels, cfg_.image_mean, cfg_.image_std,
        patch_in_dim_, patch_ts, patch_rows, patch_cols);

    std::vector<float> h;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, h, P, H, patch_in_dim_);
    if (!st) return st;

    add_bilinear_pos_embed(h, 0u, pos_embd_, 0u, cfg_.num_position_embeddings, H, patch_rows, patch_cols, gh, gw);

    auto rope_fn = [&](std::vector<float>& t) {
        apply_axial_rope_2d(t, patch_rows, patch_cols, n_heads, hd, cfg_.rope_theta, true, false);
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!(st = run_vit_block(l, h, P, false, cfg_.gelu_tanh, rope_fn))) return st;
    }

    std::vector<float> mh_buf(h.size());
    if (!post_ln_w_.empty()) {
        layer_norm_f32(h.data(), post_ln_w_, post_ln_b_, mh_buf.data(), P, H, cfg_.layer_norm_eps);
    } else {
        mh_buf = std::move(h);
    }

    const uint32_t merged_dim = H * Msz * Msz;
    std::vector<float> out = std::move(mh_buf);
    if (mm0_w_.valid()) {
        std::vector<float> m1;
        if (!(st = run_linear(out, mm0_w_, mm0_b_, m1, R, mm0_out_dim_, merged_dim))) return st;
        if (mm2_w_.valid()) {
            for (float& x : m1) x = gelu_exact_f32(x);
            std::vector<float> m2;
            if (!(st = run_linear(m1, mm2_w_, mm2_b_, m2, R, mm2_out_dim_, mm0_out_dim_))) return st;
            out = std::move(m2);
        } else {
            out = std::move(m1);
        }
    }
    return EncodedImage{std::move(out), R, mh * n_pairs, mw};
}

StatusOr<EncodedImage> VisionEncoder::encode_gemma4_unified(const RgbImage& image) {
    const uint32_t P = cfg_.patch_size;
    const uint32_t K = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t M = P * K;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t max_soft = std::max<uint32_t>(1u, read_env_u32("SI_VISION_MAX_SOFT_TOKENS", cfg_.max_soft_tokens));
    const uint64_t max_patches = static_cast<uint64_t>(max_soft) * K * K;
    const uint64_t target_px = max_patches * P * P;

    const double factor = std::sqrt(static_cast<double>(target_px) /
                                    std::max<double>(1.0, static_cast<double>(image.width) * image.height));
    uint32_t dst_h = static_cast<uint32_t>(std::floor(factor * image.height / M)) * M;
    uint32_t dst_w = static_cast<uint32_t>(std::floor(factor * image.width  / M)) * M;
    const uint32_t max_side = max_soft * M;
    if (dst_h == 0u && dst_w == 0u) {
        dst_h = M; dst_w = M;
    } else if (dst_h == 0u) {
        dst_h = M;
        dst_w = std::clamp<uint32_t>(static_cast<uint32_t>(std::floor(static_cast<double>(image.width) / image.height)) * M, M, max_side);
    } else if (dst_w == 0u) {
        dst_w = M;
        dst_h = std::clamp<uint32_t>(static_cast<uint32_t>(std::floor(static_cast<double>(image.height) / image.width)) * M, M, max_side);
    }
    while (static_cast<uint64_t>(dst_h) * dst_w > target_px && (dst_h > M || dst_w > M)) {
        if (dst_h >= dst_w && dst_h > M) dst_h -= M;
        else if (dst_w > M) dst_w -= M;
        else break;
    }

    const RgbImage resized = (image.width == dst_w && image.height == dst_h)
        ? image : image.resize_bilinear(dst_w, dst_h);

    const uint32_t gh = dst_h / M;
    const uint32_t gw = dst_w / M;
    const uint32_t N = gh * gw;
    const uint32_t patch_dim = M * M * 3u;
    if (patch_in_dim_ != patch_dim) {
        return Status::invalid_argument("Gemma4Unified patch_dense input dim mismatch");
    }

    std::vector<float> patches(static_cast<std::size_t>(N) * patch_dim);
    for (uint32_t r = 0; r < gh; ++r) {
        for (uint32_t c = 0; c < gw; ++c) {
            float* dst = patches.data() + static_cast<std::size_t>(r * gw + c) * patch_dim;
            for (uint32_t py = 0; py < M; ++py) {
                const float* src_row = resized.rgb.data() +
                    (static_cast<std::size_t>(r * M + py) * dst_w + static_cast<std::size_t>(c * M)) * 3u;
                std::memcpy(dst + static_cast<std::size_t>(py) * M * 3u, src_row, static_cast<std::size_t>(M) * 3u * sizeof(float));
            }
        }
    }

    constexpr float kPtLnEps = 1e-5f;
    std::vector<float> ln1_out(patches.size());
    layer_norm_f32(patches.data(), patch_ln1_w_, patch_ln1_b_, ln1_out.data(), N, patch_dim, kPtLnEps);

    std::vector<float> h;
    Status st = run_linear(ln1_out, patch_w_dev_, patch_b_, h, N, H, patch_dim);
    if (!st) return st;

    std::vector<float> h2(h.size());
    layer_norm_f32(h.data(), patch_ln2_w_, patch_ln2_b_, h2.data(), N, H, kPtLnEps);

    if (pos_embd_size_ > 0u && pos_embd_.size() >= static_cast<std::size_t>(pos_embd_size_) * 2u * H) {
        for (uint32_t r = 0; r < gh; ++r) {
            const uint32_t y_idx = std::min(r, pos_embd_size_ - 1u);
            const float* py_emb = pos_embd_.data() + (static_cast<std::size_t>(y_idx) * 2u + 1u) * H;
            for (uint32_t c = 0; c < gw; ++c) {
                const uint32_t x_idx = std::min(c, pos_embd_size_ - 1u);
                const float* px_emb = pos_embd_.data() + (static_cast<std::size_t>(x_idx) * 2u + 0u) * H;
                float* dst = h2.data() + static_cast<std::size_t>(r * gw + c) * H;
                for (uint32_t d = 0; d < H; ++d) dst[d] += px_emb[d] + py_emb[d];
            }
        }
    }

    std::vector<float> h3(h2.size());
    layer_norm_f32(h2.data(), pos_norm_w_, pos_norm_b_, h3.data(), N, H, kPtLnEps);

    std::vector<float> h4(h3.size());
    static const std::vector<float> kEmptyScale;
    rms_norm_f32(h3.data(), kEmptyScale, h4.data(), N, H, cfg_.layer_norm_eps);

    std::vector<float> out;
    if (!(st = run_linear(h4, mm0_w_, mm0_b_, out, N, mm0_out_dim_, mm0_in_dim_))) return st;
    return EncodedImage{std::move(out), N, gh, gw};
}

// Muse-Glimmer-1.5: bilinear pos_embed, ln_pre, 2D RoPE (col, row), window + global ViT layers,
// ln_post, 2x2 F.unfold pixel-shuffle (ch, dy, dx), 3-linear exact-GELU adapter (mm0 -> mm1 -> mm2).
StatusOr<EncodedImage> VisionEncoder::encode_muse_glimmer(const RgbImage& image) {
    const uint32_t Psz = cfg_.patch_size;
    const uint32_t Msz = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t factor = Psz * Msz;
    const uint32_t max_edge = read_env_u32("SI_VISION_MAX_EDGE", cfg_.max_image_size > 0 ? cfg_.max_image_size : 1540u);

    uint32_t dst_w = image.width, dst_h = image.height;
    const uint32_t longest = std::max(dst_w, dst_h);
    if (longest > max_edge) {
        const double sc = static_cast<double>(max_edge) / static_cast<double>(longest);
        dst_w = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(dst_w * sc)));
        dst_h = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(dst_h * sc)));
    }
    dst_w = std::clamp<uint32_t>(((dst_w + factor - 1u) / factor) * factor, factor, (max_edge / factor) * factor);
    dst_h = std::clamp<uint32_t>(((dst_h + factor - 1u) / factor) * factor, factor, (max_edge / factor) * factor);

    RgbImage resized = image.resize_bilinear(dst_w, dst_h);
    const uint32_t gh = dst_h / Psz;
    const uint32_t gw = dst_w / Psz;
    const uint32_t P = gh * gw;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    auto patches = extract_raster_patches(resized, Psz, cfg_.num_channels, cfg_.image_mean, cfg_.image_std, patch_in_dim_);
    std::vector<float> h;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, h, P, H, patch_in_dim_);
    if (!st) return st;

    std::vector<uint32_t> rows(P), cols(P);
    for (uint32_t r = 0; r < gh; ++r) {
        for (uint32_t c = 0; c < gw; ++c) {
            rows[r * gw + c] = r;
            cols[r * gw + c] = c;
        }
    }
    add_bilinear_pos_embed(h, 0u, pos_embd_, 0u, cfg_.num_position_embeddings, H, rows, cols, gh, gw);

    if (!pre_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), pre_ln_w_, pre_ln_b_, tmp.data(), P, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // Precompute spatial windows [ws x ws] for non-global layers
    const uint32_t ws = std::max<uint32_t>(1u, cfg_.window_size);
    const uint32_t sf = std::max<uint32_t>(1u, cfg_.sparse_factor);
    std::vector<std::vector<uint32_t>> windows;
    for (uint32_t wy = 0; wy < gh; wy += ws) {
        for (uint32_t wx = 0; wx < gw; wx += ws) {
            std::vector<uint32_t> w;
            for (uint32_t r = wy; r < std::min(gh, wy + ws); ++r) {
                for (uint32_t c = wx; c < std::min(gw, wx + ws); ++c) {
                    w.push_back(r * gw + c);
                }
            }
            windows.push_back(std::move(w));
        }
    }

    auto rope_fn = [&](std::vector<float>& t) {
        apply_axial_rope_2d(t, rows, cols, n_heads, hd, cfg_.rope_theta, cfg_.pixtral_rope_neox, true);
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const bool is_global = (l + 1u == cfg_.num_layers) || (((l + 1u) % sf) == 0u);
        if (!(st = run_vit_block(l, h, P, false, false, rope_fn, is_global ? nullptr : &windows))) return st;
    }

    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), post_ln_w_, post_ln_b_, tmp.data(), P, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // 2x2 spatial downsample in (ch, dy, dx) order matching muse-glimmer.cpp
    uint32_t mh = gh, mw = gw;
    std::vector<float> cur = (Msz > 1u) ? pack_unfold_ch_yx(h, gh, gw, H, Msz, mh, mw) : std::move(h);
    const uint32_t R = mh * mw;
    uint32_t cur_dim = H * Msz * Msz;

    // 3-linear exact-GELU adapter: mm0 -> gelu_erf -> mm1 -> gelu_erf -> mm2
    if (mm0_w_.valid()) {
        std::vector<float> a0;
        if (!(st = run_linear(cur, mm0_w_, mm0_b_, a0, R, mm0_out_dim_, cur_dim))) return st;
        if (mm1_w_.valid()) {
            for (float& x : a0) x = gelu_exact_f32(x);
            std::vector<float> a1;
            if (!(st = run_linear(a0, mm1_w_, mm1_b_, a1, R, mm1_out_dim_, mm0_out_dim_))) return st;
            if (mm2_w_.valid()) {
                for (float& x : a1) x = gelu_exact_f32(x);
                std::vector<float> a2;
                if (!(st = run_linear(a1, mm2_w_, mm2_b_, a2, R, mm2_out_dim_, mm1_out_dim_))) return st;
                cur = std::move(a2);
            } else {
                cur = std::move(a1);
            }
        } else if (mm2_w_.valid()) {
            for (float& x : a0) x = gelu_exact_f32(x);
            std::vector<float> a2;
            if (!(st = run_linear(a0, mm2_w_, mm2_b_, a2, R, mm2_out_dim_, mm0_out_dim_))) return st;
            cur = std::move(a2);
        } else {
            cur = std::move(a0);
        }
    }
    return EncodedImage{std::move(cur), R, mh, mw};
}

// Llama-4 Vision: patch conv + trailing [CLS] + pos_embd + 2D RoPE on spatial tokens + LN ViT
// + strip trailing [CLS] + 2x2 pixel-shuffle (dy, dx, ch) + 2-layer GELU MLP + linear projector.
StatusOr<EncodedImage> VisionEncoder::encode_llama4(const RgbImage& image) {
    const uint32_t S = cfg_.image_size;
    const uint32_t Psz = cfg_.patch_size;
    const uint32_t Msz = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t G = cfg_.grid_size();
    const uint32_t n_patches = G * G;
    const bool has_cls = cfg_.has_class_embedding && class_embd_.size() == cfg_.hidden_size;
    const uint32_t seq = n_patches + (has_cls ? 1u : 0u);
    const uint32_t H = cfg_.hidden_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    RgbImage resized = image.resize_bilinear(S, S);
    auto patches = extract_raster_patches(resized, Psz, cfg_.num_channels, cfg_.image_mean, cfg_.image_std, patch_in_dim_);

    std::vector<float> patch_emb;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, patch_emb, n_patches, H, patch_in_dim_);
    if (!st) return st;

    std::vector<float> h(static_cast<std::size_t>(seq) * H, 0.0f);
    std::memcpy(h.data(), patch_emb.data(), patch_emb.size() * sizeof(float));
    if (has_cls) {
        // Llama-4 appends [CLS] as the TRAILING token!
        std::memcpy(h.data() + static_cast<std::size_t>(n_patches) * H, class_embd_.data(), H * sizeof(float));
    }
    if (pos_embd_.size() >= static_cast<std::size_t>(seq) * H) {
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += pos_embd_[i];
    }
    if (!pre_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), pre_ln_w_, pre_ln_b_, tmp.data(), seq, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    std::vector<uint32_t> rows(n_patches), cols(n_patches);
    for (uint32_t r = 0; r < G; ++r) {
        for (uint32_t c = 0; c < G; ++c) {
            rows[r * G + c] = r;
            cols[r * G + c] = c;
        }
    }
    // Apply 2D RoPE to spatial tokens [0..n_patches) only (trailing [CLS] is unrotated)
    auto rope_fn = [&](std::vector<float>& t) {
        apply_axial_rope_2d(t, rows, cols, n_heads, hd, cfg_.rope_theta, false, true);
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!(st = run_vit_block(l, h, seq, false, cfg_.gelu_tanh, rope_fn))) return st;
    }

    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), post_ln_w_, post_ln_b_, tmp.data(), seq, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // Strip trailing [CLS] and pixel-shuffle [G, G, H] -> [mh*mw, M*M*H]
    h.resize(static_cast<std::size_t>(n_patches) * H);
    uint32_t mh = G, mw = G;
    std::vector<float> cur = (Msz > 1u) ? pack_pixel_shuffle_yxc(h, G, G, H, Msz, mh, mw) : std::move(h);
    const uint32_t R = mh * mw;
    uint32_t cur_dim = H * Msz * Msz;

    // Llama4VisionMLP2 (mm0 -> gelu -> mm1 -> gelu) + optional linear projector (mm2)
    if (mm0_w_.valid()) {
        std::vector<float> a0;
        if (!(st = run_linear(cur, mm0_w_, mm0_b_, a0, R, mm0_out_dim_, cur_dim))) return st;
        if (mm1_w_.valid()) {
            for (float& x : a0) x = gelu_exact_f32(x);
            std::vector<float> a1;
            if (!(st = run_linear(a0, mm1_w_, mm1_b_, a1, R, mm1_out_dim_, mm0_out_dim_))) return st;
            if (mm2_w_.valid()) {
                for (float& x : a1) x = gelu_exact_f32(x);
                std::vector<float> a2;
                if (!(st = run_linear(a1, mm2_w_, mm2_b_, a2, R, mm2_out_dim_, mm1_out_dim_))) return st;
                cur = std::move(a2);
            } else {
                cur = std::move(a1);
            }
        } else if (mm2_w_.valid()) {
            for (float& x : a0) x = gelu_exact_f32(x);
            std::vector<float> a2;
            if (!(st = run_linear(a0, mm2_w_, mm2_b_, a2, R, mm2_out_dim_, mm0_out_dim_))) return st;
            cur = std::move(a2);
        } else {
            cur = std::move(a0);
        }
    }
    return EncodedImage{std::move(cur), R, mh, mw};
}

// GLM-4.1V / GLM-4.6V / GLM-5V: Conv3D (T=2) + optional pos_embd + RMSNorm + 2D Axial RoPE + SwiGLU ViT
// + 2x2 Conv2d patch merger (ch, dy, dx) + fc -> LN(1e-5) -> gelu_erf -> SwiGLU projector.
StatusOr<EncodedImage> VisionEncoder::encode_glm4v_frames(const std::vector<RgbImage>& frames) {
    const uint32_t Psz = cfg_.patch_size;
    const uint32_t Tsz = std::max<uint32_t>(1u, cfg_.temporal_patch_size);
    const uint32_t Msz = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t factor = Psz * Msz;
    const uint32_t max_pixels = read_env_u32("SI_VISION_MAX_PIXELS", 784u * 784u);
    const uint32_t min_pixels = factor * factor;

    double rw = static_cast<double>(frames[0].width);
    double rh = static_cast<double>(frames[0].height);
    if (rw * rh > static_cast<double>(max_pixels)) {
        const double sc = std::sqrt(static_cast<double>(max_pixels) / (rw * rh));
        rw *= sc; rh *= sc;
    } else if (rw * rh < static_cast<double>(min_pixels)) {
        const double sc = std::sqrt(static_cast<double>(min_pixels) / (rw * rh));
        rw *= sc; rh *= sc;
    }
    const uint32_t dst_w = std::max<uint32_t>(factor, static_cast<uint32_t>(std::lround(rw / factor)) * factor);
    const uint32_t dst_h = std::max<uint32_t>(factor, static_cast<uint32_t>(std::lround(rh / factor)) * factor);

    std::vector<RgbImage> resized;
    resized.reserve(frames.size());
    for (const auto& f : frames) resized.push_back(f.resize_bilinear(dst_w, dst_h));

    const uint32_t gh = dst_h / Psz;
    const uint32_t gw = dst_w / Psz;
    const uint32_t mh = gh / Msz;
    const uint32_t mw = gw / Msz;
    const uint32_t n_pairs = (static_cast<uint32_t>(resized.size()) + Tsz - 1u) / Tsz;
    const uint32_t P = n_pairs * gh * gw;
    const uint32_t R = n_pairs * mh * mw;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    std::vector<uint32_t> patch_ts, patch_rows, patch_cols;
    auto patches = extract_temporal_merge_patches(
        resized, Psz, Tsz, Msz, cfg_.num_channels, cfg_.image_mean, cfg_.image_std,
        patch_in_dim_, patch_ts, patch_rows, patch_cols);

    std::vector<float> h;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, h, P, H, patch_in_dim_);
    if (!st) return st;

    add_bilinear_pos_embed(h, 0u, pos_embd_, 0u, cfg_.num_position_embeddings, H, patch_rows, patch_cols, gh, gw);

    auto rope_fn = [&](std::vector<float>& t) {
        apply_axial_rope_2d(t, patch_rows, patch_cols, n_heads, hd, cfg_.rope_theta, true, false);
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!(st = run_vit_block(l, h, P, true, false, rope_fn))) return st;
    }

    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        rms_norm_f32(h.data(), post_ln_w_, tmp.data(), P, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // 2x2 spatial patch merger: merge-block order [R, Msz*Msz, H] -> permute to [R, H, Msz, Msz] for Conv2d
    std::vector<float> cur;
    uint32_t cur_dim = H;
    if (Msz > 1u && patch_merger_w_.valid()) {
        const uint32_t merged_dim = H * Msz * Msz;
        std::vector<float> packed(static_cast<std::size_t>(R) * merged_dim);
        for (uint32_t tok = 0; tok < R; ++tok) {
            float* dst = packed.data() + static_cast<std::size_t>(tok) * merged_dim;
            for (uint32_t ch = 0; ch < H; ++ch) {
                for (uint32_t sub = 0; sub < Msz * Msz; ++sub) {
                    dst[static_cast<std::size_t>(ch) * (Msz * Msz) + sub] =
                        h[(static_cast<std::size_t>(tok) * (Msz * Msz) + sub) * H + ch];
                }
            }
        }
        if (!(st = run_linear(packed, patch_merger_w_, patch_merger_b_, cur, R, patch_merger_out_dim_, merged_dim))) {
            return st;
        }
        cur_dim = patch_merger_out_dim_;
    } else {
        cur = std::move(h);
        cur_dim = H * Msz * Msz;
    }

    // fc -> post_projection_norm LN(1e-5) -> gelu_erf -> SwiGLU projector
    if (mm0_w_.valid()) {
        std::vector<float> fc_out;
        if (!(st = run_linear(cur, mm0_w_, mm0_b_, fc_out, R, mm0_out_dim_, cur_dim))) return st;
        cur = std::move(fc_out);
        cur_dim = mm0_out_dim_;
    }
    if (!mm_norm_w_.empty()) {
        std::vector<float> tmp(cur.size());
        layer_norm_f32(cur.data(), mm_norm_w_, mm_norm_b_, tmp.data(), R, cur_dim, 1e-5f);
        cur.swap(tmp);
    }
    if (mm_gate_w_.valid() && mm_up_w_.valid() && mm_down_w_.valid()) {
        for (float& x : cur) x = gelu_exact_f32(x);
        std::vector<float> g_buf, u_buf, d_buf;
        if (!(st = run_linear(cur, mm_gate_w_, mm_gate_b_, g_buf, R, mm_ffn_dim_, cur_dim))) return st;
        if (!(st = run_linear(cur, mm_up_w_, mm_up_b_, u_buf, R, mm_ffn_dim_, cur_dim))) return st;
        for (std::size_t i = 0; i < g_buf.size(); ++i) g_buf[i] = silu_f32(g_buf[i]) * u_buf[i];
        if (!(st = run_linear(g_buf, mm_down_w_, mm_down_b_, d_buf, R, mm_down_out_dim_, mm_ffn_dim_))) return st;
        cur = std::move(d_buf);
    } else if (mm2_w_.valid()) {
        for (float& x : cur) x = gelu_exact_f32(x);
        std::vector<float> m2;
        if (!(st = run_linear(cur, mm2_w_, mm2_b_, m2, R, mm2_out_dim_, cur_dim))) return st;
        cur = std::move(m2);
    }
    return EncodedImage{std::move(cur), R, mh * n_pairs, mw};
}

// DeepSeek-V4-V: native-res RMSNorm + SwiGLU + 2D Axial RoPE ViT + zero-padded k x k F.unfold aligner
// + 2-layer exact-GELU MLP + optional sentinel token assembly ([START], rows + [NEWLINE], [END]).
StatusOr<EncodedImage> VisionEncoder::encode_deepseek4v(const RgbImage& image) {
    const uint32_t Psz = cfg_.patch_size;
    const uint32_t Msz = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t max_edge = read_env_u32("SI_VISION_MAX_EDGE", cfg_.max_image_size > 0 ? cfg_.max_image_size : 1540u);

    uint32_t dst_w = image.width, dst_h = image.height;
    const uint32_t longest = std::max(dst_w, dst_h);
    if (longest > max_edge) {
        const double sc = static_cast<double>(max_edge) / static_cast<double>(longest);
        dst_w = std::max<uint32_t>(Psz, static_cast<uint32_t>(std::lround(dst_w * sc)));
        dst_h = std::max<uint32_t>(Psz, static_cast<uint32_t>(std::lround(dst_h * sc)));
    }
    dst_w = std::max<uint32_t>(Psz, ((dst_w + Psz - 1u) / Psz) * Psz);
    dst_h = std::max<uint32_t>(Psz, ((dst_h + Psz - 1u) / Psz) * Psz);

    RgbImage resized = image.resize_bilinear(dst_w, dst_h);
    const uint32_t gh = dst_h / Psz;
    const uint32_t gw = dst_w / Psz;
    const uint32_t P = gh * gw;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    auto patches = extract_raster_patches(resized, Psz, cfg_.num_channels, cfg_.image_mean, cfg_.image_std, patch_in_dim_);
    std::vector<float> h;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, h, P, H, patch_in_dim_);
    if (!st) return st;

    std::vector<uint32_t> rows(P), cols(P);
    for (uint32_t r = 0; r < gh; ++r) {
        for (uint32_t c = 0; c < gw; ++c) {
            rows[r * gw + c] = r;
            cols[r * gw + c] = c;
        }
    }
    auto rope_fn = [&](std::vector<float>& t) {
        apply_axial_rope_2d(t, rows, cols, n_heads, hd, cfg_.rope_theta, true, false);
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!(st = run_vit_block(l, h, P, true, false, rope_fn))) return st;
    }

    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        rms_norm_f32(h.data(), post_ln_w_, tmp.data(), P, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // Zero-padded Msz x Msz F.unfold aligner + 2-layer exact-GELU MLP
    uint32_t mh = gh, mw = gw;
    std::vector<float> cur = pack_unfold_ch_yx(h, gh, gw, H, Msz, mh, mw);
    const uint32_t R = mh * mw;
    uint32_t cur_dim = H * Msz * Msz;

    if (mm0_w_.valid()) {
        std::vector<float> a0;
        if (!(st = run_linear(cur, mm0_w_, mm0_b_, a0, R, mm0_out_dim_, cur_dim))) return st;
        if (mm2_w_.valid()) {
            for (float& x : a0) x = gelu_exact_f32(x);
            std::vector<float> a2;
            if (!(st = run_linear(a0, mm2_w_, mm2_b_, a2, R, mm2_out_dim_, mm0_out_dim_))) return st;
            cur = std::move(a2);
            cur_dim = mm2_out_dim_;
        } else {
            cur = std::move(a0);
            cur_dim = mm0_out_dim_;
        }
    }

    // Optional sentinel token assembly: [START] + (each row + [NEWLINE]) + [END]
    const bool has_sentinels = (img_start_emb_.size() == cur_dim &&
                                img_newline_emb_.size() == cur_dim &&
                                img_end_emb_.size() == cur_dim);
    if (has_sentinels) {
        const uint32_t total_toks = 1u + mh * (mw + 1u) + 1u;
        std::vector<float> assembled;
        assembled.reserve(static_cast<std::size_t>(total_toks) * cur_dim);
        assembled.insert(assembled.end(), img_start_emb_.begin(), img_start_emb_.end());
        for (uint32_t r = 0; r < mh; ++r) {
            const std::size_t row_off = static_cast<std::size_t>(r) * mw * cur_dim;
            assembled.insert(assembled.end(), cur.begin() + row_off, cur.begin() + row_off + static_cast<std::size_t>(mw) * cur_dim);
            assembled.insert(assembled.end(), img_newline_emb_.begin(), img_newline_emb_.end());
        }
        assembled.insert(assembled.end(), img_end_emb_.begin(), img_end_emb_.end());
        return EncodedImage{std::move(assembled), total_toks, mh, mw + 1u};
    }
    return EncodedImage{std::move(cur), R, mh, mw};
}

// MiniMax-M3-VL: Conv3D (T=2) + 3-axis [t, h, w] NeoX RoPE + LayerNorm + exact-GELU ViT
// + pre-merge 2-layer exact-GELU MLP + 2x2 spatial merge + post-merge 2-layer exact-GELU MLP.
StatusOr<EncodedImage> VisionEncoder::encode_minimax_m3v_frames(const std::vector<RgbImage>& frames) {
    const uint32_t Psz = cfg_.patch_size;
    const uint32_t Tsz = std::max<uint32_t>(1u, cfg_.temporal_patch_size);
    const uint32_t Msz = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t factor = Psz * Msz;
    const uint32_t max_pixels = read_env_u32("SI_VISION_MAX_PIXELS", 784u * 784u);
    const uint32_t min_pixels = factor * factor;

    double rw = static_cast<double>(frames[0].width);
    double rh = static_cast<double>(frames[0].height);
    if (rw * rh > static_cast<double>(max_pixels)) {
        const double sc = std::sqrt(static_cast<double>(max_pixels) / (rw * rh));
        rw *= sc; rh *= sc;
    } else if (rw * rh < static_cast<double>(min_pixels)) {
        const double sc = std::sqrt(static_cast<double>(min_pixels) / (rw * rh));
        rw *= sc; rh *= sc;
    }
    const uint32_t dst_w = std::max<uint32_t>(factor, static_cast<uint32_t>(std::lround(rw / factor)) * factor);
    const uint32_t dst_h = std::max<uint32_t>(factor, static_cast<uint32_t>(std::lround(rh / factor)) * factor);

    std::vector<RgbImage> resized;
    resized.reserve(frames.size());
    for (const auto& f : frames) resized.push_back(f.resize_bilinear(dst_w, dst_h));

    const uint32_t gh = dst_h / Psz;
    const uint32_t gw = dst_w / Psz;
    const uint32_t mh = gh / Msz;
    const uint32_t mw = gw / Msz;
    const uint32_t n_pairs = (static_cast<uint32_t>(resized.size()) + Tsz - 1u) / Tsz;
    const uint32_t P = n_pairs * gh * gw;
    const uint32_t R = n_pairs * mh * mw;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    std::vector<uint32_t> patch_ts, patch_rows, patch_cols;
    auto patches = extract_temporal_merge_patches(
        resized, Psz, Tsz, Msz, cfg_.num_channels, cfg_.image_mean, cfg_.image_std,
        patch_in_dim_, patch_ts, patch_rows, patch_cols);

    std::vector<float> h;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, h, P, H, patch_in_dim_);
    if (!st) return st;

    auto rope_fn = [&](std::vector<float>& t) {
        apply_minimax_rope_3d(t, patch_ts, patch_rows, patch_cols, n_heads, hd, cfg_.rope_theta);
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!(st = run_vit_block(l, h, P, false, false, rope_fn))) return st;
    }

    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), post_ln_w_, post_ln_b_, tmp.data(), P, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // Pre-merge 2-layer exact-GELU MLP (mm0 -> gelu_erf -> mm1)
    uint32_t cur_dim = H;
    if (mm0_w_.valid() && mm1_w_.valid()) {
        std::vector<float> a0, a1;
        if (!(st = run_linear(h, mm0_w_, mm0_b_, a0, P, mm0_out_dim_, cur_dim))) return st;
        for (float& x : a0) x = gelu_exact_f32(x);
        if (!(st = run_linear(a0, mm1_w_, mm1_b_, a1, P, mm1_out_dim_, mm0_out_dim_))) return st;
        h = std::move(a1);
        cur_dim = mm1_out_dim_;
    }

    // Spatial merge: tokens are already in merge-block order (tp, bh, bw, dy, dx), so reshaping [P, cur_dim] -> [R, M*M*cur_dim] is zero-copy!
    const uint32_t merged_dim = cur_dim * Msz * Msz;
    if (mm2_w_.valid()) {
        std::vector<float> p2;
        if (!(st = run_linear(h, mm2_w_, mm2_b_, p2, R, mm2_out_dim_, merged_dim))) return st;
        if (mm3_w_.valid()) {
            for (float& x : p2) x = gelu_exact_f32(x);
            std::vector<float> p3;
            if (!(st = run_linear(p2, mm3_w_, mm3_b_, p3, R, mm3_out_dim_, mm2_out_dim_))) return st;
            h = std::move(p3);
        } else {
            h = std::move(p2);
        }
    }
    return EncodedImage{std::move(h), R, mh * n_pairs, mw};
}

// InternVL 2.5/3/3.5: leading [CLS] + pos_embd + LN/RMSNorm ViT + strip [CLS] + 2x2 pixel-shuffle + LN + 2-layer MLP.
StatusOr<EncodedImage> VisionEncoder::encode_internvl(const RgbImage& image) {
    const uint32_t S = cfg_.image_size;
    const uint32_t Psz = cfg_.patch_size;
    const uint32_t Msz = std::max<uint32_t>(1u, cfg_.spatial_merge_size);
    const uint32_t G = cfg_.grid_size();
    const uint32_t n_patches = G * G;
    const bool has_cls = cfg_.has_class_embedding && class_embd_.size() == cfg_.hidden_size;
    const uint32_t seq = n_patches + (has_cls ? 1u : 0u);
    const uint32_t H = cfg_.hidden_size;

    RgbImage resized = image.resize_bilinear(S, S);
    auto patches = extract_raster_patches(resized, Psz, cfg_.num_channels, cfg_.image_mean, cfg_.image_std, patch_in_dim_);

    std::vector<float> patch_emb;
    Status st = run_linear(patches, patch_w_dev_, patch_b_, patch_emb, n_patches, H, patch_in_dim_);
    if (!st) return st;

    std::vector<float> h(static_cast<std::size_t>(seq) * H, 0.0f);
    const uint32_t tok_off = has_cls ? 1u : 0u;
    if (has_cls) {
        std::memcpy(h.data(), class_embd_.data(), H * sizeof(float));
    }
    std::memcpy(h.data() + static_cast<std::size_t>(tok_off) * H, patch_emb.data(), patch_emb.size() * sizeof(float));

    if (pos_embd_.size() >= static_cast<std::size_t>(seq) * H) {
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += pos_embd_[i];
    }

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!(st = run_vit_block(l, h, seq, cfg_.use_rmsnorm, cfg_.gelu_tanh, nullptr))) return st;
    }

    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        if (cfg_.use_rmsnorm) rms_norm_f32(h.data(), post_ln_w_, tmp.data(), seq, H, cfg_.layer_norm_eps);
        else layer_norm_f32(h.data(), post_ln_w_, post_ln_b_, tmp.data(), seq, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // Strip leading [CLS] -> 2x2 pixel-shuffle (dy, dx, ch)
    std::vector<float> spatial(static_cast<std::size_t>(n_patches) * H);
    std::memcpy(spatial.data(), h.data() + static_cast<std::size_t>(tok_off) * H, spatial.size() * sizeof(float));

    uint32_t mh = G, mw = G;
    std::vector<float> cur = (Msz > 1u) ? pack_pixel_shuffle_yxc(spatial, G, G, H, Msz, mh, mw) : std::move(spatial);
    const uint32_t R = mh * mw;
    const uint32_t merged_dim = H * Msz * Msz;

    if (!mm_norm_w_.empty()) {
        std::vector<float> tmp(cur.size());
        layer_norm_f32(cur.data(), mm_norm_w_, mm_norm_b_, tmp.data(), R, merged_dim, cfg_.layer_norm_eps);
        cur.swap(tmp);
    }
    if (mm0_w_.valid()) {
        std::vector<float> p0;
        if (!(st = run_linear(cur, mm0_w_, mm0_b_, p0, R, mm0_out_dim_, merged_dim))) return st;
        if (mm2_w_.valid()) {
            for (float& x : p0) x = gelu_exact_f32(x);
            std::vector<float> p2;
            if (!(st = run_linear(p0, mm2_w_, mm2_b_, p2, R, mm2_out_dim_, mm0_out_dim_))) return st;
            cur = std::move(p2);
        } else {
            cur = std::move(p0);
        }
    }
    return EncodedImage{std::move(cur), R, mh, mw};
}

StatusOr<EncodedImage> VisionEncoder::encode_image(const RgbImage& image) {
    if (image.width == 0 || image.height == 0 || image.rgb.size() < static_cast<std::size_t>(image.width) * image.height * 3u) {
        return Status::invalid_argument("VisionEncoder::encode_image() received empty or malformed image");
    }
    switch (cfg_.family) {
        case ModelConfig::VisionFamily::Pixtral:       return encode_pixtral(image);
        case ModelConfig::VisionFamily::QwenVL:        return encode_qwen_vl_frames({image});
        case ModelConfig::VisionFamily::Gemma4Unified: return encode_gemma4_unified(image);
        case ModelConfig::VisionFamily::MuseGlimmer:   return encode_muse_glimmer(image);
        case ModelConfig::VisionFamily::Llama4:        return encode_llama4(image);
        case ModelConfig::VisionFamily::Glm4V:         return encode_glm4v_frames({image});
        case ModelConfig::VisionFamily::DeepSeek4V:    return encode_deepseek4v(image);
        case ModelConfig::VisionFamily::MiniMaxM3V:    return encode_minimax_m3v_frames({image});
        case ModelConfig::VisionFamily::InternVL:      return encode_internvl(image);
        default:                                       return encode_clip_siglip(image);
    }
}

StatusOr<EncodedImage> VisionEncoder::encode_video(const std::vector<RgbImage>& frames) {
    if (frames.empty()) {
        return Status::invalid_argument("VisionEncoder::encode_video() received empty frame sequence");
    }
    for (const auto& f : frames) {
        if (f.width == 0 || f.height == 0 || f.rgb.size() < static_cast<std::size_t>(f.width) * f.height * 3u) {
            return Status::invalid_argument("VisionEncoder::encode_video() received empty or malformed frame");
        }
    }
    if (frames.size() == 1u) return encode_image(frames[0]);

    // True temporal Conv3D multi-frame encoding for temporal_patch_size >= 2 families
    if (cfg_.temporal_patch_size >= 2u) {
        if (cfg_.family == ModelConfig::VisionFamily::QwenVL)     return encode_qwen_vl_frames(frames);
        if (cfg_.family == ModelConfig::VisionFamily::Glm4V)      return encode_glm4v_frames(frames);
        if (cfg_.family == ModelConfig::VisionFamily::MiniMaxM3V) return encode_minimax_m3v_frames(frames);
    }

    // Frame-wise encoding & concatenation for image-native vision encoders (Gemma4Unified, Pixtral, MuseGlimmer, etc.)
    EncodedImage combined{};
    for (const auto& f : frames) {
        auto fe_or = encode_image(f);
        if (!fe_or) return fe_or.status();
        combined.embeddings.insert(combined.embeddings.end(), fe_or->embeddings.begin(), fe_or->embeddings.end());
        combined.num_tokens += fe_or->num_tokens;
        combined.grid_h += fe_or->grid_h;
        combined.grid_w = fe_or->grid_w;
    }
    return combined;
}

StatusOr<std::vector<float>> VisionEncoder::encode(const RgbImage& image, uint32_t* out_num_tokens) {
    auto enc_or = encode_image(image);
    if (!enc_or) return enc_or.status();
    if (out_num_tokens) *out_num_tokens = enc_or->num_tokens;
    return std::move(enc_or->embeddings);
}

} // namespace si
