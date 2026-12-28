#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef SI_HAVE_ZLIB
#include <zlib.h>
#endif

#include "arch/transformer.h"
#include "core/json.h"
#include "hal/registry.h"
#include "model/model_config.h"
#include "plan/planner.h"
#include "runtime/scheduler.h"
#include "runtime/audio.h"
#include "runtime/mm_ops.h"
#include "runtime/vision.h"
#include "server/api.h"

namespace {

namespace fs = std::filesystem;

#define SI_CHECK(cond, msg)                                                                  \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n";  \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

struct TensorRec {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

void write_safetensors(const fs::path& path, const std::vector<TensorRec>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t nb = static_cast<uint64_t>(t.data.size()) * sizeof(float);
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nb) << "]}";
        off += nb;
    }
    hdr << "}";
    const std::string hstr = hdr.str();
    const uint64_t hlen = static_cast<uint64_t>(hstr.size());
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& t : tensors) {
        f.write(reinterpret_cast<const char*>(t.data.data()),
                static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    }
}

void write_text(const fs::path& p, const std::string& content) {
    std::ofstream f(p);
    f << content;
}

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<float> rand_pos_vec(std::mt19937& rng, std::size_t n) {
    std::uniform_real_distribution<float> dist(0.75f, 1.25f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

std::string b64_encode(const std::vector<uint8_t>& bytes) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2u) / 3u) * 4u);
    for (std::size_t i = 0; i < bytes.size(); i += 3u) {
        const uint32_t b0 = bytes[i];
        const uint32_t b1 = (i + 1u < bytes.size()) ? bytes[i + 1u] : 0u;
        const uint32_t b2 = (i + 2u < bytes.size()) ? bytes[i + 2u] : 0u;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1u < bytes.size()) ? kTab[(v >> 6) & 63] : '=');
        out.push_back((i + 2u < bytes.size()) ? kTab[v & 63] : '=');
    }
    return out;
}

// Minimal PNG writer (using zlib) for unit testing RGB & RGBA PNG decoding with scanline filters
#ifdef SI_HAVE_ZLIB
std::vector<uint8_t> make_png_bytes(uint32_t w, uint32_t h, const std::vector<uint8_t>& pixels,
                                    uint8_t color_type, uint8_t filter_type) {
    const uint32_t spp = (color_type == 6) ? 4u : 3u;
    const std::size_t stride = static_cast<std::size_t>(w) * spp;
    std::vector<uint8_t> raw(h * (stride + 1u), 0);
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* dst = raw.data() + y * (stride + 1u);
        dst[0] = filter_type;
        const uint8_t* row = pixels.data() + y * stride;
        const uint8_t* prev = (y > 0) ? (pixels.data() + (y - 1u) * stride) : nullptr;
        for (std::size_t i = 0; i < stride; ++i) {
            const int a = (i >= spp) ? row[i - spp] : 0;
            const int b = prev ? prev[i] : 0;
            int pred = 0;
            if (filter_type == 1) pred = a;
            else if (filter_type == 2) pred = b;
            else if (filter_type == 3) pred = (a + b) >> 1;
            dst[1 + i] = static_cast<uint8_t>((static_cast<int>(row[i]) - pred) & 0xFF);
        }
    }
    uLongf comp_len = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> comp(comp_len);
    compress2(comp.data(), &comp_len, raw.data(), static_cast<uLong>(raw.size()), Z_DEFAULT_COMPRESSION);
    comp.resize(comp_len);

    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    auto push_be32 = [&](uint32_t v) {
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        out.push_back(static_cast<uint8_t>(v & 0xFF));
    };
    auto push_chunk = [&](const char type[4], const std::vector<uint8_t>& data) {
        push_be32(static_cast<uint32_t>(data.size()));
        const std::size_t tstart = out.size();
        out.insert(out.end(), type, type + 4);
        out.insert(out.end(), data.begin(), data.end());
        const uLong crc = crc32(0L, out.data() + tstart, static_cast<uInt>(4 + data.size()));
        push_be32(static_cast<uint32_t>(crc));
    };
    std::vector<uint8_t> ihdr(13, 0);
    ihdr[0] = (w >> 24) & 0xFF; ihdr[1] = (w >> 16) & 0xFF; ihdr[2] = (w >> 8) & 0xFF; ihdr[3] = w & 0xFF;
    ihdr[4] = (h >> 24) & 0xFF; ihdr[5] = (h >> 16) & 0xFF; ihdr[6] = (h >> 8) & 0xFF; ihdr[7] = h & 0xFF;
    ihdr[8] = 8; ihdr[9] = color_type;
    push_chunk("IHDR", ihdr);
    push_chunk("IDAT", comp);
    push_chunk("IEND", {});
    return out;
}
#endif

// Minimal valid 8x8 baseline JPEG (solid Y=200, Cb=128, Cr=200 -> reddish)
std::vector<uint8_t> make_solid_8x8_jpeg() {
    // 1-component or 3-component baseline JPEG with trivial 1-bit Huffman codes (0 -> symbol 0x00)
    // Use 3 components: Y=200 (dc=+72*8=576 -> cat 10), Cb=128 (dc=0 -> cat 0), Cr=128 (dc=0 -> cat 0)
    // Keep DC table: len 1 -> sym 0 (code 0), len 2 -> sym 10 (code 10)
    // AC table: len 1 -> sym 0x00 (EOB, code 0)
    std::vector<uint8_t> out = {0xFF, 0xD8};
    // DQT (table 0, all 1s)
    out.insert(out.end(), {0xFF, 0xDB, 0x00, 0x43, 0x00});
    for (int i = 0; i < 64; ++i) out.push_back(1);
    // SOF0: 8-bit, 8x8, 3 components 4:4:4
    out.insert(out.end(), {
        0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03,
        0x01, 0x11, 0x00,
        0x02, 0x11, 0x00,
        0x03, 0x11, 0x00,
    });
    // DHT DC table 0: 1 code of len 1 (sym 0), 1 code of len 2 (sym 10 = 0x0A)
    out.insert(out.end(), {0xFF, 0xC4, 0x00, 0x15, 0x00,
                           1, 1, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                           0x00, 0x0A});
    // DHT AC table 0: 1 code of len 1 (sym 0x00 = EOB)
    out.insert(out.end(), {0xFF, 0xC4, 0x00, 0x14, 0x10,
                           1, 0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                           0x00});
    // SOS: 3 components all using DC 0, AC 0
    out.insert(out.end(), {0xFF, 0xDA, 0x00, 0x0C, 0x03,
                           0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3F, 0x00});
    // Entropy bits:
    // Comp 1 (Y): DC cat=10 (code 10), val=576 (10-bit binary: 1001000000), AC EOB (0) -> 13 bits: 10 1001000000 0
    // Comp 2 (Cb): DC cat=0 (0), AC EOB (0) -> 2 bits: 00
    // Comp 3 (Cr): DC cat=10 (10), val=576 (1001000000), AC EOB (0) -> 13 bits: 10 1001000000 0
    // Total = 28 bits -> pad 4 ones -> 32 bits:
    // 10100100 00000001 01001000 00001111 = 0xA4 0x01 0x48 0x0F
    out.insert(out.end(), {0xA4, 0x01, 0x48, 0x0F});
    out.insert(out.end(), {0xFF, 0xD9});
    return out;
}

// ============================================================================
// Independent Mathematical Reference Helpers
// ============================================================================

std::vector<float> ref_linear(const std::vector<float>& a, const std::vector<float>& w,
                              const std::vector<float>* b, uint32_t M, uint32_t N, uint32_t K) {
    std::vector<float> c(static_cast<std::size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc = b ? static_cast<double>((*b)[n]) : 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(a[m * K + k]) * static_cast<double>(w[n * K + k]);
            }
            c[m * N + n] = static_cast<float>(acc);
        }
    }
    return c;
}

std::vector<float> ref_rmsnorm(const std::vector<float>& x, const std::vector<float>& w,
                               uint32_t rows, uint32_t cols, float eps) {
    std::vector<float> y(x.size());
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) ss += static_cast<double>(x[r * cols + c]) * x[r * cols + c];
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / cols + eps));
        for (uint32_t c = 0; c < cols; ++c) y[r * cols + c] = x[r * cols + c] * inv * w[c];
    }
    return y;
}

std::vector<float> ref_layernorm(const std::vector<float>& x, const std::vector<float>& w,
                                 const std::vector<float>& b, uint32_t rows, uint32_t cols, float eps) {
    std::vector<float> y(x.size());
    for (uint32_t r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (uint32_t c = 0; c < cols; ++c) mean += x[r * cols + c];
        mean /= cols;
        double var = 0.0;
        for (uint32_t c = 0; c < cols; ++c) { const double d = x[r * cols + c] - mean; var += d * d; }
        const float inv = static_cast<float>(1.0 / std::sqrt(var / cols + eps));
        for (uint32_t c = 0; c < cols; ++c) y[r * cols + c] = (x[r * cols + c] - static_cast<float>(mean)) * inv * w[c] + b[c];
    }
    return y;
}

std::vector<float> ref_bidir_sdpa(const std::vector<float>& q, const std::vector<float>& k,
                                  const std::vector<float>& v, uint32_t seq, uint32_t nh, uint32_t hd) {
    std::vector<float> out(seq * nh * hd, 0.0f);
    const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
    for (uint32_t h = 0; h < nh; ++h) {
        for (uint32_t i = 0; i < seq; ++i) {
            std::vector<float> scores(seq);
            float mx = -1e30f;
            for (uint32_t j = 0; j < seq; ++j) {
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    dot += static_cast<double>(q[(i * nh + h) * hd + d]) * k[(j * nh + h) * hd + d];
                }
                scores[j] = static_cast<float>(dot) * sc;
                mx = std::max(mx, scores[j]);
            }
            double sum = 0.0;
            for (float& s : scores) { s = std::exp(s - mx); sum += s; }
            for (uint32_t d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (uint32_t j = 0; j < seq; ++j) {
                    acc += (scores[j] / sum) * v[(j * nh + h) * hd + d];
                }
                out[(i * nh + h) * hd + d] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

inline float ref_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
inline float ref_gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}
inline float ref_silu(float x) { return x / (1.0f + std::exp(-x)); }

// ============================================================================
// Test 1: Dependency-free PNG (RGB/RGBA/Filters), JPEG, and Base64 Data URL Decoding
// ============================================================================
int test_image_decoders() {
#ifdef SI_HAVE_ZLIB
    // RGB PNG with Sub filter (1) & Average filter (3)
    const uint32_t W = 8, H = 6;
    std::vector<uint8_t> rgb(W * H * 3u);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            rgb[(y * W + x) * 3u + 0u] = static_cast<uint8_t>((x * 31 + y * 13) & 0xFF);
            rgb[(y * W + x) * 3u + 1u] = static_cast<uint8_t>((x * 17 + y * 41) & 0xFF);
            rgb[(y * W + x) * 3u + 2u] = static_cast<uint8_t>((x * 53 + y * 7) & 0xFF);
        }
    }
    for (uint8_t ftype : {uint8_t(0), uint8_t(1), uint8_t(2), uint8_t(3)}) {
        auto png = make_png_bytes(W, H, rgb, 2, ftype);
        auto img_or = si::RgbImage::load_memory(png);
        SI_CHECK(img_or.is_ok(), "PNG RGB decode failed (filter " + std::to_string(ftype) + "): " + img_or.status().to_string());
        SI_CHECK(img_or->width == W && img_or->height == H, "PNG dimensions mismatch");
        for (std::size_t i = 0; i < rgb.size(); ++i) {
            const float exp = static_cast<float>(rgb[i]) / 255.0f;
            SI_CHECK(std::fabs(img_or->rgb[i] - exp) < 1e-5f, "PNG pixel mismatch");
        }
        // Data URL round-trip
        const std::string data_url = "data:image/png;base64," + b64_encode(png);
        auto url_or = si::RgbImage::load_data_url(data_url);
        SI_CHECK(url_or.is_ok() && url_or->width == W && url_or->height == H, "PNG data URL decode failed");
    }

    // RGBA PNG alpha-composited onto white (50% alpha black -> 50% gray ~0.5)
    std::vector<uint8_t> rgba(4 * 4 * 4u, 0);
    for (std::size_t i = 0; i < 16; ++i) rgba[i * 4u + 3u] = 128;
    auto png_a = make_png_bytes(4, 4, rgba, 6, 0);
    auto imga_or = si::RgbImage::load_memory(png_a);
    SI_CHECK(imga_or.is_ok() && std::fabs(imga_or->rgb[0] - (1.0f - 128.0f / 255.0f)) < 1e-4f,
             "PNG RGBA white-background alpha composite mismatch");
#endif

    // Baseline JPEG decode (solid reddish 8x8: Y=200, Cb=128, Cr=200 -> R~1.0, G~0.58, B~0.78)
    auto jpg = make_solid_8x8_jpeg();
    auto jimg_or = si::RgbImage::load_memory(jpg);
    SI_CHECK(jimg_or.is_ok(), "Baseline JPEG decode failed: " + jimg_or.status().to_string());
    SI_CHECK(jimg_or->width == 8 && jimg_or->height == 8, "JPEG dimensions mismatch");
    SI_CHECK(jimg_or->rgb[0] > 0.95f && jimg_or->rgb[1] < 0.65f && jimg_or->rgb[0] > jimg_or->rgb[2],
             "JPEG YCbCr->RGB decoded color out of expected range");
    auto jurl_or = si::RgbImage::load_data_url("data:image/jpeg;base64," + b64_encode(jpg));
    SI_CHECK(jurl_or.is_ok() && jurl_or->width == 8, "JPEG data URL decode failed");

    std::cout << "  [OK] Dependency-free PNG (RGB/RGBA/filters), baseline JPEG, and base64 data URL decoders\n";
    return 0;
}

// ============================================================================
// Test 2: NemoChonk-Nano Pixtral Vision Tower Mathematical Oracle + [IMG]/[IMG_BREAK]/[IMG_END]
// ============================================================================
int test_pixtral_nemochonk_oracle(const fs::path& tmp, const std::vector<si::Device*>& devs) {
    const fs::path dir = tmp / "pixtral-nemochonk-tiny";
    fs::create_directories(dir);
    std::mt19937 rng(1001);

    const uint32_t Psz = 4, Msz = 2, C = 3, H = 32, NH = 4, HD = 8, FF = 48, LLM_H = 24, NL = 2;
    const uint32_t P_DIM = C * Psz * Psz;
    const float eps = 1e-5f, theta = 10000.0f;
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    auto patch_w = rand_vec(rng, H * P_DIM);
    auto ln_pre = rand_pos_vec(rng, H);
    struct PL { std::vector<float> an, wq, wk, wv, wo, fn, w1, w2, w3; };
    std::vector<PL> ls(NL);
    std::vector<TensorRec> recs = {
        {"vision_encoder.patch_conv.weight", {H, C, Psz, Psz}, patch_w},
        {"vision_encoder.ln_pre.weight", {H}, ln_pre},
    };
    for (uint32_t l = 0; l < NL; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        ls[l].an = rand_pos_vec(rng, H);
        ls[l].wq = rand_vec(rng, H * H); ls[l].wk = rand_vec(rng, H * H);
        ls[l].wv = rand_vec(rng, H * H); ls[l].wo = rand_vec(rng, H * H);
        ls[l].fn = rand_pos_vec(rng, H);
        ls[l].w1 = rand_vec(rng, FF * H); ls[l].w3 = rand_vec(rng, FF * H); ls[l].w2 = rand_vec(rng, H * FF);
        recs.push_back({p + "attention_norm.weight", {H}, ls[l].an});
        recs.push_back({p + "attention.wq.weight", {H, H}, ls[l].wq});
        recs.push_back({p + "attention.wk.weight", {H, H}, ls[l].wk});
        recs.push_back({p + "attention.wv.weight", {H, H}, ls[l].wv});
        recs.push_back({p + "attention.wo.weight", {H, H}, ls[l].wo});
        recs.push_back({p + "ffn_norm.weight", {H}, ls[l].fn});
        recs.push_back({p + "feed_forward.w1.weight", {FF, H}, ls[l].w1});
        recs.push_back({p + "feed_forward.w3.weight", {FF, H}, ls[l].w3});
        recs.push_back({p + "feed_forward.w2.weight", {H, FF}, ls[l].w2});
    }
    auto pre_mm_n = rand_pos_vec(rng, H);
    auto pm_w = rand_vec(rng, H * (H * Msz * Msz));
    auto w_in = rand_vec(rng, LLM_H * H);
    auto w_out = rand_vec(rng, LLM_H * LLM_H);
    recs.push_back({"pre_mm_projector_norm.weight", {H}, pre_mm_n});
    recs.push_back({"patch_merger.merging_layer.weight", {H, H * Msz * Msz}, pm_w});
    recs.push_back({"vision_language_adapter.w_in.weight", {LLM_H, H}, w_in});
    recs.push_back({"vision_language_adapter.w_out.weight", {LLM_H, LLM_H}, w_out});

    write_safetensors(dir / "model.safetensors", recs);
    write_text(dir / "config.json", R"({
        "model_type": "mistral",
        "vocab_size": 32, "hidden_size": 24, "intermediate_size": 48,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
        "vision_config": {
            "model_type": "pixtral",
            "num_hidden_layers": 2, "hidden_size": 32, "intermediate_size": 48,
            "num_attention_heads": 4, "patch_size": 4, "spatial_merge_size": 2,
            "num_channels": 3, "image_size": 64, "max_image_size": 64,
            "rope_theta": 10000.0, "rms_norm_eps": 1e-5, "out_hidden_size": 24
        },
        "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13
    })");

    // 16x8 non-square image -> gh=2, gw=4 patches -> mh=1, mw=2 merged tokens (testing non-square aspect!)
    const uint32_t IW = 16, IH = 16; // gh=4, gw=4 -> mh=2, mw=2 -> R=4 merged tokens (exercises [IMG_BREAK] + [IMG_END])
    std::vector<uint8_t> px(IW * IH * 3u);
    for (std::size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i * 37 + 19) & 0xFF);
    si::RgbImage img = si::RgbImage::from_rgb_u8(IW, IH, px.data());

    // Reference Pixtral forward pass
    const uint32_t gh = IH / Psz, gw = IW / Psz, P = gh * gw, mh = gh / Msz, mw = gw / Msz, R = mh * mw;
    std::vector<float> patches(P * P_DIM);
    for (uint32_t py = 0; py < gh; ++py)
        for (uint32_t px_i = 0; px_i < gw; ++px_i) {
            uint32_t k = 0;
            for (uint32_t c = 0; c < C; ++c)
                for (uint32_t dy = 0; dy < Psz; ++dy)
                    for (uint32_t dx = 0; dx < Psz; ++dx)
                        patches[(py * gw + px_i) * P_DIM + k++] =
                            (img.rgb[((py * Psz + dy) * IW + (px_i * Psz + dx)) * 3u + c] - mean[c]) / stdv[c];
        }
    auto h = ref_linear(patches, patch_w, nullptr, P, H, P_DIM);
    h = ref_rmsnorm(h, ln_pre, P, H, eps);
    auto ref_pixtral_rope = [&](std::vector<float>& x) {
        const uint32_t half = HD / 2u, quarter = HD / 4u;
        for (uint32_t p = 0; p < P; ++p) {
            const float r = static_cast<float>(p / gw), c = static_cast<float>(p % gw);
            for (uint32_t i = 0; i < half; ++i) {
                const uint32_t axis = (i < quarter) ? 0u : 1u;
                const uint32_t j = i % quarter;
                const float inv = static_cast<float>(1.0 / std::pow(theta, (4.0 * j + 2.0 * axis) / HD));
                const float ang = (axis == 0 ? r : c) * inv;
                const float cs = std::cos(ang), sn = std::sin(ang);
                for (uint32_t hd_i = 0; hd_i < NH; ++hd_i) {
                    float* hp = x.data() + (p * NH + hd_i) * HD;
                    const float x0 = hp[2 * i], x1 = hp[2 * i + 1];
                    hp[2 * i] = x0 * cs - x1 * sn;
                    hp[2 * i + 1] = x0 * sn + x1 * cs;
                }
            }
        }
    };
    for (uint32_t l = 0; l < NL; ++l) {
        auto n = ref_rmsnorm(h, ls[l].an, P, H, eps);
        auto q = ref_linear(n, ls[l].wq, nullptr, P, H, H);
        auto k = ref_linear(n, ls[l].wk, nullptr, P, H, H);
        auto v = ref_linear(n, ls[l].wv, nullptr, P, H, H);
        ref_pixtral_rope(q); ref_pixtral_rope(k);
        auto ao = ref_bidir_sdpa(q, k, v, P, NH, HD);
        auto po = ref_linear(ao, ls[l].wo, nullptr, P, H, H);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];
        auto m = ref_rmsnorm(h, ls[l].fn, P, H, eps);
        auto g = ref_linear(m, ls[l].w1, nullptr, P, FF, H);
        auto u = ref_linear(m, ls[l].w3, nullptr, P, FF, H);
        for (std::size_t i = 0; i < g.size(); ++i) g[i] = ref_silu(g[i]) * u[i];
        auto d = ref_linear(g, ls[l].w2, nullptr, P, H, FF);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += d[i];
    }
    h = ref_rmsnorm(h, pre_mm_n, P, H, eps);
    std::vector<float> packed(R * H * Msz * Msz);
    for (uint32_t r = 0; r < mh; ++r)
        for (uint32_t c = 0; c < mw; ++c)
            for (uint32_t ch = 0; ch < H; ++ch)
                for (uint32_t dy = 0; dy < Msz; ++dy)
                    for (uint32_t dx = 0; dx < Msz; ++dx)
                        packed[(r * mw + c) * (H * Msz * Msz) + (ch * Msz + dy) * Msz + dx] =
                            h[((r * Msz + dy) * gw + (c * Msz + dx)) * H + ch];
    auto pm_o = ref_linear(packed, pm_w, nullptr, R, H, H * Msz * Msz);
    auto a0 = ref_linear(pm_o, w_in, nullptr, R, LLM_H, H);
    for (float& x : a0) x = ref_gelu_tanh(x);
    auto ref_out = ref_linear(a0, w_out, nullptr, R, LLM_H, LLM_H);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok(), "Pixtral archive load failed: " + ar_or.status().to_string());
    SI_CHECK(si::VisionEncoder::archive_has_vision_tower(**ar_or), "Pixtral vision tower not detected");

    for (si::Device* d : devs) {
        auto venc_or = si::VisionEncoder::load_embedded(**ar_or, *d);
        SI_CHECK(venc_or.is_ok(), "Pixtral VisionEncoder load failed on " + d->info().id + ": " + venc_or.status().to_string());
        auto enc_or = (*venc_or)->encode_image(img);
        SI_CHECK(enc_or.is_ok(), "Pixtral encode_image failed on " + d->info().id);
        SI_CHECK(enc_or->num_tokens == R && enc_or->grid_h == mh && enc_or->grid_w == mw,
                 "Pixtral output grid mismatch");
        const float diff = max_abs_diff(enc_or->embeddings, ref_out);
        const float tol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
        SI_CHECK(diff < tol, "Pixtral NemoChonk oracle mismatch on " + d->info().id + ": " + std::to_string(diff));
        std::cout << "  [OK] NemoChonk-Nano Pixtral Vision Oracle (" << d->info().id
                  << "): grid=" << enc_or->grid_h << "x" << enc_or->grid_w << " diff=" << diff << "\n";
    }
    return 0;
}

// ============================================================================
// Test 3: Qwen4-35B / Qwen3-VL Vision Tower Mathematical Oracle + HTTP /v1/chat/completions & /v1/messages
// ============================================================================
class CaptureWriter final : public si::HttpResponseWriter {
public:
    int status = 0;
    std::string body;
    bool send_response(int sc, std::string_view, std::string_view b) override { status = sc; body = std::string(b); return true; }
    bool begin_sse(int sc) override { status = sc; return true; }
    bool write_sse(std::string_view d) override { body.append(d); return true; }
};

int test_qwenvl_qwen4_oracle_and_http(const fs::path& tmp, const std::vector<si::Device*>& devs, si::DeviceRegistry& reg) {
    const fs::path dir = tmp / "qwen4-vl-tiny";
    fs::create_directories(dir);
    std::mt19937 rng(2002);

    // Vision geometry (Qwen4-35B / Qwen3-VL exact structure, scaled down):
    const uint32_t Psz = 4, Tsz = 2, Msz = 2, C = 3, VH = 32, VNH = 4, VHD = 8, VFF = 48, VNL = 2, SIDE = 4;
    const uint32_t P_DIM = C * Tsz * Psz * Psz;
    const uint32_t LLM_V = 64, LLM_H = 24, LLM_FF = 48, LLM_NH = 4, LLM_KV = 2, LLM_HD = 6;
    const float eps = 1e-6f, theta = 10000.0f;

    auto v_pw = rand_vec(rng, VH * P_DIM), v_pb = rand_vec(rng, VH, 0.1f);
    auto v_pos = rand_vec(rng, SIDE * SIDE * VH, 0.2f);
    struct VL { std::vector<float> n1w, n1b, qkv_w, qkv_b, ow, ob, n2w, n2b, fc1w, fc1b, fc2w, fc2b; };
    std::vector<VL> vls(VNL);

    std::vector<TensorRec> recs = {
        {"model.visual.patch_embed.proj.weight", {VH, C, Tsz, Psz, Psz}, v_pw},
        {"model.visual.patch_embed.proj.bias", {VH}, v_pb},
        {"model.visual.pos_embed.weight", {SIDE * SIDE, VH}, v_pos},
    };
    for (uint32_t l = 0; l < VNL; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        vls[l].n1w = rand_pos_vec(rng, VH); vls[l].n1b = rand_vec(rng, VH, 0.1f);
        vls[l].qkv_w = rand_vec(rng, 3 * VH * VH); vls[l].qkv_b = rand_vec(rng, 3 * VH, 0.1f);
        vls[l].ow = rand_vec(rng, VH * VH); vls[l].ob = rand_vec(rng, VH, 0.1f);
        vls[l].n2w = rand_pos_vec(rng, VH); vls[l].n2b = rand_vec(rng, VH, 0.1f);
        vls[l].fc1w = rand_vec(rng, VFF * VH); vls[l].fc1b = rand_vec(rng, VFF, 0.1f);
        vls[l].fc2w = rand_vec(rng, VH * VFF); vls[l].fc2b = rand_vec(rng, VH, 0.1f);
        recs.push_back({p + "norm1.weight", {VH}, vls[l].n1w});
        recs.push_back({p + "norm1.bias", {VH}, vls[l].n1b});
        recs.push_back({p + "attn.qkv.weight", {3 * VH, VH}, vls[l].qkv_w});
        recs.push_back({p + "attn.qkv.bias", {3 * VH}, vls[l].qkv_b});
        recs.push_back({p + "attn.proj.weight", {VH, VH}, vls[l].ow});
        recs.push_back({p + "attn.proj.bias", {VH}, vls[l].ob});
        recs.push_back({p + "norm2.weight", {VH}, vls[l].n2w});
        recs.push_back({p + "norm2.bias", {VH}, vls[l].n2b});
        recs.push_back({p + "mlp.linear_fc1.weight", {VFF, VH}, vls[l].fc1w});
        recs.push_back({p + "mlp.linear_fc1.bias", {VFF}, vls[l].fc1b});
        recs.push_back({p + "mlp.linear_fc2.weight", {VH, VFF}, vls[l].fc2w});
        recs.push_back({p + "mlp.linear_fc2.bias", {VH}, vls[l].fc2b});
    }
    auto mn_w = rand_pos_vec(rng, VH), mn_b = rand_vec(rng, VH, 0.1f);
    const uint32_t MD = VH * Msz * Msz;
    auto m1_w = rand_vec(rng, MD * MD), m1_b = rand_vec(rng, MD, 0.1f);
    auto m2_w = rand_vec(rng, LLM_H * MD), m2_b = rand_vec(rng, LLM_H, 0.1f);
    recs.push_back({"model.visual.merger.norm.weight", {VH}, mn_w});
    recs.push_back({"model.visual.merger.norm.bias", {VH}, mn_b});
    recs.push_back({"model.visual.merger.linear_fc1.weight", {MD, MD}, m1_w});
    recs.push_back({"model.visual.merger.linear_fc1.bias", {MD}, m1_b});
    recs.push_back({"model.visual.merger.linear_fc2.weight", {LLM_H, MD}, m2_w});
    recs.push_back({"model.visual.merger.linear_fc2.bias", {LLM_H}, m2_b});

    // Tiny 1-layer Qwen3 LLM trunk so we can test full embedded VisionEncoder + multimodal HTTP E2E!
    recs.push_back({"model.embed_tokens.weight", {LLM_V, LLM_H}, rand_vec(rng, LLM_V * LLM_H)});
    recs.push_back({"model.layers.0.input_layernorm.weight", {LLM_H}, rand_pos_vec(rng, LLM_H)});
    recs.push_back({"model.layers.0.self_attn.q_proj.weight", {LLM_NH * LLM_HD, LLM_H}, rand_vec(rng, LLM_NH * LLM_HD * LLM_H)});
    recs.push_back({"model.layers.0.self_attn.k_proj.weight", {LLM_KV * LLM_HD, LLM_H}, rand_vec(rng, LLM_KV * LLM_HD * LLM_H)});
    recs.push_back({"model.layers.0.self_attn.v_proj.weight", {LLM_KV * LLM_HD, LLM_H}, rand_vec(rng, LLM_KV * LLM_HD * LLM_H)});
    recs.push_back({"model.layers.0.self_attn.o_proj.weight", {LLM_H, LLM_NH * LLM_HD}, rand_vec(rng, LLM_H * LLM_NH * LLM_HD)});
    recs.push_back({"model.layers.0.self_attn.q_norm.weight", {LLM_HD}, rand_pos_vec(rng, LLM_HD)});
    recs.push_back({"model.layers.0.self_attn.k_norm.weight", {LLM_HD}, rand_pos_vec(rng, LLM_HD)});
    recs.push_back({"model.layers.0.post_attention_layernorm.weight", {LLM_H}, rand_pos_vec(rng, LLM_H)});
    recs.push_back({"model.layers.0.mlp.gate_proj.weight", {LLM_FF, LLM_H}, rand_vec(rng, LLM_FF * LLM_H)});
    recs.push_back({"model.layers.0.mlp.up_proj.weight", {LLM_FF, LLM_H}, rand_vec(rng, LLM_FF * LLM_H)});
    recs.push_back({"model.layers.0.mlp.down_proj.weight", {LLM_H, LLM_FF}, rand_vec(rng, LLM_H * LLM_FF)});
    recs.push_back({"model.norm.weight", {LLM_H}, rand_pos_vec(rng, LLM_H)});
    recs.push_back({"lm_head.weight", {LLM_V, LLM_H}, rand_vec(rng, LLM_V * LLM_H)});

    write_safetensors(dir / "model.safetensors", recs);
    write_text(dir / "config.json", R"({
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3",
            "vocab_size": 64, "hidden_size": 24, "intermediate_size": 48,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 6, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "bos_token_id": 1, "eos_token_id": 0, "tie_word_embeddings": false
        },
        "vision_config": {
            "model_type": "qwen3_5_vision",
            "depth": 2, "hidden_size": 32, "intermediate_size": 48,
            "num_heads": 4, "patch_size": 4, "temporal_patch_size": 2,
            "in_channels": 3, "spatial_merge_size": 2, "out_hidden_size": 24,
            "num_position_embeddings": 16, "hidden_act": "gelu_pytorch_tanh",
            "rope_theta": 10000.0
        },
        "vision_start_token_id": 50, "vision_end_token_id": 51, "image_token_id": 52
    })");

    // Minimal valid BPE tokenizer with special tokens
    write_text(dir / "tokenizer.json", R"({
        "model": {
            "type": "BPE",
            "vocab": {
                "<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2,
                "describe": 3, "this": 4, "red": 5, "blue": 6, " ": 7,
                "<|vision_start|>": 50, "<|vision_end|>": 51, "<|image_pad|>": 52
            },
            "merges": []
        },
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "special": true},
            {"id": 50, "content": "<|vision_start|>", "special": true},
            {"id": 51, "content": "<|vision_end|>", "special": true},
            {"id": 52, "content": "<|image_pad|>", "special": true}
        ]
    })");

    // 16x16 image -> gh=4, gw=4 -> mh=2, mw=2 -> P=16, R=4 merged visual tokens!
    const uint32_t IW = 16, IH = 16;
    std::vector<uint8_t> px(IW * IH * 3u);
    for (std::size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i * 29 + 11) & 0xFF);
    si::RgbImage img = si::RgbImage::from_rgb_u8(IW, IH, px.data());

    // Independent mathematical reference oracle for Qwen4-35B / Qwen3-VL VisionTower
    const uint32_t gh = IH / Psz, gw = IW / Psz, mh = gh / Msz, mw = gw / Msz, P = gh * gw, R = mh * mw;
    std::vector<float> patches(P * P_DIM);
    std::vector<uint32_t> prow(P), pcol(P);
    uint32_t pi = 0;
    for (uint32_t bh = 0; bh < mh; ++bh)
        for (uint32_t bw = 0; bw < mw; ++bw)
            for (uint32_t dy = 0; dy < Msz; ++dy)
                for (uint32_t dx = 0; dx < Msz; ++dx) {
                    const uint32_t py = bh * Msz + dy, px_i = bw * Msz + dx;
                    prow[pi] = py; pcol[pi] = px_i;
                    uint32_t k = 0;
                    for (uint32_t c = 0; c < C; ++c)
                        for (uint32_t t = 0; t < Tsz; ++t)
                            for (uint32_t iy = 0; iy < Psz; ++iy)
                                for (uint32_t ix = 0; ix < Psz; ++ix)
                                    patches[pi * P_DIM + k++] =
                                        (img.rgb[((py * Psz + iy) * IW + (px_i * Psz + ix)) * 3u + c] - 0.5f) / 0.5f;
                    ++pi;
                }
    auto h = ref_linear(patches, v_pw, &v_pb, P, VH, P_DIM);
    for (uint32_t p = 0; p < P; ++p) {
        // Since gh == SIDE == 4 and gw == SIDE == 4, exact bilinear tap hits (prow[p], pcol[p])
        for (uint32_t d = 0; d < VH; ++d) h[p * VH + d] += v_pos[(prow[p] * SIDE + pcol[p]) * VH + d];
    }
    auto ref_axial_rope = [&](std::vector<float>& x) {
        const uint32_t half = VHD / 2u, quarter = VHD / 4u;
        for (uint32_t p = 0; p < P; ++p) {
            for (uint32_t i = 0; i < half; ++i) {
                const bool is_col = (i >= quarter);
                const uint32_t j = is_col ? (i - quarter) : i;
                const float inv = static_cast<float>(1.0 / std::pow(theta, (2.0 * j) / half));
                const float ang = static_cast<float>(is_col ? pcol[p] : prow[p]) * inv;
                const float cs = std::cos(ang), sn = std::sin(ang);
                for (uint32_t hi = 0; hi < VNH; ++hi) {
                    float* hp = x.data() + (p * VNH + hi) * VHD;
                    const float x0 = hp[i], x1 = hp[i + half];
                    hp[i] = x0 * cs - x1 * sn;
                    hp[i + half] = x0 * sn + x1 * cs;
                }
            }
        }
    };
    for (uint32_t l = 0; l < VNL; ++l) {
        auto n1 = ref_layernorm(h, vls[l].n1w, vls[l].n1b, P, VH, eps);
        auto qkv = ref_linear(n1, vls[l].qkv_w, &vls[l].qkv_b, P, 3 * VH, VH);
        std::vector<float> q(P * VH), k(P * VH), v(P * VH);
        for (uint32_t p = 0; p < P; ++p) {
            std::memcpy(q.data() + p * VH, qkv.data() + p * 3 * VH + 0 * VH, VH * sizeof(float));
            std::memcpy(k.data() + p * VH, qkv.data() + p * 3 * VH + 1 * VH, VH * sizeof(float));
            std::memcpy(v.data() + p * VH, qkv.data() + p * 3 * VH + 2 * VH, VH * sizeof(float));
        }
        ref_axial_rope(q); ref_axial_rope(k);
        auto ao = ref_bidir_sdpa(q, k, v, P, VNH, VHD);
        auto po = ref_linear(ao, vls[l].ow, &vls[l].ob, P, VH, VH);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += po[i];
        auto n2 = ref_layernorm(h, vls[l].n2w, vls[l].n2b, P, VH, eps);
        auto ff = ref_linear(n2, vls[l].fc1w, &vls[l].fc1b, P, VFF, VH);
        for (float& x : ff) x = ref_gelu_tanh(x);
        auto dn = ref_linear(ff, vls[l].fc2w, &vls[l].fc2b, P, VH, VFF);
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += dn[i];
    }
    auto mh_b = ref_layernorm(h, mn_w, mn_b, P, VH, eps);
    auto m1 = ref_linear(mh_b, m1_w, &m1_b, R, MD, MD);
    for (float& x : m1) x = ref_gelu_exact(x);
    auto ref_out = ref_linear(m1, m2_w, &m2_b, R, LLM_H, MD);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok(), "Qwen4-VL archive load failed: " + ar_or.status().to_string());
    SI_CHECK((*ar_or)->config.vision.family == si::ModelConfig::VisionFamily::QwenVL,
             "Qwen4-VL vision_config must resolve to VisionFamily::QwenVL");

    for (si::Device* d : devs) {
        auto plan_or = si::PlacementPlanner::plan((*ar_or)->config, {d});
        SI_CHECK(plan_or.is_ok(), "Qwen4-VL plan failed on " + d->info().id);
        auto m_or = si::TransformerModel::load(**ar_or, *plan_or, 128);
        SI_CHECK(m_or.is_ok(), "Qwen4-VL model load failed on " + d->info().id + ": " + m_or.status().to_string());
        SI_CHECK((*m_or)->has_vision(), "TransformerModel::load must auto-load embedded QwenVL VisionEncoder!");

        auto enc_or = (*m_or)->vision_encoder()->encode_image(img);
        SI_CHECK(enc_or.is_ok(), "Qwen4-VL encode_image failed on " + d->info().id);
        SI_CHECK(enc_or->num_tokens == R && enc_or->grid_h == mh && enc_or->grid_w == mw,
                 "Qwen4-VL output grid mismatch");
        const float diff = max_abs_diff(enc_or->embeddings, ref_out);
        const float tol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
        SI_CHECK(diff < tol, "Qwen4-VL Vision Oracle mismatch on " + d->info().id + ": " + std::to_string(diff));

        // Verify prepare_multimodal_prompt emits <|vision_start|> + 4*<|image_pad|> + <|vision_end|>
        auto mm_or = (*m_or)->prepare_multimodal_prompt("describe <image> this", {img}, false);
        SI_CHECK(mm_or.is_ok(), "prepare_multimodal_prompt failed: " + mm_or.status().to_string());
        SI_CHECK(mm_or->vision_tokens == R, "vision_tokens must equal R=4");
        uint32_t cnt_vs = 0, cnt_ve = 0, cnt_ip = 0;
        for (int32_t tid : mm_or->tokens) {
            if (tid == 50) ++cnt_vs;
            else if (tid == 51) ++cnt_ve;
            else if (tid == 52) ++cnt_ip;
        }
        SI_CHECK(cnt_vs == 1u && cnt_ve == 1u && cnt_ip == R,
                 "Qwen4-VL multimodal splice must emit 1 vision_start, R image_pad, 1 vision_end");
        std::cout << "  [OK] Qwen4-35B / Qwen3-VL Vision Oracle + Splice (" << d->info().id
                  << "): grid=" << enc_or->grid_h << "x" << enc_or->grid_w << " diff=" << diff << "\n";
    }

    // End-to-End HTTP /v1/models, OpenAI /v1/chat/completions (image_url), and Anthropic /v1/messages (image)
    si::Device* cpu = nullptr;
    for (si::Device* d : reg.devices()) { if (d && d->info().id == "cpu:0") { cpu = d; break; } }
    SI_CHECK(cpu != nullptr, "cpu:0 missing");
    auto cplan = si::PlacementPlanner::plan((*ar_or)->config, {cpu});
    auto cm = si::TransformerModel::load(**ar_or, *cplan, 128);
    SI_CHECK(cm.is_ok() && (*cm)->has_vision(), "CPU multimodal model load failed");

    si::FleetScheduler sched;
    SI_CHECK(sched.add_model("qwen4-vl-tiny", "chat", std::move(*cm)).is_ok(), "add_model failed");
    si::ApiRouter router(reg, sched);

    {
        si::HttpRequest req; req.method = "GET"; req.path = "/v1/models";
        CaptureWriter w; router.handle(req, w);
        SI_CHECK(w.status == 200 && w.body.find("\"vision\":true") != std::string::npos,
                 "/v1/models must expose vision:true: " + w.body);
    }

#ifdef SI_HAVE_ZLIB
    std::vector<uint8_t> red_px(16 * 16 * 3u, 0);
    for (std::size_t i = 0; i < 256; ++i) red_px[i * 3u + 0u] = 255;
    const std::string red_b64 = b64_encode(make_png_bytes(16, 16, red_px, 2, 0));

    // OpenAI /v1/chat/completions with image_url data:image/png;base64,...
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.body = R"({"model":"qwen4-vl-tiny","max_tokens":4,"temperature":0.0,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,)" + red_b64 + R"("}},{"type":"text","text":"describe this"}]}]})";
        CaptureWriter w;
        router.handle(req, w);
        SI_CHECK(w.status == 200, "OpenAI multimodal /v1/chat/completions failed: " + w.body);
        auto j = si::parse_json(w.body);
        SI_CHECK(j && j->find("choices") != nullptr, "Missing choices in multimodal response");
        const auto* usage = j->find("usage");
        SI_CHECK(usage && usage->find("prompt_tokens")->as_int() >= 6, "Expected >=6 multimodal prompt tokens");
    }

    // Anthropic /v1/messages with image base64 block
    {
        si::HttpRequest req;
        req.method = "POST";
        req.path = "/v1/messages";
        req.body = R"({"model":"qwen4-vl-tiny","max_tokens":4,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" + red_b64 + R"("}},{"type":"text","text":"describe this"}]}]})";
        CaptureWriter w;
        router.handle(req, w);
        SI_CHECK(w.status == 200, "Anthropic multimodal /v1/messages failed: " + w.body);
    }
#endif

    sched.shutdown();
    std::cout << "  [OK] HTTP Multimodal E2E (/v1/models vision:true, OpenAI image_url & Anthropic image)\n";
    return 0;
}


// ============================================================================
// Test 4: Gemma 4 Unified Vision (gemma4_unified_vision) Mathematical Oracle
// ============================================================================
int test_gemma4_unified_oracle(const fs::path& tmp, const std::vector<si::Device*>& devs) {
    const fs::path dir = tmp / "gemma4-unified-tiny";
    fs::create_directories(dir);
    std::mt19937 rng(3003);

    constexpr uint32_t P = 2, K = 2, M = P * K; // 4x4 merged patch -> 48 patch_dim
    constexpr uint32_t PATCH_DIM = M * M * 3;
    constexpr uint32_t H = 16, LLM_H = 16, POS_SZ = 8;
    constexpr uint32_t W = 8, H_IMG = 8; // 2x2 merged grid -> 4 soft tokens
    constexpr float kLnEps = 1e-5f, kRmsEps = 1e-6f;

    std::vector<TensorRec> ts;
    auto add = [&](const std::string& n, std::vector<int64_t> sh, std::vector<float> d) {
        ts.push_back(TensorRec{n, std::move(sh), std::move(d)});
    };

    auto ln1_w = rand_vec(rng, PATCH_DIM, 0.2f); for (float& x : ln1_w) x += 1.0f;
    auto ln1_b = rand_vec(rng, PATCH_DIM, 0.05f);
    auto pd_w  = rand_vec(rng, H * PATCH_DIM, 0.1f);
    auto pd_b  = rand_vec(rng, H, 0.05f);
    auto ln2_w = rand_vec(rng, H, 0.2f); for (float& x : ln2_w) x += 1.0f;
    auto ln2_b = rand_vec(rng, H, 0.05f);
    auto pos_e = rand_vec(rng, POS_SZ * 2 * H, 0.15f);
    auto pn_w  = rand_vec(rng, H, 0.2f); for (float& x : pn_w) x += 1.0f;
    auto pn_b  = rand_vec(rng, H, 0.05f);
    auto proj_w = rand_vec(rng, LLM_H * H, 0.12f);

    add("model.vision_embedder.patch_ln1.weight", {PATCH_DIM}, ln1_w);
    add("model.vision_embedder.patch_ln1.bias",   {PATCH_DIM}, ln1_b);
    add("model.vision_embedder.patch_dense.weight", {H, PATCH_DIM}, pd_w);
    add("model.vision_embedder.patch_dense.bias",   {H}, pd_b);
    add("model.vision_embedder.patch_ln2.weight", {H}, ln2_w);
    add("model.vision_embedder.patch_ln2.bias",   {H}, ln2_b);
    add("model.vision_embedder.pos_embedding",    {POS_SZ, 2, H}, pos_e);
    add("model.vision_embedder.pos_norm.weight",  {H}, pn_w);
    add("model.vision_embedder.pos_norm.bias",    {H}, pn_b);
    add("model.embed_vision.embedding_projection.weight", {LLM_H, H}, proj_w);
    add("model.embed_tokens.weight", {32, LLM_H}, rand_vec(rng, 32 * LLM_H, 0.05f));
    add("model.norm.weight", {LLM_H}, std::vector<float>(LLM_H, 1.0f));
    write_safetensors(dir / "model.safetensors", ts);

    std::ofstream cfg_f(dir / "config.json");
    cfg_f << R"({
      "model_type": "gemma4_unified",
      "image_token_id": 258880,
      "boi_token_id": 255999,
      "eoi_token_id": 258882,
      "text_config": {
        "model_type": "gemma4_text",
        "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 0,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 32
      },
      "vision_config": {
        "model_type": "gemma4_unified_vision",
        "mm_embed_dim": 16, "output_proj_dims": 16, "mm_posemb_size": 8,
        "patch_size": 2, "pooling_kernel_size": 2, "model_patch_size": 4,
        "num_soft_tokens": 4, "rms_norm_eps": 1e-6
      }
    })";
    cfg_f.close();

    si::RgbImage img;
    img.width = W; img.height = H_IMG; img.rgb.resize(W * H_IMG * 3);
    for (uint32_t y = 0; y < H_IMG; ++y)
        for (uint32_t x = 0; x < W; ++x) {
            img.rgb[(y * W + x) * 3 + 0] = static_cast<float>(x) / 7.0f;
            img.rgb[(y * W + x) * 3 + 1] = static_cast<float>(y) / 7.0f;
            img.rgb[(y * W + x) * 3 + 2] = 0.25f + 0.5f * static_cast<float>((x + y) & 1);
        }

    // Reference Gemma4UnifiedVisionEmbedder: patches -> LN1 -> Dense -> LN2 -> +pos[x,0]+pos[y,1] -> LN3 -> RMSNorm(no scale) -> proj
    constexpr uint32_t GH = H_IMG / M, GW = W / M, N = GH * GW;
    std::vector<float> patches(N * PATCH_DIM);
    for (uint32_t r = 0; r < GH; ++r)
        for (uint32_t c = 0; c < GW; ++c)
            for (uint32_t py = 0; py < M; ++py)
                for (uint32_t px = 0; px < M; ++px)
                    for (uint32_t ch = 0; ch < 3; ++ch)
                        patches[(r * GW + c) * PATCH_DIM + (py * M + px) * 3 + ch] =
                            img.rgb[((r * M + py) * W + (c * M + px)) * 3 + ch];

    auto x1 = ref_layernorm(patches, ln1_w, ln1_b, N, PATCH_DIM, kLnEps);
    auto h1 = ref_linear(x1, pd_w, &pd_b, N, H, PATCH_DIM);
    auto h2 = ref_layernorm(h1, ln2_w, ln2_b, N, H, kLnEps);
    for (uint32_t r = 0; r < GH; ++r)
        for (uint32_t c = 0; c < GW; ++c)
            for (uint32_t d = 0; d < H; ++d)
                h2[(r * GW + c) * H + d] += pos_e[(c * 2 + 0) * H + d] + pos_e[(r * 2 + 1) * H + d];
    auto h3 = ref_layernorm(h2, pn_w, pn_b, N, H, kLnEps);
    std::vector<float> ones(H, 1.0f);
    auto h4 = ref_rmsnorm(h3, ones, N, H, kRmsEps);
    auto ref_out = ref_linear(h4, proj_w, nullptr, N, LLM_H, H);

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok(), "Gemma4Unified archive load failed: " + ar_or.status().to_string());
    SI_CHECK(si::VisionEncoder::archive_has_vision_tower(**ar_or), "Gemma4Unified vision embedder not detected");

    for (si::Device* d : devs) {
        auto venc_or = si::VisionEncoder::load_embedded(**ar_or, *d);
        SI_CHECK(venc_or.is_ok(), "Gemma4Unified VisionEncoder load failed on " + d->info().id + ": " + venc_or.status().to_string());
        auto enc_or = (*venc_or)->encode_image(img);
        SI_CHECK(enc_or.is_ok(), "Gemma4Unified encode_image failed on " + d->info().id);
        SI_CHECK(enc_or->num_tokens == N && enc_or->grid_h == GH && enc_or->grid_w == GW, "Gemma4Unified grid mismatch");
        const float diff = max_abs_diff(enc_or->embeddings, ref_out);
        const float tol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
        SI_CHECK(diff < tol, "Gemma4Unified oracle mismatch on " + d->info().id + ": " + std::to_string(diff));
        std::cout << "  [OK] Gemma4 Unified Vision Oracle (" << d->info().id
                  << "): grid=" << enc_or->grid_h << "x" << enc_or->grid_w << " diff=" << diff << "\n";
    }
    return 0;
}



void add_tiny_llm_layer(std::vector<TensorRec>& ts, std::mt19937& rng, uint32_t H, uint32_t FF) {
    ts.push_back({"model.layers.0.input_layernorm.weight", {H}, std::vector<float>(H, 1.0f)});
    ts.push_back({"model.layers.0.self_attn.q_proj.weight", {H, H}, rand_vec(rng, H * H, 0.08f)});
    ts.push_back({"model.layers.0.self_attn.k_proj.weight", {H, H}, rand_vec(rng, H * H, 0.08f)});
    ts.push_back({"model.layers.0.self_attn.v_proj.weight", {H, H}, rand_vec(rng, H * H, 0.08f)});
    ts.push_back({"model.layers.0.self_attn.o_proj.weight", {H, H}, rand_vec(rng, H * H, 0.08f)});
    ts.push_back({"model.layers.0.post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f)});
    ts.push_back({"model.layers.0.mlp.gate_proj.weight", {FF, H}, rand_vec(rng, FF * H, 0.08f)});
    ts.push_back({"model.layers.0.mlp.up_proj.weight",   {FF, H}, rand_vec(rng, FF * H, 0.08f)});
    ts.push_back({"model.layers.0.mlp.down_proj.weight", {H, FF}, rand_vec(rng, H * FF, 0.08f)});
}

std::vector<uint8_t> make_wav_pcm16(uint32_t sample_rate, uint16_t channels, const std::vector<int16_t>& pcm) {
    const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    const uint32_t riff_size = 36u + data_bytes;
    const uint32_t byte_rate = sample_rate * channels * 2u;
    const uint16_t block_align = static_cast<uint16_t>(channels * 2u);
    std::vector<uint8_t> buf;
    buf.reserve(44u + data_bytes);
    auto push_str = [&](const char* s) { buf.insert(buf.end(), s, s + 4); };
    auto push_u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF)); };
    auto push_u16 = [&](uint16_t v) { buf.push_back(static_cast<uint8_t>(v & 0xFF)); buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF)); };
    push_str("RIFF"); push_u32(riff_size); push_str("WAVE");
    push_str("fmt "); push_u32(16u); push_u16(1u); push_u16(channels);
    push_u32(sample_rate); push_u32(byte_rate); push_u16(block_align); push_u16(16u);
    push_str("data"); push_u32(data_bytes);
    const auto* raw = reinterpret_cast<const uint8_t*>(pcm.data());
    buf.insert(buf.end(), raw, raw + data_bytes);
    return buf;
}

std::vector<uint8_t> make_wav_f32(uint32_t sample_rate, const std::vector<float>& pcm) {
    const uint32_t data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(float));
    std::vector<uint8_t> buf;
    buf.reserve(44u + data_bytes);
    auto push_str = [&](const char* s) { buf.insert(buf.end(), s, s + 4); };
    auto push_u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF)); };
    auto push_u16 = [&](uint16_t v) { buf.push_back(static_cast<uint8_t>(v & 0xFF)); buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF)); };
    push_str("RIFF"); push_u32(36u + data_bytes); push_str("WAVE");
    push_str("fmt "); push_u32(16u); push_u16(3u); push_u16(1u);
    push_u32(sample_rate); push_u32(sample_rate * 4u); push_u16(4u); push_u16(32u);
    push_str("data"); push_u32(data_bytes);
    const auto* raw = reinterpret_cast<const uint8_t*>(pcm.data());
    buf.insert(buf.end(), raw, raw + data_bytes);
    return buf;
}

int test_audio_wav_gemma4_whisper_and_http(const fs::path& tmp, const std::vector<si::Device*>& devs, si::DeviceRegistry& reg) {
    std::cout << "[test] WAV decoders + Gemma4Unified Audio + WhisperMel + HTTP input_audio...\n";
    // 1. WAV PCM16 mono, stereo downmix, IEEE float32, linear resample, base64 data URL
    {
        std::vector<int16_t> mono(1280);
        for (std::size_t i = 0; i < mono.size(); ++i) {
            mono[i] = static_cast<int16_t>(std::lround(16384.0 * std::sin(2.0 * 3.14159265358979 * 440.0 * i / 16000.0)));
        }
        auto wav_mono = make_wav_pcm16(16000, 1, mono);
        auto c1 = si::AudioClip::load_wav_memory(wav_mono);
        SI_CHECK(c1.is_ok(), "PCM16 mono WAV decode failed: " + c1.status().to_string());
        SI_CHECK(c1->sample_rate == 16000u && c1->samples.size() == 1280u, "PCM16 mono size/rate mismatch");
        SI_CHECK(std::fabs(c1->samples[10] - static_cast<float>(mono[10]) / 32768.0f) < 1e-5f, "PCM16 sample value mismatch");

        std::vector<int16_t> stereo = {16384, -16384, 32767, 0, -32768, 0, 16384, 16384};
        auto c2 = si::AudioClip::load_wav_memory(make_wav_pcm16(8000, 2, stereo));
        SI_CHECK(c2.is_ok() && c2->samples.size() == 4u, "Stereo WAV downmix failed");
        SI_CHECK(std::fabs(c2->samples[0]) < 1e-4f && std::fabs(c2->samples[3] - 0.5f) < 1e-3f, "Stereo downmix math mismatch");
        auto res = c2->resample_linear(16000u);
        SI_CHECK(res.sample_rate == 16000u && res.samples.size() == 8u, "Linear resample length mismatch");

        std::vector<float> f32_pcm = {0.0f, 0.25f, -0.5f, 0.75f};
        auto c3 = si::AudioClip::load_base64("data:audio/wav;base64," + b64_encode(make_wav_f32(16000, f32_pcm)));
        SI_CHECK(c3.is_ok() && c3->samples.size() == 4u && std::fabs(c3->samples[2] + 0.5f) < 1e-6f, "IEEE-float WAV base64 decode failed");
    }

    // 2. Gemma4Unified Audio mathematical oracle across ALL devices + HTTP /v1/chat/completions input_audio
    std::mt19937 rng(4242);
    const fs::path g4_dir = tmp / "gemma4_audio";
    fs::create_directories(g4_dir);
    constexpr uint32_t SPT = 640u, LLM_H = 16u, VOCAB = 32u;
    auto proj_w = rand_vec(rng, LLM_H * SPT, 0.1f);
    std::vector<TensorRec> ts;
    ts.push_back({"model.embed_audio.embedding_projection.weight", {LLM_H, SPT}, proj_w});
    ts.push_back({"model.embed_tokens.weight", {VOCAB, LLM_H}, rand_vec(rng, VOCAB * LLM_H, 0.1f)});
    ts.push_back({"model.norm.weight", {LLM_H}, std::vector<float>(LLM_H, 1.0f)});
    add_tiny_llm_layer(ts, rng, LLM_H, 32u);
    ts.push_back({"lm_head.weight", {VOCAB, LLM_H}, rand_vec(rng, VOCAB * LLM_H, 0.1f)});
    write_safetensors(g4_dir / "model.safetensors", ts);
    write_text(g4_dir / "config.json", R"({
      "model_type": "gemma4_unified",
      "boa_token_id": 4, "audio_token_id": 5, "eoa_token_index": 6,
      "text_config": {
        "model_type": "gemma4_text",
        "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 32,
        "bos_token_id": 1, "eos_token_id": 2
      },
      "audio_config": {
        "model_type": "gemma4_unified_audio",
        "sample_rate": 16000, "samples_per_token": 640, "output_proj_dims": 16,
        "max_audio_tokens": 16, "rms_norm_eps": 1e-6
      }
    })");

    // 2.5 frames -> ceil(1600/640) = 3 audio tokens (last padded with zeros)
    std::vector<int16_t> pcm_a(1600), pcm_b(1600);
    for (std::size_t i = 0; i < 1600; ++i) {
        pcm_a[i] = static_cast<int16_t>(std::lround(12000.0 * std::sin(2.0 * 3.14159265358979 * 300.0 * i / 16000.0)));
        pcm_b[i] = static_cast<int16_t>(std::lround(12000.0 * std::cos(2.0 * 3.14159265358979 * 1200.0 * i / 16000.0)));
    }
    auto wav_a = make_wav_pcm16(16000, 1, pcm_a);
    auto clip_a = si::AudioClip::load_wav_memory(wav_a);
    auto clip_b = si::AudioClip::load_wav_memory(make_wav_pcm16(16000, 1, pcm_b));
    SI_CHECK(clip_a.is_ok() && clip_b.is_ok(), "Audio clip creation failed");

    // Analytical Gemma4Unified Audio reference: pad to 3*640 -> RMSNorm(no scale, 1e-6) -> Linear(640 -> 16)
    std::vector<float> padded_a(3u * SPT, 0.0f);
    std::memcpy(padded_a.data(), clip_a->samples.data(), clip_a->samples.size() * sizeof(float));
    std::vector<float> ones(SPT, 1.0f);
    auto normed_a = ref_rmsnorm(padded_a, ones, 3u, SPT, 1e-6f);
    auto ref_a = ref_linear(normed_a, proj_w, nullptr, 3u, LLM_H, SPT);

    auto ar_or = si::load_model_archive(g4_dir.string());
    SI_CHECK(ar_or.is_ok(), "Gemma4 audio archive load failed: " + ar_or.status().to_string());
    SI_CHECK(si::AudioEncoder::archive_has_audio_tower(**ar_or), "Gemma4 audio tower not detected");

    for (si::Device* d : devs) {
        auto aenc_or = si::AudioEncoder::load_embedded(**ar_or, *d);
        SI_CHECK(aenc_or.is_ok(), "Gemma4 AudioEncoder load failed on " + d->info().id);
        auto ea = (*aenc_or)->encode_audio(*clip_a);
        auto eb = (*aenc_or)->encode_audio(*clip_b);
        SI_CHECK(ea.is_ok() && eb.is_ok(), "Gemma4 encode_audio failed on " + d->info().id);
        SI_CHECK(ea->num_tokens == 3u, "Expected 3 audio tokens");
        const float diff = max_abs_diff(ea->embeddings, ref_a);
        const float tol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
        SI_CHECK(diff < tol, "Gemma4 Audio oracle mismatch on " + d->info().id + ": " + std::to_string(diff));
        SI_CHECK(max_abs_diff(ea->embeddings, eb->embeddings) > 1e-2f, "Distinct audio clips produced identical embeddings");
        std::cout << "  [OK] Gemma4 Unified Audio Oracle (" << d->info().id << "): tokens=" << ea->num_tokens << " diff=" << diff << "\n";
    }

    // End-to-end TransformerModel + FleetScheduler + HTTP /v1/models ("audio":true) + /v1/chat/completions (input_audio)
    {
        si::Device* cpu = reg.find_device("cpu:0");
        SI_CHECK(cpu != nullptr, "cpu:0 missing");
        auto plan = si::PlacementPlanner::plan((*ar_or)->config, {cpu});
        SI_CHECK(plan.is_ok(), "Plan failed");
        auto tm_or = si::TransformerModel::load(**ar_or, *plan, 64);
        SI_CHECK(tm_or.is_ok(), "TransformerModel load failed: " + tm_or.status().to_string());
        SI_CHECK((*tm_or)->has_audio(), "TransformerModel failed to auto-load embedded AudioEncoder");
        auto mm_or = (*tm_or)->prepare_multimodal_prompt("<audio> transcribe", {}, true, {*clip_a});
        SI_CHECK(mm_or.is_ok(), "prepare_multimodal_prompt(audio) failed: " + mm_or.status().to_string());
        SI_CHECK(mm_or->audio_tokens == 3u, "Expected 3 audio tokens in MultimodalPrompt");
        // Verify BOA=4, 3x AUD=5, EOA=6 present in token sequence
        bool found_seq = false;
        for (std::size_t i = 0; i + 4 < mm_or->tokens.size(); ++i) {
            if (mm_or->tokens[i] == 4 && mm_or->tokens[i+1] == 5 && mm_or->tokens[i+2] == 5 &&
                mm_or->tokens[i+3] == 5 && mm_or->tokens[i+4] == 6) {
                found_seq = true; break;
            }
        }
        SI_CHECK(found_seq, "Missing [BOA, AUD, AUD, AUD, EOA] token sequence in audio MultimodalPrompt");

        si::FleetScheduler sched(si::FleetSchedulerConfig{.max_kv_slots = 2, .max_batch_size = 1});
        SI_CHECK(sched.add_model("gemma4-audio-test", "chat", std::move(*tm_or)).is_ok(), "add_model failed");
        si::ApiRouter srv(reg, sched);
        CaptureWriter w_models;
        si::HttpRequest req_m; req_m.method = "GET"; req_m.path = "/v1/models";
        srv.handle(req_m, w_models);
        SI_CHECK(w_models.status == 200 && w_models.body.find("\"audio\":true") != std::string::npos,
                 "/v1/models missing audio:true: " + w_models.body);

        si::HttpRequest req_c;
        req_c.method = "POST";
        req_c.path = "/v1/chat/completions";
        req_c.body = std::string(R"({"model":"gemma4-audio-test","max_tokens":4,"temperature":0.0,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":")") +
                     b64_encode(wav_a) + R"(","format":"wav"}},{"type":"text","text":"transcribe"}]}]})";
        CaptureWriter w_chat;
        srv.handle(req_c, w_chat);
        SI_CHECK(w_chat.status == 200, "HTTP input_audio chat completion failed (" + std::to_string(w_chat.status) + "): " + w_chat.body);
        sched.shutdown();
        std::cout << "  [OK] HTTP /v1/models (audio:true) + /v1/chat/completions (input_audio) E2E passed\n";
    }

    // 3. WhisperMel Audio Encoder across ALL devices (frequency discrimination + cross-backend parity)
    {
        const fs::path w_dir = tmp / "whisper_audio";
        fs::create_directories(w_dir);
        constexpr uint32_t MELS = 16u, H = 16u, FF = 32u, OUT_H = 16u;
        std::vector<TensorRec> wts;
        wts.push_back({"audio_tower.conv1.weight", {H, MELS, 3}, rand_vec(rng, H * MELS * 3, 0.15f)});
        wts.push_back({"audio_tower.conv1.bias", {H}, rand_vec(rng, H, 0.05f)});
        wts.push_back({"audio_tower.conv2.weight", {H, H, 3}, rand_vec(rng, H * H * 3, 0.15f)});
        wts.push_back({"audio_tower.conv2.bias", {H}, rand_vec(rng, H, 0.05f)});
        wts.push_back({"audio_tower.embed_positions.weight", {64, H}, rand_vec(rng, 64 * H, 0.05f)});
        wts.push_back({"audio_tower.layers.0.self_attn_layer_norm.weight", {H}, rand_pos_vec(rng, H)});
        wts.push_back({"audio_tower.layers.0.self_attn_layer_norm.bias", {H}, rand_vec(rng, H, 0.02f)});
        wts.push_back({"audio_tower.layers.0.self_attn.q_proj.weight", {H, H}, rand_vec(rng, H * H, 0.15f)});
        wts.push_back({"audio_tower.layers.0.self_attn.k_proj.weight", {H, H}, rand_vec(rng, H * H, 0.15f)});
        wts.push_back({"audio_tower.layers.0.self_attn.v_proj.weight", {H, H}, rand_vec(rng, H * H, 0.15f)});
        wts.push_back({"audio_tower.layers.0.self_attn.out_proj.weight", {H, H}, rand_vec(rng, H * H, 0.15f)});
        wts.push_back({"audio_tower.layers.0.final_layer_norm.weight", {H}, rand_pos_vec(rng, H)});
        wts.push_back({"audio_tower.layers.0.final_layer_norm.bias", {H}, rand_vec(rng, H, 0.02f)});
        wts.push_back({"audio_tower.layers.0.fc1.weight", {FF, H}, rand_vec(rng, FF * H, 0.15f)});
        wts.push_back({"audio_tower.layers.0.fc2.weight", {H, FF}, rand_vec(rng, H * FF, 0.15f)});
        wts.push_back({"audio_tower.layer_norm.weight", {H}, rand_pos_vec(rng, H)});
        wts.push_back({"audio_tower.layer_norm.bias", {H}, rand_vec(rng, H, 0.02f)});
        wts.push_back({"audio_projector.linear_1.weight", {OUT_H, H}, rand_vec(rng, OUT_H * H, 0.15f)});
        wts.push_back({"audio_projector.linear_2.weight", {OUT_H, OUT_H}, rand_vec(rng, OUT_H * OUT_H, 0.15f)});
        write_safetensors(w_dir / "model.safetensors", wts);
        write_text(w_dir / "config.json", R"({
          "model_type": "qwen2_audio",
          "text_config": {"hidden_size": 16, "num_hidden_layers": 0, "num_attention_heads": 2, "vocab_size": 32},
          "audio_config": {
            "model_type": "whisper",
            "d_model": 16, "encoder_ffn_dim": 32, "encoder_layers": 1, "encoder_attention_heads": 2,
            "num_mel_bins": 16, "max_source_positions": 64
          }
        })");
        auto war_or = si::load_model_archive(w_dir.string());
        SI_CHECK(war_or.is_ok(), "WhisperMel archive load failed: " + war_or.status().to_string());
        std::vector<float> cpu_ref;
        for (si::Device* d : devs) {
            auto aenc_or = si::AudioEncoder::load_embedded(**war_or, *d);
            SI_CHECK(aenc_or.is_ok(), "WhisperMel load failed on " + d->info().id);
            auto ea = (*aenc_or)->encode_audio(*clip_a);
            auto eb = (*aenc_or)->encode_audio(*clip_b);
            SI_CHECK(ea.is_ok() && eb.is_ok() && ea->num_tokens > 0u, "WhisperMel encode failed on " + d->info().id);
            for (float v : ea->embeddings) SI_CHECK(std::isfinite(v), "Non-finite WhisperMel embedding");
            SI_CHECK(max_abs_diff(ea->embeddings, eb->embeddings) > 1e-3f, "WhisperMel failed to distinguish tones");
            if (cpu_ref.empty()) {
                cpu_ref = ea->embeddings;
            } else {
                const float diff = max_abs_diff(ea->embeddings, cpu_ref);
                const float tol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
                SI_CHECK(diff < tol, "WhisperMel backend parity mismatch on " + d->info().id + ": " + std::to_string(diff));
            }
            std::cout << "  [OK] WhisperMel Audio Encoder (" << d->info().id << "): tokens=" << ea->num_tokens << "\n";
        }
    }
    return 0;
}

int test_multiframe_video_temporal_conv3d(const fs::path& tmp, const std::vector<si::Device*>& devs, si::DeviceRegistry& reg) {
    std::cout << "[test] Multi-frame Video (T=2 Temporal Conv3D) + HTTP video_frames...\n";
    std::mt19937 rng(7331);
    const fs::path dir = tmp / "qwen_video";
    fs::create_directories(dir);
    constexpr uint32_t P = 2u, T = 2u, M = 2u, H = 16u, FF = 32u, LLM_H = 16u, VOCAB = 32u;
    constexpr uint32_t W = 4u, H_IMG = 4u; // 2x2 patches -> 1x1 merged token per frame pair!
    constexpr uint32_t PIN = 3u * T * P * P;
    auto pw = rand_vec(rng, H * PIN, 0.15f);
    auto pb = rand_vec(rng, H, 0.05f);
    std::vector<TensorRec> ts;
    ts.push_back({"model.visual.patch_embed.proj.weight", {H, 3, T, P, P}, pw});
    ts.push_back({"model.visual.patch_embed.proj.bias", {H}, pb});
    ts.push_back({"model.visual.blocks.0.norm1.weight", {H}, rand_pos_vec(rng, H)});
    ts.push_back({"model.visual.blocks.0.norm1.bias", {H}, rand_vec(rng, H, 0.02f)});
    ts.push_back({"model.visual.blocks.0.attn.qkv.weight", {3 * H, H}, rand_vec(rng, 3 * H * H, 0.12f)});
    ts.push_back({"model.visual.blocks.0.attn.proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
    ts.push_back({"model.visual.blocks.0.norm2.weight", {H}, rand_pos_vec(rng, H)});
    ts.push_back({"model.visual.blocks.0.norm2.bias", {H}, rand_vec(rng, H, 0.02f)});
    ts.push_back({"model.visual.blocks.0.mlp.linear_fc1.weight", {FF, H}, rand_vec(rng, FF * H, 0.12f)});
    ts.push_back({"model.visual.blocks.0.mlp.linear_fc2.weight", {H, FF}, rand_vec(rng, H * FF, 0.12f)});
    ts.push_back({"model.visual.merger.norm.weight", {H}, rand_pos_vec(rng, H)});
    ts.push_back({"model.visual.merger.norm.bias", {H}, rand_vec(rng, H, 0.02f)});
    ts.push_back({"model.visual.merger.linear_fc1.weight", {H * M * M, H * M * M}, rand_vec(rng, H * M * M * H * M * M, 0.08f)});
    ts.push_back({"model.visual.merger.linear_fc2.weight", {LLM_H, H * M * M}, rand_vec(rng, LLM_H * H * M * M, 0.08f)});
    ts.push_back({"model.embed_tokens.weight", {VOCAB, LLM_H}, rand_vec(rng, VOCAB * LLM_H, 0.1f)});
    ts.push_back({"model.norm.weight", {LLM_H}, std::vector<float>(LLM_H, 1.0f)});
    add_tiny_llm_layer(ts, rng, LLM_H, 32u);
    ts.push_back({"lm_head.weight", {VOCAB, LLM_H}, rand_vec(rng, VOCAB * LLM_H, 0.1f)});
    write_safetensors(dir / "model.safetensors", ts);
    write_text(dir / "config.json", R"({
      "model_type": "qwen2_5_vl",
      "vision_start_token_id": 4, "image_token_id": 5, "vision_end_token_id": 6,
      "text_config": {
        "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 32,
        "bos_token_id": 1, "eos_token_id": 2
      },
      "vision_config": {
        "depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
        "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2, "out_hidden_size": 16
      }
    })");

    // Two visually distinct 4x4 RGB frames (red frame0, blue frame1) + third green frame2
    std::vector<uint8_t> red_px(W * H_IMG * 3), blue_px(W * H_IMG * 3), green_px(W * H_IMG * 3);
    for (uint32_t i = 0; i < W * H_IMG; ++i) {
        red_px[i*3+0] = 240; red_px[i*3+1] = 20;  red_px[i*3+2] = 20;
        blue_px[i*3+0] = 20; blue_px[i*3+1] = 20; blue_px[i*3+2] = 240;
        green_px[i*3+0] = 20; green_px[i*3+1] = 240; green_px[i*3+2] = 20;
    }
    si::RgbImage f0 = si::RgbImage::from_rgb_u8(W, H_IMG, red_px.data());
    si::RgbImage f1 = si::RgbImage::from_rgb_u8(W, H_IMG, blue_px.data());
    si::RgbImage f2 = si::RgbImage::from_rgb_u8(W, H_IMG, green_px.data());

    auto ar_or = si::load_model_archive(dir.string());
    SI_CHECK(ar_or.is_ok(), "QwenVideo archive load failed");
    std::vector<float> cpu_pair_ref;
    for (si::Device* d : devs) {
        auto venc_or = si::VisionEncoder::load_embedded(**ar_or, *d);
        SI_CHECK(venc_or.is_ok(), "QwenVideo VisionEncoder load failed on " + d->info().id);
        auto e_static = (*venc_or)->encode_video({f0, f0});
        auto e_motion = (*venc_or)->encode_video({f0, f1});
        auto e_3frame = (*venc_or)->encode_video({f0, f1, f2});
        SI_CHECK(e_static.is_ok() && e_motion.is_ok() && e_3frame.is_ok(), "encode_video failed on " + d->info().id);
        SI_CHECK(e_static->num_tokens == 1u && e_motion->num_tokens == 1u && e_3frame->num_tokens == 2u,
                 "Temporal pair token count mismatch");
        SI_CHECK(max_abs_diff(e_static->embeddings, e_motion->embeddings) > 1e-2f,
                 "T=2 Conv3D failed to distinguish dynamic video pair (f0,f1) from static (f0,f0)!");
        if (cpu_pair_ref.empty()) {
            cpu_pair_ref = e_motion->embeddings;
        } else {
            const float diff = max_abs_diff(e_motion->embeddings, cpu_pair_ref);
            const float tol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
            SI_CHECK(diff < tol, "Video T=2 Conv3D backend parity mismatch on " + d->info().id + ": " + std::to_string(diff));
        }
        std::cout << "  [OK] Multi-frame Video T=2 Conv3D (" << d->info().id << "): 2f->1tok, 3f->2tok\n";
    }

#ifdef SI_HAVE_ZLIB
    // HTTP /v1/chat/completions with video_frames base64 PNG array
    {
        si::Device* cpu = reg.find_device("cpu:0");
        auto plan = si::PlacementPlanner::plan((*ar_or)->config, {cpu});
        auto tm_or = si::TransformerModel::load(**ar_or, *plan, 64);
        SI_CHECK(tm_or.is_ok() && (*tm_or)->has_vision(), "QwenVideo TransformerModel load failed");
        si::FleetScheduler sched(si::FleetSchedulerConfig{.max_kv_slots = 2, .max_batch_size = 1});
        SI_CHECK(sched.add_model("qwen-video-test", "chat", std::move(*tm_or)).is_ok(), "add_model failed");
        si::ApiRouter srv(reg, sched);
        const std::string png0 = "data:image/png;base64," + b64_encode(make_png_bytes(W, H_IMG, red_px, 2, 0));
        const std::string png1 = "data:image/png;base64," + b64_encode(make_png_bytes(W, H_IMG, blue_px, 2, 0));
        si::HttpRequest req;
        req.method = "POST"; req.path = "/v1/chat/completions";
        req.body = R"({"model":"qwen-video-test","max_tokens":4,"temperature":0.0,"messages":[{"role":"user","content":[{"type":"video_frames","video_frames":[")" +
                   png0 + R"(",")" + png1 + R"("]},{"type":"text","text":"describe motion"}]}]})";
        CaptureWriter w;
        srv.handle(req, w);
        SI_CHECK(w.status == 200, "HTTP video_frames request failed: " + w.body);
        sched.shutdown();
        std::cout << "  [OK] HTTP /v1/chat/completions (video_frames) E2E passed\n";
    }
#endif
    return 0;
}

int test_six_new_vlm_families(const fs::path& tmp, const std::vector<si::Device*>& devs) {
    std::cout << "[test] 6 New VLM Vision Families (MuseGlimmer, Llama4, Glm4V, DeepSeek4V, MiniMaxM3V, InternVL)...\n";
    std::mt19937 rng(9901);
    constexpr uint32_t H = 16u, FF = 32u, LLM_H = 16u;

    auto make_img = [](uint32_t w, uint32_t h, float shift) {
        si::RgbImage img;
        img.width = w; img.height = h; img.rgb.resize(w * h * 3u);
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                img.rgb[(y * w + x) * 3u + 0u] = std::fmod(0.1f + shift + 0.13f * x, 1.0f);
                img.rgb[(y * w + x) * 3u + 1u] = std::fmod(0.2f + shift + 0.17f * y, 1.0f);
                img.rgb[(y * w + x) * 3u + 2u] = std::fmod(0.3f + 0.09f * (x + y), 1.0f);
            }
        return img;
    };

    auto check_family = [&](const std::string& label, const fs::path& dir,
                            const si::RgbImage& img_a, const si::RgbImage& img_b,
                            uint32_t expected_tokens, si::ModelConfig::VisionFamily expected_fam,
                            bool also_check_2f_video = false) -> int {
        auto ar_or = si::load_model_archive(dir.string());
        SI_CHECK(ar_or.is_ok(), label + " archive load failed: " + ar_or.status().to_string());
        SI_CHECK(si::VisionEncoder::archive_has_vision_tower(**ar_or), label + " vision tower not detected");
        std::vector<float> cpu_ref;
        for (si::Device* d : devs) {
            auto venc_or = si::VisionEncoder::load_embedded(**ar_or, *d);
            SI_CHECK(venc_or.is_ok(), label + " load failed on " + d->info().id + ": " + venc_or.status().to_string());
            SI_CHECK((*venc_or)->config().family == expected_fam, label + " wrong VisionFamily detected");
            auto ea = (*venc_or)->encode_image(img_a);
            auto eb = (*venc_or)->encode_image(img_b);
            SI_CHECK(ea.is_ok() && eb.is_ok(), label + " encode_image failed on " + d->info().id);
            SI_CHECK(ea->num_tokens == expected_tokens,
                     label + " token count mismatch: got " + std::to_string(ea->num_tokens) +
                     " expected " + std::to_string(expected_tokens));
            SI_CHECK(ea->embeddings.size() == static_cast<std::size_t>(expected_tokens) * LLM_H, label + " embedding size mismatch");
            for (float v : ea->embeddings) SI_CHECK(std::isfinite(v), label + " produced non-finite value");
            SI_CHECK(max_abs_diff(ea->embeddings, eb->embeddings) > 1e-3f, label + " failed to distinguish images");
            if (also_check_2f_video) {
                auto ev_static = (*venc_or)->encode_video({img_a, img_a});
                auto ev_dyn    = (*venc_or)->encode_video({img_a, img_b});
                auto ev_4f     = (*venc_or)->encode_video({img_a, img_b, img_b, img_a});
                SI_CHECK(ev_static.is_ok() && ev_dyn.is_ok() && ev_4f.is_ok(), label + " encode_video failed");
                SI_CHECK(ev_4f->num_tokens == 2u * expected_tokens, label + " 4-frame video token count mismatch");
                SI_CHECK(max_abs_diff(ev_static->embeddings, ev_dyn->embeddings) > 1e-3f, label + " T=2 video did not respond to frame-1");
            }
            if (cpu_ref.empty()) {
                cpu_ref = ea->embeddings;
            } else {
                const float diff = max_abs_diff(ea->embeddings, cpu_ref);
                const float tol = (d->info().id.rfind("cuda:", 0) == 0) ? 2.5e-3f : 1e-4f;
                SI_CHECK(diff < tol, label + " backend parity mismatch on " + d->info().id + ": " + std::to_string(diff));
            }
        }
        std::cout << "  [OK] " << label << " passed across " << devs.size() << " backend(s) (tokens=" << expected_tokens << ")\n";
        return 0;
    };

    // 1. MuseGlimmer (2 layers: layer 0 windowed 2x2, layer 1 global; 4x4 patch grid -> 2x2 merged = 4 tokens; 3-linear adapter)
    {
        const fs::path d = tmp / "fam_muse_glimmer";
        fs::create_directories(d);
        std::vector<TensorRec> ts;
        ts.push_back({"model.vision_tower.patch_embedder.patch_embedding.weight", {H, 3, 2, 2}, rand_vec(rng, H * 12, 0.15f)});
        ts.push_back({"model.vision_tower.patch_embedder.patch_embedding.bias", {H}, rand_vec(rng, H, 0.03f)});
        ts.push_back({"model.vision_tower.patch_embedder.position_embedding_table.weight", {9, H}, rand_vec(rng, 9 * H, 0.05f)});
        ts.push_back({"model.vision_tower.ln_pre.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"model.vision_tower.ln_pre.bias", {H}, rand_vec(rng, H, 0.02f)});
        for (int l = 0; l < 2; ++l) {
            const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
            ts.push_back({p + "norm1.weight", {H}, rand_pos_vec(rng, H)});
            ts.push_back({p + "norm1.bias", {H}, rand_vec(rng, H, 0.02f)});
            ts.push_back({p + "attn.q_proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
            ts.push_back({p + "attn.k_proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
            ts.push_back({p + "attn.v_proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
            ts.push_back({p + "attn.proj.weight",   {H, H}, rand_vec(rng, H * H, 0.12f)});
            ts.push_back({p + "norm2.weight", {H}, rand_pos_vec(rng, H)});
            ts.push_back({p + "norm2.bias", {H}, rand_vec(rng, H, 0.02f)});
            ts.push_back({p + "mlp.fc1.weight", {FF, H}, rand_vec(rng, FF * H, 0.12f)});
            ts.push_back({p + "mlp.fc2.weight", {H, FF}, rand_vec(rng, H * FF, 0.12f)});
        }
        ts.push_back({"model.vision_tower.ln_post.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"model.vision_tower.ln_post.bias", {H}, rand_vec(rng, H, 0.02f)});
        ts.push_back({"model.vision_adapter.fc1.weight", {24, H * 4}, rand_vec(rng, 24 * H * 4, 0.1f)});
        ts.push_back({"model.vision_adapter.fc2.weight", {24, 24}, rand_vec(rng, 24 * 24, 0.1f)});
        ts.push_back({"model.vision_projection.weight",  {LLM_H, 24}, rand_vec(rng, LLM_H * 24, 0.1f)});
        write_safetensors(d / "model.safetensors", ts);
        write_text(d / "config.json", R"({
          "model_type": "muse_glimmer",
          "text_config": {"hidden_size": 16, "num_hidden_layers": 0, "num_attention_heads": 2, "vocab_size": 32},
          "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
            "patch_size": 2, "spatial_merge_size": 2, "sparse_factor": 2, "window_size": 2
          }
        })");
        if (int rc = check_family("MuseGlimmer", d, make_img(8, 8, 0.0f), make_img(8, 8, 0.4f), 4u, si::ModelConfig::VisionFamily::MuseGlimmer); rc != 0) return rc;
    }

    // 2. Llama4 (4x4 patches + trailing [CLS] -> strip [CLS] -> 2x2 pixel-shuffle -> 4 tokens; 3-linear MLP+proj)
    {
        const fs::path d = tmp / "fam_llama4";
        fs::create_directories(d);
        std::vector<TensorRec> ts;
        ts.push_back({"vision_model.patch_embedding.linear.weight", {H, 3, 2, 2}, rand_vec(rng, H * 12, 0.15f)});
        ts.push_back({"vision_model.class_embedding", {H}, rand_vec(rng, H, 0.1f)});
        ts.push_back({"vision_model.positional_embedding_vlm", {17, H}, rand_vec(rng, 17 * H, 0.05f)});
        ts.push_back({"vision_model.layernorm_pre.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision_model.model.layers.0.input_layernorm.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision_model.model.layers.0.self_attn.q_proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"vision_model.model.layers.0.self_attn.k_proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"vision_model.model.layers.0.self_attn.v_proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"vision_model.model.layers.0.self_attn.o_proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"vision_model.model.layers.0.post_attention_layernorm.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision_model.model.layers.0.mlp.fc1.weight", {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"vision_model.model.layers.0.mlp.fc2.weight", {H, FF}, rand_vec(rng, H * FF, 0.12f)});
        ts.push_back({"vision_model.vision_adapter.mlp.fc1.weight", {24, H * 4}, rand_vec(rng, 24 * H * 4, 0.1f)});
        ts.push_back({"vision_model.vision_adapter.mlp.fc2.weight", {24, 24}, rand_vec(rng, 24 * 24, 0.1f)});
        ts.push_back({"multi_modal_projector.linear_2.weight", {LLM_H, 24}, rand_vec(rng, LLM_H * 24, 0.1f)});
        write_safetensors(d / "model.safetensors", ts);
        write_text(d / "config.json", R"({
          "model_type": "llama4",
          "text_config": {"hidden_size": 16, "num_hidden_layers": 0, "num_attention_heads": 2, "vocab_size": 32},
          "vision_config": {
            "model_type": "llama4_vision_model", "image_size": 8,
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
            "patch_size": 2, "spatial_merge_size": 2
          }
        })");
        if (int rc = check_family("Llama4", d, make_img(8, 8, 0.0f), make_img(8, 8, 0.4f), 4u, si::ModelConfig::VisionFamily::Llama4); rc != 0) return rc;
    }

    // 3. Glm4V (T=2 Conv3D + RMSNorm + SwiGLU ViT + 2x2 Conv2d downsample + fc -> LN -> gelu_erf -> SwiGLU proj + 2f/4f video!)
    {
        const fs::path d = tmp / "fam_glm4v";
        fs::create_directories(d);
        std::vector<TensorRec> ts;
        ts.push_back({"model.visual.patch_embed.proj.weight", {H, 3, 2, 2, 2}, rand_vec(rng, H * 24, 0.15f)});
        ts.push_back({"model.visual.blocks.0.norm1.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"model.visual.blocks.0.attn.qkv.weight", {3 * H, H}, rand_vec(rng, 3 * H * H, 0.12f)});
        ts.push_back({"model.visual.blocks.0.attn.proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"model.visual.blocks.0.norm2.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"model.visual.blocks.0.mlp.gate_proj.weight", {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"model.visual.blocks.0.mlp.up_proj.weight",   {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"model.visual.blocks.0.mlp.down_proj.weight", {H, FF}, rand_vec(rng, H * FF, 0.12f)});
        ts.push_back({"model.visual.post_layernorm.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"model.visual.downsample.weight", {H, H, 2, 2}, rand_vec(rng, H * H * 4, 0.1f)});
        ts.push_back({"model.visual.downsample.bias", {H}, rand_vec(rng, H, 0.02f)});
        ts.push_back({"model.visual.merger.proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"model.visual.merger.post_projection_norm.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"model.visual.merger.post_projection_norm.bias", {H}, rand_vec(rng, H, 0.02f)});
        ts.push_back({"model.visual.merger.gate_proj.weight", {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"model.visual.merger.up_proj.weight",   {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"model.visual.merger.down_proj.weight", {LLM_H, FF}, rand_vec(rng, LLM_H * FF, 0.12f)});
        write_safetensors(d / "model.safetensors", ts);
        write_text(d / "config.json", R"({
          "model_type": "glm4v",
          "text_config": {"hidden_size": 16, "num_hidden_layers": 0, "num_attention_heads": 2, "vocab_size": 32},
          "vision_config": {
            "model_type": "glm4v_vision",
            "hidden_size": 16, "intermediate_size": 32, "depth": 1, "num_heads": 2,
            "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2
          }
        })");
        if (int rc = check_family("Glm4V", d, make_img(8, 8, 0.0f), make_img(8, 8, 0.4f), 4u, si::ModelConfig::VisionFamily::Glm4V, true); rc != 0) return rc;
    }

    // 4. DeepSeek4V (4x4 patches zero-padded for 3x3 unfold -> 2x2 merged + sentinels [START] + 2*(2+[NL]) + [END] = 8 tokens!)
    {
        const fs::path d = tmp / "fam_deepseek4v";
        fs::create_directories(d);
        std::vector<TensorRec> ts;
        ts.push_back({"vision.patch_embed.weight", {H, 3, 2, 2}, rand_vec(rng, H * 12, 0.15f)});
        ts.push_back({"vision.blocks.0.norm1.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision.blocks.0.attn.qkv.weight", {3 * H, H}, rand_vec(rng, 3 * H * H, 0.12f)});
        ts.push_back({"vision.blocks.0.attn.proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"vision.blocks.0.norm2.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision.blocks.0.mlp.gate_proj.weight", {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"vision.blocks.0.mlp.up_proj.weight",   {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"vision.blocks.0.mlp.down_proj.weight", {H, FF}, rand_vec(rng, H * FF, 0.12f)});
        ts.push_back({"aligner.layers.0.weight", {24, H * 9}, rand_vec(rng, 24 * H * 9, 0.08f)});
        ts.push_back({"aligner.layers.2.weight", {LLM_H, 24}, rand_vec(rng, LLM_H * 24, 0.1f)});
        ts.push_back({"aligner.img_start",   {LLM_H}, rand_vec(rng, LLM_H, 0.2f)});
        ts.push_back({"aligner.img_newline", {LLM_H}, rand_vec(rng, LLM_H, 0.2f)});
        ts.push_back({"aligner.img_end",     {LLM_H}, rand_vec(rng, LLM_H, 0.2f)});
        write_safetensors(d / "model.safetensors", ts);
        write_text(d / "config.json", R"({
          "model_type": "deepseek_vl",
          "text_config": {"hidden_size": 16, "num_hidden_layers": 0, "num_attention_heads": 2, "vocab_size": 32},
          "vision_config": {
            "model_type": "deepseek4v_vision",
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
            "patch_size": 2, "spatial_merge_size": 3
          }
        })");
        if (int rc = check_family("DeepSeek4V", d, make_img(8, 8, 0.0f), make_img(8, 8, 0.4f), 8u, si::ModelConfig::VisionFamily::DeepSeek4V); rc != 0) return rc;
    }

    // 5. MiniMaxM3V (T=2 Conv3D + 3-axis NeoX RoPE + LN+GELU ViT + pre-merge MLP + 2x2 merge + post-merge MLP + 4-frame video!)
    {
        const fs::path d = tmp / "fam_minimax_m3v";
        fs::create_directories(d);
        std::vector<TensorRec> ts;
        ts.push_back({"vision_tower.patch_embed.proj.weight", {H, 3, 2, 2, 2}, rand_vec(rng, H * 24, 0.15f)});
        ts.push_back({"vision_tower.blocks.0.norm1.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision_tower.blocks.0.norm1.bias", {H}, rand_vec(rng, H, 0.02f)});
        ts.push_back({"vision_tower.blocks.0.attn.qkv.weight", {3 * H, H}, rand_vec(rng, 3 * H * H, 0.12f)});
        ts.push_back({"vision_tower.blocks.0.attn.proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"vision_tower.blocks.0.norm2.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision_tower.blocks.0.norm2.bias", {H}, rand_vec(rng, H, 0.02f)});
        ts.push_back({"vision_tower.blocks.0.mlp.fc1.weight", {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"vision_tower.blocks.0.mlp.fc2.weight", {H, FF}, rand_vec(rng, H * FF, 0.12f)});
        ts.push_back({"multi_modal_projector.pre_fc1.weight",  {24, H}, rand_vec(rng, 24 * H, 0.1f)});
        ts.push_back({"multi_modal_projector.pre_fc2.weight",  {H, 24}, rand_vec(rng, H * 24, 0.1f)});
        ts.push_back({"multi_modal_projector.post_fc1.weight", {24, H * 4}, rand_vec(rng, 24 * H * 4, 0.1f)});
        ts.push_back({"multi_modal_projector.post_fc2.weight", {LLM_H, 24}, rand_vec(rng, LLM_H * 24, 0.1f)});
        write_safetensors(d / "model.safetensors", ts);
        write_text(d / "config.json", R"({
          "model_type": "minimax_m3_vl",
          "text_config": {"hidden_size": 16, "num_hidden_layers": 0, "num_attention_heads": 2, "vocab_size": 32},
          "vision_config": {
            "model_type": "minimax_m3_vision",
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
            "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2
          }
        })");
        if (int rc = check_family("MiniMaxM3V", d, make_img(8, 8, 0.0f), make_img(8, 8, 0.4f), 4u, si::ModelConfig::VisionFamily::MiniMaxM3V, true); rc != 0) return rc;
    }

    // 6. InternVL (leading [CLS] + pos_embd + LN ViT + strip [CLS] + 2x2 pixel-shuffle + mlp1.{0,1,3} -> 4 tokens)
    {
        const fs::path d = tmp / "fam_internvl";
        fs::create_directories(d);
        std::vector<TensorRec> ts;
        ts.push_back({"vision_model.embeddings.patch_embedding.weight", {H, 3, 2, 2}, rand_vec(rng, H * 12, 0.15f)});
        ts.push_back({"vision_model.embeddings.class_embedding", {H}, rand_vec(rng, H, 0.1f)});
        ts.push_back({"vision_model.embeddings.position_embedding", {17, H}, rand_vec(rng, 17 * H, 0.05f)});
        ts.push_back({"vision_model.encoder.layers.0.norm1.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision_model.encoder.layers.0.norm1.bias", {H}, rand_vec(rng, H, 0.02f)});
        ts.push_back({"vision_model.encoder.layers.0.attn.qkv.weight", {3 * H, H}, rand_vec(rng, 3 * H * H, 0.12f)});
        ts.push_back({"vision_model.encoder.layers.0.attn.proj.weight", {H, H}, rand_vec(rng, H * H, 0.12f)});
        ts.push_back({"vision_model.encoder.layers.0.norm2.weight", {H}, rand_pos_vec(rng, H)});
        ts.push_back({"vision_model.encoder.layers.0.norm2.bias", {H}, rand_vec(rng, H, 0.02f)});
        ts.push_back({"vision_model.encoder.layers.0.mlp.fc1.weight", {FF, H}, rand_vec(rng, FF * H, 0.12f)});
        ts.push_back({"vision_model.encoder.layers.0.mlp.fc2.weight", {H, FF}, rand_vec(rng, H * FF, 0.12f)});
        ts.push_back({"mlp1.0.weight", {H * 4}, rand_pos_vec(rng, H * 4)});
        ts.push_back({"mlp1.0.bias",   {H * 4}, rand_vec(rng, H * 4, 0.02f)});
        ts.push_back({"mlp1.1.weight", {24, H * 4}, rand_vec(rng, 24 * H * 4, 0.1f)});
        ts.push_back({"mlp1.3.weight", {LLM_H, 24}, rand_vec(rng, LLM_H * 24, 0.1f)});
        write_safetensors(d / "model.safetensors", ts);
        write_text(d / "config.json", R"({
          "model_type": "internvl_chat",
          "text_config": {"hidden_size": 16, "num_hidden_layers": 0, "num_attention_heads": 2, "vocab_size": 32},
          "vision_config": {
            "model_type": "intern_vit_6b", "image_size": 8,
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
            "patch_size": 2, "spatial_merge_size": 2
          }
        })");
        if (int rc = check_family("InternVL", d, make_img(8, 8, 0.0f), make_img(8, 8, 0.4f), 4u, si::ModelConfig::VisionFamily::InternVL); rc != 0) return rc;
    }

    return 0;
}

int test_mm_ops_parallel_norms() {
    constexpr uint32_t R = 256u, C = 256u;
    std::vector<float> x(static_cast<std::size_t>(R) * C), w(C), b(C);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.3f * std::sin(static_cast<float>(i) * 0.07f + 0.1f);
    for (uint32_t c = 0; c < C; ++c) {
        w[c] = 0.8f + 0.2f * std::cos(static_cast<float>(c) * 0.13f);
        b[c] = 0.05f * std::sin(static_cast<float>(c) * 0.19f);
    }
    std::vector<float> ln_got(x.size()), ln_ref(x.size()), rms_got(x.size()), rms_ref(x.size());
    si::mm_layer_norm_f32(x.data(), w, b, ln_got.data(), R, C, 1e-5f);
    si::mm_rms_norm_f32(x.data(), w, rms_got.data(), R, C, 1e-5f);
    for (uint32_t r = 0; r < R; ++r) {
        si::mm_layer_norm_f32(x.data() + static_cast<std::size_t>(r) * C, w, b,
                              ln_ref.data() + static_cast<std::size_t>(r) * C, 1u, C, 1e-5f);
        si::mm_rms_norm_f32(x.data() + static_cast<std::size_t>(r) * C, w,
                            rms_ref.data() + static_cast<std::size_t>(r) * C, 1u, C, 1e-5f);
    }
    float ln_err = 0.0f, rms_err = 0.0f;
    for (std::size_t i = 0; i < x.size(); ++i) {
        ln_err = std::max(ln_err, std::fabs(ln_got[i] - ln_ref[i]));
        rms_err = std::max(rms_err, std::fabs(rms_got[i] - rms_ref[i]));
    }
    SI_CHECK(ln_err < 1e-6f, "parallel mm_layer_norm_f32 parity failed");
    SI_CHECK(rms_err < 1e-6f, "parallel mm_rms_norm_f32 parity failed");
    // Also test parallel mm_add_inplace_f32, mm_swiglu_inplace_f32, mm_act_inplace_f32 (n > 32768 + odd tail)
    constexpr std::size_t kN = 65536u + 7u;
    std::vector<float> a(kN), b2(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        a[i]  = 0.8f * std::sin(static_cast<float>(i) * 0.013f + 0.3f);
        b2[i] = 0.5f * std::cos(static_cast<float>(i) * 0.029f - 0.1f);
    }
    std::vector<float> add_got = a, swi_got = a, silu_got = a, gt_got = a, ge_got = a;
    si::mm_add_inplace_f32(add_got.data(), b2.data(), kN);
    si::mm_swiglu_inplace_f32(swi_got.data(), b2.data(), kN);
    si::mm_act_inplace_f32(silu_got.data(), kN, false, false);
    si::mm_act_inplace_f32(gt_got.data(), kN, true, true);
    si::mm_act_inplace_f32(ge_got.data(), kN, true, false);
    float elem_err = 0.0f;
    for (std::size_t i = 0; i < kN; ++i) {
        elem_err = std::max(elem_err, std::fabs(add_got[i] - (a[i] + b2[i])));
        elem_err = std::max(elem_err, std::fabs(swi_got[i] - (si::mm_silu_f32(a[i]) * b2[i])));
        elem_err = std::max(elem_err, std::fabs(silu_got[i] - si::mm_silu_f32(a[i])));
        elem_err = std::max(elem_err, std::fabs(gt_got[i] - si::mm_gelu_tanh_f32(a[i])));
        elem_err = std::max(elem_err, std::fabs(ge_got[i] - si::mm_gelu_exact_f32(a[i])));
    }
    SI_CHECK(elem_err < 1e-6f, "parallel mm_add/swiglu/act parity failed");
    std::cout << "[PASS] parallel mm_ops (norms 256x256 + add/swiglu/act 65543, max_err="
              << std::max({ln_err, rms_err, elem_err}) << ")\n";
    return 0;
}

} // namespace

int main() {
    si::EngineConfig cfg{};
    si::DeviceRegistry reg;
    if (auto st = reg.discover(cfg); !st) {
        std::cerr << "Device discovery failed: " << st.to_string() << "\n";
        return 1;
    }

    std::vector<si::Device*> devs;
    for (si::Device* d : reg.devices()) {
        if (!d) continue;
        if (d->info().kind != si::DeviceKind::Npu) {
            devs.push_back(d);
        }
    }
    SI_CHECK(!devs.empty(), "No compute devices found");

    const fs::path tmp = fs::temp_directory_path() / "si_test_multimodal_vision";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    if (int rc = test_mm_ops_parallel_norms(); rc != 0) return rc;
    if (int rc = test_image_decoders(); rc != 0) return rc;
    if (int rc = test_pixtral_nemochonk_oracle(tmp, devs); rc != 0) return rc;
    if (int rc = test_qwenvl_qwen4_oracle_and_http(tmp, devs, reg); rc != 0) return rc;
    if (int rc = test_gemma4_unified_oracle(tmp, devs); rc != 0) return rc;
    if (int rc = test_audio_wav_gemma4_whisper_and_http(tmp, devs, reg); rc != 0) return rc;
    if (int rc = test_multiframe_video_temporal_conv3d(tmp, devs, reg); rc != 0) return rc;
    if (int rc = test_six_new_vlm_families(tmp, devs); rc != 0) return rc;

    fs::remove_all(tmp, ec);
    std::cout << "ALL MULTIMODAL VISION TESTS PASSED!\n";
    return 0;
}
