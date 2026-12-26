#include "runtime/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include "core/log.h"
#include "model/gguf.h"
#include "model/safetensors.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

inline float gelu_f32(float x) noexcept {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

void layer_norm_f32(const float* x, const std::vector<float>& w, const std::vector<float>& b,
                    float* y, uint32_t rows, uint32_t cols, float eps) noexcept {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * cols;
        float* yr = y + static_cast<std::size_t>(r) * cols;
        float mean = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) mean += xr[c];
        mean /= static_cast<float>(cols);
        float var = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) {
            const float d = xr[c] - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(cols) + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            float v = (xr[c] - mean) * inv;
            if (!w.empty()) v *= w[c];
            if (!b.empty()) v += b[c];
            yr[c] = v;
        }
    }
}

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

StatusOr<BufferPtr> upload_f32_mat(Device& dev, const std::vector<float>& data) {
    auto b_or = dev.allocate(data.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    Status st = dev.copy_to_device(**b_or, 0, data.data(), (*b_or)->size_bytes());
    if (!st) return st;
    return std::move(*b_or);
}

Status run_f32_linear(Device& dev, const std::vector<float>& a_host, const Buffer& w_buf,
                      const std::vector<float>& bias, std::vector<float>& c_host,
                      uint32_t M, uint32_t N, uint32_t K) {
    auto a_b = dev.allocate(a_host.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!a_b) return a_b.status();
    auto c_b = dev.allocate(static_cast<std::size_t>(M) * N * sizeof(float), MemDomain::DeviceLocal);
    if (!c_b) return c_b.status();
    Status st = dev.copy_to_device(**a_b, 0, a_host.data(), (*a_b)->size_bytes());
    if (!st) return st;
    st = dev.op_gemm(dev.default_stream(), **a_b, w_buf, **c_b,
                     GemmParams{.M = M, .N = N, .K = K, .trans_b = true, .b_dtype = DType::F32});
    if (!st) return st;
    st = dev.synchronize();
    if (!st) return st;
    c_host.resize(static_cast<std::size_t>(M) * N);
    st = dev.copy_from_device(c_host.data(), **c_b, 0, (*c_b)->size_bytes());
    if (!st) return st;
    if (!bias.empty()) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                c_host[static_cast<std::size_t>(m) * N + n] += bias[n];
            }
        }
    }
    return Status::ok();
}

} // namespace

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

StatusOr<RgbImage> RgbImage::load_ppm(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return Status::not_found("Cannot open PPM image: " + path);

    auto next_tok = [&]() -> std::string {
        std::string tok;
        while (f) {
            char c = 0;
            if (!f.get(c)) break;
            if (c == '#') {
                std::string dummy;
                std::getline(f, dummy);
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
        return Status::invalid_argument("Unsupported PPM format '" + magic + "' (expected P6 or P3)");
    }
    const uint32_t w = static_cast<uint32_t>(std::stoul(next_tok()));
    const uint32_t h = static_cast<uint32_t>(std::stoul(next_tok()));
    const uint32_t maxv = static_cast<uint32_t>(std::stoul(next_tok()));
    if (w == 0 || h == 0 || maxv == 0) return Status::invalid_argument("Invalid PPM dimensions");

    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<std::size_t>(w) * h * 3u);
    const float inv_max = 1.0f / static_cast<float>(maxv);

    if (magic == "P6") {
        std::vector<uint8_t> raw(img.rgb.size());
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (static_cast<std::size_t>(f.gcount()) != raw.size()) {
            return Status::invalid_argument("Truncated P6 PPM image: " + path);
        }
        for (std::size_t i = 0; i < raw.size(); ++i) img.rgb[i] = static_cast<float>(raw[i]) * inv_max;
    } else {
        for (std::size_t i = 0; i < img.rgb.size(); ++i) {
            img.rgb[i] = static_cast<float>(std::stoul(next_tok())) * inv_max;
        }
    }
    return img;
}

StatusOr<RgbImage> RgbImage::load_bmp(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return Status::not_found("Cannot open BMP image: " + path);
    const std::streamoff file_sz = f.tellg();
    if (file_sz < 54) return Status::invalid_argument("Truncated BMP header: " + path);
    f.seekg(0, std::ios::beg);

    std::vector<uint8_t> buf(static_cast<std::size_t>(file_sz));
    f.read(reinterpret_cast<char*>(buf.data()), file_sz);
    if (f.gcount() != file_sz) return Status::io_error("Failed reading BMP image: " + path);

    if (buf[0] != 'B' || buf[1] != 'M') {
        return Status::invalid_argument("Invalid BMP magic in: " + path);
    }
    auto rd_u16 = [&](std::size_t off) -> uint16_t {
        return static_cast<uint16_t>(buf[off]) | (static_cast<uint16_t>(buf[off + 1]) << 8);
    };
    auto rd_u32 = [&](std::size_t off) -> uint32_t {
        return static_cast<uint32_t>(buf[off]) |
               (static_cast<uint32_t>(buf[off + 1]) << 8) |
               (static_cast<uint32_t>(buf[off + 2]) << 16) |
               (static_cast<uint32_t>(buf[off + 3]) << 24);
    };
    auto rd_i32 = [&](std::size_t off) -> int32_t {
        return static_cast<int32_t>(rd_u32(off));
    };

    const uint32_t pixel_off = rd_u32(10);
    const uint32_t dib_size = rd_u32(14);
    if (dib_size < 40 || pixel_off > buf.size()) {
        return Status::invalid_argument("Unsupported BMP DIB header in: " + path);
    }
    const int32_t raw_w = rd_i32(18);
    const int32_t raw_h = rd_i32(22);
    const uint16_t planes = rd_u16(26);
    const uint16_t bpp = rd_u16(28);
    const uint32_t compression = rd_u32(30);
    if (planes != 1 || raw_w <= 0 || raw_h == 0 || raw_w > 16384 ||
        std::abs(static_cast<int64_t>(raw_h)) > 16384) {
        return Status::invalid_argument("Invalid BMP dimensions in: " + path);
    }
    if ((bpp != 24 && bpp != 32) || (compression != 0 && !(compression == 3 && bpp == 32))) {
        return Status::invalid_argument("Unsupported BMP format (only uncompressed 24/32-bit supported): " + path);
    }
    uint32_t r_shift = 16u, g_shift = 8u, b_shift = 0u;
    if (compression == 3) {
        if (buf.size() < 66) {
            return Status::invalid_argument("Truncated BITFIELDS BMP header in: " + path);
        }
        auto mask_to_shift = [](uint32_t m, uint32_t& shift) -> bool {
            if (m == 0x000000FFu) { shift = 0u; return true; }
            if (m == 0x0000FF00u) { shift = 8u; return true; }
            if (m == 0x00FF0000u) { shift = 16u; return true; }
            if (m == 0xFF000000u) { shift = 24u; return true; }
            return false;
        };
        if (!mask_to_shift(rd_u32(54), r_shift) ||
            !mask_to_shift(rd_u32(58), g_shift) ||
            !mask_to_shift(rd_u32(62), b_shift)) {
            return Status::invalid_argument("Unsupported BMP BITFIELDS channel masks in: " + path);
        }
    }

    const uint32_t w = static_cast<uint32_t>(raw_w);
    const bool top_down = (raw_h < 0);
    const uint32_t h = static_cast<uint32_t>(top_down ? -static_cast<int64_t>(raw_h) : raw_h);
    const std::size_t bytes_per_px = bpp / 8u;
    const std::size_t row_stride = (static_cast<std::size_t>(w) * bytes_per_px + 3u) & ~static_cast<std::size_t>(3u);
    const std::size_t need = static_cast<std::size_t>(pixel_off) + row_stride * h;
    if (need > buf.size()) {
        return Status::invalid_argument("Truncated BMP pixel data in: " + path);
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
                dst[static_cast<std::size_t>(x) * 3u + 0u] = static_cast<float>(px[2]) * inv255; // R
                dst[static_cast<std::size_t>(x) * 3u + 1u] = static_cast<float>(px[1]) * inv255; // G
                dst[static_cast<std::size_t>(x) * 3u + 2u] = static_cast<float>(px[0]) * inv255; // B
            }
        } else {
            for (uint32_t x = 0; x < w; ++x) {
                const uint8_t* px = row + static_cast<std::size_t>(x) * 4u;
                const uint32_t v = static_cast<uint32_t>(px[0]) |
                                   (static_cast<uint32_t>(px[1]) << 8) |
                                   (static_cast<uint32_t>(px[2]) << 16) |
                                   (static_cast<uint32_t>(px[3]) << 24);
                dst[static_cast<std::size_t>(x) * 3u + 0u] = static_cast<float>((v >> r_shift) & 0xFFu) * inv255;
                dst[static_cast<std::size_t>(x) * 3u + 1u] = static_cast<float>((v >> g_shift) & 0xFFu) * inv255;
                dst[static_cast<std::size_t>(x) * 3u + 2u] = static_cast<float>((v >> b_shift) & 0xFFu) * inv255;
            }
        }
    }
    return img;
}

StatusOr<RgbImage> RgbImage::load_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return Status::not_found("Cannot open image: " + path);
    char magic[2] = {0, 0};
    f.read(magic, 2);
    if (f.gcount() < 2) return Status::invalid_argument("Empty or truncated image: " + path);
    if (magic[0] == 'B' && magic[1] == 'M') {
        return load_bmp(path);
    }
    if (magic[0] == 'P' && (magic[1] == '3' || magic[1] == '6')) {
        return load_ppm(path);
    }
    return Status::invalid_argument("Unsupported image format (expected PPM P3/P6 or uncompressed 24/32-bit BMP): " + path);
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
// VisionEncoder (CLIP / SigLIP / LLaVA / Qwen-VL mmproj)
// ============================================================================

StatusOr<std::unique_ptr<VisionEncoder>> VisionEncoder::load(const std::string& path, Device& dev) {
    auto r = load_model_archive(path);
    if (!r) return r.status();
    std::unique_ptr<ModelArchive> ar = std::move(*r);

    VisionConfig cfg{};
    // Infer config from GGUF/Safetensors tensor shapes when available
    if (const auto* pw = find_any_vis(*ar, {"v.patch_embd.weight", "vision_model.embeddings.patch_embedding.weight"})) {
        if (pw->shape.size() >= 2) {
            cfg.hidden_size = static_cast<uint32_t>(pw->shape[0]);
            if (pw->shape.size() == 4) {
                cfg.num_channels = static_cast<uint32_t>(pw->shape[1]);
                cfg.patch_size = static_cast<uint32_t>(pw->shape[2]);
            }
        }
    }
    if (const auto* pos = find_any_vis(*ar, {"v.position_embd.weight", "vision_model.embeddings.position_embedding.weight"})) {
        if (pos->shape.size() == 2) {
            const uint32_t n_tok = static_cast<uint32_t>(pos->shape[0]);
            cfg.has_class_embedding = (find_any_vis(*ar, {"v.class_embd", "vision_model.embeddings.class_embedding"}) != nullptr);
            const uint32_t n_patches = n_tok - (cfg.has_class_embedding ? 1u : 0u);
            const uint32_t grid = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(n_patches))));
            if (grid * grid == n_patches) cfg.image_size = grid * cfg.patch_size;
        }
    }
    uint32_t n_layers = 0;
    for (uint32_t l = 0; l < 128; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const std::string hp = "vision_model.encoder.layers." + std::to_string(l) + ".";
        if (find_any_vis(*ar, {p + "attn_q.weight", p + "attn_qkv.weight", hp + "self_attn.q_proj.weight"})) {
            n_layers = l + 1u;
        } else {
            break;
        }
    }
    if (n_layers > 0) cfg.num_layers = n_layers;
    if (const auto* up = find_any_vis(*ar, {"v.blk.0.ffn_up.weight", "vision_model.encoder.layers.0.mlp.fc1.weight"})) {
        if (up->shape.size() == 2) cfg.intermediate_size = static_cast<uint32_t>(up->shape[0]);
    }
    if (const auto* m2 = find_any_vis(*ar, {"mm.2.weight", "mm.b.weight", "multi_modal_projector.linear_2.weight"})) {
        if (m2->shape.size() == 2) cfg.projection_dim = static_cast<uint32_t>(m2->shape[0]);
    } else if (const auto* m0 = find_any_vis(*ar, {"mm.0.weight", "mm.a.weight", "multi_modal_projector.linear_1.weight"})) {
        if (m0->shape.size() == 2) cfg.projection_dim = static_cast<uint32_t>(m0->shape[0]);
    }
    if (cfg.hidden_size > 0 && cfg.num_heads > 0 && (cfg.hidden_size % cfg.num_heads) != 0) {
        cfg.num_heads = std::max<uint32_t>(1u, cfg.hidden_size / 64u);
    }

    return load_from_archive(*ar, cfg, dev);
}

StatusOr<std::unique_ptr<VisionEncoder>> VisionEncoder::load_from_archive(
    const ModelArchive& ar, const VisionConfig& cfg, Device& dev) {
    if (cfg.hidden_size == 0 || cfg.patch_size == 0 || cfg.image_size < cfg.patch_size) {
        return Status::invalid_argument("Invalid VisionConfig dimensions");
    }

    auto enc = std::make_unique<VisionEncoder>();
    enc->cfg_ = cfg;
    enc->dev_ = &dev;

    const auto* pw = find_any_vis(ar, {"v.patch_embd.weight", "vision_model.embeddings.patch_embedding.weight"});
    if (!pw) return Status::not_found("VisionEncoder missing patch embedding weight (v.patch_embd.weight)");
    enc->patch_w_ = decode_tensor_f32(*pw);

    if (const auto* pb = find_any_vis(ar, {"v.patch_embd.bias", "vision_model.embeddings.patch_embedding.bias"})) {
        enc->patch_b_ = decode_tensor_f32(*pb);
    }
    if (const auto* ce = find_any_vis(ar, {"v.class_embd", "vision_model.embeddings.class_embedding"})) {
        enc->class_embd_ = decode_tensor_f32(*ce);
        enc->cfg_.has_class_embedding = true;
    }
    if (const auto* pe = find_any_vis(ar, {"v.position_embd.weight", "vision_model.embeddings.position_embedding.weight"})) {
        enc->pos_embd_ = decode_tensor_f32(*pe);
    }
    if (const auto* pre_w = find_any_vis(ar, {"v.pre_ln.weight", "vision_model.pre_layrnorm.weight"})) {
        enc->pre_ln_w_ = decode_tensor_f32(*pre_w);
    }
    if (const auto* pre_b = find_any_vis(ar, {"v.pre_ln.bias", "vision_model.pre_layrnorm.bias"})) {
        enc->pre_ln_b_ = decode_tensor_f32(*pre_b);
    }
    if (const auto* post_w = find_any_vis(ar, {"v.post_ln.weight", "vision_model.post_layernorm.weight"})) {
        enc->post_ln_w_ = decode_tensor_f32(*post_w);
    }
    if (const auto* post_b = find_any_vis(ar, {"v.post_ln.bias", "vision_model.post_layernorm.bias"})) {
        enc->post_ln_b_ = decode_tensor_f32(*post_b);
    }

    enc->layers_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        auto& vl = enc->layers_[l];
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const std::string hp = "vision_model.encoder.layers." + std::to_string(l) + ".";

        if (const auto* t = find_any_vis(ar, {p + "ln1.weight", hp + "layer_norm1.weight"})) vl.ln1_w = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "ln1.bias", hp + "layer_norm1.bias"})) vl.ln1_b = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "ln2.weight", hp + "layer_norm2.weight"})) vl.ln2_w = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "ln2.bias", hp + "layer_norm2.bias"})) vl.ln2_b = decode_tensor_f32(*t);

        const auto* tq = find_any_vis(ar, {p + "attn_q.weight", hp + "self_attn.q_proj.weight"});
        const auto* tk = find_any_vis(ar, {p + "attn_k.weight", hp + "self_attn.k_proj.weight"});
        const auto* tv = find_any_vis(ar, {p + "attn_v.weight", hp + "self_attn.v_proj.weight"});
        const auto* to = find_any_vis(ar, {p + "attn_out.weight", hp + "self_attn.out_proj.weight"});
        const auto* tup = find_any_vis(ar, {p + "ffn_up.weight", hp + "mlp.fc1.weight"});
        const auto* tdn = find_any_vis(ar, {p + "ffn_down.weight", hp + "mlp.fc2.weight"});
        if (!tq || !tk || !tv || !to || !tup || !tdn) {
            return Status::not_found("VisionEncoder missing required ViT weights at layer " + std::to_string(l));
        }

        auto uq = upload_f32_mat(dev, decode_tensor_f32(*tq)); if (!uq) return uq.status(); vl.wq = std::move(*uq);
        auto uk = upload_f32_mat(dev, decode_tensor_f32(*tk)); if (!uk) return uk.status(); vl.wk = std::move(*uk);
        auto uv = upload_f32_mat(dev, decode_tensor_f32(*tv)); if (!uv) return uv.status(); vl.wv = std::move(*uv);
        auto uo = upload_f32_mat(dev, decode_tensor_f32(*to)); if (!uo) return uo.status(); vl.wo = std::move(*uo);
        auto uu = upload_f32_mat(dev, decode_tensor_f32(*tup)); if (!uu) return uu.status(); vl.ffn_up = std::move(*uu);
        auto ud = upload_f32_mat(dev, decode_tensor_f32(*tdn)); if (!ud) return ud.status(); vl.ffn_down = std::move(*ud);

        if (const auto* t = find_any_vis(ar, {p + "attn_q.bias", hp + "self_attn.q_proj.bias"})) vl.bq = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "attn_k.bias", hp + "self_attn.k_proj.bias"})) vl.bk = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "attn_v.bias", hp + "self_attn.v_proj.bias"})) vl.bv = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "attn_out.bias", hp + "self_attn.out_proj.bias"})) vl.bo = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "ffn_up.bias", hp + "mlp.fc1.bias"})) vl.ffn_up_b = decode_tensor_f32(*t);
        if (const auto* t = find_any_vis(ar, {p + "ffn_down.bias", hp + "mlp.fc2.bias"})) vl.ffn_down_b = decode_tensor_f32(*t);
    }

    if (const auto* m0 = find_any_vis(ar, {"mm.0.weight", "mm.a.weight", "multi_modal_projector.linear_1.weight"})) {
        enc->mm0_out_dim_ = static_cast<uint32_t>(m0->shape[0]);
        auto u0 = upload_f32_mat(dev, decode_tensor_f32(*m0));
        if (!u0) return u0.status();
        enc->mm0_w_ = std::move(*u0);
        if (const auto* b0 = find_any_vis(ar, {"mm.0.bias", "mm.a.bias", "multi_modal_projector.linear_1.bias"})) {
            enc->mm0_b_ = decode_tensor_f32(*b0);
        }
    }
    if (const auto* m2 = find_any_vis(ar, {"mm.2.weight", "mm.b.weight", "multi_modal_projector.linear_2.weight"})) {
        enc->mm2_out_dim_ = static_cast<uint32_t>(m2->shape[0]);
        auto u2 = upload_f32_mat(dev, decode_tensor_f32(*m2));
        if (!u2) return u2.status();
        enc->mm2_w_ = std::move(*u2);
        if (const auto* b2 = find_any_vis(ar, {"mm.2.bias", "mm.b.bias", "multi_modal_projector.linear_2.bias"})) {
            enc->mm2_b_ = decode_tensor_f32(*b2);
        }
    }

    SI_LOG_INFO("Loaded VisionEncoder on %s: img=%ux%u patch=%u layers=%u dim=%u -> proj=%u",
                dev.info().id.c_str(), enc->cfg_.image_size, enc->cfg_.image_size, enc->cfg_.patch_size,
                enc->cfg_.num_layers, enc->cfg_.hidden_size, enc->cfg_.projection_dim);
    return enc;
}

StatusOr<std::vector<float>> VisionEncoder::encode(const RgbImage& image, uint32_t* out_num_tokens) {
    const uint32_t S = cfg_.image_size;
    const uint32_t P = cfg_.patch_size;
    const uint32_t G = cfg_.grid_size();
    const uint32_t n_patches = cfg_.num_patches();
    const uint32_t seq = cfg_.num_tokens();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t FF = cfg_.intermediate_size;
    const uint32_t n_heads = cfg_.num_heads;
    const uint32_t hd = H / n_heads;

    RgbImage resized = image.resize_bilinear(S, S);

    // 1. Patchify + normalize + 2D patch projection -> hidden[seq, H]
    std::vector<float> h(static_cast<std::size_t>(seq) * H, 0.0f);
    uint32_t tok_off = 0;
    if (cfg_.has_class_embedding && class_embd_.size() == H) {
        std::memcpy(h.data(), class_embd_.data(), H * sizeof(float));
        tok_off = 1;
    }

    const uint32_t patch_in_dim = cfg_.num_channels * P * P;
    std::vector<float> patch_vec(patch_in_dim);
    for (uint32_t py = 0; py < G; ++py) {
        for (uint32_t px = 0; px < G; ++px) {
            uint32_t idx = 0;
            for (uint32_t c = 0; c < cfg_.num_channels; ++c) {
                const float mean = cfg_.image_mean[c];
                const float inv_std = 1.0f / cfg_.image_std[c];
                for (uint32_t dy = 0; dy < P; ++dy) {
                    const uint32_t iy = py * P + dy;
                    for (uint32_t dx = 0; dx < P; ++dx) {
                        const uint32_t ix = px * P + dx;
                        const float pix = resized.rgb[(static_cast<std::size_t>(iy) * S + ix) * 3u + c];
                        patch_vec[idx++] = (pix - mean) * inv_std;
                    }
                }
            }
            const uint32_t t = tok_off + py * G + px;
            float* dst = h.data() + static_cast<std::size_t>(t) * H;
            for (uint32_t d = 0; d < H; ++d) {
                const float* wr = patch_w_.data() + static_cast<std::size_t>(d) * patch_in_dim;
                float acc = patch_b_.empty() ? 0.0f : patch_b_[d];
                for (uint32_t k = 0; k < patch_in_dim; ++k) acc += wr[k] * patch_vec[k];
                dst[d] = acc;
            }
        }
    }

    // 2. Add positional embeddings + optional pre-LN
    if (pos_embd_.size() >= static_cast<std::size_t>(seq) * H) {
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += pos_embd_[i];
    }
    if (!pre_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), pre_ln_w_, pre_ln_b_, tmp.data(), seq, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // 3. ViT transformer encoder blocks (bidirectional multi-head self-attention + MLP)
    std::vector<float> norm(h.size()), q, k, v, attn_out(h.size()), proj, ffn_h, ffn_o;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& vl = layers_[l];
        layer_norm_f32(h.data(), vl.ln1_w, vl.ln1_b, norm.data(), seq, H, cfg_.layer_norm_eps);

        Status st;
        if (!(st = run_f32_linear(*dev_, norm, *vl.wq, vl.bq, q, seq, H, H))) return st;
        if (!(st = run_f32_linear(*dev_, norm, *vl.wk, vl.bk, k, seq, H, H))) return st;
        if (!(st = run_f32_linear(*dev_, norm, *vl.wv, vl.bv, v, seq, H, H))) return st;

        // Bidirectional self-attention on Device (causal = false)
        auto qb = dev_->allocate(q.size() * sizeof(float));
        auto kb = dev_->allocate(k.size() * sizeof(float));
        auto vb = dev_->allocate(v.size() * sizeof(float));
        auto ob = dev_->allocate(attn_out.size() * sizeof(float));
        if (!qb || !kb || !vb || !ob) return Status::out_of_memory("VisionEncoder attention alloc failed");
        if (!(st = dev_->copy_to_device(**qb, 0, q.data(), (*qb)->size_bytes()))) return st;
        if (!(st = dev_->copy_to_device(**kb, 0, k.data(), (*kb)->size_bytes()))) return st;
        if (!(st = dev_->copy_to_device(**vb, 0, v.data(), (*vb)->size_bytes()))) return st;
        st = dev_->op_attention(dev_->default_stream(), **qb, **kb, **vb, **ob,
                                AttentionParams{
                                    .seq_q = seq, .seq_kv = seq,
                                    .n_heads = n_heads, .n_kv_heads = n_heads,
                                    .head_dim = hd, .pos_offset = 0,
                                    .scale = 0.0f, .causal = false,
                                    .kv_dtype = KVDType::F32,
                                });
        if (!st) return st;
        if (!(st = dev_->synchronize())) return st;
        if (!(st = dev_->copy_from_device(attn_out.data(), **ob, 0, (*ob)->size_bytes()))) return st;

        if (!(st = run_f32_linear(*dev_, attn_out, *vl.wo, vl.bo, proj, seq, H, H))) return st;
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += proj[i];

        layer_norm_f32(h.data(), vl.ln2_w, vl.ln2_b, norm.data(), seq, H, cfg_.layer_norm_eps);
        if (!(st = run_f32_linear(*dev_, norm, *vl.ffn_up, vl.ffn_up_b, ffn_h, seq, FF, H))) return st;
        for (float& x : ffn_h) x = cfg_.use_gelu ? gelu_f32(x) : silu_f32(x);
        if (!(st = run_f32_linear(*dev_, ffn_h, *vl.ffn_down, vl.ffn_down_b, ffn_o, seq, H, FF))) return st;
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += ffn_o[i];
    }

    // 4. Post-LN
    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_f32(h.data(), post_ln_w_, post_ln_b_, tmp.data(), seq, H, cfg_.layer_norm_eps);
        h.swap(tmp);
    }

    // Drop CLS token before projection if present (standard LLaVA / CLIP convention).
    const uint32_t out_toks = n_patches;
    std::vector<float> patch_feats(static_cast<std::size_t>(out_toks) * H);
    std::memcpy(patch_feats.data(),
                h.data() + static_cast<std::size_t>(tok_off) * H,
                patch_feats.size() * sizeof(float));

    // 5. Multimodal projector (mm.0 -> optional GELU -> mm.2)
    std::vector<float> projected = std::move(patch_feats);
    if (mm0_w_) {
        std::vector<float> p0;
        Status st = run_f32_linear(*dev_, projected, *mm0_w_, mm0_b_, p0, out_toks, mm0_out_dim_, H);
        if (!st) return st;
        if (mm2_w_) {
            for (float& x : p0) x = gelu_f32(x);
            std::vector<float> p2;
            st = run_f32_linear(*dev_, p0, *mm2_w_, mm2_b_, p2, out_toks, mm2_out_dim_, mm0_out_dim_);
            if (!st) return st;
            projected = std::move(p2);
        } else {
            projected = std::move(p0);
        }
    }

    if (out_num_tokens) *out_num_tokens = out_toks;
    return projected;
}

} // namespace si
