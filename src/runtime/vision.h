#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model/model_config.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

// Minimal dependency-free RGB image container (HWC float32 normalized to [0, 1]).
struct RgbImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> rgb;  // [height * width * 3]

    static StatusOr<RgbImage> load_ppm(const std::string& path);
    static StatusOr<RgbImage> load_bmp(const std::string& path);
    static StatusOr<RgbImage> load_file(const std::string& path);
    static RgbImage from_rgb_u8(uint32_t w, uint32_t h, const uint8_t* data);
    RgbImage resize_bilinear(uint32_t dst_w, uint32_t dst_h) const;
};

struct VisionConfig {
    uint32_t image_size = 224;
    uint32_t patch_size = 14;
    uint32_t num_channels = 3;
    uint32_t hidden_size = 768;
    uint32_t intermediate_size = 3072;
    uint32_t num_layers = 12;
    uint32_t num_heads = 12;
    uint32_t projection_dim = 2048;  // Output LLM hidden_size
    bool use_gelu = true;
    bool has_class_embedding = false;
    float layer_norm_eps = 1e-6f;
    float image_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float image_std[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

    uint32_t grid_size() const noexcept { return patch_size > 0 ? (image_size / patch_size) : 0u; }
    uint32_t num_patches() const noexcept { const uint32_t g = grid_size(); return g * g; }
    uint32_t num_tokens() const noexcept { return num_patches() + (has_class_embedding ? 1u : 0u); }
};

// Multimodal Vision Encoder (CLIP / SigLIP / LLaVA / Qwen-VL mmproj ViT + MLP projector).
// Produces [num_vision_tokens, projection_dim] F32 visual embeddings ready to splice into
// TransformerModel::forward_embeddings() on any heterogeneous Device!
class VisionEncoder {
public:
    static StatusOr<std::unique_ptr<VisionEncoder>> load(const std::string& path, Device& dev);
    static StatusOr<std::unique_ptr<VisionEncoder>> load_from_archive(
        const ModelArchive& ar, const VisionConfig& cfg, Device& dev);

    const VisionConfig& config() const noexcept { return cfg_; }
    Device& device() const noexcept { return *dev_; }

    // Encodes an RGB image into [num_tokens, projection_dim] F32 embeddings aligned to the LLM trunk.
    StatusOr<std::vector<float>> encode(const RgbImage& image, uint32_t* out_num_tokens = nullptr);

private:
    struct ViTLayer {
        std::vector<float> ln1_w, ln1_b;
        BufferPtr wq, wk, wv, wo;
        std::vector<float> bq, bk, bv, bo;
        std::vector<float> ln2_w, ln2_b;
        BufferPtr ffn_up, ffn_down;
        std::vector<float> ffn_up_b, ffn_down_b;
    };

    VisionConfig cfg_{};
    Device* dev_ = nullptr;

    // Patch embedding [hidden_size, num_channels * patch_size * patch_size]
    std::vector<float> patch_w_;
    std::vector<float> patch_b_;
    std::vector<float> class_embd_;
    std::vector<float> pos_embd_;
    std::vector<float> pre_ln_w_, pre_ln_b_;
    std::vector<float> post_ln_w_, post_ln_b_;

    std::vector<ViTLayer> layers_;

    // Multimodal projector: 1-layer (mm0) or 2-layer MLP (mm0 -> GELU -> mm2)
    BufferPtr mm0_w_;
    std::vector<float> mm0_b_;
    uint32_t mm0_out_dim_ = 0;
    BufferPtr mm2_w_;
    std::vector<float> mm2_b_;
    uint32_t mm2_out_dim_ = 0;
};

} // namespace si
