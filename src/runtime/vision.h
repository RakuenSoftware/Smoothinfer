#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/model_config.h"
#include "runtime/mm_ops.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

// Minimal dependency-free RGB image container (HWC float32 normalized to [0, 1]).
// Supports PNG (via zlib), baseline JPEG, uncompressed/BITFIELDS BMP, PPM (P3/P6), and base64 data URLs.
struct RgbImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> rgb;  // [height * width * 3]

    static StatusOr<RgbImage> load_ppm(const std::string& path);
    static StatusOr<RgbImage> load_bmp(const std::string& path);
    static StatusOr<RgbImage> load_file(const std::string& path);
    static StatusOr<RgbImage> load_memory(std::span<const uint8_t> bytes);
    static StatusOr<RgbImage> load_data_url(std::string_view url);
    static RgbImage from_rgb_u8(uint32_t w, uint32_t h, const uint8_t* data);
    RgbImage resize_bilinear(uint32_t dst_w, uint32_t dst_h) const;
};

struct VisionConfig {
    ModelConfig::VisionFamily family = ModelConfig::VisionFamily::Clip;
    uint32_t image_size = 224;
    uint32_t max_image_size = 1540;
    uint32_t patch_size = 14;
    uint32_t temporal_patch_size = 1;
    uint32_t spatial_merge_size = 1;
    uint32_t num_channels = 3;
    uint32_t hidden_size = 768;
    uint32_t intermediate_size = 3072;
    uint32_t num_layers = 12;
    uint32_t num_heads = 12;
    uint32_t projection_dim = 2048;  // Output LLM hidden_size
    uint32_t num_position_embeddings = 0;
    uint32_t max_soft_tokens = 280;
    uint32_t sparse_factor = 4;      // MuseGlimmer global attention stride
    uint32_t window_size = 8;        // MuseGlimmer local window size (patches)
    bool use_gelu = true;
    bool gelu_tanh = true;
    bool use_rmsnorm = false;
    bool has_class_embedding = false;
    bool pixtral_rope_neox = false;
    float layer_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    float image_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float image_std[3]  = {0.26862954f, 0.26130258f, 0.27577711f};
    int32_t image_token_id = -1;
    int32_t image_break_token_id = -1;
    int32_t image_end_token_id = -1;
    int32_t vision_start_token_id = -1;
    int32_t vision_end_token_id = -1;

    uint32_t grid_size() const noexcept { return patch_size > 0 ? (image_size / patch_size) : 0u; }
    uint32_t num_patches() const noexcept { const uint32_t g = grid_size(); return g * g; }
    uint32_t num_tokens() const noexcept { return num_patches() + (has_class_embedding ? 1u : 0u); }

    static VisionConfig from_model_config(const ModelConfig::VisionTowerConfig& vc, uint32_t llm_hidden);
};

// Output of VisionEncoder::encode_image() / encode_video() carrying post-merge grid dimensions.
struct EncodedImage {
    std::vector<float> embeddings;  // [num_tokens * projection_dim] F32
    uint32_t num_tokens = 0;        // Total visual tokens emitted
    uint32_t grid_h = 0;            // Post-merge spatial grid height (rows)
    uint32_t grid_w = 0;            // Post-merge spatial grid width (cols)
};

// Unified Multimodal Vision Encoder supporting:
//   - CLIP / SigLIP / LLaVA / Gemma 3-4 mmproj ViT + MLP projector
//   - Gemma 4 Unified encoder-free patch embedder
//   - Pixtral / NemoChonk-Nano / Mistral-Large-5 (RMSNorm, 2D Pixtral RoPE, SwiGLU, 2x2 F.unfold patch merger)
//   - Qwen-VL / Qwen3-VL / Qwen3.5 / Qwen4-35B (Conv3D temporal patch, bilinear grid_embed, 2D Axial RoPE, 2x2 merger)
//   - Muse-Glimmer-1.5 (window + global attention ViT, 2D RoPE, 2x2 pixel-shuffle, 3-linear exact-GELU adapter)
//   - Llama-4 Vision (unfold conv, trailing [CLS], 2D RoPE, 2x2 pixel-shuffle, 2-layer MLP + projector)
//   - GLM-4.1V / GLM-4.6V / GLM-5V (Conv3D temporal, RMSNorm, 2D Axial RoPE, SwiGLU ViT, 2x2 Conv2d merger + SwiGLU proj)
//   - DeepSeek-V4-V (native-res RMSNorm/SwiGLU/2D-RoPE ViT, zero-padded 3x3 unfold aligner, sentinel tokens)
//   - MiniMax-M3-VL (Conv3D temporal, 3-axis NeoX RoPE, LN+GELU ViT, pre-merge MLP, 2x2 merge, post-merge MLP)
//   - InternVL 2.5/3/3.5 (leading [CLS], LN/RMSNorm ViT, 2x2 pixel-shuffle, 2-layer MLP projector)
class VisionEncoder {
public:
    // Loads a standalone mmproj / vision archive (GGUF, Safetensors, or vision-only .rad container).
    static StatusOr<std::unique_ptr<VisionEncoder>> load(const std::string& path, Device& dev);

    // Auto-detects and loads an embedded vision tower from an already-loaded ModelArchive (returns nullptr if absent).
    static bool archive_has_vision_tower(const ModelArchive& ar) noexcept;
    static StatusOr<std::unique_ptr<VisionEncoder>> load_embedded(const ModelArchive& ar, Device& dev);

    // Loads from an archive with an explicit VisionConfig (backwards compatible with CLIP/SigLIP callers).
    static StatusOr<std::unique_ptr<VisionEncoder>> load_from_archive(
        const ModelArchive& ar, const VisionConfig& cfg, Device& dev);

    const VisionConfig& config() const noexcept { return cfg_; }
    Device& device() const noexcept { return *dev_; }

    // Encodes an RGB image into [num_tokens, projection_dim] F32 embeddings + post-merge (grid_h, grid_w).
    StatusOr<EncodedImage> encode_image(const RgbImage& image);

    // Encodes a sequence of RGB video frames. Uses true T=2 temporal Conv3D pairing for
    // QwenVL / Glm4V / MiniMaxM3V when temporal_patch_size >= 2, and frame-wise concat for other families.
    StatusOr<EncodedImage> encode_video(const std::vector<RgbImage>& frames);

    // Convenience wrapper returning flat embeddings + optional token count.
    StatusOr<std::vector<float>> encode(const RgbImage& image, uint32_t* out_num_tokens = nullptr);

private:
    struct ViTLayer {
        std::vector<float> ln1_w, ln1_b;
        MmDevMat wq, wk, wv, wqkv, wo;
        std::vector<float> bq, bk, bv, bqkv, bo;
        std::vector<float> ln2_w, ln2_b;
        MmDevMat ffn_up, ffn_gate, ffn_down;  // SwiGLU uses ffn_gate (w1), ffn_up (w3), ffn_down (w2)
        std::vector<float> ffn_up_b, ffn_gate_b, ffn_down_b;
    };

    Status run_linear(const std::vector<float>& a_host, const MmDevMat& w,
                      const std::vector<float>& bias, std::vector<float>& c_host,
                      uint32_t M, uint32_t N, uint32_t K) {
        return mm_run_linear(*dev_, sc_, a_host, w, bias, c_host, M, N, K);
    }
    Status run_bidirectional_attn(const std::vector<float>& q, const std::vector<float>& k,
                                  const std::vector<float>& v, std::vector<float>& out,
                                  uint32_t seq, uint32_t n_heads, uint32_t head_dim) {
        return mm_run_bidirectional_attn(*dev_, sc_, q, k, v, out, seq, n_heads, head_dim);
    }
    Status run_mlp_projector(std::vector<float>& cur, uint32_t R, uint32_t in_dim,
                             bool gelu_tanh, bool use_mm1 = false);
    Status run_vit_block(uint32_t layer_idx, std::vector<float>& h, uint32_t seq,
                         bool use_rmsnorm, bool gelu_tanh,
                         const std::function<void(std::vector<float>&)>& apply_rope,
                         const std::vector<std::vector<uint32_t>>* windows = nullptr);

    StatusOr<EncodedImage> encode_clip_siglip(const RgbImage& image);
    StatusOr<EncodedImage> encode_pixtral(const RgbImage& image);
    StatusOr<EncodedImage> encode_qwen_vl_frames(const std::vector<RgbImage>& frames);
    StatusOr<EncodedImage> encode_gemma4_unified(const RgbImage& image);
    StatusOr<EncodedImage> encode_muse_glimmer(const RgbImage& image);
    StatusOr<EncodedImage> encode_llama4(const RgbImage& image);
    StatusOr<EncodedImage> encode_glm4v_frames(const std::vector<RgbImage>& frames);
    StatusOr<EncodedImage> encode_deepseek4v(const RgbImage& image);
    StatusOr<EncodedImage> encode_minimax_m3v_frames(const std::vector<RgbImage>& frames);
    StatusOr<EncodedImage> encode_internvl(const RgbImage& image);

    VisionConfig cfg_{};
    Device* dev_ = nullptr;

    // Patch embedding [hidden_size, patch_in_dim] (kept on device for fast GEMM)
    MmDevMat patch_w_dev_;
    std::vector<float> patch_b_;
    uint32_t patch_in_dim_ = 0;

    std::vector<float> class_embd_;
    std::vector<float> pos_embd_;
    std::vector<float> pre_ln_w_, pre_ln_b_;
    std::vector<float> patch_ln1_w_, patch_ln1_b_;
    std::vector<float> patch_ln2_w_, patch_ln2_b_;
    std::vector<float> pos_norm_w_, pos_norm_b_;
    uint32_t pos_embd_size_ = 0;
    std::vector<float> post_ln_w_, post_ln_b_;  // post_ln / pre_mm_projector_norm / merger.norm

    std::vector<ViTLayer> layers_;

    // Optional spatial patch merger [out, in] (Pixtral patch_merger / Glm4V Conv2d downsample)
    MmDevMat patch_merger_w_;
    std::vector<float> patch_merger_b_;
    uint32_t patch_merger_in_dim_ = 0;
    uint32_t patch_merger_out_dim_ = 0;

    // Multimodal projector weights (1-layer, 2-layer, 3-layer MuseGlimmer/Llama4, 4-layer MiniMaxM3V, or Glm4V SwiGLU)
    MmDevMat mm0_w_;
    std::vector<float> mm0_b_;
    uint32_t mm0_in_dim_ = 0;
    uint32_t mm0_out_dim_ = 0;
    MmDevMat mm1_w_;
    std::vector<float> mm1_b_;
    uint32_t mm1_out_dim_ = 0;
    MmDevMat mm2_w_;
    std::vector<float> mm2_b_;
    uint32_t mm2_in_dim_ = 0;
    uint32_t mm2_out_dim_ = 0;
    MmDevMat mm3_w_;
    std::vector<float> mm3_b_;
    uint32_t mm3_out_dim_ = 0;

    // Glm4V / InternVL projector LayerNorm + Glm4V SwiGLU projector
    std::vector<float> mm_norm_w_, mm_norm_b_;
    MmDevMat mm_gate_w_, mm_up_w_, mm_down_w_;
    std::vector<float> mm_gate_b_, mm_up_b_, mm_down_b_;
    uint32_t mm_ffn_dim_ = 0;
    uint32_t mm_down_out_dim_ = 0;

    // DeepSeek4V sentinel token embeddings ([START], [NEWLINE], [END])
    std::vector<float> img_start_emb_, img_newline_emb_, img_end_emb_;

    // Persistent device scratch buffers (reused across layers and calls)
    MmScratch sc_;
};

} // namespace si
