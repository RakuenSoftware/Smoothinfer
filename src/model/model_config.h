#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <cmath>
#include <vector>

#include "model/mmap_file.h"
#include "smoothinfer/tensor.h"

namespace si {

enum class ModelFormat : uint32_t {
    Unknown = 0,
    Gguf,
    Safetensors,
    Rad,
    Strata,
    Basalt,
    Onnx,
    PyTorch,
};

inline bool is_vision_tensor_name(std::string_view name) noexcept {
    return name.rfind("v.", 0) == 0 ||
           name.rfind("mm.", 0) == 0 ||
           name.rfind("vision_encoder.", 0) == 0 ||
           name.rfind("patch_merger.", 0) == 0 ||
           name.rfind("pre_mm_projector_norm.", 0) == 0 ||
           name.rfind("vision_language_adapter.", 0) == 0 ||
           name.rfind("model.visual.", 0) == 0 ||
           name.rfind("visual.", 0) == 0 ||
           name.rfind("vision_tower.", 0) == 0 ||
           name.rfind("model.vision_tower.", 0) == 0 ||
           name.rfind("vision_model.", 0) == 0 ||
           name.rfind("multi_modal_projector.", 0) == 0 ||
           name.rfind("model.multi_modal_projector.", 0) == 0 ||
           name.rfind("model.embed_vision.", 0) == 0 ||
           name.rfind("model.vision_embedder.", 0) == 0 ||
           name.rfind("model.vision_adapter.", 0) == 0 ||
           name.rfind("model.vision_projection.", 0) == 0;
}

inline bool is_audio_tensor_name(std::string_view name) noexcept {
    return name.rfind("a.", 0) == 0 ||
           name.rfind("model.embed_audio.", 0) == 0 ||
           name.rfind("model.audio_", 0) == 0 ||
           name.rfind("audio_tower.", 0) == 0 ||
           name.rfind("audio_projector.", 0) == 0;
}

inline const char* model_format_name(ModelFormat fmt) noexcept {
    switch (fmt) {
        case ModelFormat::Gguf:        return "GGUF";
        case ModelFormat::Safetensors: return "Safetensors";
        case ModelFormat::Rad:         return "RAD";
        case ModelFormat::Strata:      return "Strata";
        case ModelFormat::Basalt:      return "Basalt";
        case ModelFormat::Onnx:        return "ONNX";
        case ModelFormat::PyTorch:     return "PyTorch";
        default:                       return "Unknown";
    }
}

struct ModelConfig {
    std::string arch = "llama";  // llama, qwen2, qwen3, qwen3moe, gemma, gemma2, gemma3, mistral, deepseek2
    std::string name;

    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t max_seq_len = 4096;

    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool rope_neox = true;
    bool tie_word_embeddings = false;
    bool has_qk_norm = false;
    bool has_qkv_bias = false;

    enum class FfnActKind : uint8_t { SwiGLU = 0, GeGLU = 1, SiTU = 2, SwiGLUOAI = 3 };
    enum class MoEGatingFunc : uint8_t { Softmax = 0, Sigmoid = 1, SqrtSoftplus = 2 };
    enum class PoolingType : uint8_t { Auto = 0, None = 1, Mean = 2, Cls = 3, Last = 4, Rank = 5 };
    enum class RerankMode : uint8_t { Auto = 0, CrossEncoder = 1, QwenYesNo = 2, JinaLbnl = 3, BiEncoder = 4 };

    // Gemma / Mistral / Muse Glimmer architecture extensions
    bool use_gelu = false;                 // GeGLU activation (Gemma 2/3/4)
    FfnActKind ffn_act = FfnActKind::SwiGLU;
    float situ_beta1 = 4.0f;               // Kimi-K3 SiTU-GLU gate softcap (beta_1=4)
    float situ_beta2 = 25.0f;              // Kimi-K3 SiTU-GLU up softcap (beta_2=25)
    float swiglu_alpha = 1.702f;           // MiniMax-M3/M4 SwiGLU-OAI alpha
    float swiglu_oai_limit = 7.0f;         // MiniMax-M3/M4 SwiGLU-OAI clamp limit
    bool rms_norm_add_one = false;         // (1 + w) RMSNorm scaling (HF Gemma / Muse Glimmer layer norms)
    bool final_norm_add_one = false;       // (1 + w) on final output norm (Gemma=true, Muse Glimmer=false)
    bool qk_norm_add_one = false;          // (1 + w) on Q/K norms (Gemma=true, Muse Glimmer=false)
    bool embed_norm = false;               // Weightless RMSNorm on token embeddings (Muse Glimmer)
    bool weightless_qk_norm = false;       // Weightless per-head Q/K RMSNorm (Muse Glimmer)
    bool separate_attn_gate = false;       // Separate self_attn.gate_proj output gate (Muse Glimmer)
    float qk_scale_factor = 1.0f;          // Query scale multiplier after Q RMSNorm (Muse Glimmer=3.87)
    float post_norm_eps = 0.0f;            // Optional distinct eps for post-attn/post-FFN norms (Muse Glimmer=1e-8)
    float output_multiplier = 1.0f;        // Pre-softcap logits scale multiplier (Muse Glimmer=0.196116)
    float residual_multiplier = 1.0f;      // Residual branch multiplier (IBM Granite 3/4)
    float embedding_scale = 1.0f;          // sqrt(hidden_size) for Gemma
    uint32_t sliding_window = 0;           // 0 = full causal; >0 = sliding window size
    uint32_t sliding_window_pattern = 0;   // 0 = all layers use sliding_window; N>0 = every Nth layer is global
    float attn_logit_softcapping = 0.0f;   // Gemma attention logit softcap
    float final_logit_softcapping = 0.0f;  // Gemma / Muse Glimmer final LM head logit softcap
    float weight_bytes_per_param = 0.0f;
    uint64_t total_layer_bytes = 0;   // Exact sum of transformer layer weight bytes (excluding embed/lm_head/PLE)
    uint64_t lm_head_bytes = 0;       // Exact output/lm_head weight bytes (or tied token_embd bytes)   // Optional exact compressed B/param hint for VRAM planner (NVFP4=0.5625)
    std::vector<float> layer_rope_theta;   // Optional per-layer RoPE theta (0 = NoPE full-attn in Muse Glimmer)
    std::vector<uint8_t> layer_is_full_attn; // Optional per-layer full-attention mask from layer_types
    std::vector<uint32_t> layer_head_dim;  // Optional per-layer head_dim (Gemma 4: 256 sliding / 512 global)
    std::vector<uint32_t> layer_rope_dim;  // Optional per-layer partial RoPE dim (Gemma 4: 256 sliding / 128 global)
    std::vector<uint8_t> layer_rope_proportional; // Optional per-layer proportional RoPE flag (Gemma 4 global attn)
    uint32_t num_kv_shared_layers = 0;     // Trailing layers sharing KV cache with earlier layers (Gemma 4 E2B/E4B)
    std::vector<uint32_t> layer_kv_source; // Per-layer physical KV cache owner (layer_kv_source[l] == l if own KV)
    uint32_t gemma4_ple_dim = 0;           // Gemma 4 E2B/E4B hidden_size_per_layer_input (0 when absent)
    bool has_v_norm = false;               // Parameter-free per-head RMSNorm on V (Gemma 4)
    bool attn_k_eq_v = false;              // Global full-attention layers tie V = K pre-RoPE (Gemma 4)
    float attn_scale = 0.0f;               // Explicit attention dot-product scale (0 = 1/sqrt(hd); Gemma 4 = 1.0)
    bool parallel_dense_and_moe = false;   // Parallel dense MLP + sparse MoE per layer (Gemma 4 26B-A4B)
    bool gemma4_router = false;            // Gemma 4 router: weightless RMSNorm * router_scale / sqrt(H) + per_expert_scale

    // Inkling 2 / Inkling 2 Mini (inkling2 / inkling2_loop) architecture extensions
    uint32_t inkling_attn_res_block = 0;   // n_layers_per_attn_res_block (e.g. 6)
    uint32_t inkling_sconv_kernel = 4;     // sconv_kernel_size (4)
    uint32_t inkling_rel_extent = 0;       // rel_extent on full layers (1024)
    uint32_t inkling_d_rel = 0;            // d_rel relative bias projection dim (16)
    float    inkling_qk_l2_clip = 0.0f;    // qk_l2_clip_threshold
    float    inkling_rel_l2_clip = 0.0f;   // rel_l2_clip_threshold
    float    inkling_log_n_floor = 0.0f;   // log_scaling_n_floor (0 = disabled)
    float    inkling_log_alpha = 0.0f;     // log_scaling_alpha
    float    inkling_gate_softcap = 0.0f;  // mlp_gate_softcap (SiTU)
    float    inkling_up_softcap = 0.0f;    // mlp_up_softcap (SiTU)
    uint32_t unpadded_vocab_size = 0;      // unpadded_vocab_size (0 = vocab_size)
    uint32_t loop_core_start = 0;          // loop_config.core_start (e.g. 6)
    uint32_t loop_core_end = 0;            // loop_config.core_end (e.g. 18)
    uint32_t loop_num_passes = 1;          // loop_config.num_passes (e.g. 3)

    // DeepSeek Multi-Head Latent Attention (MLA) & YaRN RoPE parameters (0 when standard MHA/GQA)
    uint32_t kv_lora_rank = 0;
    uint32_t q_lora_rank = 0;
    uint32_t qk_nope_head_dim = 0;
    uint32_t qk_rope_head_dim = 0;
    uint32_t v_head_dim = 0;
    float rope_yarn_factor = 1.0f;           // YaRN scaling factor (>1 enables YaRN frequency ramp & mscale)
    float rope_yarn_mscale = 1.0f;           // YaRN mscale parameter
    float rope_yarn_mscale_all_dim = 0.0f;   // DeepSeek-V2/V3/R1/V3.2 mscale_all_dim for softmax_scale
    float rope_yarn_beta_fast = 32.0f;       // YaRN high-frequency boundary
    float rope_yarn_beta_slow = 1.0f;        // YaRN low-frequency boundary
    uint32_t rope_orig_max_seq_len = 0;      // YaRN original_max_position_embeddings (e.g. 4096)

    // Llama 4 (iRoPE, chunked attention, temperature tuning) & OLMo 2/3 (post-norm-only)
    bool post_norm_only = false;             // OLMo 2/3: no pre-attn/pre-FFN norm; post-attn/post-FFN norms before residual add
    bool attn_temperature_tuning = false;    // Llama 4: position-dependent Q scale on NoPE layers
    float attn_temp_floor_scale = 8192.0f;   // Llama 4 floor_scale
    float attn_temp_scale = 0.1f;            // Llama 4 attn_scale (temperature multiplier)
    uint32_t attention_chunk_size = 0;       // Llama 4 chunked local attention size on RoPE layers (e.g. 8192)
    bool use_qk_norm_rope_only = false;      // Llama 4: weightless QK RMSNorm on RoPE layers only

    // MoE parameters (0 when dense)
    uint32_t num_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t moe_intermediate_size = 0;
    uint32_t shared_expert_intermediate_size = 0;
    bool norm_topk_prob = true;
    uint32_t moe_n_group = 0;            // DeepSeek-V2/V3/R1/V3.2/GLM-4.5/5 expert group count (e.g. 8)
    uint32_t moe_topk_group = 0;         // DeepSeek-V2/V3/R1/V3.2/GLM-4.5/5 selected groups per token (e.g. 4)
    uint32_t moe_latent_size = 0;        // NemoChonk latent MoE bottleneck (e.g. 768)
    float expert_weights_scale = 1.0f;   // NemoChonk routed weight multiplier (e.g. 3.16)
    bool expert_gating_sigmoid = false;  // true when expert_gating_func == 2 (sigmoid)
    MoEGatingFunc expert_gating_func = MoEGatingFunc::Softmax; // Softmax / Sigmoid / SqrtSoftplus (DeepSeek-V4.1)
    bool router_bias_on_logits = false;  // true -> bias on logits; false -> bias on sigmoid score
    float relu_clamp = 0.0f;             // >0 -> soft-tanh clamped ReLU^2: relu(cap*tanh(x/cap))^2
    float layer_norm_eps = 1e-6f;        // Standard LayerNorm eps (indexer norms)

    // Per-layer heterogeneous schedules (optional; empty -> uniform global value)
    std::vector<uint32_t> layer_kv_heads;
    std::vector<uint32_t> layer_ffn_len;
    std::vector<uint32_t> layer_moe_ffn_len;

    // Partial RoPE & Gated Attention (Qwen3.5 / Qwen4-Exp / NemoChonk)
    uint32_t rope_dim = 0;               // 0 = full head_dim; >0 = rotate only first rope_dim dims
    bool no_rope = false;                // NemoChonk MQA full attention omits RoPE
    bool has_attn_output_gate = false;   // Q projection emits interleaved [Q, gate] per head

    // Hybrid Linear-Attention / SSM (Gated DeltaNet / Gated DeltaProduct / Qwen3.5 / Qwen4 / NemoChonk)
    std::vector<uint8_t> layer_is_gdn;   // Empty or size == num_layers (1 = GDN/GDP linear-attn layer)
    uint32_t gdn_conv_kernel = 4;
    uint32_t gdn_num_k_heads = 0;
    uint32_t gdn_num_v_heads = 0;
    uint32_t gdn_head_k_dim = 0;
    uint32_t gdn_head_v_dim = 0;
    uint32_t gdn_householder_count = 1;  // 1 = standard GDN; 3 = NemoChonk Gated DeltaProduct
    float gdn_decay_min = 0.0f;          // < 0 clamps log-decay g to [gdn_decay_min, 0]
    bool gdn_gate_before_norm = false;   // NemoChonk GDP: silu(z) -> RMSNorm -> * ssm_norm[v*h]
    bool gdn_sigmoid_gate = false;       // Qwen4-Exp uses sigmoid(z); Qwen3.5/NemoChonk use silu(z)
    bool gdn_tiled_v_heads = false;      // GGUF _LinearAttentionVReorderBase stores V heads tiled: kh = vh % nk
    bool gdn_channel_wise_decay = false; // Kimi Delta Attention (KDA: Kimi-K3, GLM-5.3-Flash) channel-wise decay gate
    bool mla_use_output_gate = false;    // Kimi-K3 Gated MLA (sigmoid o_gate on MLA output before wo)
    uint32_t attn_res_block_size = 0;    // Kimi-K3 Block Attention Residuals block size (e.g. 12)

    // Hyper-Connections (HC) — wide multi-stream residual (hc_count * hidden_size)
    uint32_t hc_count = 0;               // 0 or 1 = standard residual; >1 (e.g. 3 or 4) = HC streams
    uint32_t hc_low_rank = 0;            // Qwen4 dynamic low-rank gate waist (e.g. 256)
    bool hc_static = false;              // NemoChonk static stream read/write/mix matrices
    bool hc_mhc = false;                 // DeepSeek-V4.1 / GLM-5.3 Single-Pass Sinkhorn-Knopp mHC
    float hc_eps = 1e-6f;                // Hy4.1-flash iHC epsilon added to sigmoid pre/post weights
    float hc_magnitude = 2.0f;           // Hy4.1-flash iHC post-branch sigmoid scale
    float swiglu_limit = 0.0f;           // Hy4.1-flash routed-expert SwiGLU clamp (>0 enables)
    uint32_t nextn_predict_layers = 0;   // Trailing MTP draft blocks excluded from trunk

    // Per-layer query head counts (Hy4.1-flash: 32 sparse / 64 SWA)
    std::vector<uint32_t> layer_num_heads;

    // Qwen4-Exp / Hy4.1-flash / DeepSeek-V3.2/V4.1 / GLM-5.3/5.4 Sparse Attention Indexer & CSA2/IndexShare metadata
    uint32_t indexer_head_count = 0;
    uint32_t indexer_head_dim = 0;
    uint32_t indexer_top_k = 0;
    uint32_t indexer_compress_ratio = 0;
    bool indexer_kpool_select_tail = true;
    std::vector<uint8_t> layer_is_indexer_full;
    std::vector<uint32_t> layer_index_source;     // Cross-layer IndexShare (DeepSeek-V4.1 / GLM-5.3/5.4)
    uint32_t indexer_local_window = 0;            // DeepSeek-V4.1 CSA2 local sliding window unioned with top-K (e.g. 128)
    uint32_t indexer_candidate_block_size = 0;    // DeepSeek-V4.1 hierarchical sparse indexer block size (e.g. 8)
    uint32_t indexer_candidate_topk_blocks = 0;   // DeepSeek-V4.1 hierarchical candidate block pre-filter (e.g. 2048)
    bool index_share_across_loops = false;        // GLM-5.4 Loop Transformer: reuse pass-0 sparse indices across loop passes

    // MiniMax-M3 / M3-VL / M4 Block-Sparse Attention (MSA / MSA2) metadata
    uint32_t msa_block_size = 0;                  // 128 for M3, 16 for M4 MSA2
    uint32_t msa_topk_blocks = 0;                 // 16 for M3, 128 for M4 MSA2
    uint32_t msa_local_blocks = 1;                // Always-included trailing local blocks
    uint32_t msa_init_blocks = 1;                 // Always-included initial sink blocks
    uint32_t msa_lookahead = 0;                   // 2 for M4 MSA2 lookahead
    std::vector<uint8_t> layer_is_msa;            // Per-layer MSA/MSA2 mask (empty -> all layers if msa_block_size > 0)

    // Qwen4-Exp PLE / Hy4.1-flash Engram n-gram hash table metadata
    std::vector<uint32_t> ple_layers;
    uint32_t ple_ngram_size = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_conv_kernel = 0;
    uint32_t ple_embed_dim = 0;
    int32_t ple_eos_token_id = -1;
    int32_t engram_pad_id = -1;
    uint32_t engram_seed = 0;
    bool engram_fp8_round_trip = false;
    std::vector<int32_t> engram_token_map;
    std::vector<int64_t> ple_layer_multipliers;
    std::vector<int64_t> ple_head_offsets;
    std::vector<int64_t> ple_head_vocab_sizes;

    // Safetensors / vLLM quantization metadata (awq / gptq / fp8 / compressed-tensors / modelopt / mxfp4 / quark / mlx / exl3 / bnb)
    std::string quant_method;
    std::string quant_format;
    std::string smoothing_mode;  // "" / "none" / "folded" (blocks double-smoothing)            // compressed-tensors format (e.g. mxfp4-pack-quantized, nvfp4-pack-quantized, pack-quantized)
    uint32_t quant_bits = 4;
    uint32_t quant_group_size = 128;
    bool quant_sym = false;
    bool quant_gptq_v2 = false;          // GPTQ v2 / GPTQModel exact qzeros (no +1 offset)
    bool quant_config_explicit = false;  // True when config.json supplied quantization_config/quantization
    std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> quant_layer_overrides; // prefix -> (bits, group_size)
    uint32_t fp8_block_r = 128;
    uint32_t fp8_block_c = 128;

    // Encoder / Embedder / Reranker metadata (Jina-v3/v3.5/v5, Qwen3-Embedding/Reranker, BERT/RoBERTa/XLM-R/BGE/E5/Nomic/ModernBERT)
    PoolingType pooling_type = PoolingType::Auto;
    RerankMode rerank_mode = RerankMode::Auto;
    bool is_encoder_only = false;          // Encoder/embedder/reranker: lm_head optional
    bool use_bidirectional_attn = false;   // Non-causal bidirectional self-attention (causal = false)
    bool use_layernorm = false;            // Standard LayerNorm (mean-centered + bias) instead of RMSNorm
    bool post_layernorm = false;           // Post-LN residual: x = LN(x + sublayer(x)) (BERT/RoBERTa/XLM-R/Jina-v3)
    bool has_abs_pos_emb = false;          // Learned absolute position embeddings (position_embd.weight)
    uint32_t pos_emb_offset = 0;           // RoBERTa/XLM-R pad_token_id + 1 offset into position_embd
    bool has_token_type_emb = false;       // Learned token_type_embd.weight (segment embeddings)
    bool has_embed_layernorm = false;      // Post-embedding LayerNorm (embeddings.LayerNorm / emb_ln)
    bool non_gated_gelu_ffn = false;       // Standard 2-linear GELU FFN: down(gelu(up(x)+b_up))+b_down
    bool ffn_gelu_exact = false;           // Exact erf GELU (BERT/RoBERTa/Jina-v3) vs tanh approx GELU
    bool embed_normalize = true;           // Default L2-normalize pooled embeddings
    bool append_eos_for_embed = false;     // Qwen3-Embedding appends EOS before last-token pooling
    uint32_t default_embed_dim = 0;        // Optional default MRL/dense output dim
    std::vector<std::string> lora_task_names; // Jina-Embeddings-v3 inline task LoRA adapters
    float lora_alpha = 1.0f;               // Jina-v3 inline LoRA alpha (effective scale = alpha / rank)
    uint32_t lora_rank = 0;
    int32_t jina_doc_emb_token_id = -1;    // Jina Reranker v3/v3.5 <|doc_emb|> token ID
    int32_t jina_query_emb_token_id = -1;  // Jina Reranker v3/v3.5 <|query_emb|> token ID
    bool jina_projector_use_gelu = false;  // Jina Reranker v3/v3.5 projector uses ReLU (default) or GELU
    bool dense_head_use_tanh = false;      // Sentence-Transformers 2_Dense optional Tanh activation
    bool has_dense_head = false;           // Post-pooling Dense head (2_Dense/model.safetensors)
    bool has_classifier_head = false;      // Cross-encoder classifier/score/cls.output head
    bool has_jina_projector = false;       // Jina Reranker v3/v3.5 2-layer MLP projector
    std::string default_rerank_instruction; // Optional default rerank instruction (Qwen3-Reranker)

    // Unified multimodal Vision Tower configuration (CLIP, SigLIP/Gemma3-4, Pixtral/NemoChonk, Qwen2.5/3/3.5/4-VL)
    enum class VisionFamily : uint8_t {
        None = 0, Clip = 1, Siglip = 2, Pixtral = 3, QwenVL = 4, Gemma4Unified = 5,
        MuseGlimmer = 6, Llama4 = 7, Glm4V = 8, DeepSeek4V = 9, MiniMaxM3V = 10, InternVL = 11
    };
    enum class AudioFamily : uint8_t { None = 0, Gemma4Unified = 1, WhisperMel = 2 };
    struct VisionTowerConfig {
        VisionFamily family = VisionFamily::None;
        uint32_t depth = 0;
        uint32_t hidden_size = 0;
        uint32_t intermediate_size = 0;
        uint32_t num_heads = 0;
        uint32_t patch_size = 14;
        uint32_t temporal_patch_size = 1;
        uint32_t num_channels = 3;
        uint32_t spatial_merge_size = 1;
        uint32_t image_size = 0;
        uint32_t max_image_size = 1540;
        uint32_t out_hidden_size = 0;
        uint32_t num_position_embeddings = 0;
        uint32_t max_soft_tokens = 280;
        uint32_t sparse_factor = 4;
        uint32_t window_size = 8;
        float eps = 1e-6f;
        float rope_theta = 10000.0f;
        float image_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
        float image_std[3]  = {0.26862954f, 0.26130258f, 0.27577711f};
        bool use_gelu = true;
        bool gelu_tanh = true;
        bool use_rmsnorm = false;
        bool has_class_embedding = false;
        bool pixtral_rope_neox = false;        // false=interleaved (2i,2i+1) HF/Safetensors; true=rotate-half RAD v.blk
        int32_t image_token_id = -1;           // [IMG]=10 (NemoChonk), <|image_pad|>=248056 (Qwen4)
        int32_t image_break_token_id = -1;     // [IMG_BREAK]=12 (NemoChonk/Pixtral)
        int32_t image_end_token_id = -1;       // [IMG_END]=13 (NemoChonk/Pixtral)
        int32_t vision_start_token_id = -1;    // <|vision_start|>=248053 (Qwen4), <start_of_image> (Gemma)
        int32_t vision_end_token_id = -1;      // <|vision_end|>=248054 (Qwen4), <end_of_image> (Gemma)
        std::vector<uint32_t> deepstack_layers;

        bool enabled() const noexcept {
            return family != VisionFamily::None && hidden_size > 0u &&
                   (depth > 0u || family == VisionFamily::Gemma4Unified);
        }
    };
    VisionTowerConfig vision{};

    struct AudioTowerConfig {
        AudioFamily family = AudioFamily::None;
        uint32_t sample_rate = 16000;
        uint32_t samples_per_token = 640;
        uint32_t hidden_size = 0;
        uint32_t intermediate_size = 0;
        uint32_t depth = 0;
        uint32_t num_heads = 0;
        uint32_t n_mels = 128;
        uint32_t max_audio_tokens = 750;
        uint32_t out_hidden_size = 0;
        float eps = 1e-6f;
        int32_t boa_token_id = -1;
        int32_t audio_token_id = -1;
        int32_t eoa_token_id = -1;
        bool enabled() const noexcept {
            return family != AudioFamily::None && (hidden_size > 0u || samples_per_token > 0u);
        }
    };
    AudioTowerConfig audio{};

    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;
    std::vector<int32_t> eos_token_ids;    // Additional stop/EOS token IDs (Llama-3 eot_id, Qwen im_end, Gemma end_of_turn)

    bool is_eos_token(int32_t tok) const noexcept {
        if (tok == eos_token_id) return true;
        for (int32_t id : eos_token_ids) {
            if (tok == id) return true;
        }
        return false;
    }

    bool is_moe() const noexcept { return num_experts > 0 && num_experts_per_tok > 0; }
    bool is_causal_attn() const noexcept { return !use_bidirectional_attn; }
    float effective_layer_norm_eps() const noexcept { return layer_norm_eps > 0.0f ? layer_norm_eps : rms_norm_eps; }
    PoolingType effective_pooling_type() const noexcept {
        if (pooling_type != PoolingType::Auto) return pooling_type;
        if (append_eos_for_embed) return PoolingType::Last;
        if (has_classifier_head && use_bidirectional_attn) return PoolingType::Cls;
        return PoolingType::Mean;
    }
    bool is_mla() const noexcept { return kv_lora_rank > 0; }
    bool is_hc() const noexcept { return hc_count > 1 && !is_hy4_flash() && !hc_mhc; }
    bool is_mhc() const noexcept { return hc_count > 1 && hc_mhc; }
    FfnActKind effective_ffn_act() const noexcept {
        if (ffn_act != FfnActKind::SwiGLU) return ffn_act;
        return use_gelu ? FfnActKind::GeGLU : FfnActKind::SwiGLU;
    }
    MoEGatingFunc effective_moe_gating() const noexcept {
        if (expert_gating_func != MoEGatingFunc::Softmax) return expert_gating_func;
        return expert_gating_sigmoid ? MoEGatingFunc::Sigmoid : MoEGatingFunc::Softmax;
    }
    uint32_t layer_index_src(uint32_t l) const noexcept {
        return (l < layer_index_source.size()) ? layer_index_source[l] : l;
    }
    bool layer_has_msa(uint32_t l) const noexcept {
        if (msa_block_size == 0u || msa_topk_blocks == 0u) return false;
        return layer_is_msa.empty() ? true : (l < layer_is_msa.size() && layer_is_msa[l] != 0u);
    }
    bool is_inkling2() const noexcept { return arch == "inkling2"; }
    bool is_hy4_flash() const noexcept { return arch == "hy_v4_flash"; }
    uint32_t layer_n_heads(uint32_t l) const noexcept {
        return (l < layer_num_heads.size() && layer_num_heads[l] > 0u) ? layer_num_heads[l] : num_heads;
    }
    bool layer_has_indexer(uint32_t l) const noexcept {
        if (indexer_top_k == 0u) return false;
        if (l < layer_is_indexer_full.size()) return layer_is_indexer_full[l] != 0u;
        return is_full_attn_layer(l);
    }
    bool has_loop() const noexcept {
        return loop_num_passes > 1u && loop_core_end > loop_core_start && loop_core_end <= num_layers;
    }
    uint32_t num_layer_apps() const noexcept {
        if (!has_loop()) return num_layers;
        return num_layers + (loop_num_passes - 1u) * (loop_core_end - loop_core_start);
    }
    uint32_t app_to_phys_layer(uint32_t app) const noexcept {
        if (!has_loop()) return app;
        if (app < loop_core_start) return app;
        const uint32_t core_len = loop_core_end - loop_core_start;
        const uint32_t core_total = loop_num_passes * core_len;
        if (app < loop_core_start + core_total) {
            return loop_core_start + ((app - loop_core_start) % core_len);
        }
        return loop_core_end + (app - loop_core_start - core_total);
    }
    bool is_gdn_layer(uint32_t l) const noexcept {
        return l < layer_is_gdn.size() && layer_is_gdn[l] != 0;
    }
    float layer_theta(uint32_t l) const noexcept {
        if (no_rope) return 0.0f;
        if (l < layer_rope_theta.size()) return layer_rope_theta[l];
        return rope_theta;
    }
    uint32_t layer_window(uint32_t l) const noexcept {
        if (sliding_window == 0u) return 0u;
        if (l < layer_is_full_attn.size()) return layer_is_full_attn[l] ? 0u : sliding_window;
        if (sliding_window_pattern == 0u) return sliding_window;
        return ((l + 1u) % sliding_window_pattern == 0u) ? 0u : sliding_window;
    }
    uint32_t layer_num_kv_heads(uint32_t l) const noexcept {
        return (l < layer_kv_heads.size()) ? layer_kv_heads[l] : num_kv_heads;
    }
    uint32_t layer_hd(uint32_t l) const noexcept {
        return (l < layer_head_dim.size() && layer_head_dim[l] > 0u) ? layer_head_dim[l] : head_dim;
    }
    uint32_t layer_rdim(uint32_t l) const noexcept {
        return (l < layer_rope_dim.size()) ? layer_rope_dim[l] : rope_dim;
    }
    bool layer_is_rope_proportional(uint32_t l) const noexcept {
        return l < layer_rope_proportional.size() && layer_rope_proportional[l] != 0u;
    }
    uint32_t layer_kv_src(uint32_t l) const noexcept {
        return (l < layer_kv_source.size()) ? layer_kv_source[l] : l;
    }
    bool layer_has_kv(uint32_t l) const noexcept {
        return layer_kv_source.empty() || l >= layer_kv_source.size() || layer_kv_source[l] == l;
    }
    bool is_full_attn_layer(uint32_t l) const noexcept {
        if (l < layer_is_full_attn.size()) return layer_is_full_attn[l] != 0u;
        if (sliding_window_pattern > 0u) return ((l + 1u) % sliding_window_pattern == 0u);
        return sliding_window == 0u;
    }
    uint32_t layer_dense_ffn(uint32_t l) const noexcept {
        return (l < layer_ffn_len.size()) ? layer_ffn_len[l] : intermediate_size;
    }
    uint32_t layer_moe_ffn(uint32_t l) const noexcept {
        return (l < layer_moe_ffn_len.size()) ? layer_moe_ffn_len[l] : moe_intermediate_size;
    }
    bool layer_is_moe(uint32_t l) const noexcept {
        if (!is_moe()) return false;
        return layer_moe_ffn_len.empty() ? true : (l < layer_moe_ffn_len.size() && layer_moe_ffn_len[l] > 0);
    }
    bool layer_has_ffn(uint32_t l) const noexcept {
        if (layer_ffn_len.empty() && layer_moe_ffn_len.empty()) return true;
        return layer_dense_ffn(l) > 0 || layer_moe_ffn(l) > 0;
    }
    float effective_post_norm_eps() const noexcept {
        return post_norm_eps > 0.0f ? post_norm_eps : rms_norm_eps;
    }
    float effective_attn_scale() const noexcept {
        if (attn_scale > 0.0f) return attn_scale;
        return (qk_scale_factor > 0.0f && head_dim > 0u)
            ? (qk_scale_factor / std::sqrt(static_cast<float>(head_dim)))
            : 0.0f;
    }
    float mla_attn_scale() const noexcept {
        if (attn_scale > 0.0f) return attn_scale;
        const uint32_t qk_d = (qk_nope_head_dim + qk_rope_head_dim > 0u) ? (qk_nope_head_dim + qk_rope_head_dim) : head_dim;
        if (qk_d == 0u) return 0.0f;
        float sc = 1.0f / std::sqrt(static_cast<float>(qk_d));
        if (rope_yarn_factor > 1.0f && rope_yarn_mscale_all_dim > 0.0f) {
            const float ms = 0.1f * rope_yarn_mscale_all_dim * std::log(rope_yarn_factor) + 1.0f;
            sc *= ms * ms;
        }
        return sc;
    }
    float llama4_temp_scale(uint32_t pos) const noexcept {
        if (!attn_temperature_tuning || attn_temp_floor_scale <= 0.0f) return 1.0f;
        const float fl = std::floor(static_cast<float>(pos + 1u) / attn_temp_floor_scale);
        return std::log(fl + 1.0f) * attn_temp_scale + 1.0f;
    }
    bool layer_is_no_rope(uint32_t l) const noexcept {
        return layer_theta(l) <= 0.0f;
    }
    int32_t kv_source_layer(uint32_t l) const noexcept {
        return (l < layer_kv_source.size() && layer_kv_source[l] != l) ? static_cast<int32_t>(layer_kv_source[l]) : -1;
    }
    bool is_ple_layer(uint32_t l) const noexcept {
        for (uint32_t pl : ple_layers) {
            if (pl == l) return true;
        }
        return false;
    }
};

// Stage 1 / Stage 2 fail-closed guardrail: never allow runtime SmoothQuant smoothing
// on a checkpoint already stamped smoothing="folded" in config.json.
inline Status validate_runtime_smoothing(const ModelConfig& cfg, bool runtime_smooth_requested) {
    if (runtime_smooth_requested && cfg.smoothing_mode == "folded") {
        return Status::invalid_argument(
            "Fail-closed double-smoothing guard: checkpoint already declares smoothing=folded");
    }
    return Status::ok();
}

struct WeightTensor {
    std::string name;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;  // Row-major logical shape (e.g. [out_dim, in_dim])
    const void* data = nullptr;  // Zero-copy pointer into mmap region
    std::size_t nbytes = 0;
    float tensor_scale = 1.0f;   // Per-tensor scale (e.g. NVFP4 weight_scale_2)
    // Native W8A8 SmoothQuant metadata (planar I8[N, K] + F32[N] row scales)
    const float* row_scales = nullptr;
    uint64_t row_scale_count = 0;
    float act_scale = 0.0f;
    W8A8ActMode w8a8_act_mode = W8A8ActMode::None;
    uint32_t a_scale_policy_id = 0u;
};

struct TokenizerSpec {
    std::string model_type = "bpe";  // "bpe" or "unigram"
    std::vector<std::string> vocab;
    std::vector<float> scores;
    std::vector<std::string> merges;  // "a b" pairs for BPE
    std::vector<int32_t> special_token_ids;  // Explicit control/special token IDs (GGUF token_type==3, HF added_tokens special, Tekken)
    std::string chat_template;        // Jinja2 chat template from GGUF or tokenizer_config.json
    int32_t bos_id = 1;
    int32_t eos_id = 2;
    bool add_bos = true;
    bool byte_level_bpe = false;
    bool spm_space_bpe = false;
    int8_t add_space_prefix = -1;    // -1=auto (true for unigram, false for BPE), 0=never, 1=prepend '▁'
};

struct ModelArchive {
    ModelFormat format = ModelFormat::Unknown;
    std::string source_path;
    ModelConfig config{};
    TokenizerSpec tokenizer{};
    std::unordered_map<std::string, WeightTensor> tensors;
    std::vector<MmapFile> mapped_files;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> owned_buffers;  // Unpacked / re-packed weights

    const WeightTensor* find_tensor(const std::string& name) const noexcept {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    uint64_t total_weight_bytes() const noexcept {
        uint64_t total = 0;
        for (const auto& [_, t] : tensors) total += t.nbytes;
        return total;
    }
};

// Auto-detects GGUF, Smooth-Radiance (.rad), Strata (.strata / pack dir), Basalt (.basalt),
// ONNX (.onnx), PyTorch ZIP (.pt/.pth/.bin), or HuggingFace/vLLM/MXFP4/EXL3/BnB/MLX Safetensors
// via magic bytes, directory markers, and extension.
StatusOr<std::unique_ptr<ModelArchive>> load_model_archive(const std::string& path);

// Canonicalizes VLM/Mistral/Llama tensor names & splits fused QKV/gate_up/3D-MoE projections.
void normalize_archive_tensors(ModelArchive& archive);

} // namespace si
