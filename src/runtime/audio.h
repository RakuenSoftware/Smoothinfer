#pragma once

#include <cstdint>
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

// Dependency-free mono F32 audio container normalized to [-1.0, 1.0].
// Supports RIFF/WAVE (PCM 8/16/24/32-bit + IEEE float 32-bit, mono/multi-channel downmix, linear resample)
// and base64-encoded payloads (OpenAI input_audio / data:audio/wav;base64,...).
struct AudioClip {
    uint32_t sample_rate = 16000;
    std::vector<float> samples;

    static StatusOr<AudioClip> load_wav_memory(std::span<const uint8_t> bytes);
    static StatusOr<AudioClip> load_file(const std::string& path);
    static StatusOr<AudioClip> load_base64(std::string_view b64_or_data_url);
    static AudioClip from_pcm_f32(uint32_t sample_rate, std::span<const float> pcm);

    AudioClip resample_linear(uint32_t target_sample_rate) const;
};

struct AudioConfig {
    ModelConfig::AudioFamily family = ModelConfig::AudioFamily::Gemma4Unified;
    uint32_t sample_rate = 16000;
    uint32_t samples_per_token = 640;  // 40 ms @ 16 kHz (Gemma 4 Unified Audio)
    uint32_t hidden_size = 640;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_heads = 0;
    uint32_t n_mels = 128;
    uint32_t n_fft = 400;
    uint32_t hop_length = 160;
    uint32_t max_audio_tokens = 750;
    uint32_t projection_dim = 3840;
    float eps = 1e-6f;
    int32_t boa_token_id = -1;
    int32_t audio_token_id = -1;
    int32_t eoa_token_id = -1;

    static AudioConfig from_model_config(const ModelConfig::AudioTowerConfig& ac, uint32_t llm_hidden);
};

struct EncodedAudio {
    std::vector<float> embeddings;  // [num_tokens * projection_dim] F32
    uint32_t num_tokens = 0;
};

// Unified Multimodal Audio Encoder supporting:
//   - Gemma 4 Unified Audio (raw 16kHz 40ms PCM frames -> RMSNorm -> embedding_projection)
//   - Whisper / Conformer Mel-Spectrogram Audio Encoder (log-Mel -> 2x Conv1d -> Transformer -> projector)
class AudioEncoder {
public:
    static bool archive_has_audio_tower(const ModelArchive& ar) noexcept;
    static StatusOr<std::unique_ptr<AudioEncoder>> load(const std::string& path, Device& dev);
    static StatusOr<std::unique_ptr<AudioEncoder>> load_embedded(const ModelArchive& ar, Device& dev);
    static StatusOr<std::unique_ptr<AudioEncoder>> load_from_archive(
        const ModelArchive& ar, const AudioConfig& cfg, Device& dev);

    const AudioConfig& config() const noexcept { return cfg_; }
    Device& device() const noexcept { return *dev_; }

    StatusOr<EncodedAudio> encode_audio(const AudioClip& clip);

private:
    struct EncLayer {
        std::vector<float> ln1_w, ln1_b;
        MmDevMat wq, wk, wv, wo;
        std::vector<float> bq, bk, bv, bo;
        std::vector<float> ln2_w, ln2_b;
        MmDevMat fc1, fc2;
        std::vector<float> b1, b2;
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

    StatusOr<EncodedAudio> encode_gemma4_unified(const AudioClip& clip);
    StatusOr<EncodedAudio> encode_whisper_mel(const AudioClip& clip);

    AudioConfig cfg_{};
    Device* dev_ = nullptr;

    // Gemma 4 Unified Audio projection [projection_dim, samples_per_token]
    MmDevMat proj_w_;
    std::vector<float> proj_b_;
    uint32_t proj_in_dim_ = 0;
    uint32_t proj_out_dim_ = 0;

    // Whisper / Mel-spectrogram frontend Conv1d(in, out, k=3) + pos_emb + layers + ln_post + mm projector
    std::vector<float> conv1_w_, conv1_b_;
    uint32_t conv1_in_ = 0, conv1_out_ = 0, conv1_k_ = 3;
    std::vector<float> conv2_w_, conv2_b_;
    uint32_t conv2_in_ = 0, conv2_out_ = 0, conv2_k_ = 3;
    std::vector<float> pos_emb_;
    uint32_t pos_max_len_ = 0;
    std::vector<EncLayer> layers_;
    std::vector<float> post_ln_w_, post_ln_b_;
    MmDevMat mm0_w_, mm2_w_;
    std::vector<float> mm0_b_, mm2_b_;
    uint32_t mm0_in_ = 0, mm0_out_ = 0, mm2_out_ = 0;

    MmScratch sc_;
};

} // namespace si
