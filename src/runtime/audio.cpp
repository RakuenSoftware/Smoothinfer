#include "runtime/audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#include <cctype>
#include <filesystem>

#include "core/log.h"
#include "model/gguf.h"
#include "model/rad.h"
#include "model/safetensors.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline float gelu_exact_f32(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

void layer_norm_rows(const float* x, const std::vector<float>& w, const std::vector<float>& b,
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

void rms_norm_rows_noscale(const float* x, float* y, uint32_t rows, uint32_t cols, float eps) noexcept {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * cols;
        float* yr = y + static_cast<std::size_t>(r) * cols;
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) ss += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(cols) + static_cast<double>(eps)));
        for (uint32_t c = 0; c < cols; ++c) yr[c] = xr[c] * inv;
    }
}

StatusOr<std::vector<uint8_t>> decode_b64_audio(std::string_view input) {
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
    if (input.rfind("data:", 0) == 0) {
        const std::size_t comma = input.find(',');
        if (comma == std::string_view::npos) return Status::invalid_argument("Malformed audio data URL");
        input = input.substr(comma + 1);
    }
    std::vector<uint8_t> out;
    out.reserve((input.size() * 3u) / 4u + 4u);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : input) {
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        const int8_t v = kDec[ch];
        if (v == -2) break;
        if (v < 0) return Status::invalid_argument("Invalid base64 character in audio payload");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

uint16_t rd_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

const WeightTensor* find_any_aud(const ModelArchive& ar, std::initializer_list<std::string> names) {
    for (const auto& n : names) {
        if (const auto* t = ar.find_tensor(n)) return t;
    }
    return nullptr;
}

std::vector<float> decode_tensor_f32_aud(const WeightTensor& wt) {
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

Status ensure_dev_buf_aud(Device& dev, BufferPtr& slot, std::size_t bytes) {
    if (slot && slot->size_bytes() >= bytes) return Status::ok();
    auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    slot = std::move(*b_or);
    return Status::ok();
}

// Compute Slaney/Whisper log-Mel spectrogram [n_frames, n_mels] from 16kHz mono PCM
std::vector<float> compute_log_mel(const std::vector<float>& pcm, uint32_t sr,
                                   uint32_t n_fft, uint32_t hop, uint32_t n_mels,
                                   uint32_t& out_frames) {
    const uint32_t n_bins = n_fft / 2u + 1u;
    const uint32_t pad = n_fft / 2u;
    std::vector<float> padded(pcm.size() + 2u * pad, 0.0f);
    for (std::size_t i = 0; i < pcm.size(); ++i) padded[pad + i] = pcm[i];
    out_frames = (padded.size() >= n_fft) ? static_cast<uint32_t>((padded.size() - n_fft) / hop + 1u) : 1u;

    std::vector<float> hann(n_fft);
    for (uint32_t i = 0; i < n_fft; ++i) {
        hann[i] = 0.5f * (1.0f - static_cast<float>(std::cos(2.0 * kPi * i / n_fft)));
    }
    auto hz_to_mel = [](double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); };
    auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
    const double m_lo = hz_to_mel(0.0);
    const double m_hi = hz_to_mel(0.5 * static_cast<double>(sr));
    std::vector<double> bin_f(n_mels + 2u);
    for (uint32_t m = 0; m < n_mels + 2u; ++m) {
        const double mel = m_lo + (m_hi - m_lo) * static_cast<double>(m) / static_cast<double>(n_mels + 1u);
        bin_f[m] = mel_to_hz(mel) * static_cast<double>(n_fft) / static_cast<double>(sr);
    }
    std::vector<float> fb(static_cast<std::size_t>(n_mels) * n_bins, 0.0f);
    for (uint32_t m = 0; m < n_mels; ++m) {
        const double f0 = bin_f[m], f1 = bin_f[m + 1u], f2 = bin_f[m + 2u];
        for (uint32_t b = 0; b < n_bins; ++b) {
            double w = 0.0;
            if (b >= f0 && b <= f1 && f1 > f0) w = (b - f0) / (f1 - f0);
            else if (b > f1 && b <= f2 && f2 > f1) w = (f2 - b) / (f2 - f1);
            fb[static_cast<std::size_t>(m) * n_bins + b] = static_cast<float>(w);
        }
    }

    // Precompute DFT cosine/sine tables [n_bins, n_fft]
    std::vector<float> cos_t(static_cast<std::size_t>(n_bins) * n_fft);
    std::vector<float> sin_t(static_cast<std::size_t>(n_bins) * n_fft);
    for (uint32_t b = 0; b < n_bins; ++b) {
        const double ang_step = 2.0 * kPi * static_cast<double>(b) / static_cast<double>(n_fft);
        for (uint32_t n = 0; n < n_fft; ++n) {
            cos_t[static_cast<std::size_t>(b) * n_fft + n] = static_cast<float>(std::cos(ang_step * n));
            sin_t[static_cast<std::size_t>(b) * n_fft + n] = static_cast<float>(std::sin(ang_step * n));
        }
    }

    std::vector<float> mel_out(static_cast<std::size_t>(out_frames) * n_mels, 0.0f);
    std::vector<float> mag2(n_bins);
    std::vector<float> win(n_fft);
    float max_log = -1e30f;
    for (uint32_t f = 0; f < out_frames; ++f) {
        const std::size_t off = static_cast<std::size_t>(f) * hop;
        for (uint32_t n = 0; n < n_fft; ++n) {
            win[n] = (off + n < padded.size() ? padded[off + n] : 0.0f) * hann[n];
        }
        for (uint32_t b = 0; b < n_bins; ++b) {
            const float* ct = cos_t.data() + static_cast<std::size_t>(b) * n_fft;
            const float* st = sin_t.data() + static_cast<std::size_t>(b) * n_fft;
            float re = 0.0f, im = 0.0f;
            for (uint32_t n = 0; n < n_fft; ++n) { re += win[n] * ct[n]; im -= win[n] * st[n]; }
            mag2[b] = re * re + im * im;
        }
        for (uint32_t m = 0; m < n_mels; ++m) {
            const float* fbr = fb.data() + static_cast<std::size_t>(m) * n_bins;
            float e = 0.0f;
            for (uint32_t b = 0; b < n_bins; ++b) e += fbr[b] * mag2[b];
            const float lm = std::log10(std::max(e, 1e-10f));
            mel_out[static_cast<std::size_t>(f) * n_mels + m] = lm;
            if (lm > max_log) max_log = lm;
        }
    }
    for (float& v : mel_out) {
        v = (std::max(v, max_log - 8.0f) + 4.0f) / 4.0f;
    }
    return mel_out;
}

std::vector<float> conv1d_gelu(const std::vector<float>& x, uint32_t T_in, uint32_t C_in,
                               const std::vector<float>& w, const std::vector<float>& b,
                               uint32_t C_out, uint32_t K, uint32_t stride, uint32_t pad,
                               uint32_t& T_out) {
    T_out = (T_in + 2u * pad >= K) ? ((T_in + 2u * pad - K) / stride + 1u) : 1u;
    std::vector<float> y(static_cast<std::size_t>(T_out) * C_out, 0.0f);
    for (uint32_t t = 0; t < T_out; ++t) {
        const int64_t t_base = static_cast<int64_t>(t * stride) - static_cast<int64_t>(pad);
        float* dst = y.data() + static_cast<std::size_t>(t) * C_out;
        for (uint32_t co = 0; co < C_out; ++co) {
            double acc = b.empty() ? 0.0 : static_cast<double>(b[co]);
            const float* w_co = w.data() + static_cast<std::size_t>(co) * C_in * K;
            for (uint32_t ci = 0; ci < C_in; ++ci) {
                const float* w_ci = w_co + static_cast<std::size_t>(ci) * K;
                for (uint32_t k = 0; k < K; ++k) {
                    const int64_t ti = t_base + static_cast<int64_t>(k);
                    if (ti >= 0 && ti < static_cast<int64_t>(T_in)) {
                        acc += static_cast<double>(x[static_cast<std::size_t>(ti) * C_in + ci]) * w_ci[k];
                    }
                }
            }
            dst[co] = gelu_exact_f32(static_cast<float>(acc));
        }
    }
    return y;
}

} // namespace

// ============================================================================
// AudioConfig & AudioClip
// ============================================================================

AudioConfig AudioConfig::from_model_config(const ModelConfig::AudioTowerConfig& ac, uint32_t llm_hidden) {
    AudioConfig out{};
    out.family = (ac.family != ModelConfig::AudioFamily::None) ? ac.family : ModelConfig::AudioFamily::Gemma4Unified;
    out.sample_rate = (ac.sample_rate > 0u) ? ac.sample_rate : 16000u;
    out.samples_per_token = (ac.samples_per_token > 0u) ? ac.samples_per_token : 640u;
    out.hidden_size = (ac.hidden_size > 0u) ? ac.hidden_size : out.samples_per_token;
    out.intermediate_size = ac.intermediate_size;
    out.num_layers = ac.depth;
    out.num_heads = ac.num_heads;
    out.n_mels = (ac.n_mels > 0u) ? ac.n_mels : 128u;
    out.max_audio_tokens = (ac.max_audio_tokens > 0u) ? ac.max_audio_tokens : 750u;
    out.projection_dim = (ac.out_hidden_size > 0u) ? ac.out_hidden_size : llm_hidden;
    out.eps = (ac.eps > 0.0f) ? ac.eps : 1e-6f;
    out.boa_token_id = ac.boa_token_id;
    out.audio_token_id = ac.audio_token_id;
    out.eoa_token_id = ac.eoa_token_id;
    return out;
}

AudioClip AudioClip::from_pcm_f32(uint32_t sr, std::span<const float> pcm) {
    AudioClip c;
    c.sample_rate = sr > 0u ? sr : 16000u;
    c.samples.assign(pcm.begin(), pcm.end());
    return c;
}

AudioClip AudioClip::resample_linear(uint32_t target_sr) const {
    if (target_sr == 0u || target_sr == sample_rate || samples.empty()) return *this;
    const double ratio = static_cast<double>(sample_rate) / static_cast<double>(target_sr);
    const std::size_t out_n = std::max<std::size_t>(1u, static_cast<std::size_t>(std::llround(samples.size() / ratio)));
    AudioClip out;
    out.sample_rate = target_sr;
    out.samples.resize(out_n);
    if (ratio > 1.0) {
        // Anti-aliased boxcar downsampling (e.g. 48kHz -> 16kHz averages every 3 input samples)
        for (std::size_t i = 0; i < out_n; ++i) {
            const double lo_f = static_cast<double>(i) * ratio;
            const double hi_f = static_cast<double>(i + 1u) * ratio;
            const std::size_t lo = std::min<std::size_t>(static_cast<std::size_t>(std::floor(lo_f)), samples.size() - 1u);
            const std::size_t hi = std::min<std::size_t>(std::max<std::size_t>(lo + 1u, static_cast<std::size_t>(std::ceil(hi_f))), samples.size());
            double acc = 0.0;
            for (std::size_t k = lo; k < hi; ++k) acc += samples[k];
            out.samples[i] = static_cast<float>(acc / static_cast<double>(hi - lo));
        }
    } else {
        for (std::size_t i = 0; i < out_n; ++i) {
            const double src_f = static_cast<double>(i) * ratio;
            const std::size_t i0 = std::min<std::size_t>(static_cast<std::size_t>(src_f), samples.size() - 1u);
            const std::size_t i1 = std::min<std::size_t>(i0 + 1u, samples.size() - 1u);
            const float frac = static_cast<float>(src_f - static_cast<double>(i0));
            out.samples[i] = samples[i0] * (1.0f - frac) + samples[i1] * frac;
        }
    }
    return out;
}

StatusOr<AudioClip> AudioClip::load_wav_memory(std::span<const uint8_t> bytes) {
    if (bytes.size() < 44u || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        return Status::invalid_argument("Unsupported audio format (expected RIFF/WAVE PCM/IEEE-float WAV)");
    }
    uint16_t audio_fmt = 0, num_ch = 0, bits_per_sample = 0;
    uint32_t sr = 0;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_len = 0;
    std::size_t pos = 12u;
    while (pos + 8u <= bytes.size()) {
        const uint8_t* ch = bytes.data() + pos;
        const uint32_t sz = rd_u32_le(ch + 4u);
        pos += 8u;
        if (pos + sz > bytes.size()) break;
        if (std::memcmp(ch, "fmt ", 4) == 0 && sz >= 16u) {
            audio_fmt = rd_u16_le(bytes.data() + pos + 0u);
            num_ch = rd_u16_le(bytes.data() + pos + 2u);
            sr = rd_u32_le(bytes.data() + pos + 4u);
            bits_per_sample = rd_u16_le(bytes.data() + pos + 14u);
            if (audio_fmt == 0xFFFEu && sz >= 40u) {
                audio_fmt = rd_u16_le(bytes.data() + pos + 24u);
            }
        } else if (std::memcmp(ch, "data", 4) == 0) {
            data_ptr = bytes.data() + pos;
            data_len = sz;
        }
        pos += sz + (sz & 1u);
    }
    if (!data_ptr || num_ch == 0u || sr == 0u || bits_per_sample == 0u) {
        return Status::invalid_argument("Malformed WAV header (missing fmt/data chunk)");
    }
    const uint32_t bps_bytes = bits_per_sample / 8u;
    if (bps_bytes == 0u || (audio_fmt != 1u && audio_fmt != 3u)) {
        return Status::invalid_argument("Unsupported WAV codec (expected PCM=1 or IEEE-float=3)");
    }
    const std::size_t frame_bytes = static_cast<std::size_t>(num_ch) * bps_bytes;
    const std::size_t n_frames = data_len / frame_bytes;
    AudioClip clip;
    clip.sample_rate = sr;
    clip.samples.resize(n_frames);
    const float inv_ch = 1.0f / static_cast<float>(num_ch);
    for (std::size_t i = 0; i < n_frames; ++i) {
        const uint8_t* fp = data_ptr + i * frame_bytes;
        float sum = 0.0f;
        for (uint16_t c = 0; c < num_ch; ++c) {
            const uint8_t* sp = fp + static_cast<std::size_t>(c) * bps_bytes;
            float v = 0.0f;
            if (audio_fmt == 3u && bits_per_sample == 32u) {
                std::memcpy(&v, sp, 4u);
            } else if (bits_per_sample == 8u) {
                v = (static_cast<float>(sp[0]) - 128.0f) / 128.0f;
            } else if (bits_per_sample == 16u) {
                const int16_t s16 = static_cast<int16_t>(rd_u16_le(sp));
                v = static_cast<float>(s16) / 32768.0f;
            } else if (bits_per_sample == 24u) {
                int32_t s24 = static_cast<int32_t>(sp[0]) | (static_cast<int32_t>(sp[1]) << 8) |
                              (static_cast<int32_t>(sp[2]) << 16);
                if (s24 & 0x800000) s24 |= ~0xFFFFFF;
                v = static_cast<float>(s24) / 8388608.0f;
            } else if (bits_per_sample == 32u) {
                const int32_t s32 = static_cast<int32_t>(rd_u32_le(sp));
                v = static_cast<float>(static_cast<double>(s32) / 2147483648.0);
            }
            sum += v;
        }
        clip.samples[i] = std::clamp(sum * inv_ch, -1.0f, 1.0f);
    }
    return clip;
}

StatusOr<AudioClip> AudioClip::load_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return Status::not_found("Cannot open audio file: " + path);
    const auto sz = f.tellg();
    if (sz <= 0) return Status::invalid_argument("Empty audio file: " + path);
    std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return load_wav_memory(buf);
}

StatusOr<AudioClip> AudioClip::load_base64(std::string_view b64_or_data_url) {
    auto bytes_or = decode_b64_audio(b64_or_data_url);
    if (!bytes_or) return bytes_or.status();
    return load_wav_memory(*bytes_or);
}

// ============================================================================
// AudioEncoder
// ============================================================================

bool AudioEncoder::archive_has_audio_tower(const ModelArchive& ar) noexcept {
    return find_any_aud(ar, {
        "model.embed_audio.embedding_projection.weight",
        "audio_tower.conv1.weight",
        "model.audio_tower.conv1.weight",
        "a.conv1d.0.weight",
        "a.mm.input_proj.weight",
    }) != nullptr;
}

StatusOr<std::unique_ptr<AudioEncoder>> AudioEncoder::load(const std::string& path, Device& dev) {
    auto ar_or = load_model_archive(path);
    if (!ar_or) return ar_or.status();
    return load_embedded(**ar_or, dev);
}

StatusOr<std::unique_ptr<AudioEncoder>> AudioEncoder::load_embedded(const ModelArchive& ar, Device& dev) {
    if (!archive_has_audio_tower(ar)) {
        return Status::not_found("ModelArchive does not contain an audio encoder");
    }
    AudioConfig cfg = ar.config.audio.enabled()
        ? AudioConfig::from_model_config(ar.config.audio, ar.config.hidden_size)
        : AudioConfig{};
    const bool has_g4ua = (find_any_aud(ar, {"model.embed_audio.embedding_projection.weight", "a.mm.input_proj.weight"}) != nullptr) &&
                          (find_any_aud(ar, {"audio_tower.conv1.weight", "model.audio_tower.conv1.weight", "a.conv1d.0.weight"}) == nullptr);
    if (!ar.config.audio.enabled()) {
        cfg.family = has_g4ua ? ModelConfig::AudioFamily::Gemma4Unified : ModelConfig::AudioFamily::WhisperMel;
    }
    if (has_g4ua) {
        if (const auto* w = find_any_aud(ar, {"model.embed_audio.embedding_projection.weight", "a.mm.input_proj.weight"})) {
            if (w->shape.size() == 2) {
                cfg.projection_dim = static_cast<uint32_t>(w->shape[0]);
                cfg.samples_per_token = static_cast<uint32_t>(w->shape[1]);
                cfg.hidden_size = cfg.samples_per_token;
            }
        }
    } else {
        if (const auto* c1 = find_any_aud(ar, {"audio_tower.conv1.weight", "model.audio_tower.conv1.weight", "a.conv1d.0.weight"})) {
            if (c1->shape.size() == 3) {
                cfg.hidden_size = static_cast<uint32_t>(c1->shape[0]);
                cfg.n_mels = static_cast<uint32_t>(c1->shape[1]);
            }
        }
        uint32_t nl = 0;
        for (uint32_t l = 0; l < 64u; ++l) {
            const std::string ls = std::to_string(l);
            if (find_any_aud(ar, {
                    "audio_tower.layers." + ls + ".self_attn.q_proj.weight",
                    "model.audio_tower.layers." + ls + ".self_attn.q_proj.weight",
                    "a.blk." + ls + ".attn_q.weight"})) {
                nl = l + 1u;
            } else {
                break;
            }
        }
        if (nl > 0u) cfg.num_layers = nl;
        if (cfg.num_heads == 0u && cfg.hidden_size > 0u) cfg.num_heads = std::max<uint32_t>(1u, cfg.hidden_size / 64u);
    }
    return load_from_archive(ar, cfg, dev);
}

StatusOr<std::unique_ptr<AudioEncoder>> AudioEncoder::load_from_archive(
    const ModelArchive& ar, const AudioConfig& cfg, Device& dev) {
    auto enc = std::make_unique<AudioEncoder>();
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
        std::vector<float> f32 = decode_tensor_f32_aud(wt);
        auto b_or = dev.allocate(f32.size() * sizeof(float), MemDomain::DeviceLocal);
        if (!b_or) return b_or.status();
        Status st = dev.copy_to_device(**b_or, 0, f32.data(), f32.size() * sizeof(float));
        if (!st) return st;
        dm.buf = std::move(*b_or);
        dm.dtype = DType::F32;
        dm.scale = 1.0f;
        return dm;
    };

    if (cfg.family == ModelConfig::AudioFamily::Gemma4Unified) {
        const auto* pw = find_any_aud(ar, {"model.embed_audio.embedding_projection.weight", "a.mm.input_proj.weight"});
        if (!pw || pw->shape.size() != 2) {
            return Status::not_found("Gemma4Unified AudioEncoder missing embedding_projection.weight");
        }
        enc->proj_out_dim_ = static_cast<uint32_t>(pw->shape[0]);
        enc->proj_in_dim_  = static_cast<uint32_t>(pw->shape[1]);
        enc->cfg_.projection_dim = enc->proj_out_dim_;
        enc->cfg_.samples_per_token = enc->proj_in_dim_;
        auto up = upload_wt(*pw);
        if (!up) return up.status();
        enc->proj_w_ = std::move(*up);
        if (const auto* pb = find_any_aud(ar, {"model.embed_audio.embedding_projection.bias", "a.mm.input_proj.bias"})) {
            enc->proj_b_ = decode_tensor_f32_aud(*pb);
        }
        SI_LOG_INFO("Loaded AudioEncoder (Gemma4Unified) on %s: sr=%u frame=%u -> proj=%u",
                    dev.info().id.c_str(), enc->cfg_.sample_rate, enc->proj_in_dim_, enc->proj_out_dim_);
        return enc;
    }

    // Whisper / Mel-Spectrogram Audio Encoder
    const auto* c1 = find_any_aud(ar, {"audio_tower.conv1.weight", "model.audio_tower.conv1.weight", "a.conv1d.0.weight"});
    const auto* c2 = find_any_aud(ar, {"audio_tower.conv2.weight", "model.audio_tower.conv2.weight", "a.conv1d.1.weight"});
    if (!c1 || !c2 || c1->shape.size() != 3 || c2->shape.size() != 3) {
        return Status::not_found("WhisperMel AudioEncoder missing conv1/conv2 weights");
    }
    enc->conv1_out_ = static_cast<uint32_t>(c1->shape[0]);
    enc->conv1_in_  = static_cast<uint32_t>(c1->shape[1]);
    enc->conv1_k_   = static_cast<uint32_t>(c1->shape[2]);
    enc->conv1_w_   = decode_tensor_f32_aud(*c1);
    if (const auto* b = find_any_aud(ar, {"audio_tower.conv1.bias", "model.audio_tower.conv1.bias", "a.conv1d.0.bias"})) {
        enc->conv1_b_ = decode_tensor_f32_aud(*b);
    }
    enc->conv2_out_ = static_cast<uint32_t>(c2->shape[0]);
    enc->conv2_in_  = static_cast<uint32_t>(c2->shape[1]);
    enc->conv2_k_   = static_cast<uint32_t>(c2->shape[2]);
    enc->conv2_w_   = decode_tensor_f32_aud(*c2);
    if (const auto* b = find_any_aud(ar, {"audio_tower.conv2.bias", "model.audio_tower.conv2.bias", "a.conv1d.1.bias"})) {
        enc->conv2_b_ = decode_tensor_f32_aud(*b);
    }
    enc->cfg_.hidden_size = enc->conv2_out_;
    if (const auto* pe = find_any_aud(ar, {"audio_tower.embed_positions.weight", "model.audio_tower.embed_positions.weight", "a.position_embd.weight"})) {
        enc->pos_emb_ = decode_tensor_f32_aud(*pe);
        if (!pe->shape.empty()) enc->pos_max_len_ = static_cast<uint32_t>(pe->shape[0]);
    }
    enc->layers_.resize(enc->cfg_.num_layers);
    for (uint32_t l = 0; l < enc->cfg_.num_layers; ++l) {
        auto& ly = enc->layers_[l];
        const std::string ls = std::to_string(l);
        const std::string p1 = "audio_tower.layers." + ls + ".";
        const std::string p2 = "model.audio_tower.layers." + ls + ".";
        const std::string p3 = "a.blk." + ls + ".";
        if (const auto* t = find_any_aud(ar, {p1 + "self_attn_layer_norm.weight", p2 + "self_attn_layer_norm.weight", p3 + "ln1.weight"})) ly.ln1_w = decode_tensor_f32_aud(*t);
        if (const auto* t = find_any_aud(ar, {p1 + "self_attn_layer_norm.bias",   p2 + "self_attn_layer_norm.bias",   p3 + "ln1.bias"}))   ly.ln1_b = decode_tensor_f32_aud(*t);
        if (const auto* t = find_any_aud(ar, {p1 + "final_layer_norm.weight", p2 + "final_layer_norm.weight", p3 + "ln2.weight"})) ly.ln2_w = decode_tensor_f32_aud(*t);
        if (const auto* t = find_any_aud(ar, {p1 + "final_layer_norm.bias",   p2 + "final_layer_norm.bias",   p3 + "ln2.bias"}))   ly.ln2_b = decode_tensor_f32_aud(*t);

        const auto* tq = find_any_aud(ar, {p1 + "self_attn.q_proj.weight", p2 + "self_attn.q_proj.weight", p3 + "attn_q.weight"});
        const auto* tk = find_any_aud(ar, {p1 + "self_attn.k_proj.weight", p2 + "self_attn.k_proj.weight", p3 + "attn_k.weight"});
        const auto* tv = find_any_aud(ar, {p1 + "self_attn.v_proj.weight", p2 + "self_attn.v_proj.weight", p3 + "attn_v.weight"});
        const auto* to = find_any_aud(ar, {p1 + "self_attn.out_proj.weight", p2 + "self_attn.out_proj.weight", p3 + "attn_out.weight"});
        const auto* tf1 = find_any_aud(ar, {p1 + "fc1.weight", p2 + "fc1.weight", p3 + "ffn_up.weight"});
        const auto* tf2 = find_any_aud(ar, {p1 + "fc2.weight", p2 + "fc2.weight", p3 + "ffn_down.weight"});
        if (!tq || !tk || !tv || !to || !tf1 || !tf2) return Status::not_found("WhisperMel missing layer " + ls);
        auto uq = upload_wt(*tq); if (!uq) return uq.status(); ly.wq = std::move(*uq);
        auto uk = upload_wt(*tk); if (!uk) return uk.status(); ly.wk = std::move(*uk);
        auto uv = upload_wt(*tv); if (!uv) return uv.status(); ly.wv = std::move(*uv);
        auto uo = upload_wt(*to); if (!uo) return uo.status(); ly.wo = std::move(*uo);
        auto u1 = upload_wt(*tf1); if (!u1) return u1.status(); ly.fc1 = std::move(*u1);
        auto u2 = upload_wt(*tf2); if (!u2) return u2.status(); ly.fc2 = std::move(*u2);
        if (enc->cfg_.intermediate_size == 0u && tf1->shape.size() == 2) enc->cfg_.intermediate_size = static_cast<uint32_t>(tf1->shape[0]);
        if (const auto* t = find_any_aud(ar, {p1 + "self_attn.q_proj.bias", p2 + "self_attn.q_proj.bias", p3 + "attn_q.bias"})) ly.bq = decode_tensor_f32_aud(*t);
        if (const auto* t = find_any_aud(ar, {p1 + "self_attn.k_proj.bias", p2 + "self_attn.k_proj.bias", p3 + "attn_k.bias"})) ly.bk = decode_tensor_f32_aud(*t);
        if (const auto* t = find_any_aud(ar, {p1 + "self_attn.v_proj.bias", p2 + "self_attn.v_proj.bias", p3 + "attn_v.bias"})) ly.bv = decode_tensor_f32_aud(*t);
        if (const auto* t = find_any_aud(ar, {p1 + "self_attn.out_proj.bias", p2 + "self_attn.out_proj.bias", p3 + "attn_out.bias"})) ly.bo = decode_tensor_f32_aud(*t);
        if (const auto* t = find_any_aud(ar, {p1 + "fc1.bias", p2 + "fc1.bias", p3 + "ffn_up.bias"})) ly.b1 = decode_tensor_f32_aud(*t);
        if (const auto* t = find_any_aud(ar, {p1 + "fc2.bias", p2 + "fc2.bias", p3 + "ffn_down.bias"})) ly.b2 = decode_tensor_f32_aud(*t);
    }
    if (const auto* t = find_any_aud(ar, {"audio_tower.layer_norm.weight", "model.audio_tower.layer_norm.weight", "a.post_ln.weight"})) enc->post_ln_w_ = decode_tensor_f32_aud(*t);
    if (const auto* t = find_any_aud(ar, {"audio_tower.layer_norm.bias",   "model.audio_tower.layer_norm.bias",   "a.post_ln.bias"}))   enc->post_ln_b_ = decode_tensor_f32_aud(*t);
    if (const auto* m0 = find_any_aud(ar, {"multi_modal_projector.linear.weight", "audio_projector.linear_1.weight", "a.mm.0.weight"})) {
        if (m0->shape.size() == 2) { enc->mm0_out_ = static_cast<uint32_t>(m0->shape[0]); enc->mm0_in_ = static_cast<uint32_t>(m0->shape[1]); }
        auto u0 = upload_wt(*m0); if (!u0) return u0.status(); enc->mm0_w_ = std::move(*u0);
        if (const auto* b = find_any_aud(ar, {"multi_modal_projector.linear.bias", "audio_projector.linear_1.bias", "a.mm.0.bias"})) enc->mm0_b_ = decode_tensor_f32_aud(*b);
        enc->cfg_.projection_dim = enc->mm0_out_;
    }
    if (const auto* m2 = find_any_aud(ar, {"audio_projector.linear_2.weight", "a.mm.2.weight"})) {
        if (m2->shape.size() == 2) enc->mm2_out_ = static_cast<uint32_t>(m2->shape[0]);
        auto u2 = upload_wt(*m2); if (!u2) return u2.status(); enc->mm2_w_ = std::move(*u2);
        if (const auto* b = find_any_aud(ar, {"audio_projector.linear_2.bias", "a.mm.2.bias"})) enc->mm2_b_ = decode_tensor_f32_aud(*b);
        enc->cfg_.projection_dim = enc->mm2_out_;
    }
    SI_LOG_INFO("Loaded AudioEncoder (WhisperMel) on %s: layers=%u dim=%u mels=%u -> proj=%u",
                dev.info().id.c_str(), enc->cfg_.num_layers, enc->cfg_.hidden_size, enc->cfg_.n_mels, enc->cfg_.projection_dim);
    return enc;
}

Status AudioEncoder::run_linear(const std::vector<float>& a_host, const DevMat& w,
                                const std::vector<float>& bias, std::vector<float>& c_host,
                                uint32_t M, uint32_t N, uint32_t K) {
    const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
    Status st = ensure_dev_buf_aud(*dev_, sc_a_, a_bytes); if (!st) return st;
    if (!(st = ensure_dev_buf_aud(*dev_, sc_c_, c_bytes))) return st;
    if (!(st = dev_->copy_to_device(*sc_a_, 0, a_host.data(), a_bytes))) return st;
    if (!(st = dev_->op_gemm(dev_->default_stream(), *sc_a_, *w.buf, *sc_c_,
                             GemmParams{.M = M, .N = N, .K = K, .trans_b = true, .alpha = w.scale, .b_dtype = w.dtype}))) return st;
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

Status AudioEncoder::run_bidirectional_attn(const std::vector<float>& q, const std::vector<float>& k,
                                            const std::vector<float>& v, std::vector<float>& out,
                                            uint32_t seq, uint32_t n_heads, uint32_t head_dim) {
    const std::size_t bytes = static_cast<std::size_t>(seq) * n_heads * head_dim * sizeof(float);
    Status st = ensure_dev_buf_aud(*dev_, sc_q_, bytes); if (!st) return st;
    if (!(st = ensure_dev_buf_aud(*dev_, sc_k_, bytes))) return st;
    if (!(st = ensure_dev_buf_aud(*dev_, sc_v_, bytes))) return st;
    if (!(st = ensure_dev_buf_aud(*dev_, sc_o_, bytes))) return st;
    if (!(st = dev_->copy_to_device(*sc_q_, 0, q.data(), bytes))) return st;
    if (!(st = dev_->copy_to_device(*sc_k_, 0, k.data(), bytes))) return st;
    if (!(st = dev_->copy_to_device(*sc_v_, 0, v.data(), bytes))) return st;
    if (!(st = dev_->op_attention(dev_->default_stream(), *sc_q_, *sc_k_, *sc_v_, *sc_o_,
                                  AttentionParams{
                                      .seq_q = seq, .seq_kv = seq,
                                      .n_heads = n_heads, .n_kv_heads = n_heads,
                                      .head_dim = head_dim, .pos_offset = 0,
                                      .scale = 0.0f, .causal = false, .kv_dtype = KVDType::F32,
                                  }))) return st;
    if (!(st = dev_->synchronize())) return st;
    out.resize(static_cast<std::size_t>(seq) * n_heads * head_dim);
    return dev_->copy_from_device(out.data(), *sc_o_, 0, bytes);
}

StatusOr<EncodedAudio> AudioEncoder::encode_gemma4_unified(const AudioClip& clip) {
    const AudioClip pcm = (clip.sample_rate == cfg_.sample_rate) ? clip : clip.resample_linear(cfg_.sample_rate);
    const uint32_t F = proj_in_dim_;
    if (F == 0u || pcm.samples.empty()) return Status::invalid_argument("Empty audio clip");
    uint32_t n_tokens = static_cast<uint32_t>((pcm.samples.size() + F - 1u) / F);
    if (cfg_.max_audio_tokens > 0u && n_tokens > cfg_.max_audio_tokens) n_tokens = cfg_.max_audio_tokens;

    std::vector<float> frames(static_cast<std::size_t>(n_tokens) * F, 0.0f);
    const std::size_t copy_n = std::min(pcm.samples.size(), frames.size());
    std::memcpy(frames.data(), pcm.samples.data(), copy_n * sizeof(float));

    std::vector<float> normed(frames.size());
    rms_norm_rows_noscale(frames.data(), normed.data(), n_tokens, F, cfg_.eps);

    std::vector<float> out;
    Status st = run_linear(normed, proj_w_, proj_b_, out, n_tokens, proj_out_dim_, F);
    if (!st) return st;
    return EncodedAudio{std::move(out), n_tokens};
}

StatusOr<EncodedAudio> AudioEncoder::encode_whisper_mel(const AudioClip& clip) {
    const AudioClip pcm = (clip.sample_rate == cfg_.sample_rate) ? clip : clip.resample_linear(cfg_.sample_rate);
    if (pcm.samples.empty()) return Status::invalid_argument("Empty audio clip");
    uint32_t T_mel = 0;
    auto mel = compute_log_mel(pcm.samples, cfg_.sample_rate, cfg_.n_fft, cfg_.hop_length, cfg_.n_mels, T_mel);
    uint32_t T1 = 0, T2 = 0;
    auto h1 = conv1d_gelu(mel, T_mel, conv1_in_, conv1_w_, conv1_b_, conv1_out_, conv1_k_, 1u, conv1_k_ / 2u, T1);
    auto h  = conv1d_gelu(h1, T1, conv2_in_, conv2_w_, conv2_b_, conv2_out_, conv2_k_, 2u, conv2_k_ / 2u, T2);
    const uint32_t H = cfg_.hidden_size;
    if (pos_max_len_ > 0u && T2 > pos_max_len_) { T2 = pos_max_len_; h.resize(static_cast<std::size_t>(T2) * H); }
    if (!pos_emb_.empty()) {
        for (uint32_t t = 0; t < T2; ++t) {
            for (uint32_t d = 0; d < H; ++d) h[static_cast<std::size_t>(t) * H + d] += pos_emb_[static_cast<std::size_t>(t) * H + d];
        }
    }
    const uint32_t nh = std::max<uint32_t>(1u, cfg_.num_heads);
    const uint32_t hd = H / nh;
    for (const auto& ly : layers_) {
        std::vector<float> ln1(h.size());
        layer_norm_rows(h.data(), ly.ln1_w, ly.ln1_b, ln1.data(), T2, H, 1e-5f);
        std::vector<float> q, k, v, ao, o;
        Status st;
        if (!(st = run_linear(ln1, ly.wq, ly.bq, q, T2, H, H))) return st;
        if (!(st = run_linear(ln1, ly.wk, ly.bk, k, T2, H, H))) return st;
        if (!(st = run_linear(ln1, ly.wv, ly.bv, v, T2, H, H))) return st;
        if (!(st = run_bidirectional_attn(q, k, v, ao, T2, nh, hd))) return st;
        if (!(st = run_linear(ao, ly.wo, ly.bo, o, T2, H, H))) return st;
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += o[i];

        std::vector<float> ln2(h.size());
        layer_norm_rows(h.data(), ly.ln2_w, ly.ln2_b, ln2.data(), T2, H, 1e-5f);
        std::vector<float> f1, f2;
        if (!(st = run_linear(ln2, ly.fc1, ly.b1, f1, T2, cfg_.intermediate_size, H))) return st;
        for (float& x : f1) x = gelu_exact_f32(x);
        if (!(st = run_linear(f1, ly.fc2, ly.b2, f2, T2, H, cfg_.intermediate_size))) return st;
        for (std::size_t i = 0; i < h.size(); ++i) h[i] += f2[i];
    }
    if (!post_ln_w_.empty()) {
        std::vector<float> tmp(h.size());
        layer_norm_rows(h.data(), post_ln_w_, post_ln_b_, tmp.data(), T2, H, 1e-5f);
        h.swap(tmp);
    }
    if (mm0_w_.valid()) {
        std::vector<float> m0;
        Status st = run_linear(h, mm0_w_, mm0_b_, m0, T2, mm0_out_, mm0_in_);
        if (!st) return st;
        if (mm2_w_.valid()) {
            for (float& x : m0) x = gelu_exact_f32(x);
            std::vector<float> m2;
            if (!(st = run_linear(m0, mm2_w_, mm2_b_, m2, T2, mm2_out_, mm0_out_))) return st;
            h.swap(m2);
        } else {
            h.swap(m0);
        }
    }
    return EncodedAudio{std::move(h), T2};
}

StatusOr<EncodedAudio> AudioEncoder::encode_audio(const AudioClip& clip) {
    if (clip.samples.empty()) return Status::invalid_argument("AudioEncoder::encode_audio() received empty clip");
    if (cfg_.family == ModelConfig::AudioFamily::WhisperMel) return encode_whisper_mel(clip);
    return encode_gemma4_unified(clip);
}

} // namespace si
