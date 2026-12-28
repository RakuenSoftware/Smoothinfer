#include "model/model_config.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

#include "core/log.h"
#include "model/basalt.h"
#include "model/gguf.h"
#include "model/onnx.h"
#include "model/pytorch.h"
#include "model/rad.h"
#include "model/safetensors.h"
#include "model/strata.h"

namespace si {

namespace {

namespace fs = std::filesystem;

ModelFormat sniff_file_magic(const fs::path& p) noexcept {
    std::ifstream f(p, std::ios::binary);
    if (!f) return ModelFormat::Unknown;
    std::array<uint8_t, 16> hdr{};
    f.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    const std::streamsize got = f.gcount();
    if (got >= 4) {
        if (std::memcmp(hdr.data(), "GGUF", 4) == 0) return ModelFormat::Gguf;
        if (std::memcmp(hdr.data(), "RAD1", 4) == 0) return ModelFormat::Rad;
        // PyTorch ZIP archive (local file header or empty archive signature).
        if (hdr[0] == 'P' && hdr[1] == 'K' && (hdr[2] == 0x03 || hdr[2] == 0x05) &&
            (hdr[3] == 0x04 || hdr[3] == 0x06)) {
            return ModelFormat::PyTorch;
        }
    }
    if (got >= 8) {
        static constexpr uint8_t kStrataMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
        if (std::memcmp(hdr.data(), kStrataMagic, 8) == 0) return ModelFormat::Strata;
        if (std::memcmp(hdr.data(), "BASALTMF", 8) == 0) return ModelFormat::Basalt;
    }
    if (got >= 14) {
        // Legacy pre-PyTorch-1.6 non-ZIP pickle checkpoint (PROTO 2 + LONG1 10B MAGIC_NUMBER).
        static constexpr uint8_t kLegacyPtMagic[14] = {
            0x80, 0x02, 0x8A, 0x0A, 0x6C, 0xFC, 0x9C, 0x46, 0xF9, 0x20, 0x6A, 0xA8, 0x50, 0x19
        };
        if (std::memcmp(hdr.data(), kLegacyPtMagic, 14) == 0) return ModelFormat::PyTorch;
    }
    return ModelFormat::Unknown;
}

bool parse_uint_prefix(std::string_view s, uint32_t& num_out, std::string_view& rest_out) noexcept {
    std::size_t pos = 0;
    if (s.empty() || s[0] < '0' || s[0] > '9') return false;
    uint32_t v = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10u + static_cast<uint32_t>(s[pos] - '0');
        ++pos;
    }
    if (pos >= s.size() || s[pos] != '.') return false;
    num_out = v;
    rest_out = s.substr(pos + 1);
    return true;
}

// Canonicalizes VLM wrapper prefixes (language_model.model.*, model.language_model.*),
// Meta-Llama / Mistral native consolidated names (tok_embeddings, layers.L.attention.wq,
// layers.L.feed_forward.w1/w2/w3, experts.E.w1/w2/w3), and GPT-style top-level aliases.
std::string canonicalize_tensor_name(const std::string& raw) {
    std::string s = raw;

    // 0. Strip PyTorch DistributedDataParallel (DDP) wrapper prefix.
    static constexpr std::string_view kDdp = "module.";
    if (s.rfind(kDdp, 0) == 0) {
        s.erase(0, kDdp.size());
    }

    // 1. Strip VLM / multimodal text wrapper prefixes.
    static constexpr std::string_view kLmModel  = "language_model.model.";
    static constexpr std::string_view kModelLm  = "model.language_model.";
    static constexpr std::string_view kModelLlm = "model.llm.";
    static constexpr std::string_view kLmHead   = "language_model.lm_head.";
    if (s.rfind(kLmModel, 0) == 0) {
        s = "model." + s.substr(kLmModel.size());
    } else if (s.rfind(kModelLm, 0) == 0) {
        s = "model." + s.substr(kModelLm.size());
    } else if (s.rfind(kModelLlm, 0) == 0) {
        s = "model." + s.substr(kModelLlm.size());
    } else if (s.rfind(kLmHead, 0) == 0) {
        s = "lm_head." + s.substr(kLmHead.size());
    }

    // 2. Meta-Llama / Mistral native consolidated names & GPT-style aliases.
    if (s == "tok_embeddings.weight" || s == "transformer.wte.weight" || s == "model.embed.weight") {
        return "token_embd.weight";
    }
    if (s == "model.unembed.weight") {
        return "output.weight";
    }
    if (s == "norm.weight" || s == "transformer.ln_f.weight") {
        return "output_norm.weight";
    }
    if (s == "lm_head.weight" || s == "output.weight") {
        return s;
    }

    // 1b. Mixtral HF block_sparse_moe & vLLM MoE fused expert aliases.
    static constexpr std::string_view kModelLayers = "model.layers.";
    if (s.rfind(kModelLayers, 0) == 0) {
        uint32_t l = 0;
        std::string_view tail;
        if (parse_uint_prefix(std::string_view(s).substr(kModelLayers.size()), l, tail)) {
            const std::string g_pre = "blk." + std::to_string(l) + ".";
            const std::string h_pre = "model.layers." + std::to_string(l) + ".";
            if (tail == "block_sparse_moe.gate.weight") return g_pre + "ffn_gate_inp.weight";
            if (tail == "block_sparse_moe.gate.bias")   return g_pre + "ffn_gate_inp.bias";
            if (tail == "block_sparse_moe.e_score_correction_bias" ||
                tail == "block_sparse_moe.gate.e_score_correction_bias") return g_pre + "exp_probs_b.bias";
            if (tail == "mlp.gate.bias")                return g_pre + "ffn_gate_inp.bias";
            if (tail == "mlp.gate.e_score_correction_bias") return g_pre + "exp_probs_b.bias";
            if (tail == "mlp.experts.w13_weight")       return h_pre + "mlp.experts.gate_up_proj.weight";
            if (tail == "mlp.experts.w2_weight")        return h_pre + "mlp.experts.down_proj.weight";
            if (tail == "mlp.switch_mlp.gate_proj.weight") return g_pre + "ffn_gate_exps.weight";
            if (tail == "mlp.switch_mlp.up_proj.weight")   return g_pre + "ffn_up_exps.weight";
            if (tail == "mlp.switch_mlp.down_proj.weight") return g_pre + "ffn_down_exps.weight";
            if (tail == "mlp.shared_expert.gate_proj.weight" || tail == "mlp.shared_experts.gate_proj.weight" ||
                tail == "feed_forward.shared_expert.gate_proj.weight") return g_pre + "ffn_gate_shexp.weight";
            if (tail == "mlp.shared_expert.up_proj.weight" || tail == "mlp.shared_experts.up_proj.weight" ||
                tail == "feed_forward.shared_expert.up_proj.weight") return g_pre + "ffn_up_shexp.weight";
            if (tail == "mlp.shared_expert.down_proj.weight" || tail == "mlp.shared_experts.down_proj.weight" ||
                tail == "feed_forward.shared_expert.down_proj.weight") return g_pre + "ffn_down_shexp.weight";
            if (tail == "mlp.shared_expert_gate.weight") return g_pre + "ffn_gate_inp_shexp.weight";
            if (tail == "block_sparse_moe.shared_expert.gate_proj.weight" ||
                tail == "block_sparse_moe.shared_expert.w1.weight") return g_pre + "ffn_gate_shexp.weight";
            if (tail == "block_sparse_moe.shared_expert.up_proj.weight" ||
                tail == "block_sparse_moe.shared_expert.w3.weight") return g_pre + "ffn_up_shexp.weight";
            if (tail == "block_sparse_moe.shared_expert.down_proj.weight" ||
                tail == "block_sparse_moe.shared_expert.w2.weight") return g_pre + "ffn_down_shexp.weight";
            if (tail == "mlp.fc1_latent.weight" || tail == "mlp.latent_down_proj.weight" ||
                tail == "mlp.routed_down_proj.weight") return g_pre + "ffn_latent_down.weight";
            if (tail == "mlp.fc2_latent.weight" || tail == "mlp.latent_up_proj.weight" ||
                tail == "mlp.routed_up_proj.weight") return g_pre + "ffn_latent_up.weight";
            if (tail == "mlp.routed_norm.weight" || tail == "mlp.latent_norm.weight") return g_pre + "ffn_routed_norm.weight";
            if (tail == "self_attn.o_gate.weight" || tail == "self_attn.o_gate_proj.weight") return g_pre + "attn_gate.weight";
            if (tail == "feed_forward.router.weight")    return g_pre + "ffn_gate_inp.weight";
            if (tail == "feed_forward.gate_proj.weight") return g_pre + "ffn_gate.weight";
            if (tail == "feed_forward.up_proj.weight")   return g_pre + "ffn_up.weight";
            if (tail == "feed_forward.down_proj.weight") return g_pre + "ffn_down.weight";
            if (tail == "feed_forward.experts.gate_up_proj" || tail == "feed_forward.experts.gate_up_proj.weight")
                return h_pre + "mlp.experts.gate_up_proj.weight";
            if (tail == "feed_forward.experts.down_proj" || tail == "feed_forward.experts.down_proj.weight")
                return h_pre + "mlp.experts.down_proj.weight";
            if (tail == "self_attn.wqkv.weight") return h_pre + "self_attn.qkv_proj.weight";
            if (tail == "self_attn.wqkv.bias")   return h_pre + "self_attn.qkv_proj.bias";
            static constexpr std::string_view kBsmExp = "block_sparse_moe.experts.";
            if (tail.rfind(kBsmExp, 0) == 0) {
                uint32_t e = 0;
                std::string_view etail;
                if (parse_uint_prefix(tail.substr(kBsmExp.size()), e, etail)) {
                    const std::string ep = h_pre + "mlp.experts." + std::to_string(e) + ".";
                    if (etail == "w1.weight") return ep + "gate_proj.weight";
                    if (etail == "w2.weight") return ep + "down_proj.weight";
                    if (etail == "w3.weight") return ep + "up_proj.weight";
                }
            }
        }
    }

    static constexpr std::string_view kLayers = "layers.";
    if (s.rfind(kLayers, 0) == 0) {
        uint32_t l = 0;
        std::string_view tail;
        if (parse_uint_prefix(std::string_view(s).substr(kLayers.size()), l, tail)) {
            const std::string g_pre = "blk." + std::to_string(l) + ".";
            if (tail == "attention_norm.weight") return g_pre + "attn_norm.weight";
            if (tail == "ffn_norm.weight")       return g_pre + "ffn_norm.weight";
            if (tail == "attention.wq.weight")   return g_pre + "attn_q.weight";
            if (tail == "attention.wk.weight")   return g_pre + "attn_k.weight";
            if (tail == "attention.wv.weight")   return g_pre + "attn_v.weight";
            if (tail == "attention.wo.weight")   return g_pre + "attn_output.weight";
            if (tail == "attention.wq.bias")     return g_pre + "attn_q.bias";
            if (tail == "attention.wk.bias")     return g_pre + "attn_k.bias";
            if (tail == "attention.wv.bias")     return g_pre + "attn_v.bias";
            if (tail == "attention.wo.bias")     return g_pre + "attn_output.bias";
            if (tail == "feed_forward.w1.weight") return g_pre + "ffn_gate.weight";
            if (tail == "feed_forward.w2.weight") return g_pre + "ffn_down.weight";
            if (tail == "feed_forward.w3.weight") return g_pre + "ffn_up.weight";
            if (tail == "feed_forward.gate.weight") return g_pre + "ffn_gate_inp.weight";
            static constexpr std::string_view kExpPre = "feed_forward.experts.";
            if (tail.rfind(kExpPre, 0) == 0) {
                uint32_t e = 0;
                std::string_view etail;
                if (parse_uint_prefix(tail.substr(kExpPre.size()), e, etail)) {
                    const std::string hp = "model.layers." + std::to_string(l) +
                                           ".mlp.experts." + std::to_string(e) + ".";
                    if (etail == "w1.weight") return hp + "gate_proj.weight";
                    if (etail == "w2.weight") return hp + "down_proj.weight";
                    if (etail == "w3.weight") return hp + "up_proj.weight";
                }
            }
        }
    }

    return s;
}

} // namespace

void normalize_archive_tensors(ModelArchive& archive) {
    // 1. Canonicalize wrapper prefixes & native Mistral/Llama tensor names (zero-copy move).
    {
        std::vector<std::string> keys;
        keys.reserve(archive.tensors.size());
        for (const auto& [k, _] : archive.tensors) keys.push_back(k);

        std::size_t n_renamed = 0;
        for (const std::string& old_k : keys) {
            const std::string new_k = canonicalize_tensor_name(old_k);
            if (new_k == old_k || archive.find_tensor(new_k) != nullptr) continue;
            auto it = archive.tensors.find(old_k);
            if (it == archive.tensors.end()) continue;
            WeightTensor wt = std::move(it->second);
            wt.name = new_k;
            archive.tensors.erase(it);
            archive.tensors.emplace(new_k, std::move(wt));
            ++n_renamed;
        }
        if (n_renamed > 0) {
            SI_LOG_DEBUG("Canonicalized %zu model tensor names", n_renamed);
        }
    }

    // 2. Split fused QKV, dense gate_up_proj, and 3D MoE experts across ALL container formats.
    const auto& cfg = archive.config;
    std::vector<std::string> keys;
    keys.reserve(archive.tensors.size());
    for (const auto& [k, _] : archive.tensors) keys.push_back(k);

    std::size_t n_qkv = 0, n_gu = 0, n_moe_fused = 0;
    const bool interleaved_moe_gu = (cfg.arch == "gpt_oss");

    for (const std::string& name : keys) {
        auto it = archive.tensors.find(name);
        if (it == archive.tensors.end()) continue;

        static constexpr std::string_view kHfPre = "model.layers.";
        static constexpr std::string_view kGgPre = "blk.";
        uint32_t layer = 0;
        std::string_view tail;
        bool is_gguf_name = false;
        if (name.rfind(kHfPre, 0) == 0) {
            if (!parse_uint_prefix(std::string_view(name).substr(kHfPre.size()), layer, tail)) continue;
        } else if (name.rfind(kGgPre, 0) == 0) {
            if (!parse_uint_prefix(std::string_view(name).substr(kGgPre.size()), layer, tail)) continue;
            is_gguf_name = true;
        } else {
            continue;
        }

        const std::string h_pre = "model.layers." + std::to_string(layer) + ".";
        const std::string g_pre = "blk." + std::to_string(layer) + ".";
        const WeightTensor t = it->second;

        auto split_qkv_rows = [&](const std::string& q_name, const std::string& k_name, const std::string& v_name) {
            if (t.shape.empty() || cfg.num_heads == 0 || cfg.head_dim == 0) return;
            if (archive.find_tensor(q_name) != nullptr) return;
            const uint32_t lhd = (layer < cfg.layer_head_dim.size() && cfg.layer_head_dim[layer] > 0u) ? cfg.layer_head_dim[layer] : cfg.head_dim;
            const uint64_t q_rows = static_cast<uint64_t>(cfg.num_heads) * lhd;
            const uint32_t nkv = cfg.layer_num_kv_heads(layer);
            const uint64_t kv_rows = static_cast<uint64_t>(nkv > 0 ? nkv : cfg.num_heads) * lhd;
            const uint64_t total_rows = q_rows + 2u * kv_rows;
            if (static_cast<uint64_t>(t.shape[0]) != total_rows || (t.nbytes % total_rows) != 0) return;
            const std::size_t row_bytes = t.nbytes / static_cast<std::size_t>(total_rows);
            const auto* base = static_cast<const uint8_t*>(t.data);
            auto emit = [&](const std::string& out_name, uint64_t row_off, uint64_t nrows) {
                WeightTensor wt = t;
                wt.name = out_name;
                wt.shape[0] = static_cast<int64_t>(nrows);
                wt.data = base + row_off * row_bytes;
                wt.nbytes = static_cast<std::size_t>(nrows) * row_bytes;
                archive.tensors[out_name] = std::move(wt);
            };
            emit(q_name, 0, q_rows);
            emit(k_name, q_rows, kv_rows);
            emit(v_name, q_rows + kv_rows, kv_rows);
            archive.tensors.erase(name);
            ++n_qkv;
        };
        auto split_gate_up_rows = [&](const std::string& g_name, const std::string& u_name) {
            if (t.shape.empty() || (t.shape[0] % 2 != 0) || (t.nbytes % 2u != 0)) return;
            if (archive.find_tensor(g_name) != nullptr) return;
            const int64_t half_rows = t.shape[0] / 2;
            const std::size_t half_bytes = t.nbytes / 2u;
            const auto* base = static_cast<const uint8_t*>(t.data);
            WeightTensor wg = t; wg.name = g_name; wg.shape[0] = half_rows; wg.data = base; wg.nbytes = half_bytes;
            WeightTensor wu = t; wu.name = u_name; wu.shape[0] = half_rows; wu.data = base + half_bytes; wu.nbytes = half_bytes;
            archive.tensors[wg.name] = std::move(wg);
            archive.tensors[wu.name] = std::move(wu);
            archive.tensors.erase(name);
            ++n_gu;
        };

        // 2a-gguf. Fused GGUF/Basalt QKV (non-GDN layers only) & fused ffn_gate_up
        if (is_gguf_name) {
            if ((tail == "attn_qkv.weight" || tail == "attn_qkv.bias") && !cfg.is_gdn_layer(layer)) {
                const std::string sfx = (tail == "attn_qkv.bias") ? ".bias" : ".weight";
                split_qkv_rows(g_pre + "attn_q" + sfx, g_pre + "attn_k" + sfx, g_pre + "attn_v" + sfx);
            } else if (tail == "ffn_gate_up.weight" || tail == "ffn_gate_up.bias") {
                const std::string sfx = (tail == "ffn_gate_up.bias") ? ".bias" : ".weight";
                split_gate_up_rows(g_pre + "ffn_gate" + sfx, g_pre + "ffn_up" + sfx);
            }
            continue;
        }

        // 2a. Fused QKV projection (Phi-3 / vLLM / InternLM2): self_attn.qkv_proj.{weight,bias}
        if (tail == "self_attn.qkv_proj.weight" || tail == "self_attn.qkv_proj.bias") {
            const std::string sfx = (tail == "self_attn.qkv_proj.bias") ? ".bias" : ".weight";
            split_qkv_rows(h_pre + "self_attn.q_proj" + sfx, h_pre + "self_attn.k_proj" + sfx, h_pre + "self_attn.v_proj" + sfx);
            continue;
        }

        // 2b. Fused dense MLP gate_up_proj.{weight,bias}
        if (tail == "mlp.gate_up_proj.weight" || tail == "mlp.gate_up_proj.bias") {
            const std::string sfx = (tail == "mlp.gate_up_proj.bias") ? ".bias" : ".weight";
            split_gate_up_rows(h_pre + "mlp.gate_proj" + sfx, h_pre + "mlp.up_proj" + sfx);
            continue;
        }

        // 2c. Fused 3D MoE experts: mlp.experts.gate_up_proj[.weight] -> blk.L.ffn_{gate,up}_exps.weight
        //     Supports both standard [E, 2*FF, H] and Llama 4 transposed [E, H, 2*FF] layouts.
        if ((tail == "mlp.experts.gate_up_proj" || tail == "mlp.experts.gate_up_proj.weight" ||
             tail == "experts.gate_up_proj" || tail == "experts.gate_up_proj.weight") &&
            t.shape.size() == 3 && t.shape[0] > 0 && t.shape[1] > 0 && t.shape[2] > 0) {
            if (archive.find_tensor(g_pre + "ffn_gate_exps.weight") != nullptr) continue;
            const std::size_t E = static_cast<std::size_t>(t.shape[0]);
            const bool is_transposed_gu =
                (cfg.arch == "llama4" && (t.shape[2] % 2 == 0) &&
                 (cfg.hidden_size == 0u || static_cast<uint64_t>(t.shape[1]) == cfg.hidden_size));

            auto add_buf = [&](const std::string& out_name, std::vector<uint8_t>&& buf, const std::vector<int64_t>& shape) {
                archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
                WeightTensor wt;
                wt.name = out_name;
                wt.dtype = t.dtype;
                wt.shape = shape;
                wt.data = archive.owned_buffers.back()->data();
                wt.nbytes = archive.owned_buffers.back()->size();
                wt.tensor_scale = t.tensor_scale;
                archive.tensors[out_name] = std::move(wt);
            };

            if (is_transposed_gu) {
                const std::size_t H_dim = static_cast<std::size_t>(t.shape[1]);
                const std::size_t M = static_cast<std::size_t>(t.shape[2] / 2);
                const std::size_t total_elems = E * H_dim * (2u * M);
                if (total_elems == 0 || (t.nbytes % total_elems) != 0) continue;
                const std::size_t esz = t.nbytes / total_elems;
                const auto* src = static_cast<const uint8_t*>(t.data);
                std::vector<uint8_t> gate_buf(E * M * H_dim * esz);
                std::vector<uint8_t> up_buf(E * M * H_dim * esz);
                for (std::size_t e = 0; e < E; ++e) {
                    const uint8_t* esrc = src + e * H_dim * (2u * M) * esz;
                    uint8_t* gdst = gate_buf.data() + e * M * H_dim * esz;
                    uint8_t* udst = up_buf.data() + e * M * H_dim * esz;
                    for (std::size_t k = 0; k < H_dim; ++k) {
                        const uint8_t* srow = esrc + k * (2u * M) * esz;
                        for (std::size_t r = 0; r < M; ++r) {
                            std::memcpy(gdst + (r * H_dim + k) * esz, srow + r * esz, esz);
                            std::memcpy(udst + (r * H_dim + k) * esz, srow + (M + r) * esz, esz);
                        }
                    }
                }
                const std::vector<int64_t> exp_shape = {t.shape[0], static_cast<int64_t>(M), t.shape[1]};
                add_buf(g_pre + "ffn_gate_exps.weight", std::move(gate_buf), exp_shape);
                add_buf(g_pre + "ffn_up_exps.weight", std::move(up_buf), exp_shape);
                archive.tensors.erase(name);
                ++n_moe_fused;
                continue;
            }
            if (t.shape[1] % 2 != 0) continue;
            const std::size_t M = static_cast<std::size_t>(t.shape[1] / 2);
            const std::size_t total_rows = E * 2u * M;
            if (total_rows == 0 || (t.nbytes % total_rows) != 0) continue;

            const std::size_t row_bytes = t.nbytes / total_rows;
            const std::size_t exp_half_bytes = M * row_bytes;
            const auto* src = static_cast<const uint8_t*>(t.data);

            std::vector<uint8_t> gate_buf(E * exp_half_bytes);
            std::vector<uint8_t> up_buf(E * exp_half_bytes);
            if (interleaved_moe_gu) {
                for (std::size_t e = 0; e < E; ++e) {
                    for (std::size_t r = 0; r < M; ++r) {
                        std::memcpy(gate_buf.data() + (e * M + r) * row_bytes,
                                    src + (e * 2u * M + 2u * r) * row_bytes, row_bytes);
                        std::memcpy(up_buf.data() + (e * M + r) * row_bytes,
                                    src + (e * 2u * M + 2u * r + 1u) * row_bytes, row_bytes);
                    }
                }
            } else {
                for (std::size_t e = 0; e < E; ++e) {
                    std::memcpy(gate_buf.data() + e * exp_half_bytes,
                                src + (e * 2u * M) * row_bytes, exp_half_bytes);
                    std::memcpy(up_buf.data() + e * exp_half_bytes,
                                src + (e * 2u * M + M) * row_bytes, exp_half_bytes);
                }
            }

            const std::vector<int64_t> exp_shape = {t.shape[0], static_cast<int64_t>(M), t.shape[2]};
            add_buf(g_pre + "ffn_gate_exps.weight", std::move(gate_buf), exp_shape);
            add_buf(g_pre + "ffn_up_exps.weight", std::move(up_buf), exp_shape);
            archive.tensors.erase(name);
            ++n_moe_fused;
            continue;
        }

        // 2c-bias. OpenAI gpt-oss 2D MoE expert biases: mlp.experts.gate_up_proj_bias [E, 2*M] & down_proj_bias [E, H]
        if ((tail == "mlp.experts.gate_up_proj_bias" || tail == "mlp.experts.gate_up_proj.bias") &&
            t.shape.size() == 2 && t.shape[0] > 0 && t.shape[1] > 0 && (t.shape[1] % 2 == 0)) {
            if (archive.find_tensor(g_pre + "ffn_gate_exps.bias") == nullptr) {
                const std::size_t E = static_cast<std::size_t>(t.shape[0]);
                const std::size_t M = static_cast<std::size_t>(t.shape[1] / 2);
                const std::size_t total_elems = E * 2u * M;
                if (total_elems > 0 && (t.nbytes % total_elems) == 0) {
                    const std::size_t esz = t.nbytes / total_elems;
                    const auto* src = static_cast<const uint8_t*>(t.data);
                    std::vector<uint8_t> g_buf(E * M * esz), u_buf(E * M * esz);
                    if (interleaved_moe_gu) {
                        for (std::size_t e = 0; e < E; ++e) {
                            for (std::size_t r = 0; r < M; ++r) {
                                std::memcpy(g_buf.data() + (e * M + r) * esz, src + (e * 2u * M + 2u * r) * esz, esz);
                                std::memcpy(u_buf.data() + (e * M + r) * esz, src + (e * 2u * M + 2u * r + 1u) * esz, esz);
                            }
                        }
                    } else {
                        for (std::size_t e = 0; e < E; ++e) {
                            std::memcpy(g_buf.data() + e * M * esz, src + (e * 2u * M) * esz, M * esz);
                            std::memcpy(u_buf.data() + e * M * esz, src + (e * 2u * M + M) * esz, M * esz);
                        }
                    }
                    auto add_bbuf = [&](const std::string& out_name, std::vector<uint8_t>&& buf) {
                        archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(buf)));
                        WeightTensor wt;
                        wt.name = out_name;
                        wt.dtype = t.dtype;
                        wt.shape = {t.shape[0], static_cast<int64_t>(M)};
                        wt.data = archive.owned_buffers.back()->data();
                        wt.nbytes = archive.owned_buffers.back()->size();
                        archive.tensors[out_name] = std::move(wt);
                    };
                    add_bbuf(g_pre + "ffn_gate_exps.bias", std::move(g_buf));
                    add_bbuf(g_pre + "ffn_up_exps.bias", std::move(u_buf));
                    archive.tensors.erase(name);
                    ++n_moe_fused;
                }
            }
            continue;
        }
        if ((tail == "mlp.experts.down_proj_bias" || tail == "mlp.experts.down_proj.bias") &&
            t.shape.size() == 2 && archive.find_tensor(g_pre + "ffn_down_exps.bias") == nullptr) {
            WeightTensor wt = t;
            wt.name = g_pre + "ffn_down_exps.bias";
            archive.tensors[wt.name] = std::move(wt);
            archive.tensors.erase(name);
            ++n_moe_fused;
            continue;
        }

        // 2d. Stacked 3D MoE experts: mlp.experts.{down,gate,up}_proj[.weight] -> blk.L.ffn_{down,gate,up}_exps.weight
        if (t.shape.size() == 3) {
            std::string target;
            if (tail == "mlp.experts.down_proj" || tail == "mlp.experts.down_proj.weight" ||
                tail == "experts.down_proj" || tail == "experts.down_proj.weight") {
                target = g_pre + "ffn_down_exps.weight";
            } else if (tail == "mlp.experts.gate_proj" || tail == "mlp.experts.gate_proj.weight" ||
                       tail == "experts.gate_proj" || tail == "experts.gate_proj.weight") {
                target = g_pre + "ffn_gate_exps.weight";
            } else if (tail == "mlp.experts.up_proj" || tail == "mlp.experts.up_proj.weight" ||
                       tail == "experts.up_proj" || tail == "experts.up_proj.weight") {
                target = g_pre + "ffn_up_exps.weight";
            }
            if (!target.empty() && archive.find_tensor(target) == nullptr) {
                const bool is_transposed_down =
                    (target == g_pre + "ffn_down_exps.weight") &&
                    (cfg.arch == "llama4") && t.shape[0] > 0 && t.shape[1] > 0 && t.shape[2] > 0 &&
                    (cfg.hidden_size == 0u || static_cast<uint64_t>(t.shape[2]) == cfg.hidden_size);
                if (is_transposed_down) {
                    const std::size_t E = static_cast<std::size_t>(t.shape[0]);
                    const std::size_t FF_d = static_cast<std::size_t>(t.shape[1]);
                    const std::size_t H_d = static_cast<std::size_t>(t.shape[2]);
                    const std::size_t total_elems = E * FF_d * H_d;
                    if (total_elems > 0 && (t.nbytes % total_elems) == 0) {
                        const std::size_t esz = t.nbytes / total_elems;
                        const auto* src = static_cast<const uint8_t*>(t.data);
                        std::vector<uint8_t> d_buf(t.nbytes);
                        for (std::size_t e = 0; e < E; ++e) {
                            const uint8_t* esrc = src + e * FF_d * H_d * esz;
                            uint8_t* edst = d_buf.data() + e * H_d * FF_d * esz;
                            for (std::size_t f = 0; f < FF_d; ++f) {
                                for (std::size_t h = 0; h < H_d; ++h) {
                                    std::memcpy(edst + (h * FF_d + f) * esz, esrc + (f * H_d + h) * esz, esz);
                                }
                            }
                        }
                        archive.owned_buffers.push_back(std::make_shared<std::vector<uint8_t>>(std::move(d_buf)));
                        WeightTensor wt = t;
                        wt.name = target;
                        wt.shape = {t.shape[0], t.shape[2], t.shape[1]};
                        wt.data = archive.owned_buffers.back()->data();
                        wt.nbytes = archive.owned_buffers.back()->size();
                        archive.tensors[target] = std::move(wt);
                        archive.tensors.erase(name);
                        ++n_moe_fused;
                        continue;
                    }
                }
                WeightTensor wt = t;
                wt.name = target;
                archive.tensors[target] = std::move(wt);
                archive.tensors.erase(name);
                ++n_moe_fused;
            }
        }
    }

    if (n_qkv || n_gu || n_moe_fused) {
        SI_LOG_INFO("Split/normalized fused projections: qkv=%zu gate_up=%zu moe_3d=%zu",
                    n_qkv, n_gu, n_moe_fused);
    }

    // 3. Refresh derived config flags across ALL layers (supports hybrid GDN/attention models across all formats).
    {
        auto& acfg = archive.config;
        const uint32_t n_scan = std::max<uint32_t>(1u, acfg.num_layers);
        for (uint32_t l = 0; l < n_scan; ++l) {
            const std::string hp = "model.layers." + std::to_string(l) + ".";
            const std::string gp = "blk." + std::to_string(l) + ".";
            if (!acfg.has_qk_norm &&
                (archive.find_tensor(hp + "self_attn.q_norm.weight") != nullptr ||
                 archive.find_tensor(gp + "attn_q_norm.weight") != nullptr)) {
                acfg.has_qk_norm = true;
            }
            if (!acfg.has_qkv_bias &&
                (archive.find_tensor(hp + "self_attn.q_proj.bias") != nullptr ||
                 archive.find_tensor(gp + "attn_q.bias") != nullptr)) {
                acfg.has_qkv_bias = true;
            }
            if (!acfg.separate_attn_gate &&
                archive.find_tensor(hp + "self_attn.gate_proj.weight") != nullptr) {
                acfg.separate_attn_gate = true;
            }
            if (!acfg.has_attn_output_gate && acfg.num_heads > 0 && acfg.head_dim > 0) {
                const WeightTensor* wq = archive.find_tensor(gp + "attn_q.weight");
                if (!wq) wq = archive.find_tensor(hp + "self_attn.q_proj.weight");
                const uint64_t q_dim = static_cast<uint64_t>(acfg.num_heads) * acfg.layer_hd(l);
                if (wq && !wq->shape.empty() && q_dim > 0 && static_cast<uint64_t>(wq->shape[0]) == 2u * q_dim) {
                    acfg.has_attn_output_gate = true;
                }
            }
        }
        // Gemma 4 proportional RoPE detection from rope_freqs.weight (covers Basalt packs where config ran before tensors).
        if (acfg.arch == "gemma4" && acfg.num_layers > 0 && acfg.layer_rope_dim.size() == acfg.num_layers) {
            for (uint32_t l = 0; l < acfg.num_layers; ++l) {
                if (!acfg.is_full_attn_layer(l)) continue;
                const uint32_t hd_full = acfg.layer_hd(l);
                if (acfg.layer_rope_dim[l] < hd_full) break;
                const WeightTensor* rf = archive.find_tensor("blk." + std::to_string(l) + ".rope_freqs.weight");
                if (!rf) rf = archive.find_tensor("rope_freqs.weight");
                if (rf && rf->dtype == DType::F32 && rf->data && rf->nbytes >= (hd_full / 2u) * sizeof(float)) {
                    const auto* fp = static_cast<const float*>(rf->data);
                    const uint32_t half_f = hd_full >> 1u;
                    uint32_t active = 0u;
                    while (active < half_f && std::isfinite(fp[active]) && fp[active] > 0.0f && fp[active] < 1e4f) {
                        ++active;
                    }
                    if (active > 0u && active < half_f) {
                        const uint32_t rdim_full = active * 2u;
                        acfg.layer_rope_proportional.resize(acfg.num_layers, 0u);
                        for (uint32_t fl = 0; fl < acfg.num_layers; ++fl) {
                            if (acfg.is_full_attn_layer(fl)) {
                                acfg.layer_rope_dim[fl] = rdim_full;
                                acfg.layer_rope_proportional[fl] = 1u;
                            }
                        }
                    }
                }
                break;
            }
        }
        if (archive.find_tensor("lm_head.weight") == nullptr &&
            archive.find_tensor("output.weight") == nullptr) {
            acfg.tie_word_embeddings = true;
        }
    }

    // 4. Compute exact compressed bytes/param across all 2D/3D weight matrices (accurate for UD dynamic quants & all formats).
    if (archive.config.weight_bytes_per_param <= 0.0f) {
        uint64_t tot_bytes = 0u;
        uint64_t tot_params = 0u;
        for (const auto& [tname, wt] : archive.tensors) {
            if (wt.shape.size() < 2u || wt.nbytes == 0u) continue;
            if (tname == "per_layer_token_embd.weight" || tname == "model.embed_tokens_per_layer.weight") continue;
            uint64_t ne = 1u;
            for (int64_t d : wt.shape) ne *= static_cast<uint64_t>(std::max<int64_t>(1, d));
            tot_bytes += wt.nbytes;
            tot_params += ne;
        }
        if (tot_params > 0u) {
            archive.config.weight_bytes_per_param =
                static_cast<float>(static_cast<double>(tot_bytes) / static_cast<double>(tot_params));
        }
    }

    // 5. Split any fused 3D blk.{l}.ffn_gate_up_exps.weight [E, 2*FF, H] across all formats (matching GGUF).
    for (uint32_t l = 0; l < archive.config.num_layers; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        const WeightTensor* gu = archive.find_tensor(bp + "ffn_gate_up_exps.weight");
        if (gu && gu->data && gu->shape.size() == 3 && gu->shape[0] > 0 && gu->shape[1] > 0 &&
            (gu->shape[1] % 2) == 0 && gu->shape[2] > 0 &&
            !archive.find_tensor(bp + "ffn_gate_exps.weight") && !archive.find_tensor(bp + "ffn_up_exps.weight")) {
            const std::size_t E = static_cast<std::size_t>(gu->shape[0]);
            const std::size_t ff = static_cast<std::size_t>(gu->shape[1] / 2);
            const std::size_t H = static_cast<std::size_t>(gu->shape[2]);
            const std::size_t total_rows = E * 2u * ff;
            if (total_rows > 0 && (gu->nbytes % total_rows) == 0) {
                const std::size_t half_eb = ff * (gu->nbytes / total_rows);
                auto g_sp = std::make_shared<std::vector<uint8_t>>(E * half_eb);
                auto u_sp = std::make_shared<std::vector<uint8_t>>(E * half_eb);
                const auto* src_p = static_cast<const uint8_t*>(gu->data);
                for (std::size_t e = 0; e < E; ++e) {
                    std::memcpy(g_sp->data() + e * half_eb, src_p + e * 2u * half_eb, half_eb);
                    std::memcpy(u_sp->data() + e * half_eb, src_p + (e * 2u + 1u) * half_eb, half_eb);
                }
                archive.owned_buffers.push_back(g_sp);
                archive.owned_buffers.push_back(u_sp);
                const std::vector<int64_t> esh{static_cast<int64_t>(E), static_cast<int64_t>(ff), static_cast<int64_t>(H)};
                WeightTensor gw{bp + "ffn_gate_exps.weight", gu->dtype, esh, g_sp->data(), g_sp->size(), gu->tensor_scale};
                WeightTensor uw{bp + "ffn_up_exps.weight",   gu->dtype, esh, u_sp->data(), u_sp->size(), gu->tensor_scale};
                archive.tensors[gw.name] = std::move(gw);
                archive.tensors[uw.name] = std::move(uw);
                archive.tensors.erase(bp + "ffn_gate_up_exps.weight");
            }
        }
    }

    // 6. Populate exact planner byte budgets (total_layer_bytes & lm_head_bytes) for all 7 model formats.
    if (archive.config.total_layer_bytes == 0u) {
        uint64_t layer_b = 0u;
        for (const auto& [tn, wt] : archive.tensors) {
            if (tn.find("vision_tower") != std::string::npos || tn.find("embed_vision") != std::string::npos ||
                tn == "per_layer_token_embd.weight" || tn == "model.embed_tokens_per_layer.weight") {
                continue;
            }
            if (tn.rfind("blk.", 0) == 0 || tn.rfind("model.layers.", 0) == 0 ||
                tn.rfind("model.language_model.layers.", 0) == 0) {
                layer_b += wt.nbytes;
            }
        }
        archive.config.total_layer_bytes = layer_b;
    }
    if (archive.config.lm_head_bytes == 0u) {
        const WeightTensor* lm = archive.find_tensor("output.weight");
        if (!lm) lm = archive.find_tensor("lm_head.weight");
        if (!lm) lm = archive.find_tensor("token_embd.weight");
        if (!lm) lm = archive.find_tensor("model.embed_tokens.weight");
        if (!lm) lm = archive.find_tensor("model.language_model.embed_tokens.weight");
        if (lm) archive.config.lm_head_bytes = lm->nbytes;
    }
}

StatusOr<std::unique_ptr<ModelArchive>> load_model_archive(const std::string& path) {
    const fs::path p(path);

    const fs::path sibling_dir = fs::is_directory(p) ? p : p.parent_path();
    auto finalize = [&sibling_dir](StatusOr<std::unique_ptr<ModelArchive>> res) -> StatusOr<std::unique_ptr<ModelArchive>> {
        if (res && *res) {
            load_sibling_generation_config(sibling_dir.string(), (*res)->config);
            normalize_archive_tensors(**res);
        }
        return res;
    };

    if (fs::is_directory(p)) {
        // 1. Strata pack directory (dense.bin + dense.index).
        if (fs::exists(p / "dense.bin") && fs::exists(p / "dense.index")) {
            return finalize(load_strata_pack_dir(path));
        }
        // 2. HuggingFace / vLLM / MXFP4 / EXL3 / BnB / MLX Safetensors directory.
        if (fs::exists(p / "model.safetensors.index.json") || fs::exists(p / "model.safetensors")) {
            return finalize(load_safetensors(path));
        }
        // 3. Sharded or single PyTorch directory.
        if (fs::exists(p / "pytorch_model.bin.index.json") || fs::exists(p / "pytorch_model.bin")) {
            return finalize(load_pytorch(path));
        }
        // 4. Scan directory for known model files.
        std::vector<fs::path> st_files, gguf_files, rad_files, strata_files, basalt_files, onnx_files, pt_files;
        for (const auto& entry : fs::directory_iterator(p)) {
            if (!entry.is_regular_file()) continue;
            const auto ext = entry.path().extension().string();
            if (ext == ".safetensors") st_files.push_back(entry.path());
            else if (ext == ".gguf") gguf_files.push_back(entry.path());
            else if (ext == ".rad") rad_files.push_back(entry.path());
            else if (ext == ".strata") strata_files.push_back(entry.path());
            else if (ext == ".basalt") basalt_files.push_back(entry.path());
            else if (ext == ".onnx") onnx_files.push_back(entry.path());
            else if (ext == ".pt" || ext == ".pth" || ext == ".bin") pt_files.push_back(entry.path());
        }
        if (!st_files.empty()) return finalize(load_safetensors(path));
        auto pick_first = [](std::vector<fs::path>& v) -> std::string {
            std::sort(v.begin(), v.end());
            // Prefer the primary LLM file over companion mmproj vision projector files.
            for (const auto& cand : v) {
                std::string fn = cand.filename().string();
                std::string low;
                low.reserve(fn.size());
                for (char ch : fn) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
                if (low.find("mmproj") == std::string::npos) {
                    return cand.string();
                }
            }
            return v.front().string();
        };
        if (!basalt_files.empty()) return finalize(load_basalt(pick_first(basalt_files)));
        if (!strata_files.empty()) return finalize(load_strata(pick_first(strata_files)));
        if (!rad_files.empty())    return finalize(load_rad(pick_first(rad_files)));
        if (!gguf_files.empty())   return finalize(load_gguf(pick_first(gguf_files)));
        if (!onnx_files.empty())   return finalize(load_onnx(pick_first(onnx_files)));
        if (!pt_files.empty())     return finalize(load_pytorch(path));
        return finalize(load_safetensors(path));
    }

    // Regular file: sniff magic bytes first so renamed / extensionless files work seamlessly.
    switch (sniff_file_magic(p)) {
        case ModelFormat::Gguf:    return finalize(load_gguf(path));
        case ModelFormat::Rad:     return finalize(load_rad(path));
        case ModelFormat::Strata:  return finalize(load_strata(path));
        case ModelFormat::Basalt:  return finalize(load_basalt(path));
        case ModelFormat::PyTorch: return finalize(load_pytorch(path));
        default: break;
    }

    // Extension fallback (preserves format-specific error diagnostics for corrupt/truncated files).
    if (path.ends_with(".gguf"))   return finalize(load_gguf(path));
    if (path.ends_with(".rad"))    return finalize(load_rad(path));
    if (path.ends_with(".strata")) return finalize(load_strata(path));
    if (path.ends_with(".basalt")) return finalize(load_basalt(path));
    if (path.ends_with(".onnx"))   return finalize(load_onnx(path));
    if (path.ends_with(".bin.index.json") || path.ends_with(".pt.index.json") ||
        path.ends_with(".pth.index.json")) {
        return finalize(load_pytorch(path));
    }
    if (path.ends_with(".safetensors.index.json")) {
        return finalize(load_safetensors(path));
    }
    if (path.ends_with(".pt") || path.ends_with(".pth") || path.ends_with(".bin")) {
        return finalize(load_pytorch(path));
    }
    return finalize(load_safetensors(path));
}

} // namespace si
