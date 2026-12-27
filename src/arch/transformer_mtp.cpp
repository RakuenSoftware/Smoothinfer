#include "arch/transformer.h"
#include "core/log.h"
#include "core/timer.h"
#include "core/thread_pool.h"
#include "model/gguf.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/quant.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace si {

namespace {

[[maybe_unused]] [[maybe_unused]] const WeightTensor* mtp_find_any(const ModelArchive& ar, std::initializer_list<const char*> names) {
    for (const char* n : names) {
        if (const auto* t = ar.find_tensor(n)) return t;
    }
    return nullptr;
}

StatusOr<WeightBuf> mtp_upload_raw(Device& dev, DType dt, const void* data,
                                   uint64_t rows, uint64_t cols, bool force_f32,
                                   bool quantize_bf16_q8_0 = false) {
    WeightBuf wb;
    if (!force_f32 && quantize_bf16_q8_0 && dt == DType::BF16 &&
        rows > 0 && cols >= 32u && (cols & 31u) == 0u &&
        (dev.info().supported_quants & QuantBit::Q8_0) != 0) {
        const std::size_t dst_rb = dtype_nbytes(DType::Q8_0, static_cast<std::size_t>(cols));
        const std::size_t dst_bytes = static_cast<std::size_t>(rows) * dst_rb;
        std::vector<uint8_t> q8(dst_bytes);
        const auto* src16 = static_cast<const uint16_t*>(data);
        for (uint64_t r = 0; r < rows; ++r) {
            quantize_bf16_row_to_q8_0(src16 + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols),
                                      q8.data() + static_cast<std::size_t>(r) * dst_rb,
                                      static_cast<uint32_t>(cols));
        }
        auto b = dev.allocate(dst_bytes, MemDomain::DeviceLocal);
        if (!b) return b.status();
        Status st = dev.copy_to_device(**b, 0, q8.data(), dst_bytes);
        if (!st) return st;
        wb.dtype = DType::Q8_0;
        wb.buf = std::move(*b);
        return wb;
    }
    const std::size_t src_rb = dtype_nbytes(dt, cols);
    if (force_f32 && dt != DType::F32) {
        wb.dtype = DType::F32;
        std::vector<float> tmp(static_cast<std::size_t>(rows) * cols);
        const auto* src = static_cast<const uint8_t*>(data);
        for (uint64_t r = 0; r < rows; ++r) {
            dequantize_row(dt, src + static_cast<std::size_t>(r) * src_rb,
                           tmp.data() + static_cast<std::size_t>(r) * cols,
                           static_cast<std::size_t>(cols));
        }
        const std::size_t bytes = tmp.size() * sizeof(float);
        auto b = dev.allocate(bytes, MemDomain::DeviceLocal);
        if (!b) return b.status();
        Status st = dev.copy_to_device(**b, 0, tmp.data(), bytes);
        if (!st) return st;
        wb.buf = std::move(*b);
        return wb;
    }
    wb.dtype = dt;
    const std::size_t bytes = static_cast<std::size_t>(rows) * src_rb;
    auto b = dev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b) return b.status();
    Status st = dev.copy_to_device(**b, 0, data, bytes);
    if (!st) return st;
    wb.buf = std::move(*b);
    return wb;
}

StatusOr<WeightBuf> mtp_upload_tensor(Device& dev, const WeightTensor& wt, bool force_f32,
                                      bool quantize_bf16_q8_0 = false) {
    uint64_t rows = 1, cols = 1;
    if (wt.shape.size() == 1) {
        cols = static_cast<uint64_t>(wt.shape[0]);
    } else if (wt.shape.size() >= 2) {
        cols = static_cast<uint64_t>(wt.shape.back());
        for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) rows *= static_cast<uint64_t>(wt.shape[i]);
    }
    return mtp_upload_raw(dev, wt.dtype, wt.data, rows, cols, force_f32, quantize_bf16_q8_0);
}

StatusOr<WeightBuf> mtp_upload_row_slice(Device& dev, const WeightTensor& wt,
                                         uint64_t row_start, uint64_t row_count, bool force_f32,
                                         bool quantize_bf16_q8_0 = false) {
    const uint64_t cols = wt.shape.empty() ? 0 : static_cast<uint64_t>(wt.shape.back());
    const std::size_t rb = dtype_nbytes(wt.dtype, cols);
    const auto* src = static_cast<const uint8_t*>(wt.data) + static_cast<std::size_t>(row_start) * rb;
    auto up = mtp_upload_raw(dev, wt.dtype, src, row_count, cols, force_f32, quantize_bf16_q8_0);
    if (up) up->tensor_scale *= wt.tensor_scale;
    return up;
}

StatusOr<WeightBuf> mtp_upload_col_slice(Device& dev, const WeightTensor& wt,
                                         uint64_t col_start, uint64_t col_count,
                                         bool quantize_bf16_q8_0 = false) {
    const uint64_t total_cols = static_cast<uint64_t>(wt.shape.back());
    uint64_t rows = 1;
    for (std::size_t i = 0; i + 1 < wt.shape.size(); ++i) rows *= static_cast<uint64_t>(wt.shape[i]);
    const std::size_t blk_el = dtype_block_elements(wt.dtype);
    const std::size_t blk_sz = dtype_block_bytes(wt.dtype);
    if ((col_start % blk_el) != 0 || (col_count % blk_el) != 0) {
        return Status::invalid_argument("MTP col slice must align to quant block size");
    }
    const std::size_t src_rb = dtype_nbytes(wt.dtype, total_cols);
    const std::size_t dst_rb = dtype_nbytes(wt.dtype, col_count);
    const auto* src = static_cast<const uint8_t*>(wt.data);
    std::vector<uint8_t> packed(static_cast<std::size_t>(rows) * dst_rb);
    if (wt.dtype == DType::MXFP8 || wt.dtype == DType::NVFP4_SPLIT) {
        const bool is_mx8 = (wt.dtype == DType::MXFP8);
        const std::size_t src_data_b = is_mx8 ? static_cast<std::size_t>(total_cols) : static_cast<std::size_t>(total_cols >> 1u);
        const std::size_t dst_data_b = is_mx8 ? static_cast<std::size_t>(col_count)  : static_cast<std::size_t>(col_count >> 1u);
        const std::size_t data_off   = is_mx8 ? static_cast<std::size_t>(col_start)  : static_cast<std::size_t>(col_start >> 1u);
        const std::size_t sc_off     = is_mx8 ? static_cast<std::size_t>(col_start >> 5u) : static_cast<std::size_t>(col_start >> 4u);
        const std::size_t sc_cnt     = is_mx8 ? static_cast<std::size_t>(col_count >> 5u) : static_cast<std::size_t>(col_count >> 4u);
        for (uint64_t r = 0; r < rows; ++r) {
            const uint8_t* sr = src + static_cast<std::size_t>(r) * src_rb;
            uint8_t* dr = packed.data() + static_cast<std::size_t>(r) * dst_rb;
            std::memcpy(dr, sr + data_off, dst_data_b);
            std::memcpy(dr + dst_data_b, sr + src_data_b + sc_off, sc_cnt);
        }
    } else {
        const std::size_t col_off = (col_start / blk_el) * blk_sz;
        for (uint64_t r = 0; r < rows; ++r) {
            std::memcpy(packed.data() + static_cast<std::size_t>(r) * dst_rb,
                        src + static_cast<std::size_t>(r) * src_rb + col_off, dst_rb);
        }
    }
    auto up = mtp_upload_raw(dev, wt.dtype, packed.data(), rows, col_count, false, quantize_bf16_q8_0);
    if (up) up->tensor_scale *= wt.tensor_scale;
    return up;
}

StatusOr<WeightBuf> mtp_upload_stacked_exps_ff(Device& dev, const WeightTensor& wt,
                                               uint32_t E, uint32_t total_ff, uint32_t in_dim,
                                               uint32_t ff_start, uint32_t ff_count, bool is_down,
                                               bool split_mxfp4 = false) {
    const DType dt = wt.dtype;
    const auto* src_base = static_cast<const uint8_t*>(wt.data);
    static ThreadPool mtp_slice_pool;

    if (!is_down) {
        const std::size_t rb = dtype_nbytes(dt, in_dim);
        const std::size_t src_eb = static_cast<std::size_t>(total_ff) * rb;
        const std::size_t dst_eb = static_cast<std::size_t>(ff_count) * rb;
        const std::size_t row_off = static_cast<std::size_t>(ff_start) * rb;
        std::vector<uint8_t> packed(static_cast<std::size_t>(E) * dst_eb);
        mtp_slice_pool.parallel_for(E, [&](std::size_t b, std::size_t e) {
            for (std::size_t ei = b; ei < e; ++ei) {
                if (split_mxfp4) {
                    pack_mxfp4_split(src_base + ei * src_eb + row_off, ff_count, in_dim, rb, 0u,
                                     packed.data() + ei * dst_eb);
                } else {
                    std::memcpy(packed.data() + ei * dst_eb, src_base + ei * src_eb + row_off, dst_eb);
                }
            }
        });
        return mtp_upload_raw(dev, dt, packed.data(), static_cast<uint64_t>(E) * ff_count, in_dim, false);
    }

    const std::size_t blk_el = dtype_block_elements(dt);
    const std::size_t blk_sz = dtype_block_bytes(dt);
    if ((ff_start % blk_el) != 0 || (ff_count % blk_el) != 0) {
        return Status::invalid_argument("MTP MoE down_exps FF slice must align to quant block size");
    }
    const std::size_t src_rb = dtype_nbytes(dt, total_ff);
    const std::size_t dst_rb = dtype_nbytes(dt, ff_count);
    const std::size_t src_eb = static_cast<std::size_t>(in_dim) * src_rb;
    const std::size_t dst_eb = static_cast<std::size_t>(in_dim) * dst_rb;
    const std::size_t col_off = (ff_start / blk_el) * blk_sz;
    const uint32_t col_blk_start = static_cast<uint32_t>(ff_start / blk_el);
    std::vector<uint8_t> packed(static_cast<std::size_t>(E) * dst_eb);
    mtp_slice_pool.parallel_for(E, [&](std::size_t b, std::size_t e) {
        for (std::size_t ei = b; ei < e; ++ei) {
            if (split_mxfp4) {
                pack_mxfp4_split(src_base + ei * src_eb, in_dim, ff_count, src_rb, col_blk_start,
                                 packed.data() + ei * dst_eb);
            } else {
                const uint8_t* s_exp = src_base + ei * src_eb + col_off;
                uint8_t* d_exp = packed.data() + ei * dst_eb;
                for (uint32_t r = 0; r < in_dim; ++r) {
                    std::memcpy(d_exp + static_cast<std::size_t>(r) * dst_rb,
                                s_exp + static_cast<std::size_t>(r) * src_rb, dst_rb);
                }
            }
        }
    });
    return mtp_upload_raw(dev, dt, packed.data(), static_cast<uint64_t>(E) * in_dim, ff_count, false);
}

// Helper: upload a gated-Q (interleaved [Q_h, G_h] per head) or plain Q tensor sliced across Q heads.
StatusOr<WeightBuf> mtp_upload_q_heads(Device& dev, const WeightTensor& wt,
                                       uint32_t head_start, uint32_t head_count,
                                       uint32_t head_dim, bool has_gate,
                                       bool quantize_bf16_q8_0 = false) {
    const uint64_t rows_per_head = has_gate ? (2u * head_dim) : head_dim;
    return mtp_upload_row_slice(dev, wt,
                                static_cast<uint64_t>(head_start) * rows_per_head,
                                static_cast<uint64_t>(head_count) * rows_per_head, false, quantize_bf16_q8_0);
}

} // namespace

bool TransformerModel::has_mtp() const noexcept {
    return mtp_.kind != MtpKind::None;
}

uint32_t TransformerModel::mtp_depth() const noexcept {
    return mtp_.depth;
}

void TransformerModel::set_mtp_depth(uint32_t depth) noexcept {
    if (mtp_.kind != MtpKind::None) {
        mtp_.depth = std::min<uint32_t>(depth, MtpState::kMaxSnaps - 1u);
    } else {
        mtp_.depth = 0u;
    }
}

// ============================================================================
// 1. Load Qwen4-35B External MTP GGUF (blk.40.*) onto Dual-GPU TP=2
// ============================================================================
Status TransformerModel::load_mtp_model(const std::string& mtp_gguf_path, uint32_t depth) {
    if (!tp_full_active_ || !tp_peer_dev_ || plan_.layers.empty() || plan_.layers[0].tp_shards.size() != 2) {
        return Status::unimplemented("Native MTP currently requires Dual-GPU TP=2 (--tp)");
    }
    auto ar_or = load_model_archive(mtp_gguf_path);
    if (!ar_or) return ar_or.status();
    const ModelArchive& ar = **ar_or;

    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.is_hc() ? cfg_.hc_count : 1u;
    const uint32_t E = cfg_.num_experts;
    const uint32_t total_ff = cfg_.moe_intermediate_size;
    const uint32_t hd = cfg_.head_dim;

    // Detect block prefix (e.g., blk.40.)
    std::string pfx = "blk." + std::to_string(cfg_.num_layers) + ".";
    if (!ar.find_tensor(pfx + "nextn.eh_proj.weight")) {
        // Fallback: scan for *.nextn.eh_proj.weight
        for (const auto& [k, _] : ar.tensors) {
            const auto pos = k.find("nextn.eh_proj.weight");
            if (pos != std::string::npos) {
                pfx = k.substr(0, pos);
                break;
            }
        }
    }

    const WeightTensor* t_enorm = ar.find_tensor(pfx + "nextn.enorm.weight");
    const WeightTensor* t_hnorm = ar.find_tensor(pfx + "nextn.hnorm.weight");
    const WeightTensor* t_eh    = ar.find_tensor(pfx + "nextn.eh_proj.weight");
    const WeightTensor* t_hh_n  = ar.find_tensor(pfx + "nextn.hc_head_norm.weight");
    const WeightTensor* t_hh_d  = ar.find_tensor(pfx + "nextn.hc_head_down.weight");
    const WeightTensor* t_hh_u  = ar.find_tensor(pfx + "nextn.hc_head_up.weight");
    const WeightTensor* t_wq    = ar.find_tensor(pfx + "attn_q.weight");
    const WeightTensor* t_wk    = ar.find_tensor(pfx + "attn_k.weight");
    const WeightTensor* t_wv    = ar.find_tensor(pfx + "attn_v.weight");
    const WeightTensor* t_wo    = ar.find_tensor(pfx + "attn_output.weight");
    const WeightTensor* t_qn    = ar.find_tensor(pfx + "attn_q_norm.weight");
    const WeightTensor* t_kn    = ar.find_tensor(pfx + "attn_k_norm.weight");
    const WeightTensor* t_han   = ar.find_tensor(pfx + "hc_attn_norm.weight");
    const WeightTensor* t_hadi  = ar.find_tensor(pfx + "hc_attn_down_inject.weight");
    const WeightTensor* t_hau   = ar.find_tensor(pfx + "hc_attn_up.weight");
    const WeightTensor* t_hfn   = ar.find_tensor(pfx + "hc_ffn_norm.weight");
    const WeightTensor* t_hfdi  = ar.find_tensor(pfx + "hc_ffn_down_inject.weight");
    const WeightTensor* t_hfu   = ar.find_tensor(pfx + "hc_ffn_up.weight");
    const WeightTensor* t_rtr   = ar.find_tensor(pfx + "ffn_gate_inp.weight");
    const WeightTensor* t_ge    = ar.find_tensor(pfx + "ffn_gate_exps.weight");
    const WeightTensor* t_ue    = ar.find_tensor(pfx + "ffn_up_exps.weight");
    const WeightTensor* t_de    = ar.find_tensor(pfx + "ffn_down_exps.weight");
    const WeightTensor* t_sg    = ar.find_tensor(pfx + "ffn_gate_shexp.weight");
    const WeightTensor* t_su    = ar.find_tensor(pfx + "ffn_up_shexp.weight");
    const WeightTensor* t_sd    = ar.find_tensor(pfx + "ffn_down_shexp.weight");
    const WeightTensor* t_sgi   = ar.find_tensor(pfx + "ffn_gate_inp_shexp.weight");

    if (!t_enorm || !t_hnorm || !t_eh || !t_hh_n || !t_hh_d || !t_hh_u ||
        !t_wq || !t_wk || !t_wv || !t_wo || !t_han || !t_hadi || !t_hau ||
        !t_hfn || !t_hfdi || !t_hfu || !t_rtr || !t_ge || !t_ue || !t_de) {
        return Status::not_found("Missing required Qwen4 MTP tensors in " + mtp_gguf_path);
    }

    const bool swap_eh = (std::getenv("SI_MTP_SWAP_EH") && std::getenv("SI_MTP_SWAP_EH")[0] == '1');
    mtp_.swap_eh = swap_eh;
    const uint64_t e_col0 = swap_eh ? H : 0u;
    const uint64_t h_col0 = swap_eh ? 0u : H;

    // Attention & MoE sharding matching trunk TP=2
    const auto& sh0 = plan_.layers[0].tp_shards[0];
    const auto& sh1 = plan_.layers[0].tp_shards[1];
    const uint32_t q_starts[2]   = {sh0.q_head_start, sh1.q_head_start};
    const uint32_t q_counts[2]   = {sh0.q_head_count, sh1.q_head_count};
    const uint32_t kv_starts[2]  = {sh0.kv_head_start, sh1.kv_head_start};
    const uint32_t kv_counts[2]  = {sh0.kv_head_count, sh1.kv_head_count};
    const uint32_t mf_starts[2]  = {sh0.moe_ffn_start, sh1.moe_ffn_start};
    const uint32_t mf_counts[2]  = {sh0.moe_ffn_count, sh1.moe_ffn_count};
    const uint32_t sf_starts[2]  = {sh0.shexp_ffn_start, sh1.shexp_ffn_start};
    const uint32_t sf_counts[2]  = {sh0.shexp_ffn_count, sh1.shexp_ffn_count};

    const bool has_q_gate = (!t_wq->shape.empty() && static_cast<uint64_t>(t_wq->shape[0]) == 2ULL * cfg_.num_heads * hd);
    mtp_.max_seq_len = kv_cache_.max_seq_len();
    const std::size_t kv_head_stride = kv_head_stride_bytes(kv_cache_.kv_dtype(), hd);

    for (int r = 0; r < 2; ++r) {
        Device& d = *devs[r];
        auto u_en = mtp_upload_tensor(d, *t_enorm, true);  if (!u_en) return u_en.status();
        auto u_hn = mtp_upload_tensor(d, *t_hnorm, true);  if (!u_hn) return u_hn.status();
        auto u_fe = mtp_upload_col_slice(d, *t_eh, e_col0, H); if (!u_fe) return u_fe.status();
        auto u_fh = mtp_upload_col_slice(d, *t_eh, h_col0, H); if (!u_fh) return u_fh.status();
        mtp_.enorm[r] = std::move(*u_en);
        mtp_.hnorm[r] = std::move(*u_hn);
        mtp_.fc_e[r]  = std::move(*u_fe);
        mtp_.fc_h[r]  = std::move(*u_fh);

        auto hhn = mtp_upload_tensor(d, *t_hh_n, true);  if (!hhn) return hhn.status();
        auto hhd = mtp_upload_tensor(d, *t_hh_d, false); if (!hhd) return hhd.status();
        auto hhu = mtp_upload_tensor(d, *t_hh_u, false); if (!hhu) return hhu.status();
        mtp_.head_hc[r].norm = std::move(*hhn);
        mtp_.head_hc[r].down = std::move(*hhd);
        mtp_.head_hc[r].up   = std::move(*hhu);

        LayerWeights& lw = mtp_.layer[r];
        lw.attn_dev = &d;
        lw.ffn_dev  = &d;
        lw.is_gdn = false;
        lw.attn_has_output_gate = has_q_gate;
        lw.tp_num_q_heads  = q_counts[r];
        lw.tp_num_kv_heads = kv_counts[r];
        lw.layer_moe_ffn_dim = mf_counts[r];
        lw.tp_shexp_ffn_dim  = sf_counts[r];

        auto han  = mtp_upload_tensor(d, *t_han, true);   if (!han)  return han.status();
        auto hadi = mtp_upload_tensor(d, *t_hadi, false); if (!hadi) return hadi.status();
        auto hau  = mtp_upload_tensor(d, *t_hau, false);  if (!hau)  return hau.status();
        lw.hc_attn.norm = std::move(*han);
        lw.hc_attn.down_inject = std::move(*hadi);
        lw.hc_attn.up = std::move(*hau);

        auto hfn  = mtp_upload_tensor(d, *t_hfn, true);   if (!hfn)  return hfn.status();
        auto hfdi = mtp_upload_tensor(d, *t_hfdi, false); if (!hfdi) return hfdi.status();
        auto hfu  = mtp_upload_tensor(d, *t_hfu, false);  if (!hfu)  return hfu.status();
        lw.hc_ffn.norm = std::move(*hfn);
        lw.hc_ffn.down_inject = std::move(*hfdi);
        lw.hc_ffn.up = std::move(*hfu);

        auto wq = mtp_upload_q_heads(d, *t_wq, q_starts[r], q_counts[r], hd, has_q_gate);
        if (!wq) return wq.status();
        lw.wq = std::move(*wq);
        auto wk = mtp_upload_row_slice(d, *t_wk, static_cast<uint64_t>(kv_starts[r]) * hd,
                                       static_cast<uint64_t>(kv_counts[r]) * hd, false);
        if (!wk) return wk.status();
        lw.wk = std::move(*wk);
        auto wv = mtp_upload_row_slice(d, *t_wv, static_cast<uint64_t>(kv_starts[r]) * hd,
                                       static_cast<uint64_t>(kv_counts[r]) * hd, false);
        if (!wv) return wv.status();
        lw.wv = std::move(*wv);
        auto wo = mtp_upload_col_slice(d, *t_wo, static_cast<uint64_t>(q_starts[r]) * hd,
                                       static_cast<uint64_t>(q_counts[r]) * hd);
        if (!wo) return wo.status();
        lw.wo = std::move(*wo);
        if (t_qn) { auto qn = mtp_upload_tensor(d, *t_qn, true); if (!qn) return qn.status(); lw.q_norm = std::move(*qn); }
        if (t_kn) { auto kn = mtp_upload_tensor(d, *t_kn, true); if (!kn) return kn.status(); lw.k_norm = std::move(*kn); }

        auto rtr = mtp_upload_tensor(d, *t_rtr, true); if (!rtr) return rtr.status();
        lw.moe_router = std::move(*rtr);
        auto ge = mtp_upload_stacked_exps_ff(d, *t_ge, E, total_ff, H, mf_starts[r], mf_counts[r], false);
        if (!ge) return ge.status();
        lw.moe_gate_exps = std::move(*ge);
        auto ue = mtp_upload_stacked_exps_ff(d, *t_ue, E, total_ff, H, mf_starts[r], mf_counts[r], false);
        if (!ue) return ue.status();
        lw.moe_up_exps = std::move(*ue);
        auto de = mtp_upload_stacked_exps_ff(d, *t_de, E, total_ff, H, mf_starts[r], mf_counts[r], true);
        if (!de) return de.status();
        lw.moe_down_exps = std::move(*de);

        if (t_sg && t_su && t_sd && cfg_.shared_expert_intermediate_size > 0u) {
            auto sg = mtp_upload_row_slice(d, *t_sg, sf_starts[r], sf_counts[r], false); if (!sg) return sg.status();
            auto su = mtp_upload_row_slice(d, *t_su, sf_starts[r], sf_counts[r], false); if (!su) return su.status();
            auto sd = mtp_upload_col_slice(d, *t_sd, sf_starts[r], sf_counts[r]);        if (!sd) return sd.status();
            lw.shexp_gate = std::move(*sg);
            lw.shexp_up   = std::move(*su);
            lw.shexp_down = std::move(*sd);
            if (t_sgi) {
                auto sgi = mtp_upload_tensor(d, *t_sgi, true); if (!sgi) return sgi.status();
                lw.shexp_gate_inp = std::move(*sgi);
            }
        }

        const std::size_t kv_bytes = static_cast<std::size_t>(mtp_.max_seq_len) * kv_counts[r] * kv_head_stride;
        auto kk = d.allocate(kv_bytes, MemDomain::DeviceLocal); if (!kk) return kk.status();
        auto kv = d.allocate(kv_bytes, MemDomain::DeviceLocal); if (!kv) return kv.status();
        mtp_.kv_k[r] = std::move(*kk);
        mtp_.kv_v[r] = std::move(*kv);
    }

    mtp_.kind = MtpKind::Qwen4Hc;
    mtp_.depth = std::min<uint32_t>(depth, MtpState::kMaxSnaps - 1u);
    mtp_.kv_len = 0u;
    mtp_.stats = {};

    Status sst = ensure_mtp_snaps_tp2(mtp_.depth);
    if (!sst) return sst;

    build_mtp_draft_lm_head_tp2();
    SI_LOG_INFO("Loaded Qwen4 TP=2 Native MTP drafter '%s' (depth=%u, HC=%u, E=%u, FF=%u/GPU, 100%% VRAM)",
                mtp_gguf_path.c_str(), mtp_.depth, HC, E, mf_counts[0]);
    return Status::ok();
}

void TransformerModel::build_mtp_draft_lm_head_tp2() {
    if (std::getenv("SI_NO_MTP_DRAFT_Q2")) return;
    if (!tp_full_active_ || !tp_peer_dev_ || plan_.layers.empty() || plan_.layers[0].tp_shards.size() != 2) return;
    const uint32_t H = cfg_.hidden_size;
    if ((H & 63u) != 0u) return;
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    const WeightBuf* lmhs[2] = {&lm_head_, &tp_peer_lm_head_};
    const bool use_u4 = (std::getenv("SI_MTP_FORCE_U4") != nullptr);
    BufferPtr tmp[2];
    for (int r = 0; r < 2; ++r) {
        if (!lmhs[r]->buf) return;
        const uint32_t vc = tp_vocab_counts_[r];
        const std::size_t bytes = static_cast<std::size_t>(vc) * (use_u4 ? (H >> 1u) : (H >> 2u)) +
                                  static_cast<std::size_t>(vc) * (H >> 6u) * sizeof(uint32_t);
        auto b = devs[r]->allocate(bytes, MemDomain::DeviceLocal);
        if (!b) {
            SI_LOG_WARN("MTP %s draft head alloc skipped on rank %d: %s", use_u4 ? "U4G64" : "U2G64", r, b.status().to_string().c_str());
            return;
        }
        Status st = use_u4
            ? devs[r]->op_quantize_u4g64(devs[r]->default_stream(), *lmhs[r]->buf, **b, vc, H, lmhs[r]->dtype)
            : devs[r]->op_quantize_u2g64(devs[r]->default_stream(), *lmhs[r]->buf, **b, vc, H, lmhs[r]->dtype);
        if (!st) {
            SI_LOG_WARN("MTP %s draft head quantize skipped on rank %d: %s", use_u4 ? "U4G64" : "U2G64", r, st.to_string().c_str());
            return;
        }
        tmp[r] = std::move(*b);
    }
    (void)devs[0]->synchronize();
    (void)devs[1]->synchronize();
    mtp_.draft_lm_head[0] = std::move(tmp[0]);
    mtp_.draft_lm_head[1] = std::move(tmp[1]);
    mtp_.draft_lm_head_is_u4 = use_u4;
    const double mib = static_cast<double>(mtp_.draft_lm_head[0]->size_bytes()) / (1024.0 * 1024.0);
    SI_LOG_INFO("Built %s MTP draft-only lm_head on GPU0+GPU1 (%.1f MiB/GPU, src=%s, Top-32 exact rerank)",
                use_u4 ? "U4G64 4-bit" : "U2G64 2-bit", mib, dtype_name(lm_head_.dtype));
    if (std::getenv("SI_CHECK_U2")) {
        const uint32_t vc = tp_vocab_counts_[0];
        auto xbuf = devs[0]->allocate(static_cast<std::size_t>(H) * sizeof(float), MemDomain::DeviceLocal);
        auto c_full = devs[0]->allocate(static_cast<std::size_t>(vc) * sizeof(float), MemDomain::DeviceLocal);
        auto c_u2 = devs[0]->allocate(static_cast<std::size_t>(vc) * sizeof(float), MemDomain::DeviceLocal);
        if (xbuf && c_full && c_u2) {
            std::vector<float> hx(H), hf(vc), hu(vc);
            for (uint32_t i = 0; i < H; ++i) hx[i] = std::sin(static_cast<float>(i) * 0.137f) * 1.5f;
            (void)devs[0]->copy_to_device(**xbuf, 0, hx.data(), H * sizeof(float));
            (void)devs[0]->op_gemm(devs[0]->default_stream(), **xbuf, *lm_head_.buf, **c_full,
                                   {.M = 1u, .N = vc, .K = H, .trans_b = true, .b_dtype = lm_head_.dtype});
            if (use_u4) {
                (void)devs[0]->op_gemv_u4g64_rerank_argmax_launch(devs[0]->default_stream(), **xbuf,
                                                                  *mtp_.draft_lm_head[0], *lm_head_.buf, lm_head_.dtype,
                                                                  **c_u2, vc, H);
            } else {
                (void)devs[0]->op_gemv_u2g64_rerank_argmax_launch(devs[0]->default_stream(), **xbuf,
                                                                  *mtp_.draft_lm_head[0], *lm_head_.buf, lm_head_.dtype,
                                                                  **c_u2, vc, H);
            }
            int32_t rid = -1; float rval = 0.0f;
            (void)devs[0]->op_argmax_batch_read(devs[0]->default_stream(), 1u, &rid, &rval);
            (void)devs[0]->copy_from_device(hf.data(), **c_full, 0, vc * sizeof(float));
            (void)devs[0]->copy_from_device(hu.data(), **c_u2, 0, vc * sizeof(float));
            double dot = 0.0, nf = 0.0, nu = 0.0;
            int32_t bf = 0, bu = 0;
            for (uint32_t i = 0; i < vc; ++i) {
                dot += double(hf[i]) * double(hu[i]);
                nf += double(hf[i]) * double(hf[i]);
                nu += double(hu[i]) * double(hu[i]);
                if (hf[i] > hf[bf]) bf = int32_t(i);
                if (hu[i] > hu[bu]) bu = int32_t(i);
            }
            const double cos_sim = dot / (std::sqrt(nf * nu) + 1e-12);
            SI_LOG_INFO("[U2-CHECK] cos=%.5f full_top1=%d(%.4f) u2_top1=%d(%.4f) rerank=%d(%.4f) full_at_rerank=%.4f",
                        cos_sim, bf, hf[bf], bu, hu[bu], rid, rval, (rid >= 0 && rid < int32_t(vc)) ? hf[rid] : -999.0f);
        }
    }
}

// ============================================================================
// 2. Load NemoChonk-Nano-95B Built-In MTP (mtp.*) onto Dual-GPU TP=2 (100% VRAM!)
// ============================================================================
Status TransformerModel::load_mtp_nemochonk_tp2(const ModelArchive& ar) {
    if (!tp_full_active_ || !tp_peer_dev_ || plan_.layers.empty() || plan_.layers[0].tp_shards.size() != 2) {
        return Status::unimplemented("NemoChonk MTP requires Dual-GPU TP=2");
    }
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    const uint32_t H = cfg_.hidden_size;
    const uint32_t E = cfg_.num_experts;
    const uint32_t lat = cfg_.moe_latent_size > 0 ? cfg_.moe_latent_size : H;
    const uint32_t total_ff = cfg_.moe_intermediate_size;
    const uint32_t hd = cfg_.head_dim;

    const WeightTensor* t_enorm = ar.find_tensor("mtp.enorm.weight");
    const WeightTensor* t_hnorm = ar.find_tensor("mtp.hnorm.weight");
    const WeightTensor* t_eh    = ar.find_tensor("mtp.eh_proj.weight");
    const WeightTensor* t_onorm = ar.find_tensor("mtp.out_norm.weight");
    const WeightTensor* t_anorm = ar.find_tensor("mtp.attn_norm.weight");
    const WeightTensor* t_wq    = ar.find_tensor("mtp.attn_q.weight");
    const WeightTensor* t_wk    = ar.find_tensor("mtp.attn_k.weight");
    const WeightTensor* t_wv    = ar.find_tensor("mtp.attn_v.weight");
    const WeightTensor* t_wo    = ar.find_tensor("mtp.attn_output.weight");
    const WeightTensor* t_fnorm = ar.find_tensor("mtp.ffn_norm.weight");
    const WeightTensor* t_snorm = ar.find_tensor("mtp.ffn_pre_exp_norm.weight");
    const WeightTensor* t_rtr   = ar.find_tensor("mtp.ffn_gate_inp.weight");
    const WeightTensor* t_rbias = ar.find_tensor("mtp.exp_probs_b.bias");
    const WeightTensor* t_ldn   = ar.find_tensor("mtp.ffn_latent_down.weight");
    const WeightTensor* t_lup   = ar.find_tensor("mtp.ffn_latent_up.weight");
    const WeightTensor* t_lrn   = ar.find_tensor("mtp.ffn_routed_norm.weight");
    const WeightTensor* t_su    = ar.find_tensor("mtp.ffn_up_shexp.weight");
    const WeightTensor* t_sd    = ar.find_tensor("mtp.ffn_down_shexp.weight");
    const WeightTensor* t_ue    = ar.find_tensor("mtp.ffn_up_exps.weight");
    const WeightTensor* t_de    = ar.find_tensor("mtp.ffn_down_exps.weight");

    if (!t_enorm || !t_hnorm || !t_eh || !t_onorm || !t_anorm ||
        !t_wq || !t_wk || !t_wv || !t_wo || !t_fnorm || !t_snorm ||
        !t_rtr || !t_ldn || !t_lup || !t_su || !t_sd || !t_ue || !t_de) {
        return Status::not_found("Incomplete NemoChonk built-in MTP tensors");
    }

    const auto& sh0 = plan_.layers[0].tp_shards[0];
    const auto& sh1 = plan_.layers[0].tp_shards[1];
    const uint32_t q_starts[2]  = {sh0.q_head_start, sh1.q_head_start};
    const uint32_t q_counts[2]  = {sh0.q_head_count, sh1.q_head_count};
    const uint32_t kv_starts[2] = {sh0.kv_head_start, sh1.kv_head_start};
    const uint32_t kv_counts[2] = {sh0.kv_head_count, sh1.kv_head_count};
    const uint32_t mf_starts[2] = {sh0.moe_ffn_start, sh1.moe_ffn_start};
    const uint32_t mf_counts[2] = {sh0.moe_ffn_count, sh1.moe_ffn_count};
    const uint32_t sf_starts[2] = {sh0.shexp_ffn_start, sh1.shexp_ffn_start};
    const uint32_t sf_counts[2] = {sh0.shexp_ffn_count, sh1.shexp_ffn_count};

    const bool q8_dense = !std::getenv("SI_NO_Q8_DENSE");
    const bool q8_router = q8_dense && (std::getenv("SI_Q8_ROUTER") != nullptr);

    // Split mtp_linear [H, 2H] across K: GPU0 gets fc_e [H, H] (cols 0..H-1), GPU1 gets fc_h [H, H] (cols H..2H-1)!
    {
        auto u_fe0 = mtp_upload_col_slice(*devs[0], *t_eh, 0u, H, q8_dense); if (!u_fe0) return u_fe0.status();
        auto u_fh1 = mtp_upload_col_slice(*devs[1], *t_eh, H, H, q8_dense);  if (!u_fh1) return u_fh1.status();
        mtp_.fc_e[0] = std::move(*u_fe0);
        mtp_.fc_h[1] = std::move(*u_fh1);
    }

    mtp_.max_seq_len = kv_cache_.max_seq_len();
    const std::size_t kv_head_stride = kv_head_stride_bytes(kv_cache_.kv_dtype(), hd);

    for (int r = 0; r < 2; ++r) {
        Device& d = *devs[r];
        auto u_en = mtp_upload_tensor(d, *t_enorm, true); if (!u_en) return u_en.status();
        auto u_hn = mtp_upload_tensor(d, *t_hnorm, true); if (!u_hn) return u_hn.status();
        auto u_on = mtp_upload_tensor(d, *t_onorm, true); if (!u_on) return u_on.status();
        mtp_.enorm[r]    = std::move(*u_en);
        mtp_.hnorm[r]    = std::move(*u_hn);
        mtp_.out_norm[r] = std::move(*u_on);

        LayerWeights& lw = mtp_.layer[r];
        lw.attn_dev = &d;
        lw.ffn_dev  = &d;
        lw.is_gdn = false;
        lw.attn_has_output_gate = false;
        lw.tp_num_q_heads  = q_counts[r];
        lw.tp_num_kv_heads = kv_counts[r];
        lw.layer_moe_ffn_dim = mf_counts[r];
        lw.tp_shexp_ffn_dim  = sf_counts[r];

        auto an = mtp_upload_tensor(d, *t_anorm, true); if (!an) return an.status();
        auto fn = mtp_upload_tensor(d, *t_fnorm, true); if (!fn) return fn.status();
        auto sn = mtp_upload_tensor(d, *t_snorm, true); if (!sn) return sn.status();
        lw.attn_norm = std::move(*an);
        lw.ffn_norm  = std::move(*fn);
        lw.ffn_pre_exp_norm = std::move(*sn);

        auto wq = mtp_upload_q_heads(d, *t_wq, q_starts[r], q_counts[r], hd, false, q8_dense); if (!wq) return wq.status();
        auto wk = mtp_upload_row_slice(d, *t_wk, static_cast<uint64_t>(kv_starts[r]) * hd,
                                       static_cast<uint64_t>(kv_counts[r]) * hd, false, q8_dense); if (!wk) return wk.status();
        auto wv = mtp_upload_row_slice(d, *t_wv, static_cast<uint64_t>(kv_starts[r]) * hd,
                                       static_cast<uint64_t>(kv_counts[r]) * hd, false, q8_dense); if (!wv) return wv.status();
        auto wo = mtp_upload_col_slice(d, *t_wo, static_cast<uint64_t>(q_starts[r]) * hd,
                                       static_cast<uint64_t>(q_counts[r]) * hd, q8_dense); if (!wo) return wo.status();
        lw.wq = std::move(*wq); lw.wk = std::move(*wk); lw.wv = std::move(*wv); lw.wo = std::move(*wo);

        auto rtr = mtp_upload_tensor(d, *t_rtr, false, q8_router); if (!rtr) return rtr.status();
        lw.moe_router = std::move(*rtr);
        if (t_rbias) {
            auto rb = mtp_upload_tensor(d, *t_rbias, true); if (!rb) return rb.status();
            lw.moe_exp_probs_b = std::move(*rb);
        }
        auto ldn = mtp_upload_tensor(d, *t_ldn, false, q8_dense); if (!ldn) return ldn.status();
        lw.moe_latent_down = std::move(*ldn);
        {
            const uint32_t h_half = H / 2u;
            const uint32_t h_off  = (r == 0) ? 0u : h_half;
            const uint32_t h_cnt  = (r == 0) ? h_half : (H - h_half);
            auto lup = mtp_upload_row_slice(d, *t_lup, h_off, h_cnt, false, q8_dense); if (!lup) return lup.status();
            lw.moe_latent_up = std::move(*lup);
            if (t_lrn) {
                auto lrn = mtp_upload_tensor(d, *t_lrn, true); if (!lrn) return lrn.status();
                lw.moe_routed_norm = std::move(*lrn);
            }
        }

        auto su = mtp_upload_row_slice(d, *t_su, sf_starts[r], sf_counts[r], false, q8_dense); if (!su) return su.status();
        auto sd = mtp_upload_col_slice(d, *t_sd, sf_starts[r], sf_counts[r], q8_dense);        if (!sd) return sd.status();
        lw.shexp_up   = std::move(*su);
        lw.shexp_down = std::move(*sd);

        // Upload ALL 512 MXFP4 experts FF-split into VRAM (~0.80 GiB/GPU -> 0 CPU misses during MTP draft!)
        const bool use_split = (t_ue->dtype == DType::MXFP4 && t_de->dtype == DType::MXFP4 &&
                                !std::getenv("SI_NO_SPLIT_MXFP4") && !std::getenv("SI_ZC_MOE") &&
                                lat <= 1024u && mf_counts[r] <= 2048u &&
                                (lat & 31u) == 0u && (mf_counts[r] & 31u) == 0u);
        auto ue = mtp_upload_stacked_exps_ff(d, *t_ue, E, total_ff, lat, mf_starts[r], mf_counts[r], false, use_split);
        if (!ue) return ue.status();
        auto de = mtp_upload_stacked_exps_ff(d, *t_de, E, total_ff, lat, mf_starts[r], mf_counts[r], true, use_split);
        if (!de) return de.status();
        lw.moe_up_exps     = std::move(*ue);
        lw.moe_down_exps   = std::move(*de);
        lw.moe_split_mxfp4 = use_split;

        const std::size_t kv_bytes = static_cast<std::size_t>(mtp_.max_seq_len) * kv_counts[r] * kv_head_stride;
        auto kk = d.allocate(kv_bytes, MemDomain::DeviceLocal); if (!kk) return kk.status();
        auto kv = d.allocate(kv_bytes, MemDomain::DeviceLocal); if (!kv) return kv.status();
        mtp_.kv_k[r] = std::move(*kk);
        mtp_.kv_v[r] = std::move(*kv);
    }

    mtp_.kind = MtpKind::NemoChonkMl5;
    mtp_.depth = 3u;
    mtp_.kv_len = 0u;
    mtp_.stats = {};

    build_mtp_draft_lm_head_tp2();
    SI_LOG_INFO("Loaded NemoChonk built-in TP=2 MTP drafter (depth=%u, E=%u MXFP4 100%% in VRAM, FF=%u/GPU)",
                mtp_.depth, E, mf_counts[0]);
    return Status::ok();
}

// ============================================================================
// 3. On-GPU Per-Token Recurrent State Snapshot Allocation & Zero-Recompute Restore
// ============================================================================
Status TransformerModel::ensure_mtp_snaps_tp2(uint32_t max_slots) {
    if (max_slots == 0u) return Status::ok();
    max_slots = std::min<uint32_t>(max_slots, MtpState::kMaxSnaps);
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    if (mtp_.snap_conv_slab.size() < cfg_.num_layers) {
        mtp_.snap_conv_slab.resize(cfg_.num_layers);
        mtp_.snap_ssm_slab.resize(cfg_.num_layers);
    }
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        LayerWeights* lws[2] = {&layers_[l], &tp_peer_layers_[l]};
        if (lws[0]->is_gdn) {
            for (int r = 0; r < 2; ++r) {
                if (lws[r]->gdn_conv_state_dev) {
                    const std::size_t need = static_cast<std::size_t>(max_slots) * lws[r]->gdn_conv_state_dev->size_bytes();
                    if (!mtp_.snap_conv_slab[l][r] || mtp_.snap_conv_slab[l][r]->size_bytes() < need) {
                        auto b = devs[r]->allocate(need, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        mtp_.snap_conv_slab[l][r] = std::move(*b);
                    }
                }
                if (lws[r]->gdn_ssm_state_dev) {
                    const std::size_t need = static_cast<std::size_t>(max_slots) * lws[r]->gdn_ssm_state_dev->size_bytes();
                    if (!mtp_.snap_ssm_slab[l][r] || mtp_.snap_ssm_slab[l][r]->size_bytes() < need) {
                        auto b = devs[r]->allocate(need, MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        mtp_.snap_ssm_slab[l][r] = std::move(*b);
                    }
                }
            }
        }
        if (lws[0]->ple.active) {
            for (uint32_t s = 0u; s < max_slots; ++s) {
                for (int r = 0; r < 2; ++r) {
                    if (lws[r]->ple.conv_hist_dev && !mtp_.snap_ple[s][r]) {
                        auto b = devs[r]->allocate(lws[r]->ple.conv_hist_dev->size_bytes(), MemDomain::DeviceLocal);
                        if (!b) return b.status();
                        mtp_.snap_ple[s][r] = std::move(*b);
                    }
                }
            }
        }
    }
    return Status::ok();
}

Status TransformerModel::restore_mtp_snap_tp2(uint32_t snap_idx) {
    if (snap_idx >= MtpState::kMaxSnaps) return Status::invalid_argument("MTP snap index out of range");
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    Stream* streams[2] = {&devs[0]->default_stream(), &devs[1]->default_stream()};
    std::vector<Device::BufferCopyOp> ops[2];
    ops[0].reserve(72u);
    ops[1].reserve(72u);
    for (uint32_t l = 0u; l < cfg_.num_layers; ++l) {
        LayerWeights* lws[2] = {&layers_[l], &tp_peer_layers_[l]};
        if (lws[0]->is_gdn && l < mtp_.snap_ssm_slab.size()) {
            for (int r = 0; r < 2; ++r) {
                if (mtp_.snap_conv_slab[l][r] && lws[r]->gdn_conv_state_dev) {
                    const std::size_t cb = lws[r]->gdn_conv_state_dev->size_bytes();
                    ops[r].push_back({mtp_.snap_conv_slab[l][r].get(), static_cast<std::size_t>(snap_idx) * cb,
                                      lws[r]->gdn_conv_state_dev.get(), 0, cb});
                }
                if (mtp_.snap_ssm_slab[l][r] && lws[r]->gdn_ssm_state_dev) {
                    const std::size_t sb = lws[r]->gdn_ssm_state_dev->size_bytes();
                    ops[r].push_back({mtp_.snap_ssm_slab[l][r].get(), static_cast<std::size_t>(snap_idx) * sb,
                                      lws[r]->gdn_ssm_state_dev.get(), 0, sb});
                }
            }
        }
        if (lws[0]->ple.active) {
            for (int r = 0; r < 2; ++r) {
                if (mtp_.snap_ple[snap_idx][r] && lws[r]->ple.conv_hist_dev) {
                    ops[r].push_back({mtp_.snap_ple[snap_idx][r].get(), 0,
                                      lws[r]->ple.conv_hist_dev.get(), 0,
                                      lws[r]->ple.conv_hist_dev->size_bytes()});
                }
            }
        }
    }
    for (int r = 0; r < 2; ++r) {
        if (!ops[r].empty()) {
            Status st = devs[r]->copy_buffers_batch(*streams[r], ops[r]);
            if (!st) return st;
        }
    }
    return Status::ok();
}

// ============================================================================
// 4. Batched Dual-GPU Vocab-Split LM Head + GPU Argmax (Zero Full-Vocab D2H!)
// ============================================================================
StatusOr<std::vector<int32_t>> TransformerModel::run_lm_head_argmax_batch_tp2(
    Buffer& h0, Buffer& h1, uint32_t seq_q,
    BufferPtr* out_normed0, BufferPtr* out_normed1) {
    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    Buffer* hs[2] = {&h0, &h1};
    const uint32_t H = cfg_.hidden_size;
    const std::size_t h_all_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
    Status st = Status::ok();

    BufferPtr normed[2];
    for (int r = 0; r < 2; ++r) {
        Device& d = *devs[r];
        Stream& ds = d.default_stream();
        auto& sc = scratch_for(d);
        auto fn = ensure_scratch(d, sc.lm_norm, h_all_bytes);
        if (!fn) return fn.status();
        const WeightBuf& onorm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
        const WeightBuf& hrd   = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
        const HcWeights& ohc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
        const WeightBuf& lmh   = (r == 0) ? lm_head_ : tp_peer_lm_head_;
        if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(st = run_static_hc_read(d, *hs[r], *hrd.buf, *onorm.buf, **fn, seq_q))) return st;
        } else if (cfg_.is_hc()) {
            if (!(st = run_hc_read(d, *hs[r], ohc, **fn, nullptr, seq_q))) return st;
        } else {
            if (!(st = d.op_rmsnorm(ds, *hs[r], *onorm.buf, **fn,
                                    {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
        }
        normed[r] = *fn;
        const uint32_t vc = tp_vocab_counts_[r];
        auto lb = ensure_scratch(d, sc.logits, static_cast<std::size_t>(seq_q) * vc * sizeof(float));
        if (!lb) return lb.status();
        if (!(st = d.op_gemm(ds, **fn, *lmh.buf, **lb,
                             {.M = seq_q, .N = vc, .K = H, .trans_b = true, .b_dtype = lmh.dtype}))) return st;
    }

    if (out_normed0) *out_normed0 = normed[0];
    if (out_normed1) *out_normed1 = normed[1];

    // Batched on-device argmax on both GPUs in parallel (0 copy_buffer, 1 tiny pinned D2H per GPU!)
    std::vector<int32_t> preds(seq_q, 0);
    if (seq_q <= 16u) {
        Status b0 = devs[0]->op_argmax_batch_launch(devs[0]->default_stream(), *scratch_for(*devs[0]).logits, seq_q, tp_vocab_counts_[0]);
        Status b1 = b0 ? devs[1]->op_argmax_batch_launch(devs[1]->default_stream(), *scratch_for(*devs[1]).logits, seq_q, tp_vocab_counts_[1]) : b0;
        if (b0 && b1) {
            int32_t ids0[16], ids1[16];
            float vals0[16], vals1[16];
            if (!(st = devs[0]->op_argmax_batch_read(devs[0]->default_stream(), seq_q, ids0, vals0))) return st;
            if (!(st = devs[1]->op_argmax_batch_read(devs[1]->default_stream(), seq_q, ids1, vals1))) return st;
            for (uint32_t t = 0u; t < seq_q; ++t) {
                preds[t] = (vals1[t] > vals0[t]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + ids1[t])
                                                 : (static_cast<int32_t>(tp_vocab_starts_[0]) + ids0[t]);
            }
            return preds;
        }
    }
    for (uint32_t t = 0u; t < seq_q; ++t) {
        int32_t idx[2] = {0, 0};
        float val[2] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        for (int r = 0; r < 2; ++r) {
            Device& d = *devs[r];
            auto& sc = scratch_for(d);
            const uint32_t vc = tp_vocab_counts_[r];
            if (seq_q == 1u) {
                auto id_or = d.op_argmax(d.default_stream(), *sc.logits, vc);
                if (!id_or) return id_or.status();
                idx[r] = *id_or;
                if (!(st = d.copy_from_device(&val[r], *sc.logits,
                                              static_cast<std::size_t>(idx[r]) * sizeof(float), sizeof(float)))) return st;
            } else {
                const std::size_t row_b = static_cast<std::size_t>(vc) * sizeof(float);
                auto row_buf = ensure_scratch(d, mtp_.scratch_e[r], row_b);
                if (!row_buf) return row_buf.status();
                if (!(st = d.copy_buffer(d.default_stream(), *sc.logits, static_cast<std::size_t>(t) * row_b,
                                         **row_buf, 0, row_b))) return st;
                auto id_or = d.op_argmax(d.default_stream(), **row_buf, vc);
                if (!id_or) return id_or.status();
                idx[r] = *id_or;
                if (!(st = d.copy_from_device(&val[r], **row_buf,
                                              static_cast<std::size_t>(idx[r]) * sizeof(float), sizeof(float)))) return st;
            }
        }
        preds[t] = (val[1] > val[0]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + idx[1])
                                     : (static_cast<int32_t>(tp_vocab_starts_[0]) + idx[0]);
    }
    return preds;
}

// ============================================================================
// 5. Execute 1 TP=2 MTP Block (Prefill / History / Draft Round)
// ============================================================================
Status TransformerModel::mtp_run_block_tp2(std::span<const int32_t> next_tokens,
                                           const Buffer& h0_in, const Buffer& h1_in,
                                           uint32_t kv_pos, bool compute_last_logits,
                                           BufferPtr& out_h0, BufferPtr& out_h1,
                                           int32_t* out_argmax_tok,
                                           bool pre_uploaded_emb,
                                           bool skip_argmax_read) {
    const uint32_t seq_q = static_cast<uint32_t>(next_tokens.size());
    if (seq_q == 0u || mtp_.kind == MtpKind::None) return Status::ok();
    if (kv_pos + seq_q > mtp_.max_seq_len) {
        return Status::invalid_argument("MTP KV cache length exceeded");
    }

    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    Stream* streams[2] = {&devs[0]->default_stream(), &devs[1]->default_stream()};
    DeviceScratch* scs[2] = {&scratch_for(*devs[0]), &scratch_for(*devs[1])};
    const Buffer* h_ins[2] = {&h0_in, &h1_in};

    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = (mtp_.kind == MtpKind::Qwen4Hc) ? cfg_.hc_count : 1u;
    const uint32_t stream_dim = HC * H;
    const std::size_t h_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);
    const std::size_t stream_bytes = static_cast<std::size_t>(seq_q) * stream_dim * sizeof(float);
    const uint32_t seq_kv = kv_pos + seq_q;
    Status st = Status::ok();

    // ---- 5a. Embed next_tokens onto GPU0 (& GPU1 if needed) ----
    BufferPtr emb_b[2];
    const int n_emb_ranks = (mtp_.kind == MtpKind::NemoChonkMl5) ? 1 : 2;
    if (host_tok_embd_.valid()) {
        if (pre_uploaded_emb) {
            for (int r = 0; r < n_emb_ranks; ++r) {
                auto eb = ensure_scratch(*devs[r], mtp_.scratch_a[r], h_bytes);
                if (!eb) return eb.status();
                emb_b[r] = *eb;
            }
        } else {
            std::vector<float> emb_host(static_cast<std::size_t>(seq_q) * H, 0.0f);
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            for (uint32_t t = 0; t < seq_q; ++t) {
                const int32_t tid = next_tokens[t];
                float* dst = emb_host.data() + static_cast<std::size_t>(t) * H;
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                    const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                    if (escale != 1.0f) {
                        for (uint32_t d = 0; d < H; ++d) dst[d] *= escale;
                    }
                }
            }
            for (int r = 0; r < n_emb_ranks; ++r) {
                auto eb = ensure_scratch(*devs[r], mtp_.scratch_a[r], h_bytes);
                if (!eb) return eb.status();
                if (!(st = devs[r]->copy_to_device(**eb, 0, emb_host.data(), h_bytes))) return st;
                emb_b[r] = *eb;
            }
        }
    } else {
        for (int r = 0; r < n_emb_ranks; ++r) {
            const WeightBuf& te = (r == 0) ? token_embd_ : (tp_peer_token_embd_.buf ? tp_peer_token_embd_ : token_embd_);
            auto id_b = ensure_scratch(*devs[r], scs[r]->ids, static_cast<std::size_t>(seq_q) * sizeof(int32_t));
            auto eb   = ensure_scratch(*devs[r], mtp_.scratch_a[r], h_bytes);
            if (!id_b || !eb) return Status::out_of_memory("MTP embed scratch failed");
            if (!pre_uploaded_emb) {
                if (!(st = devs[r]->copy_to_device(**id_b, 0, next_tokens.data(),
                                                   static_cast<std::size_t>(seq_q) * sizeof(int32_t)))) return st;
            }
            if (!(st = devs[r]->op_embedding(*streams[r], *te.buf, **id_b, **eb,
                                             {.tokens = seq_q, .hidden_dim = H, .vocab_size = cfg_.vocab_size,
                                              .weight_dtype = te.dtype, .scale = te.tensor_scale * cfg_.embedding_scale}))) return st;
            emb_b[r] = *eb;
        }
    }

    // ---- 5b. MTP Entry Projection ----
    BufferPtr hw[2];
    if (mtp_.kind == MtpKind::Qwen4Hc) {
        // Qwen4 HC MTP entry:
        //   ne = RMSNorm(e; enorm)                [seq_q, H]
        //   nh = flat RMSNorm(h_wide; hnorm)      [seq_q, HC*H]
        //   fe = fc_e @ ne                        [seq_q, H]
        //   hw[t, c, :] = fc_h @ nh[t, c, :] + fe[t, :]   (replicated on GPU0 & GPU1!)
        for (int r = 0; r < 2; ++r) {
            auto ne_b = ensure_scratch(*devs[r], mtp_.scratch_b[r], h_bytes);
            auto fe_b = ensure_scratch(*devs[r], scs[r]->post_norm, h_bytes);
            auto nh_b = ensure_scratch(*devs[r], mtp_.scratch_c[r], stream_bytes);
            auto hw_b = ensure_scratch(*devs[r], mtp_.scratch_d[r], stream_bytes);
            if (!ne_b || !fe_b || !nh_b || !hw_b) return Status::out_of_memory("Qwen4 MTP entry scratch failed");

            if (!(st = devs[r]->op_rmsnorm(*streams[r], *emb_b[r], *mtp_.enorm[r].buf, **ne_b,
                                           {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
            if (!(st = devs[r]->op_rmsnorm(*streams[r], *h_ins[r], *mtp_.hnorm[r].buf, **nh_b,
                                           {.rows = seq_q, .cols = stream_dim, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return st;
            if (!(st = devs[r]->op_gemm(*streams[r], **ne_b, *mtp_.fc_e[r].buf, **fe_b,
                                        {.M = seq_q, .N = H, .K = H, .trans_b = true, .b_dtype = mtp_.fc_e[r].dtype}))) return st;
            // All seq_q * HC sub-streams in ONE batched GEMM!
            if (!(st = devs[r]->op_gemm(*streams[r], **nh_b, *mtp_.fc_h[r].buf, **hw_b,
                                        {.M = seq_q * HC, .N = H, .K = H, .trans_b = true, .b_dtype = mtp_.fc_h[r].dtype}))) return st;
            // Broadcast-add fe[t, :] into hw[t, c, :] for c = 0..HC-1
            if (seq_q == 1u) {
                if (!(st = devs[r]->op_bias_add(*streams[r], **fe_b, **hw_b, {.rows = HC, .cols = H}))) return st;
            } else {
                // Tile fe [seq_q, H] -> [seq_q, HC, H] in nh_b (dead now!) and op_add!
                const std::size_t row_b = static_cast<std::size_t>(H) * sizeof(float);
                for (uint32_t t = 0u; t < seq_q; ++t) {
                    for (uint32_t c = 0u; c < HC; ++c) {
                        if (!(st = devs[r]->copy_buffer(*streams[r], **fe_b, t * row_b,
                                                        **nh_b, (static_cast<std::size_t>(t) * HC + c) * row_b, row_b))) return st;
                    }
                }
                if (!(st = devs[r]->op_add(*streams[r], **hw_b, **nh_b, **hw_b, {.count = seq_q * stream_dim}))) return st;
            }
            hw[r] = *hw_b;
        }
    } else {
        // NemoChonk ML5 MTP entry:
        //   GPU0: x0_part0 = fc_e @ RMSNorm(e; enorm)
        //   GPU1: x0_part1 = fc_h @ RMSNorm(h; hnorm)
        //   P2P AllReduce -> x0 on BOTH GPUs!
        auto ne0 = ensure_scratch(*devs[0], mtp_.scratch_b[0], h_bytes);
        auto nh1 = ensure_scratch(*devs[1], mtp_.scratch_b[1], h_bytes);
        auto x0_0 = ensure_scratch(*devs[0], mtp_.scratch_d[0], h_bytes);
        auto x0_1 = ensure_scratch(*devs[1], mtp_.scratch_d[1], h_bytes);
        if (!ne0 || !nh1 || !x0_0 || !x0_1) return Status::out_of_memory("NemoChonk MTP entry scratch failed");

        if (!(st = devs[0]->op_rmsnorm(*streams[0], *emb_b[0], *mtp_.enorm[0].buf, **ne0,
                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
        if (!(st = devs[1]->op_rmsnorm(*streams[1], *h_ins[1], *mtp_.hnorm[1].buf, **nh1,
                                       {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
        if (!(st = devs[0]->op_gemm(*streams[0], **ne0, *mtp_.fc_e[0].buf, **x0_0,
                                    {.M = seq_q, .N = H, .K = H, .trans_b = true, .b_dtype = mtp_.fc_e[0].dtype}))) return st;
        if (!(st = devs[1]->op_gemm(*streams[1], **nh1, *mtp_.fc_h[1].buf, **x0_1,
                                    {.M = seq_q, .N = H, .K = H, .trans_b = true, .b_dtype = mtp_.fc_h[1].dtype}))) return st;
        std::vector<Buffer*> ar_x0 = {x0_0->get(), x0_1->get()};
        if (!(st = tp_full_comm_->all_reduce_sum(ar_x0, seq_q * H))) return st;
        hw[0] = *x0_0;
        hw[1] = *x0_1;
    }

    // ---- 5c. Pre-Attention Norm / HC Read + Head-Split Attention ----
    BufferPtr norm_b[2], attn_hc_inj[2], proj_out[2];
    for (int r = 0; r < 2; ++r) {
        auto& lw = mtp_.layer[r];
        auto nb = ensure_scratch(*devs[r], scs[r]->norm, h_bytes);
        auto po = ensure_scratch(*devs[r], scs[r]->proj_out, h_bytes);
        if (!nb || !po) return Status::out_of_memory("MTP attn scratch failed");
        norm_b[r] = *nb;
        proj_out[r] = *po;
        if (mtp_.kind == MtpKind::Qwen4Hc) {
            auto inj = ensure_scratch(*devs[r], scs[r]->hc_inj, static_cast<std::size_t>(seq_q) * HC * sizeof(float));
            if (!inj) return inj.status();
            attn_hc_inj[r] = *inj;
            if (!(st = run_hc_read(*devs[r], *hw[r], lw.hc_attn, *norm_b[r], attn_hc_inj[r].get(), seq_q))) return st;
        } else {
            if (!(st = devs[r]->op_rmsnorm(*streams[r], *hw[r], *lw.attn_norm.buf, *norm_b[r],
                                           {.rows = seq_q, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
        }
    }

    for (int r = 0; r < 2; ++r) {
        auto& lw = mtp_.layer[r];
        const uint32_t sq_h = lw.tp_num_q_heads;
        const uint32_t skv_h = lw.tp_num_kv_heads;
        const uint32_t sq_dim = sq_h * cfg_.head_dim;
        const uint32_t skv_dim = skv_h * cfg_.head_dim;
        auto qb = ensure_scratch(*devs[r], scs[r]->q, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
        auto kb = ensure_scratch(*devs[r], scs[r]->k, static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float));
        auto vb = ensure_scratch(*devs[r], scs[r]->v, static_cast<std::size_t>(seq_q) * skv_dim * sizeof(float));
        if (!qb || !kb || !vb) return Status::out_of_memory("MTP QKV scratch failed");

        bool qkv_multi_done = false;
        if (lw.attn_has_output_gate) {
            auto qgb = ensure_scratch(*devs[r], scs[r]->qg, static_cast<std::size_t>(seq_q) * 2u * sq_dim * sizeof(float));
            auto qgate = ensure_scratch(*devs[r], scs[r]->q_gate, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
            if (!qgb || !qgate) return Status::out_of_memory("MTP Q-gate scratch failed");
            if (seq_q <= 6u && lw.wq.dtype == DType::Q8_0 && lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                const Device::GemmMultiOut mouts[3] = {
                    {lw.wq.buf.get(), qgb->get(), 2u * sq_dim, 0u, 2u * sq_dim, DType::Q8_0, 1.0f, 0.0f},
                    {lw.wk.buf.get(), kb->get(),  skv_dim,     0u, skv_dim,     DType::Q8_0, 1.0f, 0.0f},
                    {lw.wv.buf.get(), vb->get(),  skv_dim,     0u, skv_dim,     DType::Q8_0, 1.0f, 0.0f},
                };
                if (devs[r]->op_gemm_multi(*streams[r], *norm_b[r], mouts, 3u, seq_q, H).is_ok()) {
                    qkv_multi_done = true;
                }
            }
            if (!qkv_multi_done) {
                if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wq.buf, **qgb,
                                            {.M = seq_q, .N = 2u * sq_dim, .K = H, .trans_b = true, .b_dtype = lw.wq.dtype}))) return st;
            }
            if (!(st = devs[r]->op_q_gate_split(*streams[r], **qgb, **qb, **qgate,
                                                {.tokens = seq_q, .n_heads = sq_h, .head_dim = cfg_.head_dim}))) return st;
        } else {
            if (seq_q <= 6u && lw.wq.dtype == DType::Q8_0 && lw.wk.dtype == DType::Q8_0 && lw.wv.dtype == DType::Q8_0) {
                const Device::GemmMultiOut mouts[3] = {
                    {lw.wq.buf.get(), qb->get(), sq_dim,  0u, sq_dim,  DType::Q8_0, 1.0f, 0.0f},
                    {lw.wk.buf.get(), kb->get(), skv_dim, 0u, skv_dim, DType::Q8_0, 1.0f, 0.0f},
                    {lw.wv.buf.get(), vb->get(), skv_dim, 0u, skv_dim, DType::Q8_0, 1.0f, 0.0f},
                };
                if (devs[r]->op_gemm_multi(*streams[r], *norm_b[r], mouts, 3u, seq_q, H).is_ok()) {
                    qkv_multi_done = true;
                }
            }
            if (!qkv_multi_done) {
                if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wq.buf, **qb,
                                            {.M = seq_q, .N = sq_dim, .K = H, .trans_b = true, .b_dtype = lw.wq.dtype}))) return st;
            }
        }
        if (!qkv_multi_done) {
            if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wk.buf, **kb,
                                        {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .b_dtype = lw.wk.dtype, .reuse_a_preq = true}))) return st;
            if (!(st = devs[r]->op_gemm(*streams[r], *norm_b[r], *lw.wv.buf, **vb,
                                        {.M = seq_q, .N = skv_dim, .K = H, .trans_b = true, .b_dtype = lw.wv.dtype, .reuse_a_preq = true}))) return st;
        }

        bool fused_qk_kv = false;
        if (mtp_.kind == MtpKind::Qwen4Hc) {
            const QkNormRopeParams qkrp{
                .tokens = seq_q, .n_q_heads = sq_h, .n_kv_heads = skv_h,
                .head_dim = cfg_.head_dim, .pos_offset = kv_pos,
                .theta = cfg_.rope_theta, .eps = cfg_.rms_norm_eps,
                .neox_style = cfg_.rope_neox, .add_one = cfg_.rms_norm_add_one,
                .rope_dim = cfg_.rope_dim};
            Status fk = devs[r]->op_qk_norm_rope_kv_store(
                *streams[r], **qb, **kb, **vb,
                lw.q_norm.buf.get(), lw.k_norm.buf.get(),
                *mtp_.kv_k[r], *mtp_.kv_v[r], qkrp, kv_cache_.kv_dtype());
            if (fk.is_ok()) {
                fused_qk_kv = true;
            } else {
                if (!(st = devs[r]->op_qk_norm_rope(*streams[r], **qb, **kb, lw.q_norm.buf.get(), lw.k_norm.buf.get(), qkrp))) return st;
            }
        }
        if (!fused_qk_kv) {
            if (!(st = devs[r]->op_kv_store(*streams[r], **kb, **vb, *mtp_.kv_k[r], *mtp_.kv_v[r],
                                            {.seq_q = seq_q, .n_kv_heads = skv_h, .head_dim = cfg_.head_dim,
                                             .dst_pos_offset = kv_pos, .kv_dtype = kv_cache_.kv_dtype()}))) return st;
        }

        auto ao = ensure_scratch(*devs[r], scs[r]->attn_out, static_cast<std::size_t>(seq_q) * sq_dim * sizeof(float));
        if (!ao) return ao.status();
        const bool gqa_inline_gate = (lw.attn_has_output_gate && seq_q <= 8u &&
                                      skv_h > 0u && (sq_h % skv_h) == 0u &&
                                      (sq_h / skv_h) >= 2u && (sq_h / skv_h) <= 16u &&
                                      (cfg_.head_dim == 64u || cfg_.head_dim == 128u || cfg_.head_dim == 256u));
        const bool emit_ao_q8 = (!(compute_last_logits && seq_q > 1u) && seq_q <= 6u &&
                                 lw.wo.dtype == DType::Q8_0 && (cfg_.head_dim & 31u) == 0u);
        if (!(st = devs[r]->op_attention(*streams[r], **qb, *mtp_.kv_k[r], *mtp_.kv_v[r], **ao,
                                         {.seq_q = seq_q, .seq_kv = seq_kv,
                                          .n_heads = sq_h, .n_kv_heads = skv_h,
                                          .head_dim = cfg_.head_dim, .pos_offset = kv_pos,
                                          .scale = 0.0f, .causal = true,
                                          .sliding_window = 0u,
                                          .logit_softcap = cfg_.attn_logit_softcapping,
                                          .kv_dtype = kv_cache_.kv_dtype(),
                                          .out_gate = gqa_inline_gate ? scs[r]->q_gate.get() : nullptr,
                                          .emit_q8_preq = emit_ao_q8}))) return st;
        if (lw.attn_has_output_gate && !gqa_inline_gate) {
            if (!(st = devs[r]->op_sigmoid_mul(*streams[r], *scs[r]->q_gate, **ao,
                                               {.rows = seq_q, .cols = sq_dim, .scalar_gate = false}))) return st;
        }
        // When compute_last_logits && seq_q > 1, KV cache already stored all seq_q rows;
        // slice ONLY the final proposal row so wo + AR + HC + MoE + shexp + AR run at M=1 (4x faster Round 0!).
        if (compute_last_logits && seq_q > 1u) {
            const std::size_t ao_row_b = static_cast<std::size_t>(sq_dim) * sizeof(float);
            const std::size_t hw_row_b = static_cast<std::size_t>(stream_dim) * sizeof(float);
            auto ao1 = ensure_scratch(*devs[r], mtp_.scratch_e[r], std::max(ao_row_b, hw_row_b));
            if (!ao1) return ao1.status();
            if (!(st = devs[r]->copy_buffer(*streams[r], **ao, static_cast<std::size_t>(seq_q - 1u) * ao_row_b, **ao1, 0, ao_row_b))) return st;
            if (!(st = devs[r]->op_gemm(*streams[r], **ao1, *lw.wo.buf, *proj_out[r],
                                        {.M = 1u, .N = H, .K = sq_dim, .trans_b = true, .b_dtype = lw.wo.dtype}))) return st;
            // Shift final row of hw[r] (and attn_hc_inj[r] if Qwen4) to index 0!
            if (!(st = devs[r]->copy_buffer(*streams[r], *hw[r], static_cast<std::size_t>(seq_q - 1u) * hw_row_b, **ao1, 0, hw_row_b))) return st;
            if (!(st = devs[r]->copy_buffer(*streams[r], **ao1, 0, *hw[r], 0, hw_row_b))) return st;
            if (mtp_.kind == MtpKind::Qwen4Hc && attn_hc_inj[r]) {
                const std::size_t inj_row_b = static_cast<std::size_t>(HC) * sizeof(float);
                if (!(st = devs[r]->copy_buffer(*streams[r], *attn_hc_inj[r], static_cast<std::size_t>(seq_q - 1u) * inj_row_b, **ao1, 0, inj_row_b))) return st;
                if (!(st = devs[r]->copy_buffer(*streams[r], **ao1, 0, *attn_hc_inj[r], 0, inj_row_b))) return st;
            }
        } else {
            if (!(st = devs[r]->op_gemm(*streams[r], **ao, *lw.wo.buf, *proj_out[r],
                                        {.M = seq_q, .N = H, .K = sq_dim, .trans_b = true, .b_dtype = lw.wo.dtype, .reuse_a_preq = emit_ao_q8}))) return st;
        }
    }

    const uint32_t post_m = (compute_last_logits && seq_q > 1u) ? 1u : seq_q;
    const std::size_t post_h_bytes = static_cast<std::size_t>(post_m) * H * sizeof(float);
    bool fused_attn_hc_done = false;
    if (mtp_.kind == MtpKind::Qwen4Hc && post_m <= 8u && mtp_.layer[0].hc_ffn.norm.buf != nullptr) {
        if (devs[0]->op_allreduce_hc_write_norm_q8_peer_pair(
                *devs[1], *proj_out[0], *proj_out[1], *hw[0], *hw[1],
                *attn_hc_inj[0], *attn_hc_inj[1],
                *mtp_.layer[0].hc_ffn.norm.buf, *mtp_.layer[1].hc_ffn.norm.buf,
                post_m, H, HC, cfg_.rms_norm_eps, cfg_.rms_norm_add_one).is_ok()) {
            fused_attn_hc_done = true;
        }
    }
    if (!fused_attn_hc_done) {
        std::vector<Buffer*> ar_att = {proj_out[0].get(), proj_out[1].get()};
        if (!(st = tp_full_comm_->all_reduce_sum(ar_att, post_m * H))) return st;
    }

    // ---- 5d. Post-Attention Residual / HC Write + Pre-FFN Norm ----
    BufferPtr r1[2], ffn_norm_b[2], shortcut_b[2], ffn_hc_inj[2];
    for (int r = 0; r < 2; ++r) {
        auto& lw = mtp_.layer[r];
        auto fnb = ensure_scratch(*devs[r], scs[r]->norm, post_h_bytes);
        if (!fnb) return fnb.status();
        ffn_norm_b[r] = *fnb;

        if (mtp_.kind == MtpKind::Qwen4Hc) {
            if (!fused_attn_hc_done) {
                if (!(st = run_hc_write(*devs[r], *proj_out[r], *attn_hc_inj[r], *hw[r], post_m))) return st;
            }
            auto finj = ensure_scratch(*devs[r], scs[r]->hc_inj, static_cast<std::size_t>(post_m) * HC * sizeof(float));
            if (!finj) return finj.status();
            ffn_hc_inj[r] = *finj;
            if (!(st = run_hc_read(*devs[r], *hw[r], lw.hc_ffn, *ffn_norm_b[r], ffn_hc_inj[r].get(), post_m))) return st;
        } else {
            // NemoChonk ML5 MTP:
            //   r1 = x0 + a; ffn_norm = RMSNorm(r1; ffn_norm) [fused op_add_rmsnorm!]
            //   shortcut = RMSNorm(x0; shortcut_moe_pre_norm)
            auto r1b = ensure_scratch(*devs[r], mtp_.scratch_c[r], post_h_bytes);
            auto scb = ensure_scratch(*devs[r], scs[r]->post_norm, post_h_bytes);
            if (!r1b || !scb) return Status::out_of_memory("NemoChonk MTP join scratch failed");
            if (!(st = devs[r]->op_add_rmsnorm(*streams[r], *hw[r], *proj_out[r], *lw.ffn_norm.buf, **r1b, *ffn_norm_b[r],
                                               {.rows = post_m, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (!(st = devs[r]->op_rmsnorm(*streams[r], *hw[r], *lw.ffn_pre_exp_norm.buf, **scb,
                                           {.rows = post_m, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            r1[r] = *r1b;
            shortcut_b[r] = *scb;
        }
    }

    // ---- 5e. 100%-VRAM TP=2 MoE + Shared Expert ----
    const uint32_t E = cfg_.num_experts;
    const uint32_t K_top = cfg_.num_experts_per_tok;
    const bool is_latent = (mtp_.kind == MtpKind::NemoChonkMl5 && cfg_.moe_latent_size > 0u);
    const uint32_t exp_dim = is_latent ? cfg_.moe_latent_size : H;
    const std::size_t exp_bytes_tok = static_cast<std::size_t>(post_m) * exp_dim * sizeof(float);

    BufferPtr moe_out[2], lat_out[2], shexp_out[2];
    bool mtp_shexp_aux[2] = {false, false};
    for (int r = 0; r < 2; ++r) {
        auto& lw = mtp_.layer[r];
        auto rl = ensure_scratch(*devs[r], scs[r]->moe_logits, static_cast<std::size_t>(post_m) * E * sizeof(float));
        auto mo = ensure_scratch(*devs[r], scs[r]->moe_out, post_h_bytes);
        if (!rl || !mo) return Status::out_of_memory("MTP MoE scratch failed");
        moe_out[r] = *mo;
        const Buffer& routed_in = shortcut_b[r] ? *shortcut_b[r] : *ffn_norm_b[r];
        if (!(st = devs[r]->op_gemm(*streams[r], routed_in, *lw.moe_router.buf, **rl,
                                    {.M = post_m, .N = E, .K = H, .trans_b = true, .b_dtype = lw.moe_router.dtype}))) return st;

        if (is_latent) {
            auto li = ensure_scratch(*devs[r], scs[r]->moe_latent, exp_bytes_tok);
            auto lo = ensure_scratch(*devs[r], scs[r]->moe_latent_out, exp_bytes_tok);
            if (!li || !lo) return Status::out_of_memory("MTP latent scratch failed");
            lat_out[r] = *lo;
            if (!(st = devs[r]->op_gemm(*streams[r], routed_in, *lw.moe_latent_down.buf, **li,
                                        {.M = post_m, .N = exp_dim, .K = H, .trans_b = true, .b_dtype = lw.moe_latent_down.dtype,
                                         .reuse_a_preq = (lw.moe_router.dtype == lw.moe_latent_down.dtype)}))) return st;

            const MoeFusedParams mp{
                .M = post_m, .H = exp_dim, .FF = lw.layer_moe_ffn_dim, .num_experts = E, .top_k = K_top,
                .norm_topk_prob = cfg_.norm_topk_prob, .gelu = false,
                .gate_dtype = lw.moe_up_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                .non_gated = true, .relu_clamp = cfg_.relu_clamp,
                .sigmoid_gating = cfg_.expert_gating_sigmoid,
                .router_bias_on_logits = cfg_.router_bias_on_logits,
                .weights_scale = cfg_.expert_weights_scale,
                .split_mxfp4 = lw.moe_split_mxfp4,
            };
            // 2-stream overlap for NemoChonk MTP: fork aux_stream before MoE, run MoE on streams[r] first,
            // run shexp_up->relu_clamp_sqr->shexp_down on aux_stream concurrently with MoE + P2P AR+RMSNorm!
            const uint32_t sff = lw.tp_shexp_ffn_dim;
            const std::size_t sff_b = static_cast<std::size_t>(post_m) * sff * sizeof(float);
            auto su = ensure_scratch(*devs[r], scs[r]->shexp_up, sff_b);
            auto sa = ensure_scratch(*devs[r], scs[r]->shexp_act, sff_b);
            auto so = ensure_scratch(*devs[r], scs[r]->shexp_out, post_h_bytes);
            if (!su || !sa || !so) return Status::out_of_memory("MTP shexp scratch failed");
            shexp_out[r] = *so;
            Stream* sh_stream = streams[r];
            if (post_m <= 8u && devs[r]->aux_stream() && devs[r]->fork_aux_stream().is_ok()) {
                sh_stream = devs[r]->aux_stream();
                mtp_shexp_aux[r] = true;
            }
            if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], **li, **rl,
                                                 *lw.moe_up_exps.buf, *lw.moe_up_exps.buf,
                                                 *lw.moe_down_exps.buf, *lat_out[r], mp,
                                                 nullptr, nullptr, nullptr, nullptr,
                                                 lw.moe_exp_probs_b.buf.get()))) return st;

            if (!(st = devs[r]->op_gemm(*sh_stream, *ffn_norm_b[r], *lw.shexp_up.buf, **su,
                                        {.M = post_m, .N = sff, .K = H, .trans_b = true, .b_dtype = lw.shexp_up.dtype}))) return st;
            if (mtp_shexp_aux[r]) {
                if (!(st = devs[r]->op_relu_clamp_sqr(*sh_stream, **su, **sa, post_m * sff, cfg_.relu_clamp))) return st;
            } else {
                if (!(st = run_relu_clamp_sqr(*devs[r], **su, **sa, post_m * sff))) return st;
            }
            if (!(st = devs[r]->op_gemm(*sh_stream, **sa, *lw.shexp_down.buf, *shexp_out[r],
                                        {.M = post_m, .N = H, .K = sff, .trans_b = true, .b_dtype = lw.shexp_down.dtype}))) return st;
        } else {
            // Qwen4 gated MoE + gated shexp
            const uint32_t sff = lw.tp_shexp_ffn_dim;
            const bool can_fuse_sh = (post_m == 1u) && lw.shexp_gate.buf && lw.shexp_up.buf && lw.shexp_down.buf &&
                                     lw.shexp_gate.dtype == DType::Q8_0 && lw.shexp_up.dtype == DType::Q8_0 && lw.shexp_down.dtype == DType::Q8_0 &&
                                     sff > 0u && sff <= 1024u && (sff & 31u) == 0u;
            if (can_fuse_sh) {
                const MoeFusedParams mp{
                    .M = post_m, .H = H, .FF = lw.layer_moe_ffn_dim, .num_experts = E, .top_k = K_top,
                    .norm_topk_prob = cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                    .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                    .shexp_ff = sff, .shexp_dtype = lw.shexp_gate.dtype,
                };
                if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *ffn_norm_b[r], **rl,
                                                     *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                     *lw.moe_down_exps.buf, *moe_out[r], mp,
                                                     lw.shexp_gate.buf.get(), lw.shexp_up.buf.get(),
                                                     lw.shexp_down.buf.get(), lw.shexp_gate_inp.buf.get()))) return st;
            } else {
                const MoeFusedParams mp{
                    .M = post_m, .H = H, .FF = lw.layer_moe_ffn_dim, .num_experts = E, .top_k = K_top,
                    .norm_topk_prob = cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                    .gate_dtype = lw.moe_gate_exps.dtype, .up_dtype = lw.moe_up_exps.dtype, .down_dtype = lw.moe_down_exps.dtype,
                };
                if (!(st = devs[r]->op_moe_fused_ffn(*streams[r], *ffn_norm_b[r], **rl,
                                                     *lw.moe_gate_exps.buf, *lw.moe_up_exps.buf,
                                                     *lw.moe_down_exps.buf, *moe_out[r], mp))) return st;
                if (lw.shexp_gate.buf && lw.shexp_up.buf && lw.shexp_down.buf && sff > 0u) {
                    const std::size_t sff_b = static_cast<std::size_t>(post_m) * sff * sizeof(float);
                    auto sg = ensure_scratch(*devs[r], scs[r]->shexp_gate, sff_b);
                    auto su = ensure_scratch(*devs[r], scs[r]->shexp_up, sff_b);
                    auto sa = ensure_scratch(*devs[r], scs[r]->shexp_act, sff_b);
                    auto so = ensure_scratch(*devs[r], scs[r]->shexp_out, post_h_bytes);
                    if (!sg || !su || !sa || !so) return Status::out_of_memory("MTP Qwen4 shexp scratch failed");
                    if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_gate.buf, **sg,
                                                {.M = post_m, .N = sff, .K = H, .trans_b = true, .b_dtype = lw.shexp_gate.dtype}))) return st;
                    if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_up.buf, **su,
                                                {.M = post_m, .N = sff, .K = H, .trans_b = true, .b_dtype = lw.shexp_up.dtype}))) return st;
                    if (!(st = devs[r]->op_silu_mul(*streams[r], **sg, **su, **sa, {.count = post_m * sff, .gelu = cfg_.use_gelu}))) return st;
                    if (!(st = devs[r]->op_gemm(*streams[r], **sa, *lw.shexp_down.buf, **so,
                                                {.M = post_m, .N = H, .K = sff, .trans_b = true, .b_dtype = lw.shexp_down.dtype}))) return st;
                    if (lw.shexp_gate_inp.buf) {
                        auto scg = ensure_scratch(*devs[r], scs[r]->shexp_sg, static_cast<std::size_t>(post_m) * sizeof(float));
                        if (!scg) return scg.status();
                        if (!(st = devs[r]->op_gemm(*streams[r], *ffn_norm_b[r], *lw.shexp_gate_inp.buf, **scg,
                                                    {.M = post_m, .N = 1u, .K = H, .trans_b = true, .b_dtype = lw.shexp_gate_inp.dtype}))) return st;
                        if (!(st = devs[r]->op_sigmoid_mul(*streams[r], **scg, **so, {.rows = post_m, .cols = H, .scalar_gate = true}))) return st;
                    }
                    if (!(st = devs[r]->op_add(*streams[r], *moe_out[r], **so, *moe_out[r], {.count = post_m * H}))) return st;
                }
            }
        }
    }

    if (is_latent) {
        bool lat_fused = false;
        BufferPtr ln_b[2];
        if (mtp_.layer[0].moe_routed_norm.buf && mtp_.layer[1].moe_routed_norm.buf && post_m <= 8u) {
            auto ln0 = ensure_scratch(*devs[0], scs[0]->moe_latent_norm, exp_bytes_tok);
            auto ln1 = ensure_scratch(*devs[1], scs[1]->moe_latent_norm, exp_bytes_tok);
            if (ln0 && ln1 && devs[0]->op_allreduce_rmsnorm_q8_peer_pair(
                    *devs[1], *lat_out[0], *lat_out[1],
                    *mtp_.layer[0].moe_routed_norm.buf, *mtp_.layer[1].moe_routed_norm.buf,
                    **ln0, **ln1, post_m, exp_dim, cfg_.rms_norm_eps, false, true).is_ok()) {
                lat_fused = true;
                ln_b[0] = *ln0;
                ln_b[1] = *ln1;
            }
        }
        if (!lat_fused) {
            std::vector<Buffer*> lat_ar = {lat_out[0].get(), lat_out[1].get()};
            if (!(st = tp_full_comm_->all_reduce_sum(lat_ar, post_m * exp_dim))) return st;
            for (int r = 0; r < 2; ++r) {
                if (mtp_.layer[r].moe_routed_norm.buf) {
                    auto lnr = ensure_scratch(*devs[r], scs[r]->moe_latent_norm, exp_bytes_tok);
                    if (!lnr) return lnr.status();
                    if (!(st = devs[r]->op_rmsnorm(*streams[r], *lat_out[r], *mtp_.layer[r].moe_routed_norm.buf, **lnr,
                                                   {.rows = post_m, .cols = exp_dim, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
                    ln_b[r] = *lnr;
                }
            }
        }
        const uint32_t h_half = H / 2u;
        const uint32_t h_offs[2] = {0u, h_half};
        const uint32_t h_cnts[2] = {h_half, H - h_half};
        for (int r = 0; r < 2; ++r) {
            if (mtp_shexp_aux[r]) {
                if (!(st = devs[r]->join_aux_stream())) return st;
                mtp_shexp_aux[r] = false;
            }
            auto& lw = mtp_.layer[r];
            const Buffer& lu_in = ln_b[r] ? *ln_b[r] : *lat_out[r];
            const Device::GemmMultiOut lu_out{lw.moe_latent_up.buf.get(), shexp_out[r].get(),
                                              h_cnts[r], h_offs[r], H, lw.moe_latent_up.dtype, 1.0f, 1.0f};
            if (!(post_m <= 6u && lw.moe_latent_up.dtype == DType::Q8_0 &&
                  devs[r]->op_gemm_multi(*streams[r], lu_in, &lu_out, 1u, post_m, exp_dim).is_ok())) {
                if (!(st = devs[r]->op_gemm(*streams[r], lu_in, *lw.moe_latent_up.buf, *moe_out[r],
                                            {.M = post_m, .N = h_cnts[r], .K = exp_dim, .trans_b = true, .b_dtype = lw.moe_latent_up.dtype, .reuse_a_preq = lat_fused}))) return st;
                if (!(st = devs[r]->op_add(*streams[r], *shexp_out[r], *moe_out[r], *shexp_out[r],
                                           {.count = post_m * h_cnts[r], .dst_stride = H, .src_stride = h_cnts[r], .dst_col_off = h_offs[r]}))) return st;
            }
            moe_out[r] = shexp_out[r];
        }
    }

    const std::size_t one_state_bytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
    for (int r = 0; r < 2; ++r) {
        auto cb = ensure_scratch(*devs[r], mtp_.carry_h[r], one_state_bytes);
        if (!cb) return cb.status();
    }

    bool fused_ffn_hc_done = false;
    if (mtp_.kind == MtpKind::Qwen4Hc && post_m == 1u && compute_last_logits &&
        (out_argmax_tok || skip_argmax_read) && mtp_.head_hc[0].norm.buf != nullptr) {
        if (devs[0]->op_allreduce_hc_write_norm_q8_peer_pair(
                *devs[1], *moe_out[0], *moe_out[1], *hw[0], *hw[1],
                *ffn_hc_inj[0], *ffn_hc_inj[1],
                *mtp_.head_hc[0].norm.buf, *mtp_.head_hc[1].norm.buf,
                1u, H, HC, cfg_.rms_norm_eps, cfg_.rms_norm_add_one).is_ok()) {
            fused_ffn_hc_done = true;
        }
    }
    if (!fused_ffn_hc_done) {
        std::vector<Buffer*> ar_ffn = {moe_out[0].get(), moe_out[1].get()};
        if (!(st = tp_full_comm_->all_reduce_sum(ar_ffn, post_m * H))) return st;
    }

    // ---- 5f. Final MTP Residual / Output Carry & Optional Draft Token Argmax ----
    bool carry_ready = false;
    for (int r = 0; r < 2; ++r) {
        if (mtp_.kind == MtpKind::Qwen4Hc) {
            if (!fused_ffn_hc_done) {
                if (!(st = run_hc_write(*devs[r], *moe_out[r], *ffn_hc_inj[r], *hw[r], post_m))) return st;
            }
        } else {
            // y = RMSNorm(U + r1; mtp_norm) — write directly into carry_h when post_m == 1 (zero copyBuffer!)
            Buffer& norm_dst = (post_m == 1u) ? *mtp_.carry_h[r] : *hw[r];
            if (!(st = devs[r]->op_add_rmsnorm(*streams[r], *r1[r], *moe_out[r], *mtp_.out_norm[r].buf, *r1[r], norm_dst,
                                               {.rows = post_m, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = false}))) return st;
            if (post_m == 1u) carry_ready = true;
        }
    }

    if (!carry_ready) {
        // Copy last row of hw into persistent carry_h (so next round never aliases scratch_d!)
        // When fused_ffn_hc_done, run_hc_read below consumes *hw[r] to hit hc_norm_ready_, then carry_h gets copy!
        if (!fused_ffn_hc_done) {
            for (int r = 0; r < 2; ++r) {
                if (!(st = devs[r]->copy_buffer(*streams[r], *hw[r], static_cast<std::size_t>(post_m - 1u) * one_state_bytes,
                                                *mtp_.carry_h[r], 0, one_state_bytes))) return st;
            }
        }
    }
    out_h0 = mtp_.carry_h[0];
    out_h1 = mtp_.carry_h[1];
    mtp_.kv_len = seq_kv;

    if (compute_last_logits && (out_argmax_tok || skip_argmax_read)) {
        const std::size_t last_h_b = static_cast<std::size_t>(H) * sizeof(float);
        int32_t idx[2] = {0, 0};
        float val[2] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        bool used_rerank = (mtp_.draft_lm_head[0] && mtp_.draft_lm_head[1]);
        for (int r = 0; r < 2; ++r) {
            Device& d = *devs[r];
            Stream& ds = *streams[r];
            auto& sc = *scs[r];
            const WeightBuf& lmh = (r == 0) ? lm_head_ : tp_peer_lm_head_;
            const Buffer* lm_in = out_h0.get();
            if (mtp_.kind == MtpKind::Qwen4Hc) {
                auto fn = ensure_scratch(d, sc.lm_norm, last_h_b);
                if (!fn) return fn.status();
                Buffer& hc_src = fused_ffn_hc_done ? *hw[r] : *mtp_.carry_h[r];
                if (!(st = run_hc_read(d, hc_src, mtp_.head_hc[r], **fn, nullptr, 1u))) return st;
                if (fused_ffn_hc_done) {
                    if (!(st = d.copy_buffer(ds, *hw[r], 0, *mtp_.carry_h[r], 0, one_state_bytes))) return st;
                }
                lm_in = fn->get();
            } else {
                lm_in = mtp_.carry_h[r].get();
            }
            const uint32_t vc = tp_vocab_counts_[r];
            auto lb = ensure_scratch(d, sc.logits, static_cast<std::size_t>(vc) * sizeof(float));
            if (!lb) return lb.status();
            if (used_rerank) {
                st = mtp_.draft_lm_head_is_u4
                    ? d.op_gemv_u4g64_rerank_argmax_launch(ds, *lm_in, *mtp_.draft_lm_head[r], *lmh.buf, lmh.dtype, **lb, vc, H)
                    : d.op_gemv_u2g64_rerank_argmax_launch(ds, *lm_in, *mtp_.draft_lm_head[r], *lmh.buf, lmh.dtype, **lb, vc, H);
                if (!st) {
                    used_rerank = false;
                    if (!(st = d.op_gemm(ds, *lm_in, *lmh.buf, **lb,
                                         {.M = 1u, .N = vc, .K = H, .trans_b = true, .b_dtype = lmh.dtype}))) return st;
                }
            } else {
                if (!(st = d.op_gemm(ds, *lm_in, *lmh.buf, **lb,
                                     {.M = 1u, .N = vc, .K = H, .trans_b = true, .b_dtype = lmh.dtype}))) return st;
            }
        }
        Status b0 = used_rerank ? Status::ok() : devs[0]->op_argmax_batch_launch(*streams[0], *scs[0]->logits, 1u, tp_vocab_counts_[0]);
        Status b1 = used_rerank ? Status::ok() : (b0 ? devs[1]->op_argmax_batch_launch(*streams[1], *scs[1]->logits, 1u, tp_vocab_counts_[1]) : b0);
        if (skip_argmax_read) {
            if (!b0) return b0;
            if (!b1) return b1;
            return Status::ok();
        }
        if (b0 && b1) {
            if (!(st = devs[0]->op_argmax_batch_read(*streams[0], 1u, &idx[0], &val[0]))) return st;
            if (!(st = devs[1]->op_argmax_batch_read(*streams[1], 1u, &idx[1], &val[1]))) return st;
        } else {
            for (int r = 0; r < 2; ++r) {
                Device& d = *devs[r];
                auto& sc = *scs[r];
                auto id_or = d.op_argmax(d.default_stream(), *sc.logits, tp_vocab_counts_[r]);
                if (!id_or) return id_or.status();
                idx[r] = *id_or;
                if (!(st = d.copy_from_device(&val[r], *sc.logits,
                                              static_cast<std::size_t>(idx[r]) * sizeof(float), sizeof(float)))) return st;
            }
        }
        *out_argmax_tok = (val[1] > val[0]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + idx[1])
                                            : (static_cast<int32_t>(tp_vocab_starts_[0]) + idx[0]);
    }
    return Status::ok();
}

// ============================================================================
// 6. Full Native MTP Speculative Decoding Loop (100% Exact Greedy Equivalence!)
// ============================================================================
StatusOr<std::vector<int32_t>> TransformerModel::generate_mtp_tp2(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    const bool is_greedy = (sampler_cfg.temperature <= 1e-6f);
    Sampler sampler(sampler_cfg);
    std::vector<float> sample_row_logits;
    if (!is_greedy) sample_row_logits.resize(cfg_.vocab_size);
    if (prompt_tokens.empty()) return Status::invalid_argument("generate_mtp_tp2 requires >= 1 prompt token");
    if (mtp_.kind == MtpKind::None || mtp_.depth == 0u) {
        return Status::invalid_argument("MTP not enabled");
    }

    reset_kv();
    mtp_.kv_len = 0u;
    mtp_.stats = {};
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

    Device* devs[2] = {plan_.layers[0].tp_shards[0].device, tp_peer_dev_};
    Stream* streams[2] = {&devs[0]->default_stream(), &devs[1]->default_stream()};
    const uint32_t H = cfg_.hidden_size;
    const uint32_t state_dim = (mtp_.kind == MtpKind::Qwen4Hc) ? (cfg_.hc_count * H) : H;
    const std::size_t row_bytes = static_cast<std::size_t>(state_dim) * sizeof(float);

    Status st = ensure_mtp_snaps_tp2(mtp_.depth);
    if (!st) return st;

    // Persistent history buffers holding trunk hidden states for MTP history+round-1 fused pass
    BufferPtr hist_h[2];
    const uint32_t max_hist_rows = mtp_.depth + 1u;
    for (int r = 0; r < 2; ++r) {
        auto b = devs[r]->allocate(static_cast<std::size_t>(max_hist_rows) * row_bytes, MemDomain::DeviceLocal);
        if (!b) return b.status();
        hist_h[r] = std::move(*b);
    }

    // ---- Phase 1: Chunked Prefill (also populates MTP's 1-layer KV cache for pos 0..P-2!) ----
    Timer t_prefill;
    const uint32_t P = static_cast<uint32_t>(prompt_tokens.size());
    const uint32_t kChunk = tp_cputail_active_ ? 128u : 512u;
    int32_t cur_tok = 0;

    for (uint32_t off = 0u; off < P; ) {
        const uint32_t chunk = std::min<uint32_t>(kChunk, P - off);
        const bool is_last_chunk = (off + chunk == P);
        auto trunk_or = forward_trunk(prompt_tokens.subspan(off, chunk), off);
        if (!trunk_or) return trunk_or.status();

        // For NemoChonk, MTP reads final normed hidden (post static HC read); for Qwen4, raw wide stream!
        const Buffer* src_h0 = tp_last_h0_.get();
        const Buffer* src_h1 = tp_last_h1_.get();
        BufferPtr pf_norm0, pf_norm1;
        if (mtp_.kind == MtpKind::NemoChonkMl5) {
            const std::size_t nb = static_cast<std::size_t>(chunk) * H * sizeof(float);
            auto n0 = ensure_scratch(*devs[0], scratch_for(*devs[0]).lm_norm, nb);
            auto n1 = ensure_scratch(*devs[1], scratch_for(*devs[1]).lm_norm, nb);
            if (!n0 || !n1) return Status::out_of_memory("MTP prefill norm scratch failed");
            if (!(st = run_static_hc_read(*devs[0], *tp_last_h0_, *hc_head_read_.buf, *output_norm_.buf, **n0, chunk))) return st;
            if (!(st = run_static_hc_read(*devs[1], *tp_last_h1_, *tp_peer_hc_head_read_.buf, *tp_peer_output_norm_.buf, **n1, chunk))) return st;
            pf_norm0 = *n0; pf_norm1 = *n1;
            src_h0 = pf_norm0.get(); src_h1 = pf_norm1.get();
        }

        // Populate MTP KV cache for positions [off .. off + n_hist - 1] paired with prompt_tokens[off+1 .. off+n_hist]!
        const uint32_t n_hist = is_last_chunk ? (chunk > 0u ? chunk - 1u : 0u) : chunk;
        if (n_hist > 0u) {
            BufferPtr dummy0, dummy1;
            if (!(st = mtp_run_block_tp2(prompt_tokens.subspan(off + 1u, n_hist),
                                         *src_h0, *src_h1, off, false, dummy0, dummy1, nullptr))) return st;
        }

        if (is_last_chunk) {
            // Save the very last prompt row's hidden state into hist_h[r][0] for the first MTP draft step!
            const std::size_t last_off = static_cast<std::size_t>(chunk - 1u) * row_bytes;
            if (!(st = devs[0]->copy_buffer(*streams[0], *src_h0, last_off, *hist_h[0], 0, row_bytes))) return st;
            if (!(st = devs[1]->copy_buffer(*streams[1], *src_h1, last_off, *hist_h[1], 0, row_bytes))) return st;

            // Compute first generated token via vocab-split lm_head + GPU argmax on last row
            BufferPtr last0, last1;
            const std::size_t full_row_b = static_cast<std::size_t>(cfg_.is_hc() ? cfg_.hc_count * H : H) * sizeof(float);
            auto l0 = ensure_scratch(*devs[0], mtp_.scratch_a[0], full_row_b);
            auto l1 = ensure_scratch(*devs[1], mtp_.scratch_a[1], full_row_b);
            if (!l0 || !l1) return Status::out_of_memory("MTP last row scratch failed");
            if (!(st = devs[0]->copy_buffer(*streams[0], *tp_last_h0_, static_cast<std::size_t>(chunk - 1u) * full_row_b,
                                            **l0, 0, full_row_b))) return st;
            if (!(st = devs[1]->copy_buffer(*streams[1], *tp_last_h1_, static_cast<std::size_t>(chunk - 1u) * full_row_b,
                                            **l1, 0, full_row_b))) return st;
            if (is_greedy) {
                auto preds_or = run_lm_head_argmax_batch_tp2(**l0, **l1, 1u);
                if (!preds_or) return preds_or.status();
                cur_tok = (*preds_or)[0];
            } else {
                auto logits_or = run_lm_head_last_tp2(**l0, **l1, 1u);
                if (!logits_or) return logits_or.status();
                cur_tok = sampler.sample(*logits_or);
            }
        }
        off += chunk;
    }
    stats_.prefill_ms = t_prefill.elapsed_ms();

    // ---- Phase 2: Native MTP Speculative Decode Loop ----
    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    uint32_t pos = P;

    Timer t_decode;
    // Emit first token sampled from prefill
    generated.push_back(cur_tok);
    ++stats_.generated_tokens;
    if (on_token) on_token(cur_tok);
    if (cfg_.is_eos_token(cur_tok) || generated.size() >= max_new_tokens) {
        stats_.decode_ms = t_decode.elapsed_ms();
        return generated;
    }

    // Pending MTP history to feed on next draft step:
    // Initially: 1 row at KV pos (P - 1) = (hist_h[0], cur_tok)!
    std::vector<int32_t> hist_next_toks = {cur_tok};
    uint32_t hist_kv_pos = P - 1u;

    std::vector<int32_t> drafts;
    std::vector<int32_t> verify_toks;
    const bool prof_mtp = (std::getenv("SI_PROFILE_MTP") != nullptr);
    double prof_draft_ms = 0.0, prof_trunk_ms = 0.0, prof_lm_ms = 0.0, prof_rb_ms = 0.0;
    uint64_t prof_r_hit[8] = {}, prof_r_tot[8] = {};

    // Invalidate MTP draft graph slots (1..3) since hist_h[0..1] are per-request buffers
    devs[0]->invalidate_decode_graph(1u); devs[1]->invalidate_decode_graph(1u);
    devs[0]->invalidate_decode_graph(2u); devs[1]->invalidate_decode_graph(2u);
    devs[0]->invalidate_decode_graph(3u); devs[1]->invalidate_decode_graph(3u);

    // Dual-GPU TP=2 HIP Graph for fixed-shape M = K + 1 verification (Regime 1, ZC, OR Zero-Sync CPU Tail!)
    const bool can_verify_graph =
        (!gpu_cache_for(devs[0]) || tp_zc_moe_active_ || tp_cputail_active_) &&
        devs[0]->supports_decode_graph() && devs[1]->supports_decode_graph() &&
        (host_tok_embd_.valid() || tp_peer_token_embd_.buf != nullptr) &&
        !std::getenv("SI_NO_GRAPH");
    const bool can_mtp_graph =
        devs[0]->supports_decode_graph() && devs[1]->supports_decode_graph() &&
        (host_tok_embd_.valid() || tp_peer_token_embd_.buf != nullptr) &&
        !std::getenv("SI_NO_GRAPH") && !std::getenv("SI_NO_MTP_GRAPH");
    uint32_t verify_graph_M = 0u;
    bool verify_graph_warmed = false;
    bool verify_graph_failed = false;
    // Slot 1: M=1 chained draft (carry_h -> carry_h); Slot 2: M=depth+1 round-0 (hist_h -> carry_h); Slot 3: M=1 round-0 (hist_h -> carry_h)
    bool mtp_g_warmed[4] = {false, false, false, false};
    bool mtp_g_captured[4] = {false, false, false, false};
    bool mtp_g_failed[4] = {false, false, false, false};

    auto prep_mtp_tokens = [&](std::span<const int32_t> toks) -> Status {
        const uint32_t tm = static_cast<uint32_t>(toks.size());
        const int n_emb_ranks = (mtp_.kind == MtpKind::NemoChonkMl5) ? 1 : 2;
        Status pst = Status::ok();
        if (host_tok_embd_.valid()) {
            const std::size_t tb_bytes = static_cast<std::size_t>(tm) * H * sizeof(float);
            std::vector<float> emb_host(static_cast<std::size_t>(tm) * H, 0.0f);
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            for (uint32_t t = 0u; t < tm; ++t) {
                const int32_t tid = toks[t];
                float* dst = emb_host.data() + static_cast<std::size_t>(t) * H;
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                    const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                    if (escale != 1.0f) {
                        for (uint32_t d = 0u; d < H; ++d) dst[d] *= escale;
                    }
                }
            }
            for (int r = 0; r < n_emb_ranks; ++r) {
                auto eb = ensure_scratch(*devs[r], mtp_.scratch_a[r], tb_bytes);
                if (!eb) return eb.status();
                if (!(pst = devs[r]->copy_to_device_async(*streams[r], **eb, 0, emb_host.data(), tb_bytes))) return pst;
            }
        } else {
            for (int r = 0; r < n_emb_ranks; ++r) {
                auto idb = ensure_scratch(*devs[r], scratch_for(*devs[r]).ids, toks.size() * sizeof(int32_t));
                if (!idb) return idb.status();
                if (!(pst = devs[r]->copy_to_device_async(*streams[r], **idb, 0, toks.data(), toks.size() * sizeof(int32_t)))) return pst;
            }
        }
        return Status::ok();
    };

    auto read_mtp_argmax1 = [&](int32_t& out_tok) -> Status {
        int32_t i0 = 0, i1 = 0;
        float v0 = -std::numeric_limits<float>::infinity(), v1 = -std::numeric_limits<float>::infinity();
        Status r0 = devs[0]->op_argmax_batch_read(*streams[0], 1u, &i0, &v0);
        if (!r0) return r0;
        Status r1 = devs[1]->op_argmax_batch_read(*streams[1], 1u, &i1, &v1);
        if (!r1) return r1;
        out_tok = (v1 > v0) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + i1)
                            : (static_cast<int32_t>(tp_vocab_starts_[0]) + i0);
        return Status::ok();
    };

    auto run_mtp_draft_step = [&](uint32_t gslot, std::span<const int32_t> toks,
                                  const Buffer& h0_in, const Buffer& h1_in,
                                  uint32_t kv_pos, BufferPtr& out_h0, BufferPtr& out_h1,
                                  int32_t& out_tok) -> Status {
        if (can_mtp_graph && gslot >= 1u && gslot <= 3u && !mtp_g_failed[gslot]) {
            if (mtp_g_captured[gslot]) {
                Status st0 = prep_mtp_tokens(toks);
                if (!st0) return st0;
                if (!(st0 = launch_tp2_graph_pair(*devs[0], *devs[1], kv_pos, gslot))) return st0;
                out_h0 = mtp_.carry_h[0];
                out_h1 = mtp_.carry_h[1];
                mtp_.kv_len = kv_pos + static_cast<uint32_t>(toks.size());
                return read_mtp_argmax1(out_tok);
            }
            if (mtp_g_warmed[gslot]) {
                Status st0 = prep_mtp_tokens(toks);
                if (!st0) return st0;
                (void)streams[0]->synchronize();
                (void)streams[1]->synchronize();
                Status c0 = devs[0]->begin_decode_graph_capture(kv_pos, gslot);
                Status c1 = c0 ? devs[1]->begin_decode_graph_capture(kv_pos, gslot) : c0;
                if (c0 && c1) {
                    Status mst = mtp_run_block_tp2(toks, h0_in, h1_in, kv_pos, true, out_h0, out_h1, nullptr, true, true);
                    Status e0 = devs[0]->end_decode_graph_capture(gslot);
                    Status e1 = devs[1]->end_decode_graph_capture(gslot);
                    if (mst && e0 && e1) {
                        mtp_g_captured[gslot] = true;
                        SI_LOG_INFO("Captured Dual-GPU TP=2 MTP draft HIP Graph slot=%u (M=%zu)", gslot, toks.size());
                        if (!(st0 = launch_tp2_graph_pair(*devs[0], *devs[1], kv_pos, gslot))) return st0;
                        out_h0 = mtp_.carry_h[0];
                        out_h1 = mtp_.carry_h[1];
                        mtp_.kv_len = kv_pos + static_cast<uint32_t>(toks.size());
                        return read_mtp_argmax1(out_tok);
                    }
                    SI_LOG_WARN("MTP draft HIP Graph slot=%u capture failed (mst=%s e0=%s e1=%s)",
                                gslot, mst.to_string().c_str(), e0.to_string().c_str(), e1.to_string().c_str());
                    devs[0]->invalidate_decode_graph(gslot);
                    devs[1]->invalidate_decode_graph(gslot);
                }
                mtp_g_failed[gslot] = true;
            }
        }
        Status st0 = mtp_run_block_tp2(toks, h0_in, h1_in, kv_pos, true, out_h0, out_h1, &out_tok);
        if (st0 && gslot >= 1u && gslot <= 3u) mtp_g_warmed[gslot] = true;
        return st0;
    };

    auto prep_verify_inputs = [&](std::span<const int32_t> vtoks) -> Status {
        const uint32_t vm = static_cast<uint32_t>(vtoks.size());
        const std::size_t vh_bytes = static_cast<std::size_t>(vm) * H * sizeof(float);
        Status pst = Status::ok();
        if (host_tok_embd_.valid()) {
            std::vector<float> emb_host(static_cast<std::size_t>(vm) * H, 0.0f);
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            for (uint32_t t = 0u; t < vm; ++t) {
                const int32_t tid = vtoks[t];
                float* dst = emb_host.data() + static_cast<std::size_t>(t) * H;
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes, dst, H);
                    const float escale = host_tok_embd_scale_ * cfg_.embedding_scale;
                    if (escale != 1.0f) {
                        for (uint32_t d = 0u; d < H; ++d) dst[d] *= escale;
                    }
                }
            }
            for (int r = 0; r < 2; ++r) {
                auto hb = ensure_scratch(*devs[r], scratch_for(*devs[r]).h_a, vh_bytes);
                if (!hb) return hb.status();
                if (!(pst = devs[r]->copy_to_device_async(*streams[r], **hb, 0, emb_host.data(), vh_bytes))) return pst;
            }
        } else {
            for (int r = 0; r < 2; ++r) {
                auto idb = ensure_scratch(*devs[r], scratch_for(*devs[r]).ids, vtoks.size() * sizeof(int32_t));
                if (!idb) return idb.status();
                if (!(pst = devs[r]->copy_to_device_async(*streams[r], **idb, 0, vtoks.data(), vtoks.size() * sizeof(int32_t)))) return pst;
            }
        }
        if (ple_layer_count_ == 1u && ple_table_.valid()) {
            const uint32_t ple_ed = ple_state_.embed_dim();
            const std::size_t ple_bytes = static_cast<std::size_t>(vm) * ple_ed * sizeof(float);
            std::vector<float> ple_emb_h(static_cast<std::size_t>(vm) * ple_ed, 0.0f);
            ple_hash_and_gather_f32(ple_state_, ple_table_, vtoks,
                                    cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                    cfg_.ple_head_offsets, ple_emb_h.data());
            for (int r = 0; r < 2; ++r) {
                auto pe = ensure_scratch(*devs[r], scratch_for(*devs[r]).ple_emb, ple_bytes);
                if (!pe) return pe.status();
                if (!(pst = devs[r]->copy_to_device_async(*streams[r], **pe, 0, ple_emb_h.data(), ple_bytes))) return pst;
            }
        }
        return Status::ok();
    };

    auto run_lm_gemm_only_tp2 = [&](uint32_t vm) -> Status {
        const std::size_t h_all_bytes = static_cast<std::size_t>(vm) * H * sizeof(float);
        Buffer* hs[2] = {tp_last_h0_.get(), tp_last_h1_.get()};
        Status lst = Status::ok();
        for (int r = 0; r < 2; ++r) {
            Device& d = *devs[r];
            Stream& ds = *streams[r];
            auto& sc = scratch_for(d);
            auto fn = ensure_scratch(d, sc.lm_norm, h_all_bytes);
            if (!fn) return fn.status();
            const WeightBuf& onorm = (r == 0) ? output_norm_ : tp_peer_output_norm_;
            const WeightBuf& hrd   = (r == 0) ? hc_head_read_ : tp_peer_hc_head_read_;
            const HcWeights& ohc   = (r == 0) ? output_hc_ : tp_peer_output_hc_;
            const WeightBuf& lmh   = (r == 0) ? lm_head_ : tp_peer_lm_head_;
            if (cfg_.is_hc() && cfg_.hc_static) {
                if (!(lst = run_static_hc_read(d, *hs[r], *hrd.buf, *onorm.buf, **fn, vm))) return lst;
            } else if (cfg_.is_hc()) {
                if (!(lst = run_hc_read(d, *hs[r], ohc, **fn, nullptr, vm))) return lst;
            } else {
                if (!(lst = d.op_rmsnorm(ds, *hs[r], *onorm.buf, **fn,
                                         {.rows = vm, .cols = H, .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return lst;
            }
            const uint32_t vc = tp_vocab_counts_[r];
            auto lb = ensure_scratch(d, sc.logits, static_cast<std::size_t>(vm) * vc * sizeof(float));
            if (!lb) return lb.status();
            if (!(lst = d.op_gemm(ds, **fn, *lmh.buf, **lb,
                                  {.M = vm, .N = vc, .K = H, .trans_b = true, .b_dtype = lmh.dtype, .reuse_a_preq = true}))) return lst;
            (void)d.op_argmax_batch_launch(ds, **lb, vm, vc);
        }
        return Status::ok();
    };

    auto verify_logits_batch_tp2 = [&](uint32_t vm, std::span<const int32_t> cur_drafts) -> StatusOr<std::vector<int32_t>> {
        if (!is_greedy) {
            // Exact lossless delta-draft speculative rejection sampling:
            // Fast path extracts exact full-vocab (max, Z) + compact <=256 survivors on BOTH GPUs in parallel
            // (~10 KB D2H vs ~5 MB D2H -> ~10x faster), falling back seamlessly to full-row D2H on overflow!
            std::vector<int32_t> out(vm, 0);
            const uint32_t k_cnt = static_cast<uint32_t>(cur_drafts.size());
            const float softcap = cfg_.final_logit_softcapping;
            const auto& scfg = sampler.config();
            const float temp = scfg.temperature;
            const float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;
            const float tail_delta = 16.5f * temp;
            float keep_delta = tail_delta;
            if (scfg.min_p > 0.0f) {
                keep_delta = std::min(tail_delta, -temp * std::log(scfg.min_p) + 1e-3f);
            } else if (scfg.top_k > 0u) {
                keep_delta = std::min(tail_delta, 8.0f * temp);
            }

            bool gpu_filtered = false;
            static thread_local std::vector<Device::LogitFilterRow> lf_rows0(16), lf_rows1(16);
            static thread_local std::vector<std::pair<int32_t, float>> merged_cands;
            if (vm <= 16u && temp > 1e-6f) {
                auto& sc0 = scratch_for(*devs[0]);
                auto& sc1 = scratch_for(*devs[1]);
                Status l0 = devs[0]->op_logit_filter_batch_launch(
                    *streams[0], *sc0.logits, vm, tp_vocab_counts_[0], inv_t, keep_delta, tail_delta, softcap);
                Status l1 = l0 ? devs[1]->op_logit_filter_batch_launch(
                    *streams[1], *sc1.logits, vm, tp_vocab_counts_[1], inv_t, keep_delta, tail_delta, softcap) : l0;
                if (l0 && l1) {
                    Status r0 = devs[0]->op_logit_filter_batch_read(*streams[0], vm, lf_rows0.data());
                    Status r1 = r0 ? devs[1]->op_logit_filter_batch_read(*streams[1], vm, lf_rows1.data()) : r0;
                    if (r0 && r1) gpu_filtered = true;
                }
            }

            for (uint32_t j = 0u; j < vm; ++j) {
                bool row_ok = false;
                if (gpu_filtered) {
                    const auto& f0 = lf_rows0[j];
                    const auto& f1 = lf_rows1[j];
                    if (f0.count <= Device::LogitFilterRow::kCap && f1.count <= Device::LogitFilterRow::kCap) {
                        const float gmax = std::max(f0.max_val, f1.max_val);
                        if (std::isfinite(gmax) && gmax > -3.0e+38f) {
                            const float z0 = (f0.sum_exp > 0.0f && std::isfinite(f0.max_val))
                                                 ? (f0.sum_exp * std::exp((f0.max_val - gmax) * inv_t)) : 0.0f;
                            const float z1 = (f1.sum_exp > 0.0f && std::isfinite(f1.max_val))
                                                 ? (f1.sum_exp * std::exp((f1.max_val - gmax) * inv_t)) : 0.0f;
                            const float z_sum = z0 + z1;
                            const float gcut = gmax - keep_delta;
                            merged_cands.clear();
                            uint32_t within_cut = 0u;
                            const int32_t base0 = static_cast<int32_t>(tp_vocab_starts_[0]);
                            const int32_t base1 = static_cast<int32_t>(tp_vocab_starts_[1]);
                            for (uint32_t i = 0u; i < f0.count; ++i) {
                                merged_cands.emplace_back(base0 + f0.ids[i], f0.vals[i]);
                                if (f0.vals[i] >= gcut) ++within_cut;
                            }
                            for (uint32_t i = 0u; i < f1.count; ++i) {
                                merged_cands.emplace_back(base1 + f1.ids[i], f1.vals[i]);
                                if (f1.vals[i] >= gcut) ++within_cut;
                            }
                            const bool enough = (scfg.min_p > 0.0f) || (scfg.top_k == 0u) || (within_cut >= scfg.top_k);
                            if (enough && z_sum > 0.0f && !merged_cands.empty()) {
                                row_ok = true;
                                if (j < k_cnt) {
                                    auto [accepted, tok] = sampler.verify_speculative_from_candidates(
                                        merged_cands, gmax, z_sum, cur_drafts[j]);
                                    out[j] = tok;
                                    if (!accepted) break;
                                } else {
                                    out[j] = sampler.sample_from_candidates(merged_cands, gmax, z_sum);
                                }
                            }
                        }
                    }
                }
                if (!row_ok) {
                    for (int r = 0; r < 2; ++r) {
                        Device& d = *devs[r];
                        auto& sc = scratch_for(d);
                        const uint32_t vc = tp_vocab_counts_[r];
                        const std::size_t row_off = static_cast<std::size_t>(j) * vc * sizeof(float);
                        Status cst = d.copy_from_device(sample_row_logits.data() + tp_vocab_starts_[r],
                                                        *sc.logits, row_off, static_cast<std::size_t>(vc) * sizeof(float));
                        if (!cst) return cst;
                    }
                    if (softcap > 0.0f) {
                        for (float& v : sample_row_logits) v = softcap * std::tanh(v / softcap);
                    }
                    if (j < k_cnt) {
                        auto [accepted, tok] = sampler.verify_speculative_token(sample_row_logits, cur_drafts[j]);
                        out[j] = tok;
                        if (!accepted) break;
                    } else {
                        out[j] = sampler.sample(sample_row_logits);
                    }
                }
            }
            return out;
        }
        std::vector<int32_t> out(vm, 0);
        if (vm <= 16u) {
            int32_t ids0[16], ids1[16];
            float vals0[16], vals1[16];
            Status r0 = devs[0]->op_argmax_batch_read(*streams[0], vm, ids0, vals0);
            Status r1 = r0 ? devs[1]->op_argmax_batch_read(*streams[1], vm, ids1, vals1) : r0;
            if (r0 && r1) {
                for (uint32_t t = 0u; t < vm; ++t) {
                    out[t] = (vals1[t] > vals0[t]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + ids1[t])
                                                   : (static_cast<int32_t>(tp_vocab_starts_[0]) + ids0[t]);
                }
                return out;
            }
        }
        for (uint32_t t = 0u; t < vm; ++t) {
            int32_t idx[2] = {0, 0};
            float val[2] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
            for (int r = 0; r < 2; ++r) {
                Device& d = *devs[r];
                auto& sc = scratch_for(d);
                const uint32_t vc = tp_vocab_counts_[r];
                const std::size_t row_off = static_cast<std::size_t>(t) * vc * sizeof(float);
                if (t == 0u) {
                    auto id_or = d.op_argmax(d.default_stream(), *sc.logits, vc);
                    if (!id_or) return id_or.status();
                    idx[r] = *id_or;
                } else {
                    auto tmp_row = ensure_scratch(d, mtp_.scratch_a[r], static_cast<std::size_t>(vc) * sizeof(float));
                    if (!tmp_row) return tmp_row.status();
                    Status cst = d.copy_buffer(d.default_stream(), *sc.logits, row_off, **tmp_row, 0,
                                               static_cast<std::size_t>(vc) * sizeof(float));
                    if (!cst) return cst;
                    auto id_or = d.op_argmax(d.default_stream(), **tmp_row, vc);
                    if (!id_or) return id_or.status();
                    idx[r] = *id_or;
                }
                Status fst = d.copy_from_device(&val[r], *sc.logits,
                                                row_off + static_cast<std::size_t>(idx[r]) * sizeof(float), sizeof(float));
                if (!fst) return fst;
            }
            out[t] = (val[1] > val[0]) ? (static_cast<int32_t>(tp_vocab_starts_[1]) + idx[1])
                                       : (static_cast<int32_t>(tp_vocab_starts_[0]) + idx[0]);
        }
        return out;
    };

    while (generated.size() < max_new_tokens) {
        const uint32_t rem = max_new_tokens - static_cast<uint32_t>(generated.size());
        const uint32_t max_pos_left = (mtp_.max_seq_len > pos + 1u) ? (mtp_.max_seq_len - pos - 1u) : 0u;
        const uint32_t K = std::min<uint32_t>({mtp_.depth, rem > 1u ? (rem - 1u) : 0u, max_pos_left});

        if (K == 0u) {
            // Final single token — no drafting needed (invalidate M=K+1 verify graph first!)
            if (verify_graph_M > 0u) { devs[0]->invalidate_decode_graph(); devs[1]->invalidate_decode_graph(); verify_graph_M = 0u; }
            if (is_greedy) {
                auto tok_or = forward_decode_greedy_tp2(cur_tok, pos);
                if (!tok_or) return tok_or.status();
                cur_tok = *tok_or;
            } else {
                int32_t one_tok[1] = {cur_tok};
                auto logits_or = forward(one_tok, pos);
                if (!logits_or) return logits_or.status();
                cur_tok = sampler.sample(*logits_or);
            }
            ++pos;
            generated.push_back(cur_tok);
            ++stats_.generated_tokens;
            if (on_token) on_token(cur_tok);
            break;
        }

        // 1. Draft K tokens using 1-layer TP=2 MTP head
        Timer t_p0;
        drafts.resize(K);
        BufferPtr carry0, carry1;
        // Round 0 (fused with true-trunk history pass; slot 2 for M=depth+1, slot 3 for M=1!)
        const uint32_t r0_slot = (hist_next_toks.size() == mtp_.depth + 1u) ? 2u
                               : (hist_next_toks.size() == 1u ? 3u : 0u);
        if (!(st = run_mtp_draft_step(r0_slot, hist_next_toks, *hist_h[0], *hist_h[1], hist_kv_pos,
                                      carry0, carry1, drafts[0]))) return st;
        // Rounds 1 .. K-1 (chaining head's own carry_h -> carry_h, captured in HIP Graph Slot 1!)
        for (uint32_t d = 1u; d < K; ++d) {
            int32_t prev_d[1] = {drafts[d - 1u]};
            if (!(st = run_mtp_draft_step(1u, prev_d, *carry0, *carry1,
                                          hist_kv_pos + static_cast<uint32_t>(hist_next_toks.size()) - 1u + d,
                                          carry0, carry1, drafts[d]))) return st;
        }

        if (prof_mtp) { (void)streams[0]->synchronize(); (void)streams[1]->synchronize(); prof_draft_ms += t_p0.elapsed_ms(); }
        Timer t_p1;
        // 2. Batched Trunk Verification of M = K + 1 tokens: [cur_tok, drafts[0..K-1]] at pos .. pos+K!
        verify_toks.resize(K + 1u);
        verify_toks[0] = cur_tok;
        for (uint32_t d = 0u; d < K; ++d) verify_toks[d + 1u] = drafts[d];

        const std::vector<int32_t> pre_ple_tok_hist = ple_state_.tok_hist;
        const uint32_t vm = K + 1u;
        BufferPtr normed0, normed1;
        std::vector<int32_t> preds;

        cputail_finish_async_promote_tp2();
        if (can_verify_graph && !verify_graph_failed && verify_graph_M == vm) {
            // Fast path: Replay captured Dual-GPU TP=2 M=K+1 Verify + LM-Head HIP Graph!
            if (!(st = prep_verify_inputs(verify_toks))) return st;
            if (!(st = kv_cache_.ensure_blocks_for(pos + vm))) return st;
            cputail_begin_step(vm);
            if (!(st = launch_tp2_graph_pair(*devs[0], *devs[1], pos, 0u))) { cputail_end_step(true); return st; }
            kv_cache_.advance(vm);
            if (cfg_.is_moe()) stats_.moe_expert_dispatches += static_cast<uint64_t>(vm) * cfg_.num_layers * cfg_.num_experts_per_tok;
            if (prof_mtp) { (void)streams[0]->synchronize(); (void)streams[1]->synchronize(); prof_trunk_ms += t_p1.elapsed_ms(); }
            Timer t_p2;
            auto preds_or = verify_logits_batch_tp2(vm, drafts);
            const uint32_t promo_budget = cputail_step_seq_ <= 30u ? 6u : (cputail_step_seq_ <= 100u ? 2u : 1u);
            cputail_end_step(!preds_or.is_ok(), promo_budget > 0u);
            if (!preds_or) return preds_or.status();
            // Overlap CPU MXFP4 split-pack + independent SDMA H2D promotion with the ~2ms MTP draft window!
            cputail_start_async_promote_tp2(promo_budget);
            preds = std::move(*preds_or);
            if (mtp_.kind == MtpKind::NemoChonkMl5) {
                normed0 = scratch_for(*devs[0]).lm_norm;
                normed1 = scratch_for(*devs[1]).lm_norm;
            }
            if (prof_mtp) prof_lm_ms += t_p2.elapsed_ms();
        } else if (can_verify_graph && !verify_graph_failed && verify_graph_warmed && verify_graph_M == 0u && vm == mtp_.depth + 1u) {
            // Capture Dual-GPU TP=2 M=K+1 Verify + LM-Head HIP Graph on step 2 (all scratch already allocated!)
            if (!(st = prep_verify_inputs(verify_toks))) return st;
            if (!(st = kv_cache_.ensure_blocks_for(kv_cache_.max_seq_len()))) return st;
            (void)streams[0]->synchronize();
            (void)streams[1]->synchronize();
            Status c0 = devs[0]->begin_decode_graph_capture(pos, 0u);
            Status c1 = c0 ? devs[1]->begin_decode_graph_capture(pos, 0u) : c0;
            if (c0 && c1) {
                pre_uploaded_decode_ = true;
                cputail_armed_ = tp_cputail_active_;
                mtp_.snap_active = true;
                auto trunk_or = forward_trunk(verify_toks, pos);
                Status lm_st = trunk_or ? run_lm_gemm_only_tp2(vm) : trunk_or.status();
                mtp_.snap_active = false;
                cputail_armed_ = false;
                pre_uploaded_decode_ = false;
                Status e0 = devs[0]->end_decode_graph_capture(0u);
                Status e1 = devs[1]->end_decode_graph_capture(0u);
                if (trunk_or && lm_st && e0 && e1) {
                    // Note: forward_trunk during capture called kv_cache_.advance(vm), so replay does NOT re-advance!
                    cputail_begin_step(vm);
                    if (!(st = launch_tp2_graph_pair(*devs[0], *devs[1], pos, 0u))) { cputail_end_step(true); return st; }
                    verify_graph_M = vm;
                    SI_LOG_INFO("Captured Dual-GPU TP=2 MTP M=%u verify+lm_head HIP Graph across hip:0 + hip:1", vm);
                    if (prof_mtp) { (void)streams[0]->synchronize(); (void)streams[1]->synchronize(); prof_trunk_ms += t_p1.elapsed_ms(); }
                    Timer t_p2;
                    auto preds_or = verify_logits_batch_tp2(vm, drafts);
                    cputail_end_step(!preds_or.is_ok());
                    if (!preds_or) return preds_or.status();
                    cputail_promote_hot_experts_tp2(cputail_step_seq_ <= 25u ? 6u : (cputail_step_seq_ <= 60u ? 2u : 1u));
                    preds = std::move(*preds_or);
                    if (mtp_.kind == MtpKind::NemoChonkMl5) {
                        normed0 = scratch_for(*devs[0]).lm_norm;
                        normed1 = scratch_for(*devs[1]).lm_norm;
                    }
                    if (prof_mtp) prof_lm_ms += t_p2.elapsed_ms();
                } else {
                    SI_LOG_WARN("Dual-GPU TP=2 MTP M=%u graph capture failed (trunk=%s lm=%s e0=%s e1=%s) — falling back",
                                vm, trunk_or ? "ok" : trunk_or.status().to_string().c_str(),
                                lm_st.to_string().c_str(), e0.to_string().c_str(), e1.to_string().c_str());
                    devs[0]->invalidate_decode_graph();
                    devs[1]->invalidate_decode_graph();
                    verify_graph_failed = true;
                    // Fallback: run eager since capture didn't execute on GPU (reset kv_len back to pos first!)
                    kv_cache_.set_seq_len(pos);
                    ple_state_.tok_hist = pre_ple_tok_hist;
                    mtp_.snap_active = true;
                    auto fb_or = forward_trunk(verify_toks, pos);
                    mtp_.snap_active = false;
                    if (!fb_or) return fb_or.status();
                    if (prof_mtp) { (void)streams[0]->synchronize(); (void)streams[1]->synchronize(); prof_trunk_ms += t_p1.elapsed_ms(); }
                    Timer t_p2;
                    auto preds_or = run_lm_head_argmax_batch_tp2(
                        *tp_last_h0_, *tp_last_h1_, vm,
                        (mtp_.kind == MtpKind::NemoChonkMl5) ? &normed0 : nullptr,
                        (mtp_.kind == MtpKind::NemoChonkMl5) ? &normed1 : nullptr);
                    if (!preds_or) return preds_or.status();
                    preds = std::move(*preds_or);
                    if (prof_mtp) prof_lm_ms += t_p2.elapsed_ms();
                }
            } else {
                verify_graph_failed = true;
                devs[0]->invalidate_decode_graph();
                devs[1]->invalidate_decode_graph();
                ple_state_.tok_hist = pre_ple_tok_hist;
                mtp_.snap_active = true;
                auto fb_or = forward_trunk(verify_toks, pos);
                mtp_.snap_active = false;
                if (!fb_or) return fb_or.status();
                if (prof_mtp) { (void)streams[0]->synchronize(); (void)streams[1]->synchronize(); prof_trunk_ms += t_p1.elapsed_ms(); }
                Timer t_p2;
                auto preds_or = run_lm_head_argmax_batch_tp2(
                    *tp_last_h0_, *tp_last_h1_, vm,
                    (mtp_.kind == MtpKind::NemoChonkMl5) ? &normed0 : nullptr,
                    (mtp_.kind == MtpKind::NemoChonkMl5) ? &normed1 : nullptr);
                if (!preds_or) return preds_or.status();
                preds = std::move(*preds_or);
                if (prof_mtp) prof_lm_ms += t_p2.elapsed_ms();
            }
        } else {
            // Warmup step (or Regime 2 / final short K)
            const bool warm_for_graph = (can_verify_graph && !verify_graph_failed && !verify_graph_warmed && vm == mtp_.depth + 1u);
            if (warm_for_graph) {
                if (!(st = prep_verify_inputs(verify_toks))) return st;
                pre_uploaded_decode_ = true;
            }
            if (vm <= 8u) cputail_begin_step(vm);
            mtp_.snap_active = true;
            auto trunk_or = forward_trunk(verify_toks, pos);
            Status lm_warm_st = Status::ok();
            if (warm_for_graph && trunk_or) {
                lm_warm_st = run_lm_gemm_only_tp2(vm);
            }
            mtp_.snap_active = false;
            pre_uploaded_decode_ = false;
            if (!trunk_or) { if (vm <= 8u) cputail_end_step(true); return trunk_or.status(); }
            if (!lm_warm_st) { if (vm <= 8u) cputail_end_step(true); return lm_warm_st; }
            if (prof_mtp) { (void)streams[0]->synchronize(); (void)streams[1]->synchronize(); prof_trunk_ms += t_p1.elapsed_ms(); }
            Timer t_p2;
            if (warm_for_graph) {
                auto preds_or = verify_logits_batch_tp2(vm, drafts);
                if (vm <= 8u) cputail_end_step(!preds_or.is_ok());
                if (!preds_or) return preds_or.status();
                cputail_promote_hot_experts_tp2(cputail_step_seq_ <= 25u ? 6u : (cputail_step_seq_ <= 60u ? 2u : 1u));
                preds = std::move(*preds_or);
                if (mtp_.kind == MtpKind::NemoChonkMl5) {
                    normed0 = scratch_for(*devs[0]).lm_norm;
                    normed1 = scratch_for(*devs[1]).lm_norm;
                }
                verify_graph_warmed = true;
            } else if (!is_greedy) {
                Status lst = run_lm_gemm_only_tp2(vm);
                auto preds_or = lst ? verify_logits_batch_tp2(vm, drafts) : StatusOr<std::vector<int32_t>>(lst);
                if (vm <= 8u) cputail_end_step(!preds_or.is_ok());
                if (!preds_or) return preds_or.status();
                cputail_promote_hot_experts_tp2(cputail_step_seq_ <= 25u ? 6u : (cputail_step_seq_ <= 60u ? 2u : 1u));
                preds = std::move(*preds_or);
                if (mtp_.kind == MtpKind::NemoChonkMl5) {
                    normed0 = scratch_for(*devs[0]).lm_norm;
                    normed1 = scratch_for(*devs[1]).lm_norm;
                }
            } else {
                auto preds_or = run_lm_head_argmax_batch_tp2(
                    *tp_last_h0_, *tp_last_h1_, vm,
                    (mtp_.kind == MtpKind::NemoChonkMl5) ? &normed0 : nullptr,
                    (mtp_.kind == MtpKind::NemoChonkMl5) ? &normed1 : nullptr);
                if (vm <= 8u) cputail_end_step(!preds_or.is_ok());
                if (!preds_or) return preds_or.status();
                cputail_promote_hot_experts_tp2(cputail_step_seq_ <= 25u ? 6u : (cputail_step_seq_ <= 60u ? 2u : 1u));
                preds = std::move(*preds_or);
            }
            if (prof_mtp) prof_lm_ms += t_p2.elapsed_ms();
        }

        Timer t_p3;
        // 3. Exact Greedy Accept/Reject Verification
        uint32_t acc = 0u;
        while (acc < K && preds[acc] == drafts[acc]) {
            ++acc;
        }
        if (prof_mtp) {
            for (uint32_t j = 0u; j < K && j < 8u; ++j) {
                ++prof_r_tot[j];
                if (j < acc) ++prof_r_hit[j];
            }
        }
        const int32_t bonus = preds[acc];

        ++mtp_.stats.verify_steps;
        mtp_.stats.tokens_drafted += K;
        mtp_.stats.tokens_accepted += acc;
        ++mtp_.stats.bonus_tokens;

        // 4. Zero-Recompute On-GPU Rollback if partial rejection (acc < K)
        if (acc < K) {
            if (!(st = restore_mtp_snap_tp2(acc))) return st;
            if (!pre_ple_tok_hist.empty()) {
                ple_state_.tok_hist = pre_ple_tok_hist;
                for (uint32_t j = 0u; j <= acc; ++j) {
                    for (std::size_t k = 0; k + 1 < ple_state_.tok_hist.size(); ++k) {
                        ple_state_.tok_hist[k] = ple_state_.tok_hist[k + 1];
                    }
                    ple_state_.tok_hist.back() = verify_toks[j];
                }
            }
            kv_cache_.set_seq_len(pos + acc + 1u);
        }

        if (prof_mtp) { (void)streams[0]->synchronize(); (void)streams[1]->synchronize(); prof_rb_ms += t_p3.elapsed_ms(); }
        // 5. Emit all accepted drafts + bonus verified token (stopping cleanly on EOS or max_new_tokens)
        bool done = false;
        for (uint32_t j = 0u; j < acc; ++j) {
            generated.push_back(drafts[j]);
            ++stats_.generated_tokens;
            if (on_token) on_token(drafts[j]);
            if (cfg_.is_eos_token(drafts[j]) || generated.size() >= max_new_tokens) {
                done = true;
                break;
            }
        }
        if (!done) {
            generated.push_back(bonus);
            ++stats_.generated_tokens;
            if (on_token) on_token(bonus);
            if (cfg_.is_eos_token(bonus) || generated.size() >= max_new_tokens) {
                done = true;
            }
        }
        if (done) break;

        // 6. Save true trunk hidden states [0 .. acc] for next step's fused MTP history+round-1 pass!
        const Buffer* src_h0 = (mtp_.kind == MtpKind::NemoChonkMl5) ? normed0.get() : tp_last_h0_.get();
        const Buffer* src_h1 = (mtp_.kind == MtpKind::NemoChonkMl5) ? normed1.get() : tp_last_h1_.get();
        const std::size_t save_bytes = static_cast<std::size_t>(acc + 1u) * row_bytes;
        if (!(st = devs[0]->copy_buffer(*streams[0], *src_h0, 0, *hist_h[0], 0, save_bytes))) return st;
        if (!(st = devs[1]->copy_buffer(*streams[1], *src_h1, 0, *hist_h[1], 0, save_bytes))) return st;

        hist_next_toks.resize(acc + 1u);
        for (uint32_t j = 0u; j < acc; ++j) hist_next_toks[j] = drafts[j];
        hist_next_toks[acc] = bonus;
        hist_kv_pos = pos;

        cur_tok = bonus;
        pos += acc + 1u;
    }

    cputail_finish_async_promote_tp2();
    cputail_release_spin();
    if (verify_graph_M > 0u) { devs[0]->invalidate_decode_graph(); devs[1]->invalidate_decode_graph(); }
    stats_.decode_ms = t_decode.elapsed_ms();
    if (prof_mtp && mtp_.stats.verify_steps > 0) {
        const double inv = 1.0 / static_cast<double>(mtp_.stats.verify_steps);
        std::fprintf(stderr, "[MTP-PROF] steps=%llu total=%.2fms/step (draft=%.2fms trunk=%.2fms lm=%.2fms rb=%.2fms) tok/step=%.2f | r0=%llu/%llu r1=%llu/%llu r2=%llu/%llu\n",
                     static_cast<unsigned long long>(mtp_.stats.verify_steps),
                     stats_.decode_ms * inv, prof_draft_ms * inv, prof_trunk_ms * inv,
                     prof_lm_ms * inv, prof_rb_ms * inv,
                     static_cast<double>(mtp_.stats.tokens_accepted + mtp_.stats.bonus_tokens) * inv,
                     static_cast<unsigned long long>(prof_r_hit[0]), static_cast<unsigned long long>(prof_r_tot[0]),
                     static_cast<unsigned long long>(prof_r_hit[1]), static_cast<unsigned long long>(prof_r_tot[1]),
                     static_cast<unsigned long long>(prof_r_hit[2]), static_cast<unsigned long long>(prof_r_tot[2]));
    }
    return generated;
}

} // namespace si
