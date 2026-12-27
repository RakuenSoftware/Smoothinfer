#include "arch/transformer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "comm/transfer.h"
#include "core/log.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

const WeightTensor* find_ik(const ModelArchive& archive, std::initializer_list<std::string> names) {
    for (const auto& n : names) {
        if (const WeightTensor* w = archive.find_tensor(n)) return w;
    }
    return nullptr;
}

std::size_t tensor_numel(const WeightTensor& wt) {
    std::size_t n = 1;
    for (uint64_t d : wt.shape) n *= static_cast<std::size_t>(d);
    return n;
}

// Convert any supported 1D/2D/3D weight tensor into contiguous F32 host values.
Status decode_tensor_f32(const WeightTensor& wt, std::vector<float>& out) {
    if (!wt.data) return Status::invalid_argument("Null weight tensor data: " + wt.name);
    const std::size_t total = tensor_numel(wt);
    out.resize(total);
    if (wt.dtype == DType::F32) {
        std::memcpy(out.data(), wt.data, total * sizeof(float));
        return Status::ok();
    }
    const uint64_t cols = wt.shape.empty() ? total : wt.shape.back();
    const uint64_t rows = (cols > 0) ? (total / cols) : 0;
    const std::size_t rb = dtype_nbytes(wt.dtype, static_cast<uint32_t>(cols));
    const auto* base = static_cast<const uint8_t*>(wt.data);
    for (uint64_t r = 0; r < rows; ++r) {
        dequantize_row(wt.dtype, base + r * rb, out.data() + r * cols, static_cast<uint32_t>(cols));
    }
    if (wt.tensor_scale != 1.0f) {
        for (float& v : out) v *= wt.tensor_scale;
    }
    return Status::ok();
}

StatusOr<WeightBuf> upload_f32_vec_buf(Device& dev, const std::vector<float>& vec) {
    const std::size_t bytes = vec.size() * sizeof(float);
    auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    if (bytes > 0) {
        Status st = dev.copy_to_device(**b_or, 0, vec.data(), bytes);
        if (!st) return st;
    }
    WeightBuf wb;
    wb.device = &dev;
    wb.buf = std::move(*b_or);
    wb.dtype = DType::F32;
    wb.tensor_scale = 1.0f;
    return wb;
}

StatusOr<WeightBuf> upload_ik_f32(Device& dev, const WeightTensor& wt) {
    std::vector<float> vals;
    Status st = decode_tensor_f32(wt, vals);
    if (!st) return st;
    return upload_f32_vec_buf(dev, vals);
}

StatusOr<WeightBuf> upload_ik_matrix(Device& dev, const WeightTensor& wt) {
    if (!wt.data) return Status::invalid_argument("Null matrix weight: " + wt.name);
    if (wt.shape.size() == 2u) {
        auto opt = dev.upload_quantized_weight(wt.dtype, wt.data, wt.shape[0], wt.shape[1], MemDomain::DeviceLocal);
        if (opt.is_ok()) {
            WeightBuf wb;
            wb.device = &dev;
            wb.buf = std::move(*opt);
            wb.dtype = wt.dtype;
            wb.tensor_scale = wt.tensor_scale;
            return wb;
        }
    }
    auto b_or = dev.allocate(wt.nbytes, MemDomain::DeviceLocal);
    if (!b_or) return b_or.status();
    if (wt.nbytes > 0) {
        Status st = dev.copy_to_device(**b_or, 0, wt.data, wt.nbytes);
        if (!st) return st;
    }
    WeightBuf wb;
    wb.device = &dev;
    wb.buf = std::move(*b_or);
    wb.dtype = wt.dtype;
    wb.tensor_scale = wt.tensor_scale;
    return wb;
}

// Normalize Inkling 2 sconv taps into [kconv, C] F32 (row = lag 0..kconv-1):
// - If <prefix>.static_w exists: already [kconv, C]
// - Else <prefix>.weight is PyTorch conv1d [C, 1, kconv] or [C, kconv] -> reverse along kconv and transpose!
StatusOr<WeightBuf> load_sconv_taps(Device& dev, const ModelArchive& archive,
                                    const std::string& prefix, uint32_t C, uint32_t kconv) {
    if (const WeightTensor* sw = find_ik(archive, {prefix + ".static_w"})) {
        std::vector<float> vals;
        Status st = decode_tensor_f32(*sw, vals);
        if (!st) return st;
        if (vals.size() != static_cast<std::size_t>(kconv) * C) {
            return Status::invalid_argument("Unexpected sconv static_w size for " + prefix);
        }
        return upload_f32_vec_buf(dev, vals);
    }
    const WeightTensor* wt = find_ik(archive, {prefix + ".weight"});
    if (!wt) return Status::not_found("Missing Inkling 2 sconv weight: " + prefix + ".{static_w,weight}");
    std::vector<float> raw;
    Status st = decode_tensor_f32(*wt, raw);
    if (!st) return st;
    if (raw.size() != static_cast<std::size_t>(C) * kconv) {
        return Status::invalid_argument("Unexpected sconv weight size for " + prefix);
    }
    std::vector<float> taps(static_cast<std::size_t>(kconv) * C);
    for (uint32_t c = 0u; c < C; ++c) {
        for (uint32_t lag = 0u; lag < kconv; ++lag) {
            taps[static_cast<std::size_t>(lag) * C + c] =
                raw[static_cast<std::size_t>(c) * kconv + (kconv - 1u - lag)];
        }
    }
    return upload_f32_vec_buf(dev, taps);
}

// Broadcast [1], [nh], [dim], or [nh, dim] clip scale into contiguous [nh * dim] F32.
StatusOr<WeightBuf> load_clip_scale(Device& dev, const WeightTensor& wt, uint32_t nh, uint32_t dim) {
    std::vector<float> raw;
    Status st = decode_tensor_f32(wt, raw);
    if (!st) return st;
    const std::size_t total = static_cast<std::size_t>(nh) * dim;
    std::vector<float> out(total, 1.0f);
    if (raw.size() == total) {
        out = std::move(raw);
    } else if (raw.size() == 1u) {
        std::fill(out.begin(), out.end(), raw[0]);
    } else if (raw.size() == nh) {
        for (uint32_t h = 0u; h < nh; ++h) {
            for (uint32_t d = 0u; d < dim; ++d) out[static_cast<std::size_t>(h) * dim + d] = raw[h];
        }
    } else if (raw.size() == dim) {
        for (uint32_t h = 0u; h < nh; ++h) {
            for (uint32_t d = 0u; d < dim; ++d) out[static_cast<std::size_t>(h) * dim + d] = raw[d];
        }
    } else {
        return Status::invalid_argument("Unexpected clip scale shape for " + wt.name);
    }
    return upload_f32_vec_buf(dev, out);
}

Status copy_same_or_cross(Device& src_dev, const Buffer& src, std::size_t src_off,
                          Device& dst_dev, Buffer& dst, std::size_t dst_off, std::size_t bytes) {
    if (&src_dev == &dst_dev) {
        Status st = src_dev.copy_buffer(src_dev.default_stream(), src, src_off, dst, dst_off, bytes);
        if (st.is_ok()) return st;
    }
    return TransferEngine::copy(src_dev, src, src_off, dst_dev, dst, dst_off, bytes);
}

} // namespace

Status TransformerModel::load_inkling2_model(const ModelArchive& archive) {
    const uint32_t L = cfg_.num_layers;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t nh = cfg_.num_heads;
    const uint32_t nkv = cfg_.num_kv_heads;
    const uint32_t E = cfg_.num_experts;
    const uint32_t FF = (cfg_.moe_intermediate_size > 0u) ? cfg_.moe_intermediate_size : cfg_.intermediate_size;
    const uint32_t kconv = (cfg_.inkling_sconv_kernel > 0u) ? cfg_.inkling_sconv_kernel : 4u;
    const uint32_t d_rel = cfg_.inkling_d_rel;

    inkling2_ = Inkling2ModelData{};
    inkling2_.active = true;

    // 1. embed_norm.weight & attn_res.output_query
    const WeightTensor* en_wt = find_ik(archive, {"model.embed_norm.weight", "embed_norm.weight"});
    if (!en_wt) return Status::not_found("Missing Inkling 2 model.embed_norm.weight");
    {
        auto u = upload_ik_f32(*plan_.embed_device, *en_wt);
        if (!u) return u.status();
        inkling2_.embed_norm = std::move(*u);
    }

    Device* out_dev = plan_.layers.back().attn_device ? plan_.layers.back().attn_device : plan_.lm_head_device;
    const WeightTensor* oq_wt = find_ik(archive, {"model.attn_res.output_query", "attn_res.output_query"});
    if (!oq_wt) return Status::not_found("Missing Inkling 2 model.attn_res.output_query");
    {
        auto u = upload_ik_f32(*out_dev, *oq_wt);
        if (!u) return u.status();
        inkling2_.output_res_q = std::move(*u);
    }

    // 2. Cross-pass message bank queries (if looped)
    std::vector<float> cp_q, cp_kv;
    if (cfg_.has_loop()) {
        const WeightTensor* q_wt = find_ik(archive, {"model.middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_queries"});
        const WeightTensor* kv_wt = find_ik(archive, {"model.middle_cycle_cross_pass_kv_queries", "middle_cycle_cross_pass_kv_queries"});
        if (!q_wt || !kv_wt) {
            return Status::not_found("Missing Inkling 2 cross-pass query tables");
        }
        Status st = decode_tensor_f32(*q_wt, cp_q);
        if (!st) return st;
        st = decode_tensor_f32(*kv_wt, cp_kv);
        if (!st) return st;
        const uint32_t core_len = cfg_.loop_core_end - cfg_.loop_core_start;
        if (cp_q.size() != static_cast<std::size_t>(2u * core_len) * H || cp_kv.size() != cp_q.size()) {
            return Status::invalid_argument("Inkling 2 cross-pass query size mismatch");
        }
    }

    // 3. Per-physical-layer weights
    inkling2_.layers.resize(L);
    for (uint32_t l = 0u; l < L; ++l) {
        auto& lw = inkling2_.layers[l];
        Device* dev = plan_.layers[l].attn_device ? plan_.layers[l].attn_device : plan_.embed_device;
        Device* ffn_dev = plan_.layers[l].ffn_device ? plan_.layers[l].ffn_device : dev;
        lw.dev = dev;
        lw.ffn_dev = ffn_dev;
        lw.is_full = cfg_.is_full_attn_layer(l);
        lw.head_dim = (l < cfg_.layer_head_dim.size() && cfg_.layer_head_dim[l] > 0u)
                          ? cfg_.layer_head_dim[l]
                          : cfg_.head_dim;
        lw.extent = lw.is_full ? cfg_.inkling_rel_extent : cfg_.sliding_window;
        lw.window = lw.is_full ? 0u : cfg_.sliding_window;

        const std::string lp = "model.layers." + std::to_string(l) + ".";
        const std::string ap = lp + "attn.";
        const std::string gp = "blk." + std::to_string(l) + ".";

        // AttnRes queries
        if (l > 0u) {
            const WeightTensor* aq = find_ik(archive, {"model.attn_res.attn_queries." + std::to_string(l - 1u),
                                                       "attn_res.attn_queries." + std::to_string(l - 1u)});
            if (!aq) return Status::not_found("Missing Inkling 2 attn_res.attn_queries." + std::to_string(l - 1u));
            auto u = upload_ik_f32(*dev, *aq);
            if (!u) return u.status();
            lw.attn_res_q = std::move(*u);
        }
        {
            const WeightTensor* mq = find_ik(archive, {"model.attn_res.mlp_queries." + std::to_string(l),
                                                       "attn_res.mlp_queries." + std::to_string(l)});
            if (!mq) return Status::not_found("Missing Inkling 2 attn_res.mlp_queries." + std::to_string(l));
            auto u = upload_ik_f32(*dev, *mq);
            if (!u) return u.status();
            lw.mlp_res_q = std::move(*u);
        }

        // Cross-pass message query [4, H] and 4 gated controllers for core layers
        if (cfg_.has_loop() && l >= cfg_.loop_core_start && l < cfg_.loop_core_end) {
            const uint32_t ci = l - cfg_.loop_core_start;
            std::vector<float> mq4(static_cast<std::size_t>(4u) * H);
            std::memcpy(mq4.data() + static_cast<std::size_t>(0u) * H, cp_q.data()  + static_cast<std::size_t>(2u * ci) * H, H * sizeof(float));
            std::memcpy(mq4.data() + static_cast<std::size_t>(1u) * H, cp_kv.data() + static_cast<std::size_t>(2u * ci) * H, H * sizeof(float));
            std::memcpy(mq4.data() + static_cast<std::size_t>(2u) * H, cp_kv.data() + static_cast<std::size_t>(2u * ci + 1u) * H, H * sizeof(float));
            std::memcpy(mq4.data() + static_cast<std::size_t>(3u) * H, cp_q.data()  + static_cast<std::size_t>(2u * ci + 1u) * H, H * sizeof(float));
            auto u = upload_f32_vec_buf(*dev, mq4);
            if (!u) return u.status();
            lw.msg_q = std::move(*u);

            auto load_ctrl = [&](const char* which, Inkling2ControllerWeights& dst) -> Status {
                const std::string cp = lp + "controllers." + which + ".";
                const WeightTensor* wd = find_ik(archive, {cp + "down_weight"});
                const WeightTensor* wg = find_ik(archive, {cp + "gain_weight"});
                const WeightTensor* wf = find_ik(archive, {cp + "forget_weight"});
                if (!wd || !wg || !wf) return Status::not_found("Missing Inkling 2 controller weights: " + cp);
                dst.rank = wd->shape.empty() ? 0u : static_cast<uint32_t>(wd->shape[0]);
                auto ud = upload_ik_matrix(*dev, *wd); if (!ud) return ud.status();
                auto ug = upload_ik_matrix(*dev, *wg); if (!ug) return ug.status();
                auto uf = upload_ik_matrix(*dev, *wf); if (!uf) return uf.status();
                dst.down = std::move(*ud);
                dst.gain = std::move(*ug);
                dst.forget = std::move(*uf);
                return Status::ok();
            };
            Status st = load_ctrl("attn", lw.ctrl_attn); if (!st) return st;
            st = load_ctrl("k", lw.ctrl_k);              if (!st) return st;
            st = load_ctrl("v", lw.ctrl_v);              if (!st) return st;
            st = load_ctrl("mlp", lw.ctrl_mlp);          if (!st) return st;
        }

        // Input norms
        if (lw.is_full) {
            const WeightTensor* qn = find_ik(archive, {lp + "q_input_norm.weight"});
            const WeightTensor* kn = find_ik(archive, {lp + "k_input_norm.weight"});
            const WeightTensor* vn = find_ik(archive, {lp + "v_input_norm.weight"});
            if (!qn || !kn || !vn) return Status::not_found("Missing Inkling 2 full-layer q/k/v input norms at layer " + std::to_string(l));
            auto uq = upload_ik_f32(*dev, *qn); if (!uq) return uq.status();
            auto uk = upload_ik_f32(*dev, *kn); if (!uk) return uk.status();
            auto uv = upload_ik_f32(*dev, *vn); if (!uv) return uv.status();
            lw.q_input_norm = std::move(*uq);
            lw.k_input_norm = std::move(*uk);
            lw.v_input_norm = std::move(*uv);
        } else {
            const WeightTensor* an = find_ik(archive, {lp + "attn_norm.weight", gp + "attn_norm.weight"});
            if (!an) return Status::not_found("Missing Inkling 2 attn_norm.weight at layer " + std::to_string(l));
            auto ua = upload_ik_f32(*dev, *an); if (!ua) return ua.status();
            lw.attn_norm = std::move(*ua);
        }
        {
            const WeightTensor* mn = find_ik(archive, {lp + "mlp_norm.weight"});
            if (!mn) return Status::not_found("Missing Inkling 2 mlp_norm.weight at layer " + std::to_string(l));
            auto um = upload_ik_f32(*dev, *mn); if (!um) return um.status();
            lw.mlp_norm = std::move(*um);
        }

        // Attention linears
        auto load_mat = [&](const std::string& tname, WeightBuf& dst) -> Status {
            const WeightTensor* wt = find_ik(archive, {tname});
            if (!wt) return Status::not_found("Missing Inkling 2 tensor: " + tname);
            auto u = upload_ik_matrix(*dev, *wt);
            if (!u) return u.status();
            dst = std::move(*u);
            return Status::ok();
        };
        Status st = Status::ok();
        if (!(st = load_mat(ap + "wq_du.weight", lw.wq))) return st;
        if (!(st = load_mat(ap + "wk_dv.weight", lw.wk))) return st;
        if (!(st = load_mat(ap + "wv_dv.weight", lw.wv))) return st;
        if (!(st = load_mat(ap + "wr_du.weight", lw.wr))) return st;
        if (!(st = load_mat(ap + "attn_sink_proj.weight", lw.w_sink))) return st;
        if (!(st = load_mat(ap + "gate_attn.weight", lw.w_gate))) return st;
        if (!(st = load_mat(ap + "wo_ud.weight", lw.wo))) return st;

        // Clip scales ([nh * hd] and [nh * d_rel] F32)
        if (const WeightTensor* qs = find_ik(archive, {ap + "q_l2_clip.scale"})) {
            auto u = load_clip_scale(*dev, *qs, nh, lw.head_dim);
            if (!u) return u.status();
            lw.q_l2_scale = std::move(*u);
        } else {
            return Status::not_found("Missing Inkling 2 " + ap + "q_l2_clip.scale");
        }
        if (const WeightTensor* rs = find_ik(archive, {ap + "rel_l2_clip.scale"})) {
            auto u = load_clip_scale(*dev, *rs, nh, d_rel);
            if (!u) return u.status();
            lw.r_l2_scale = std::move(*u);
        } else {
            return Status::not_found("Missing Inkling 2 " + ap + "rel_l2_clip.scale");
        }

        // Relative logits projection: stored [d_rel, extent] -> transpose to [extent, d_rel] F32 for coalesced GPU reads!
        if (const WeightTensor* rp = find_ik(archive, {ap + "rel_logits_proj.proj"})) {
            std::vector<float> raw;
            if (!(st = decode_tensor_f32(*rp, raw))) return st;
            if (raw.size() != static_cast<std::size_t>(d_rel) * lw.extent) {
                return Status::invalid_argument("Unexpected rel_logits_proj.proj size at layer " + std::to_string(l));
            }
            std::vector<float> trans(raw.size());
            for (uint32_t r = 0u; r < d_rel; ++r) {
                for (uint32_t e = 0u; e < lw.extent; ++e) {
                    trans[static_cast<std::size_t>(e) * d_rel + r] =
                        raw[static_cast<std::size_t>(r) * lw.extent + e];
                }
            }
            auto u = upload_f32_vec_buf(*dev, trans);
            if (!u) return u.status();
            lw.rel_proj_t = std::move(*u);
        } else {
            return Status::not_found("Missing Inkling 2 " + ap + "rel_logits_proj.proj");
        }

        // Short convolutions (k, v, attn, mlp) + full-layer dynamic projections
        const uint32_t kv_dim = nkv * lw.head_dim;
        {
            auto uk = load_sconv_taps(*dev, archive, ap + "k_sconv", kv_dim, kconv); if (!uk) return uk.status();
            auto uv = load_sconv_taps(*dev, archive, ap + "v_sconv", kv_dim, kconv); if (!uv) return uv.status();
            auto ua = load_sconv_taps(*dev, archive, lp + "attn_sconv", H, kconv);   if (!ua) return ua.status();
            auto um = load_sconv_taps(*dev, archive, lp + "mlp_sconv", H, kconv);    if (!um) return um.status();
            lw.k_sconv_taps = std::move(*uk);
            lw.v_sconv_taps = std::move(*uv);
            lw.attn_sconv_taps = std::move(*ua);
            lw.mlp_sconv_taps = std::move(*um);
        }
        if (lw.is_full) {
            if (!(st = load_mat(ap + "k_sconv.weight_proj", lw.k_sconv_dyn_w))) return st;
            if (!(st = load_mat(ap + "v_sconv.weight_proj", lw.v_sconv_dyn_w))) return st;
        }

        // MoE router + bias
        {
            const WeightTensor* rw = find_ik(archive, {lp + "mlp.gate.weight", gp + "ffn_gate_inp.weight"});
            if (!rw) return Status::not_found("Missing Inkling 2 mlp.gate.weight at layer " + std::to_string(l));
            auto u = upload_ik_matrix(*dev, *rw);
            if (!u) return u.status();
            lw.moe_router = std::move(*u);
        }
        {
            const WeightTensor* rb = find_ik(archive, {gp + "ffn_gate_inp.bias", lp + "mlp.gate.bias"});
            if (!rb) return Status::not_found("Missing Inkling 2 mlp.gate.bias at layer " + std::to_string(l));
            if (!(st = decode_tensor_f32(*rb, lw.moe_router_bias))) return st;
            if (lw.moe_router_bias.size() != E) {
                return Status::invalid_argument("Inkling 2 mlp.gate.bias size mismatch at layer " + std::to_string(l));
            }
        }

        // Routed experts (3D stacked tensors already normalized by safetensors.cpp)
        const WeightTensor* gw = find_ik(archive, {gp + "ffn_gate_exps.weight"});
        const WeightTensor* uw = find_ik(archive, {gp + "ffn_up_exps.weight"});
        const WeightTensor* dw = find_ik(archive, {gp + "ffn_down_exps.weight"});
        if (!gw || !uw || !dw) {
            return Status::not_found("Missing Inkling 2 routed experts at layer " + std::to_string(l));
        }
        const std::size_t g_exp_bytes = static_cast<std::size_t>(FF) * dtype_nbytes(gw->dtype, H);
        const std::size_t u_exp_bytes = static_cast<std::size_t>(FF) * dtype_nbytes(uw->dtype, H);
        const std::size_t d_exp_bytes = static_cast<std::size_t>(H) * dtype_nbytes(dw->dtype, FF);
        const auto* g_base = static_cast<const uint8_t*>(gw->data);
        const auto* u_base = static_cast<const uint8_t*>(uw->data);
        const auto* d_base = static_cast<const uint8_t*>(dw->data);

        lw.gate_exps.resize(E);
        lw.up_exps.resize(E);
        lw.down_exps.resize(E);
        for (uint32_t e = 0u; e < E; ++e) {
            Device* edev = (e < plan_.layers[l].expert_devices.size() && plan_.layers[l].expert_devices[e])
                               ? plan_.layers[l].expert_devices[e]
                               : ffn_dev;
            auto upload_exp = [&](const uint8_t* src, std::size_t bytes, DType dt,
                                  uint64_t rows, uint64_t cols, float tscale) -> StatusOr<WeightBuf> {
                auto opt = edev->upload_quantized_weight(dt, src, rows, cols, MemDomain::DeviceLocal);
                if (opt.is_ok()) {
                    WeightBuf wb;
                    wb.device = edev;
                    wb.buf = std::move(*opt);
                    wb.dtype = dt;
                    wb.tensor_scale = tscale;
                    return wb;
                }
                auto b_or = edev->allocate(bytes, MemDomain::DeviceLocal);
                if (!b_or) return b_or.status();
                Status cst = edev->copy_to_device(**b_or, 0, src, bytes);
                if (!cst) return cst;
                WeightBuf wb;
                wb.device = edev;
                wb.buf = std::move(*b_or);
                wb.dtype = dt;
                wb.tensor_scale = tscale;
                return wb;
            };
            auto eg = upload_exp(g_base + static_cast<std::size_t>(e) * g_exp_bytes, g_exp_bytes, gw->dtype, FF, H, gw->tensor_scale);
            if (!eg) return eg.status();
            auto eu = upload_exp(u_base + static_cast<std::size_t>(e) * u_exp_bytes, u_exp_bytes, uw->dtype, FF, H, uw->tensor_scale);
            if (!eu) return eu.status();
            auto ed = upload_exp(d_base + static_cast<std::size_t>(e) * d_exp_bytes, d_exp_bytes, dw->dtype, H, FF, dw->tensor_scale);
            if (!ed) return ed.status();
            lw.gate_exps[e] = std::move(*eg);
            lw.up_exps[e] = std::move(*eu);
            lw.down_exps[e] = std::move(*ed);
        }
    }

    // 4. Per-layer-application stateful short-conv buffers (0 .. num_layer_apps() - 1)
    const uint32_t n_apps = cfg_.num_layer_apps();
    const uint32_t km1 = (kconv > 1u) ? (kconv - 1u) : 1u;
    inkling2_.app_states.resize(n_apps);
    for (uint32_t app = 0u; app < n_apps; ++app) {
        const uint32_t pl = cfg_.app_to_phys_layer(app);
        Device& dev = *inkling2_.layers[pl].dev;
        const uint32_t kv_dim = nkv * inkling2_.layers[pl].head_dim;
        auto alloc_zero = [&](std::size_t elems, BufferPtr& dst) -> Status {
            const std::size_t bytes = elems * sizeof(float);
            auto b_or = dev.allocate(bytes, MemDomain::DeviceLocal);
            if (!b_or) return b_or.status();
            Status st = dev.fill_zero(dev.default_stream(), **b_or, 0, bytes);
            if (!st) return st;
            dst = std::move(*b_or);
            return Status::ok();
        };
        auto& as = inkling2_.app_states[app];
        as.dev = &dev;
        as.kv_elems = static_cast<std::size_t>(km1) * kv_dim;
        as.h_elems = static_cast<std::size_t>(km1) * H;
        Status st = alloc_zero(as.kv_elems, as.k_sconv_state); if (!st) return st;
        st = alloc_zero(as.kv_elems, as.v_sconv_state);        if (!st) return st;
        st = alloc_zero(as.h_elems, as.attn_sconv_state);      if (!st) return st;
        st = alloc_zero(as.h_elems, as.mlp_sconv_state);       if (!st) return st;
    }

    SI_LOG_INFO("Loaded Inkling 2 model: %u physical layers -> %u layer apps (loop [%u..%u) x %u), H=%u, nh=%u/%u, E=%u top-%u, unpadded_vocab=%u",
                L, n_apps, cfg_.loop_core_start, cfg_.loop_core_end, cfg_.loop_num_passes,
                H, nh, nkv, E, cfg_.num_experts_per_tok, effective_vocab_size());
    return Status::ok();
}

StatusOr<std::pair<Device*, BufferPtr>> TransformerModel::forward_inkling2_trunk(
    Device* cur_dev, BufferPtr h_buf, uint32_t seq_q, uint32_t pos_offset) {
    if (!inkling2_.active) {
        return Status::invalid_argument("Inkling 2 model weights not initialized");
    }
    const uint32_t L = cfg_.num_layers;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t nh = cfg_.num_heads;
    const uint32_t nkv = cfg_.num_kv_heads;
    const uint32_t E = cfg_.num_experts;
    const uint32_t top_k = cfg_.num_experts_per_tok;
    const uint32_t FF = (cfg_.moe_intermediate_size > 0u) ? cfg_.moe_intermediate_size : cfg_.intermediate_size;
    const uint32_t kconv = (cfg_.inkling_sconv_kernel > 0u) ? cfg_.inkling_sconv_kernel : 4u;
    const uint32_t d_rel = cfg_.inkling_d_rel;
    const uint32_t block_sz = (cfg_.inkling_attn_res_block > 0u) ? cfg_.inkling_attn_res_block : L;
    const float eps = cfg_.rms_norm_eps;
    const float route_scale = (cfg_.expert_weights_scale > 0.0f) ? cfg_.expert_weights_scale : 1.0f;
    const std::size_t mh_bytes = static_cast<std::size_t>(seq_q) * H * sizeof(float);

    Status st = kv_cache_.ensure_blocks_for(pos_offset + seq_q);
    if (!st) return st;

    auto clone_buf = [&](Device& dev, const Buffer& src, std::size_t bytes) -> StatusOr<BufferPtr> {
        auto dst_or = dev.allocate(bytes, MemDomain::DeviceLocal);
        if (!dst_or) return dst_or.status();
        Status cst = copy_same_or_cross(dev, src, 0, dev, **dst_or, 0, bytes);
        if (!cst) return cst;
        return std::move(*dst_or);
    };

    auto move_to_dev = [&](Device*& src_dev, BufferPtr& buf, Device& dst_dev, std::size_t bytes) -> Status {
        if (src_dev == &dst_dev) return Status::ok();
        auto dst_or = dst_dev.allocate(bytes, MemDomain::DeviceLocal);
        if (!dst_or) return dst_or.status();
        Status cst = transfer_buffer(*src_dev, *buf, 0, dst_dev, **dst_or, 0, bytes);
        if (!cst) return cst;
        buf = std::move(*dst_or);
        src_dev = &dst_dev;
        return Status::ok();
    };

    // 1. Weighted embed_norm: cur = rms(embed(ids), embed_norm.weight)
    {
        auto cur_or = cur_dev->allocate(mh_bytes, MemDomain::DeviceLocal);
        if (!cur_or) return cur_or.status();
        if (!(st = cur_dev->op_rmsnorm(cur_dev->default_stream(), *h_buf, *inkling2_.embed_norm.buf, **cur_or,
                                       {.rows = seq_q, .cols = H, .eps = eps, .add_one = false}))) return st;
        h_buf = std::move(*cur_or);
    }

    struct StateEntry {
        Device* dev = nullptr;
        BufferPtr buf;
    };
    auto clone_state_vec = [&](const std::vector<StateEntry>& src) -> StatusOr<std::vector<StateEntry>> {
        std::vector<StateEntry> dst;
        dst.reserve(src.size());
        for (const auto& se : src) {
            auto c_or = clone_buf(*se.dev, *se.buf, mh_bytes);
            if (!c_or) return c_or.status();
            dst.push_back({se.dev, std::move(*c_or)});
        }
        return dst;
    };

    auto run_attn_res_mix = [&](Device& dev, const std::vector<StateEntry>& states,
                                const WeightBuf& query, uint32_t n_queries, Buffer& out) -> Status {
        std::vector<BufferPtr> tmp_moved;
        std::vector<const Buffer*> ptrs;
        ptrs.reserve(states.size());
        for (const auto& se : states) {
            if (se.dev == &dev) {
                ptrs.push_back(se.buf.get());
            } else {
                auto tb_or = dev.allocate(mh_bytes, MemDomain::DeviceLocal);
                if (!tb_or) return tb_or.status();
                Status cst = transfer_buffer(*se.dev, *se.buf, 0, dev, **tb_or, 0, mh_bytes);
                if (!cst) return cst;
                ptrs.push_back(tb_or->get());
                tmp_moved.push_back(std::move(*tb_or));
            }
        }
        return dev.op_inkling2_attn_res_mix(dev.default_stream(), ptrs.data(),
                                            static_cast<uint32_t>(ptrs.size()),
                                            *query.buf, out, seq_q, n_queries, H, eps);
    };

    auto run_controller = [&](Device& dev, const Buffer& x, const Buffer& msg,
                              const Inkling2ControllerWeights& ctrl, Buffer& out) -> Status {
        Stream& s = dev.default_stream();
        auto cat_or = dev.allocate(static_cast<std::size_t>(seq_q) * (2u * H) * sizeof(float), MemDomain::DeviceLocal);
        if (!cat_or) return cat_or.status();
        auto g_or = dev.allocate(static_cast<std::size_t>(seq_q) * ctrl.rank * sizeof(float), MemDomain::DeviceLocal);
        if (!g_or) return g_or.status();
        auto f_or = dev.allocate(mh_bytes, MemDomain::DeviceLocal);
        if (!f_or) return f_or.status();
        auto gn_or = dev.allocate(mh_bytes, MemDomain::DeviceLocal);
        if (!gn_or) return gn_or.status();

        Status cst = dev.op_inkling2_rms_concat(s, x, msg, **cat_or, seq_q, H, eps);
        if (!cst) return cst;
        cst = dev.op_gemm(s, **cat_or, *ctrl.down.buf, **g_or,
                          {.M = seq_q, .N = ctrl.rank, .K = 2u * H, .trans_b = true,
                           .alpha = ctrl.down.tensor_scale, .b_dtype = ctrl.down.dtype});
        if (!cst) return cst;
        cst = dev.op_gemm(s, **g_or, *ctrl.forget.buf, **f_or,
                          {.M = seq_q, .N = H, .K = ctrl.rank, .trans_b = true,
                           .alpha = ctrl.forget.tensor_scale, .b_dtype = ctrl.forget.dtype});
        if (!cst) return cst;
        cst = dev.op_gemm(s, **g_or, *ctrl.gain.buf, **gn_or,
                          {.M = seq_q, .N = H, .K = ctrl.rank, .trans_b = true,
                           .alpha = ctrl.gain.tensor_scale, .b_dtype = ctrl.gain.dtype});
        if (!cst) return cst;
        return dev.op_inkling2_controller_blend(s, x, msg, **f_or, **gn_or, out, seq_q, H);
    };

    auto run_layer = [&](uint32_t ip, uint32_t app_idx, Device*& io_dev, BufferPtr& cur,
                         std::vector<StateEntry>& blocks,
                         const std::array<BufferPtr, 4>* msgs) -> Status {
        const auto& lw = inkling2_.layers[ip];
        auto& as = inkling2_.app_states[app_idx];
        Device& dev = *lw.dev;
        Stream& s = dev.default_stream();
        Status lst = move_to_dev(io_dev, cur, dev, mh_bytes);
        if (!lst) return lst;

        auto inp_or = clone_buf(dev, *cur, mh_bytes);
        if (!inp_or) return inp_or.status();
        BufferPtr inp = std::move(*inp_or);

        // Attention input AttnRes mix
        BufferPtr xq, xk, xv;
        if (ip > 0u) {
            std::vector<StateEntry> all_st;
            all_st.reserve(blocks.size() + 1u);
            for (const auto& b : blocks) all_st.push_back({b.dev, b.buf});
            all_st.push_back({&dev, cur});
            const uint32_t nq = lw.is_full ? 3u : 1u;
            auto mix_or = dev.allocate(static_cast<std::size_t>(nq) * mh_bytes, MemDomain::DeviceLocal);
            if (!mix_or) return mix_or.status();
            if (!(lst = run_attn_res_mix(dev, all_st, lw.attn_res_q, nq, **mix_or))) return lst;
            if (lw.is_full) {
                auto b0 = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!b0) return b0.status();
                auto b1 = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!b1) return b1.status();
                auto b2 = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!b2) return b2.status();
                if (!(lst = copy_same_or_cross(dev, **mix_or, 0,            dev, **b0, 0, mh_bytes))) return lst;
                if (!(lst = copy_same_or_cross(dev, **mix_or, mh_bytes,     dev, **b1, 0, mh_bytes))) return lst;
                if (!(lst = copy_same_or_cross(dev, **mix_or, 2u * mh_bytes, dev, **b2, 0, mh_bytes))) return lst;
                xq = std::move(*b0);
                xk = std::move(*b1);
                xv = std::move(*b2);
            } else {
                xq = std::move(*mix_or);
                xk = xq;
                xv = xq;
            }
        } else {
            xq = cur;
            xk = cur;
            xv = cur;
        }

        // Cross-pass controllers for q, k, v inputs
        if (msgs) {
            auto cq = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!cq) return cq.status();
            auto ck = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!ck) return ck.status();
            auto cv = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!cv) return cv.status();
            if (!(lst = run_controller(dev, *xq, *(*msgs)[0], lw.ctrl_attn, **cq))) return lst;
            if (!(lst = run_controller(dev, *xk, *(*msgs)[1], lw.ctrl_k,    **ck))) return lst;
            if (!(lst = run_controller(dev, *xv, *(*msgs)[2], lw.ctrl_v,    **cv))) return lst;
            xq = std::move(*cq);
            xk = std::move(*ck);
            xv = std::move(*cv);
        }

        // Input RMSNorms
        if (lw.is_full) {
            auto nq = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!nq) return nq.status();
            auto nk = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!nk) return nk.status();
            auto nv = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!nv) return nv.status();
            if (!(lst = dev.op_rmsnorm(s, *xq, *lw.q_input_norm.buf, **nq, {.rows = seq_q, .cols = H, .eps = eps, .add_one = false}))) return lst;
            if (!(lst = dev.op_rmsnorm(s, *xk, *lw.k_input_norm.buf, **nk, {.rows = seq_q, .cols = H, .eps = eps, .add_one = false}))) return lst;
            if (!(lst = dev.op_rmsnorm(s, *xv, *lw.v_input_norm.buf, **nv, {.rows = seq_q, .cols = H, .eps = eps, .add_one = false}))) return lst;
            xq = std::move(*nq);
            xk = std::move(*nk);
            xv = std::move(*nv);
        } else {
            auto nq = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!nq) return nq.status();
            if (!(lst = dev.op_rmsnorm(s, *xq, *lw.attn_norm.buf, **nq, {.rows = seq_q, .cols = H, .eps = eps, .add_one = false}))) return lst;
            if (msgs) {
                auto nk = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!nk) return nk.status();
                auto nv = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!nv) return nv.status();
                if (!(lst = dev.op_rmsnorm(s, *xk, *lw.attn_norm.buf, **nk, {.rows = seq_q, .cols = H, .eps = eps, .add_one = false}))) return lst;
                if (!(lst = dev.op_rmsnorm(s, *xv, *lw.attn_norm.buf, **nv, {.rows = seq_q, .cols = H, .eps = eps, .add_one = false}))) return lst;
                xq = std::move(*nq);
                xk = std::move(*nk);
                xv = std::move(*nv);
            } else {
                xq = std::move(*nq);
                xk = xq;
                xv = xq;
            }
        }

        // Attention projections
        const uint32_t hd = lw.head_dim;
        const uint32_t q_dim = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t r_dim = nh * d_rel;

        auto q_buf    = dev.allocate(static_cast<std::size_t>(seq_q) * q_dim * sizeof(float), MemDomain::DeviceLocal);  if (!q_buf) return q_buf.status();
        auto k_raw    = dev.allocate(static_cast<std::size_t>(seq_q) * kv_dim * sizeof(float), MemDomain::DeviceLocal); if (!k_raw) return k_raw.status();
        auto v_raw    = dev.allocate(static_cast<std::size_t>(seq_q) * kv_dim * sizeof(float), MemDomain::DeviceLocal); if (!v_raw) return v_raw.status();
        auto k_conv   = dev.allocate(static_cast<std::size_t>(seq_q) * kv_dim * sizeof(float), MemDomain::DeviceLocal); if (!k_conv) return k_conv.status();
        auto v_conv   = dev.allocate(static_cast<std::size_t>(seq_q) * kv_dim * sizeof(float), MemDomain::DeviceLocal); if (!v_conv) return v_conv.status();
        auto r_buf    = dev.allocate(static_cast<std::size_t>(seq_q) * r_dim * sizeof(float), MemDomain::DeviceLocal);  if (!r_buf) return r_buf.status();
        auto sink_buf = dev.allocate(static_cast<std::size_t>(seq_q) * nh * sizeof(float), MemDomain::DeviceLocal);     if (!sink_buf) return sink_buf.status();
        auto gate_buf = dev.allocate(static_cast<std::size_t>(seq_q) * q_dim * sizeof(float), MemDomain::DeviceLocal);  if (!gate_buf) return gate_buf.status();
        auto ao_buf   = dev.allocate(static_cast<std::size_t>(seq_q) * q_dim * sizeof(float), MemDomain::DeviceLocal);  if (!ao_buf) return ao_buf.status();
        auto o_proj   = dev.allocate(mh_bytes, MemDomain::DeviceLocal);                                                 if (!o_proj) return o_proj.status();
        auto a_out    = dev.allocate(mh_bytes, MemDomain::DeviceLocal);                                                 if (!a_out) return a_out.status();

        if (!(lst = dev.op_gemm(s, *xq, *lw.wq.buf, **q_buf,       {.M = seq_q, .N = q_dim,  .K = H, .trans_b = true, .alpha = lw.wq.tensor_scale,     .b_dtype = lw.wq.dtype}))) return lst;
        if (!(lst = dev.op_gemm(s, *xk, *lw.wk.buf, **k_raw,       {.M = seq_q, .N = kv_dim, .K = H, .trans_b = true, .alpha = lw.wk.tensor_scale,     .b_dtype = lw.wk.dtype}))) return lst;
        if (!(lst = dev.op_gemm(s, *xv, *lw.wv.buf, **v_raw,       {.M = seq_q, .N = kv_dim, .K = H, .trans_b = true, .alpha = lw.wv.tensor_scale,     .b_dtype = lw.wv.dtype}))) return lst;
        if (!(lst = dev.op_gemm(s, *xq, *lw.wr.buf, **r_buf,       {.M = seq_q, .N = r_dim,  .K = H, .trans_b = true, .alpha = lw.wr.tensor_scale,     .b_dtype = lw.wr.dtype}))) return lst;
        if (!(lst = dev.op_gemm(s, *xq, *lw.w_sink.buf, **sink_buf,{.M = seq_q, .N = nh,     .K = H, .trans_b = true, .alpha = lw.w_sink.tensor_scale, .b_dtype = lw.w_sink.dtype}))) return lst;
        if (!(lst = dev.op_gemm(s, *xq, *lw.w_gate.buf, **gate_buf,{.M = seq_q, .N = q_dim,  .K = H, .trans_b = true, .alpha = lw.w_gate.tensor_scale, .b_dtype = lw.w_gate.dtype}))) return lst;

        BufferPtr dk_buf, dv_buf;
        if (lw.is_full) {
            auto dkb = dev.allocate(static_cast<std::size_t>(seq_q) * nkv * kconv * sizeof(float), MemDomain::DeviceLocal); if (!dkb) return dkb.status();
            auto dvb = dev.allocate(static_cast<std::size_t>(seq_q) * nkv * kconv * sizeof(float), MemDomain::DeviceLocal); if (!dvb) return dvb.status();
            if (!(lst = dev.op_gemm(s, *xk, *lw.k_sconv_dyn_w.buf, **dkb, {.M = seq_q, .N = nkv * kconv, .K = H, .trans_b = true, .alpha = lw.k_sconv_dyn_w.tensor_scale, .b_dtype = lw.k_sconv_dyn_w.dtype}))) return lst;
            if (!(lst = dev.op_gemm(s, *xv, *lw.v_sconv_dyn_w.buf, **dvb, {.M = seq_q, .N = nkv * kconv, .K = H, .trans_b = true, .alpha = lw.v_sconv_dyn_w.tensor_scale, .b_dtype = lw.v_sconv_dyn_w.dtype}))) return lst;
            dk_buf = std::move(*dkb);
            dv_buf = std::move(*dvb);
        }

        if (!(lst = dev.op_inkling2_sconv_res(s, **k_raw, *lw.k_sconv_taps.buf, dk_buf.get(),
                                              *as.k_sconv_state, **k_conv, seq_q, kv_dim, lw.is_full ? nkv : 0u, kconv, true))) return lst;
        if (!(lst = dev.op_inkling2_sconv_res(s, **v_raw, *lw.v_sconv_taps.buf, dv_buf.get(),
                                              *as.v_sconv_state, **v_conv, seq_q, kv_dim, lw.is_full ? nkv : 0u, kconv, true))) return lst;

        // L2-clip Q/K/R + optional log-tau + weightless V RMSNorm + KV store
        if (!(lst = dev.op_inkling2_l2clip_vnorm_kv_store(
                  s, **q_buf, *lw.q_l2_scale.buf, **k_conv, **v_conv,
                  **r_buf, *lw.r_l2_scale.buf,
                  kv_cache_.k_buffer_mut(app_idx), kv_cache_.v_buffer_mut(app_idx),
                  seq_q, pos_offset, nh, nkv, hd, d_rel,
                  cfg_.inkling_qk_l2_clip, cfg_.inkling_rel_l2_clip,
                  lw.is_full ? cfg_.inkling_log_n_floor : 0.0f,
                  lw.is_full ? cfg_.inkling_log_alpha : 0.0f,
                  eps, kv_cache_.kv_dtype()))) return lst;

        // Relative-bias + sink attention + sigmoid gate
        if (!(lst = dev.op_inkling2_attn_rel_sink(
                  s, **q_buf, kv_cache_.k_buffer(app_idx), kv_cache_.v_buffer(app_idx),
                  **r_buf, *lw.rel_proj_t.buf, **sink_buf, **gate_buf, **ao_buf,
                  seq_q, pos_offset + seq_q, pos_offset, nh, nkv, hd, d_rel,
                  lw.extent, lw.window, kv_cache_.kv_dtype()))) return lst;

        // O projection + attn_sconv
        if (!(lst = dev.op_gemm(s, **ao_buf, *lw.wo.buf, **o_proj,
                                {.M = seq_q, .N = H, .K = q_dim, .trans_b = true, .alpha = lw.wo.tensor_scale, .b_dtype = lw.wo.dtype}))) return lst;
        if (!(lst = dev.op_inkling2_sconv_res(s, **o_proj, *lw.attn_sconv_taps.buf, nullptr,
                                              *as.attn_sconv_state, **a_out, seq_q, H, 0u, kconv, true))) return lst;

        // Block residual update
        if (block_sz > 0u && (ip % block_sz) == 0u) {
            blocks.push_back({&dev, std::move(inp)});
            cur = std::move(*a_out);
        } else {
            auto next_c = dev.allocate(mh_bytes, MemDomain::DeviceLocal);
            if (!next_c) return next_c.status();
            if (!(lst = dev.op_add(s, *inp, **a_out, **next_c, {.count = seq_q * H}))) return lst;
            cur = std::move(*next_c);
        }

        // MLP input AttnRes mix + optional controller + mlp_norm
        auto ffn_in_or = clone_buf(dev, *cur, mh_bytes);
        if (!ffn_in_or) return ffn_in_or.status();
        BufferPtr ffn_in = std::move(*ffn_in_or);

        BufferPtr m_buf;
        {
            std::vector<StateEntry> all_st;
            all_st.reserve(blocks.size() + 1u);
            for (const auto& b : blocks) all_st.push_back({b.dev, b.buf});
            all_st.push_back({&dev, cur});
            auto mb = dev.allocate(mh_bytes, MemDomain::DeviceLocal);
            if (!mb) return mb.status();
            if (!(lst = run_attn_res_mix(dev, all_st, lw.mlp_res_q, 1u, **mb))) return lst;
            m_buf = std::move(*mb);
        }
        if (msgs) {
            auto cm = dev.allocate(mh_bytes, MemDomain::DeviceLocal);
            if (!cm) return cm.status();
            if (!(lst = run_controller(dev, *m_buf, *(*msgs)[3], lw.ctrl_mlp, **cm))) return lst;
            m_buf = std::move(*cm);
        }
        {
            auto mn = dev.allocate(mh_bytes, MemDomain::DeviceLocal);
            if (!mn) return mn.status();
            if (!(lst = dev.op_rmsnorm(s, *m_buf, *lw.mlp_norm.buf, **mn, {.rows = seq_q, .cols = H, .eps = eps, .add_one = false}))) return lst;
            m_buf = std::move(*mn);
        }

        // Sigmoid + bias top-k MoE with SiTU softcap
        auto rtr_buf = dev.allocate(static_cast<std::size_t>(seq_q) * E * sizeof(float), MemDomain::DeviceLocal);
        if (!rtr_buf) return rtr_buf.status();
        if (!(lst = dev.op_gemm(s, *m_buf, *lw.moe_router.buf, **rtr_buf,
                                {.M = seq_q, .N = E, .K = H, .trans_b = true, .alpha = lw.moe_router.tensor_scale, .b_dtype = lw.moe_router.dtype}))) return lst;

        std::vector<float> rtr_host(static_cast<std::size_t>(seq_q) * E);
        if (!(lst = dev.copy_from_device(rtr_host.data(), **rtr_buf, 0, rtr_host.size() * sizeof(float)))) return lst;

        // Group active tokens per expert
        struct TokAssign { uint32_t tok; float weight; };
        std::unordered_map<uint32_t, std::vector<TokAssign>> groups;
        std::vector<uint32_t> order(E);
        std::iota(order.begin(), order.end(), 0u);
        std::vector<float> pr(E), score(E);
        for (uint32_t t = 0u; t < seq_q; ++t) {
            const float* row = rtr_host.data() + static_cast<std::size_t>(t) * E;
            for (uint32_t e = 0u; e < E; ++e) {
                pr[e] = 1.0f / (1.0f + std::exp(-row[e]));
                score[e] = pr[e] + lw.moe_router_bias[e];
            }
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                              [&](uint32_t a, uint32_t b) {
                                  if (score[a] != score[b]) return score[a] > score[b];
                                  return a < b;
                              });
            float wsum = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) wsum += pr[order[k]];
            const float inv_w = route_scale / (wsum + 1e-20f);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t eid = order[k];
                groups[eid].push_back({t, pr[eid] * inv_w});
            }
            stats_.moe_expert_dispatches += top_k;
        }

        auto moe_b = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!moe_b) return moe_b.status();
        auto y_out = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!y_out) return y_out.status();

        // Reusable per-device scratch buffers (avoids O(E) cudaMalloc/cudaFree per layer!)
        struct DevExpScratch {
            uint32_t cap_m = 0u;
            BufferPtr xe, g, u, a, y;
        };
        std::unordered_map<Device*, DevExpScratch> scratch_by_dev;
        auto ensure_exp_scratch = [&](Device& edev, uint32_t me, bool need_xe) -> Status {
            auto& sc = scratch_by_dev[&edev];
            if (me > sc.cap_m || (need_xe && !sc.xe)) {
                const uint32_t new_m = std::max(me, sc.cap_m);
                if (need_xe) {
                    auto b = edev.allocate(static_cast<std::size_t>(new_m) * H * sizeof(float), MemDomain::DeviceLocal);
                    if (!b) return b.status();
                    sc.xe = std::move(*b);
                }
                if (new_m > sc.cap_m) {
                    auto gb = edev.allocate(static_cast<std::size_t>(new_m) * FF * sizeof(float), MemDomain::DeviceLocal); if (!gb) return gb.status();
                    auto ub = edev.allocate(static_cast<std::size_t>(new_m) * FF * sizeof(float), MemDomain::DeviceLocal); if (!ub) return ub.status();
                    auto ab = edev.allocate(static_cast<std::size_t>(new_m) * FF * sizeof(float), MemDomain::DeviceLocal); if (!ab) return ab.status();
                    auto yb = edev.allocate(static_cast<std::size_t>(new_m) * H * sizeof(float), MemDomain::DeviceLocal);  if (!yb) return yb.status();
                    sc.g = std::move(*gb); sc.u = std::move(*ub); sc.a = std::move(*ab); sc.y = std::move(*yb);
                    sc.cap_m = new_m;
                }
            }
            return Status::ok();
        };

        if (seq_q == 1u) {
            // Fast zero-copy M=1 decode path: experts on `dev` stay 100% on-device (no m_host/y_host round-trips!)
            if (!(lst = dev.fill_zero(s, **moe_b, 0, mh_bytes))) return lst;
            bool need_cpu = false;
            for (const auto& [eid, assigns] : groups) {
                if (lw.gate_exps[eid].device != &dev) { need_cpu = true; break; }
            }
            std::vector<float> m_host;
            std::vector<float> cpu_acc;
            if (need_cpu) {
                m_host.resize(H);
                cpu_acc.assign(H, 0.0f);
                if (!(lst = dev.copy_from_device(m_host.data(), *m_buf, 0, mh_bytes))) return lst;
            }
            std::vector<float> y_host;
            for (const auto& [eid, assigns] : groups) {
                const auto& wg = lw.gate_exps[eid];
                const auto& wu = lw.up_exps[eid];
                const auto& wd = lw.down_exps[eid];
                Device& edev = *wg.device;
                Stream& es = edev.default_stream();
                const bool on_dev = (&edev == &dev);
                if (!(lst = ensure_exp_scratch(edev, 1u, !on_dev))) return lst;
                auto& sc = scratch_by_dev[&edev];
                const Buffer* x_in = on_dev ? m_buf.get() : sc.xe.get();
                if (!on_dev) {
                    if (!(lst = edev.copy_to_device(*sc.xe, 0, m_host.data(), mh_bytes))) return lst;
                }
                if (!(lst = edev.op_gemm(es, *x_in, *wg.buf, *sc.g,
                                         {.M = 1u, .N = FF, .K = H, .trans_b = true, .alpha = wg.tensor_scale, .b_dtype = wg.dtype}))) return lst;
                if (!(lst = edev.op_gemm(es, *x_in, *wu.buf, *sc.u,
                                         {.M = 1u, .N = FF, .K = H, .trans_b = true, .alpha = wu.tensor_scale, .b_dtype = wu.dtype}))) return lst;
                if (!(lst = edev.op_inkling2_situ_mul(es, *sc.g, *sc.u, *sc.a, FF,
                                                      cfg_.inkling_gate_softcap, cfg_.inkling_up_softcap))) return lst;
                if (!(lst = edev.op_gemm(es, *sc.a, *wd.buf, *sc.y,
                                         {.M = 1u, .N = H, .K = FF, .trans_b = true, .alpha = wd.tensor_scale, .b_dtype = wd.dtype}))) return lst;
                const float w = assigns[0].weight;
                if (on_dev) {
                    if (!(lst = dev.op_scale_add(s, *sc.y, **moe_b, {.count = H, .scale = w}))) return lst;
                } else {
                    y_host.resize(H);
                    if (!(lst = edev.copy_from_device(y_host.data(), *sc.y, 0, mh_bytes))) return lst;
                    for (uint32_t d = 0u; d < H; ++d) cpu_acc[d] += w * y_host[d];
                }
            }
            if (need_cpu) {
                if (!(lst = ensure_exp_scratch(dev, 1u, true))) return lst;
                auto& dsc = scratch_by_dev[&dev];
                if (!(lst = dev.copy_to_device(*dsc.xe, 0, cpu_acc.data(), mh_bytes))) return lst;
                if (!(lst = dev.op_scale_add(s, *dsc.xe, **moe_b, {.count = H, .scale = 1.0f}))) return lst;
            }
        } else {
            // Multi-token prefill MoE: hoisted per-device scratch buffers eliminate per-expert cudaMalloc/cudaFree.
            std::vector<float> m_host(static_cast<std::size_t>(seq_q) * H);
            if (!(lst = dev.copy_from_device(m_host.data(), *m_buf, 0, mh_bytes))) return lst;
            std::vector<float> moe_acc(static_cast<std::size_t>(seq_q) * H, 0.0f);
            std::vector<float> xe_host, y_host;
            for (const auto& [eid, assigns] : groups) {
                const uint32_t me = static_cast<uint32_t>(assigns.size());
                const auto& wg = lw.gate_exps[eid];
                const auto& wu = lw.up_exps[eid];
                const auto& wd = lw.down_exps[eid];
                Device& edev = *wg.device;
                Stream& es = edev.default_stream();
                if (!(lst = ensure_exp_scratch(edev, me, true))) return lst;
                auto& sc = scratch_by_dev[&edev];

                xe_host.resize(static_cast<std::size_t>(me) * H);
                for (uint32_t i = 0u; i < me; ++i) {
                    std::memcpy(xe_host.data() + static_cast<std::size_t>(i) * H,
                                m_host.data() + static_cast<std::size_t>(assigns[i].tok) * H,
                                H * sizeof(float));
                }
                if (!(lst = edev.copy_to_device(*sc.xe, 0, xe_host.data(), xe_host.size() * sizeof(float)))) return lst;
                if (!(lst = edev.op_gemm(es, *sc.xe, *wg.buf, *sc.g,
                                         {.M = me, .N = FF, .K = H, .trans_b = true, .alpha = wg.tensor_scale, .b_dtype = wg.dtype}))) return lst;
                if (!(lst = edev.op_gemm(es, *sc.xe, *wu.buf, *sc.u,
                                         {.M = me, .N = FF, .K = H, .trans_b = true, .alpha = wu.tensor_scale, .b_dtype = wu.dtype}))) return lst;
                if (!(lst = edev.op_inkling2_situ_mul(es, *sc.g, *sc.u, *sc.a,
                                                      static_cast<std::size_t>(me) * FF,
                                                      cfg_.inkling_gate_softcap, cfg_.inkling_up_softcap))) return lst;
                if (!(lst = edev.op_gemm(es, *sc.a, *wd.buf, *sc.y,
                                         {.M = me, .N = H, .K = FF, .trans_b = true, .alpha = wd.tensor_scale, .b_dtype = wd.dtype}))) return lst;

                y_host.resize(static_cast<std::size_t>(me) * H);
                if (!(lst = edev.copy_from_device(y_host.data(), *sc.y, 0, y_host.size() * sizeof(float)))) return lst;
                for (uint32_t i = 0u; i < me; ++i) {
                    const float w = assigns[i].weight;
                    float* dst = moe_acc.data() + static_cast<std::size_t>(assigns[i].tok) * H;
                    const float* src = y_host.data() + static_cast<std::size_t>(i) * H;
                    for (uint32_t d = 0u; d < H; ++d) dst[d] += w * src[d];
                }
            }
            if (!(lst = dev.copy_to_device(**moe_b, 0, moe_acc.data(), mh_bytes))) return lst;
        }
        if (!(lst = dev.op_inkling2_sconv_res(s, **moe_b, *lw.mlp_sconv_taps.buf, nullptr,
                                              *as.mlp_sconv_state, **y_out, seq_q, H, 0u, kconv, true))) return lst;
        auto cur_next = dev.allocate(mh_bytes, MemDomain::DeviceLocal); if (!cur_next) return cur_next.status();
        if (!(lst = dev.op_add(s, *ffn_in, **y_out, **cur_next, {.count = seq_q * H}))) return lst;
        cur = std::move(*cur_next);
        return Status::ok();
    };

    // 2. Execute prelude -> looped core passes (with cross-pass message bank) -> coda
    std::vector<StateEntry> blocks;
    const uint32_t cs = cfg_.has_loop() ? cfg_.loop_core_start : L;
    const uint32_t ce = cfg_.has_loop() ? cfg_.loop_core_end : L;
    const uint32_t np = cfg_.has_loop() ? cfg_.loop_num_passes : 1u;
    uint32_t app_idx = 0u;

    for (uint32_t ip = 0u; ip < cs; ++ip) {
        if (!(st = run_layer(ip, app_idx++, cur_dev, h_buf, blocks, nullptr))) return st;
    }

    if (cfg_.has_loop()) {
        Device* prelude_dev = cur_dev;
        auto prelude_or = clone_buf(*prelude_dev, *h_buf, mh_bytes);
        if (!prelude_or) return prelude_or.status();
        BufferPtr prelude_cur = std::move(*prelude_or);
        auto pblocks_or = clone_state_vec(blocks);
        if (!pblocks_or) return pblocks_or.status();
        std::vector<StateEntry> pblocks = std::move(*pblocks_or);

        for (uint32_t pss = 0u; pss < np; ++pss) {
            std::vector<StateEntry> bank;
            if (pss > 0u) {
                for (std::size_t bi = pblocks.size() + 1u; bi < blocks.size(); ++bi) {
                    bank.push_back(std::move(blocks[bi]));
                }
                bank.push_back({cur_dev, std::move(h_buf)});

                cur_dev = prelude_dev;
                auto rc_or = clone_buf(*prelude_dev, *prelude_cur, mh_bytes);
                if (!rc_or) return rc_or.status();
                h_buf = std::move(*rc_or);
                auto rb_or = clone_state_vec(pblocks);
                if (!rb_or) return rb_or.status();
                blocks = std::move(*rb_or);
            }

            for (uint32_t ip = cs; ip < ce; ++ip) {
                std::array<BufferPtr, 4> msg_bufs;
                const std::array<BufferPtr, 4>* msg_ptr = nullptr;
                if (pss > 0u) {
                    Device& ldev = *inkling2_.layers[ip].dev;
                    auto m4_or = ldev.allocate(4u * mh_bytes, MemDomain::DeviceLocal);
                    if (!m4_or) return m4_or.status();
                    if (!(st = run_attn_res_mix(ldev, bank, inkling2_.layers[ip].msg_q, 4u, **m4_or))) return st;
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        auto mb = ldev.allocate(mh_bytes, MemDomain::DeviceLocal);
                        if (!mb) return mb.status();
                        if (!(st = copy_same_or_cross(ldev, **m4_or, static_cast<std::size_t>(mi) * mh_bytes,
                                                      ldev, **mb, 0, mh_bytes))) return st;
                        msg_bufs[mi] = std::move(*mb);
                    }
                    msg_ptr = &msg_bufs;
                }
                if (!(st = run_layer(ip, app_idx++, cur_dev, h_buf, blocks, msg_ptr))) return st;
            }
        }
    }

    for (uint32_t ip = ce; ip < L; ++ip) {
        if (!(st = run_layer(ip, app_idx++, cur_dev, h_buf, blocks, nullptr))) return st;
    }

    // 3. Final AttnRes mix (output_norm + unembed + softcap happen in run_lm_head_last_device / finalize_logits)
    Device& out_dev = *inkling2_.output_res_q.device;
    std::vector<StateEntry> final_st;
    final_st.reserve(blocks.size() + 1u);
    for (const auto& b : blocks) final_st.push_back({b.dev, b.buf});
    final_st.push_back({cur_dev, h_buf});
    auto out_h = out_dev.allocate(mh_bytes, MemDomain::DeviceLocal);
    if (!out_h) return out_h.status();
    if (!(st = run_attn_res_mix(out_dev, final_st, inkling2_.output_res_q, 1u, **out_h))) return st;

    kv_cache_.advance(seq_q);
    return std::make_pair(&out_dev, std::move(*out_h));
}

} // namespace si
