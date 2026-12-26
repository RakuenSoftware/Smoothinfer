#include "arch/transformer.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

#include "core/log.h"
#include "core/thread_pool.h"
#include "core/timer.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/quant.h"

namespace si {

namespace {

uint64_t mtp_dtype_to_quant_bit(DType dt) noexcept {
    switch (dt) {
        case DType::F32:      return QuantBit::F32;
        case DType::F16:      return QuantBit::F16;
        case DType::BF16:     return QuantBit::BF16;
        case DType::FP8_E4M3: return QuantBit::FP8_E4M3;
        case DType::I8:       return QuantBit::I8;
        case DType::Q4_0:     return QuantBit::Q4_0;
        case DType::Q4_1:     return QuantBit::Q4_1;
        case DType::Q5_0:     return QuantBit::Q5_0;
        case DType::Q5_1:     return QuantBit::Q5_1;
        case DType::Q8_0:     return QuantBit::Q8_0;
        case DType::Q2_K:     return QuantBit::Q2_K;
        case DType::Q3_K:     return QuantBit::Q3_K;
        case DType::Q4_K:     return QuantBit::Q4_K;
        case DType::Q5_K:     return QuantBit::Q5_K;
        case DType::Q6_K:     return QuantBit::Q6_K;
        case DType::IQ2_XXS:  return QuantBit::IQ2_XXS;
        case DType::IQ2_XS:   return QuantBit::IQ2_XS;
        case DType::IQ2_S:    return QuantBit::IQ2_S;
        case DType::IQ3_XXS:  return QuantBit::IQ3_XXS;
        case DType::IQ3_S:    return QuantBit::IQ3_S;
        case DType::IQ4_NL:   return QuantBit::IQ4_NL;
        case DType::IQ4_XS:   return QuantBit::IQ4_XS;
        case DType::MXFP4:    return QuantBit::MXFP4;
        case DType::NVFP4:    return QuantBit::NVFP4;
        default:              return 0;
    }
}

StatusOr<WeightBuf> mtp_upload_tensor(Device& dev, const WeightTensor& wt, bool force_f32) {
    WeightBuf wb;
    const bool dev_supports = (dev.info().supported_quants & mtp_dtype_to_quant_bit(wt.dtype)) != 0;
    if (!force_f32 && dev_supports) {
        wb.dtype = wt.dtype;
        auto buf_or = dev.allocate(wt.nbytes, MemDomain::DeviceLocal);
        if (!buf_or) return buf_or.status();
        Status st = dev.copy_to_device(**buf_or, 0, wt.data, wt.nbytes);
        if (!st) return st;
        wb.buf = std::move(*buf_or);
        return wb;
    }
    wb.dtype = DType::F32;
    uint64_t ne = 1;
    for (uint64_t d : wt.shape) ne *= d;
    std::vector<float> f32(static_cast<std::size_t>(ne));
    if (wt.dtype == DType::F32) {
        std::memcpy(f32.data(), wt.data, static_cast<std::size_t>(ne) * sizeof(float));
    } else {
        const uint64_t cols = wt.shape.empty() ? ne : wt.shape.back();
        const uint64_t rows = (cols > 0) ? (ne / cols) : 1;
        const std::size_t rb = dtype_nbytes(wt.dtype, cols);
        const auto* src = static_cast<const uint8_t*>(wt.data);
        for (uint64_t r = 0; r < rows; ++r) {
            dequantize_row(wt.dtype, src + static_cast<std::size_t>(r) * rb,
                           f32.data() + static_cast<std::size_t>(r) * cols,
                           static_cast<std::size_t>(cols));
        }
    }
    auto buf_or = dev.allocate(f32.size() * sizeof(float), MemDomain::DeviceLocal);
    if (!buf_or) return buf_or.status();
    Status st = dev.copy_to_device(**buf_or, 0, f32.data(), f32.size() * sizeof(float));
    if (!st) return st;
    wb.buf = std::move(*buf_or);
    return wb;
}


// Fast parallel Q4_0/generic -> Q2_K packer (252 MiB vs 432 MiB VRAM for 256 blk.40 experts!).
// Matches include/smoothinfer/ggml_decode.h RAD_GG_Q2_K layout bit-for-bit.
std::vector<uint8_t> pack_experts_to_q2_k(const WeightTensor& wt, uint32_t K, uint32_t total_rows) {
    const uint32_t nb = K >> 8u;  // 256 weights per Q2_K superblock
    const std::size_t dst_rb = static_cast<std::size_t>(nb) * 84u;
    const std::size_t src_rb = dtype_nbytes(wt.dtype, K);
    std::vector<uint8_t> out(static_cast<std::size_t>(total_rows) * dst_rb);
    const auto* src_base = static_cast<const uint8_t*>(wt.data);

    static ThreadPool pack_pool(std::max<std::size_t>(4u, std::min<std::size_t>(std::thread::hardware_concurrency(), 20u)));
    pack_pool.parallel_for(total_rows, [&](std::size_t r_beg, std::size_t r_end) {
        std::vector<float> row_f(K);
        for (std::size_t r = r_beg; r < r_end; ++r) {
            dequantize_row(wt.dtype, src_base + r * src_rb, row_f.data(), K);
            uint8_t* dst_row = out.data() + r * dst_rb;
            for (uint32_t blk = 0u; blk < nb; ++blk) {
                const float* xb = row_f.data() + static_cast<std::size_t>(blk) * 256u;
                uint8_t* b = dst_row + static_cast<std::size_t>(blk) * 84u;
                uint8_t* scales = b;
                uint8_t* qs = b + 16;
                std::memset(qs, 0, 64);

                float span[16], min_mag[16];
                float max_span = 0.0f, max_min = 0.0f;
                for (int sb = 0; sb < 16; ++sb) {
                    const float* xs = xb + sb * 16;
                    float vmin = xs[0], vmax = xs[0];
                    for (int l = 1; l < 16; ++l) {
                        if (xs[l] < vmin) vmin = xs[l];
                        if (xs[l] > vmax) vmax = xs[l];
                    }
                    const float mm = (vmin < 0.0f) ? -vmin : 0.0f;
                    const float sp = (vmax + mm) * (1.0f / 3.0f);
                    min_mag[sb] = mm;
                    span[sb] = sp;
                    if (sp > max_span) max_span = sp;
                    if (mm > max_min)  max_min  = mm;
                }
                const uint16_t d_h    = f32_to_f16(max_span * (1.0f / 15.0f));
                const uint16_t dmin_h = f32_to_f16(max_min  * (1.0f / 15.0f));
                std::memcpy(b + 80, &d_h, 2);
                std::memcpy(b + 82, &dmin_h, 2);
                const float d_f    = f16_to_f32(d_h);
                const float dmin_f = f16_to_f32(dmin_h);
                const float inv_d    = (d_f > 0.0f)    ? (1.0f / d_f)    : 0.0f;
                const float inv_dmin = (dmin_f > 0.0f) ? (1.0f / dmin_f) : 0.0f;

                for (int u = 0; u < 8; ++u) {
                    const int half = u >> 2;
                    const int shift = 2 * (u & 3);
                    uint8_t* q = qs + 32 * half;
                    for (int part = 0; part < 2; ++part) {
                        const int sb = 2 * u + part;
                        const int sc = std::clamp<int>(static_cast<int>(std::lround(span[sb] * inv_d)), 0, 15);
                        const int mn = std::clamp<int>(static_cast<int>(std::lround(min_mag[sb] * inv_dmin)), 0, 15);
                        scales[sb] = static_cast<uint8_t>((sc & 0xF) | ((mn & 0xF) << 4));
                        const float dl = d_f * static_cast<float>(sc);
                        const float ml = dmin_f * static_cast<float>(mn);
                        const float inv_dl = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
                        const float* xs = xb + u * 32 + part * 16;
                        for (int l = 0; l < 16; ++l) {
                            const int qv = std::clamp<int>(static_cast<int>(std::lround((xs[l] + ml) * inv_dl)), 0, 3);
                            q[part * 16 + l] |= static_cast<uint8_t>(qv << shift);
                        }
                    }
                }
            }
        }
    });
    return out;
}

} // namespace

Status TransformerModel::load_qwen4_mtp(const ModelArchive& archive, Device& dev,
                                        uint32_t max_seq_len, KVDType kv_dtype) {
    if (!cfg_.is_hc() || cfg_.hc_static) {
        return Status::ok();
    }
    // Also keep Qwen4 MTP opt-in (via --mtp <N> or SI_MTP_DRAFT=<N>) so 16K chunk=1024 prefill keeps full VRAM headroom!
    mtp_draft_k_ = 0u;
    if (const char* env_k = std::getenv("SI_MTP_DRAFT")) {
        const int v = std::atoi(env_k);
        if (v >= 0 && v <= 5) mtp_draft_k_ = static_cast<uint32_t>(v);
    }
    if (mtp_draft_k_ == 0u) return Status::ok();

    const std::string pre = "blk." + std::to_string(cfg_.num_layers) + ".";
    const WeightTensor* t_eh     = archive.find_tensor(pre + "nextn.eh_proj.weight");
    const WeightTensor* t_enorm  = archive.find_tensor(pre + "nextn.enorm.weight");
    const WeightTensor* t_hnorm  = archive.find_tensor(pre + "nextn.hnorm.weight");
    const WeightTensor* t_hh_n   = archive.find_tensor(pre + "nextn.hc_head_norm.weight");
    const WeightTensor* t_hh_d   = archive.find_tensor(pre + "nextn.hc_head_down.weight");
    const WeightTensor* t_hh_u   = archive.find_tensor(pre + "nextn.hc_head_up.weight");
    const WeightTensor* t_g_exp  = archive.find_tensor(pre + "ffn_gate_exps.weight");
    const WeightTensor* t_u_exp  = archive.find_tensor(pre + "ffn_up_exps.weight");
    const WeightTensor* t_d_exp  = archive.find_tensor(pre + "ffn_down_exps.weight");
    if (!t_eh || !t_enorm || !t_hnorm || !t_hh_n || !t_hh_d || !t_hh_u ||
        !t_g_exp || !t_u_exp || !t_d_exp) {
        return Status::ok();
    }

    const uint32_t H = cfg_.hidden_size;
    const uint32_t FF = cfg_.moe_intermediate_size > 0 ? cfg_.moe_intermediate_size : cfg_.intermediate_size;
    const uint32_t n_kvh = cfg_.num_kv_heads;
    const uint32_t hd = cfg_.head_dim;

    // Verify VRAM headroom (~115 MiB needed for dense weights + 1-layer KV + 63 MiB GDN snapshot).
    const std::size_t kv_stride = kv_head_stride_bytes(kv_dtype, hd);
    const std::size_t kv_bytes = static_cast<std::size_t>(max_seq_len) * n_kvh * kv_stride;
    const uint64_t est_need = 110ULL * 1024ULL * 1024ULL + 2u * kv_bytes;
    if (dev.info().kind != DeviceKind::Cpu && dev.query_free_mem_bytes() < est_need) {
        SI_LOG_INFO("Qwen4 MTP blk.%u skipped (free VRAM %.1f MiB < %.1f MiB needed)",
                    cfg_.num_layers,
                    static_cast<double>(dev.query_free_mem_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(est_need) / (1024.0 * 1024.0));
        return Status::ok();
    }

    auto load_w = [&](const std::string& name, bool force_f32, WeightBuf& dst) -> Status {
        const WeightTensor* wt = archive.find_tensor(name);
        if (!wt) return Status::not_found("MTP missing tensor: " + name);
        auto up = mtp_upload_tensor(dev, *wt, force_f32);
        if (!up) return up.status();
        dst = std::move(*up);
        return Status::ok();
    };

    Status st = Status::ok();
    if (!(st = load_w(pre + "nextn.enorm.weight", true, qwen4_mtp_.enorm))) return st;
    if (!(st = load_w(pre + "nextn.hnorm.weight", true, qwen4_mtp_.hnorm))) return st;

    // Split eh_proj [H, 2*H] along K=2*H into eh_proj_e [H, H] (cols 0..H-1) and eh_proj_h [H, H] (cols H..2H-1)!
    {
        const std::size_t full_rb = dtype_nbytes(t_eh->dtype, 2u * H);
        const std::size_t half_rb = dtype_nbytes(t_eh->dtype, H);
        if (full_rb != 2u * half_rb) {
            return Status::invalid_argument("MTP eh_proj dtype cannot be half-split along K");
        }
        std::vector<uint8_t> buf_e(static_cast<std::size_t>(H) * half_rb);
        std::vector<uint8_t> buf_h(static_cast<std::size_t>(H) * half_rb);
        const auto* src = static_cast<const uint8_t*>(t_eh->data);
        for (uint32_t r = 0; r < H; ++r) {
            std::memcpy(buf_e.data() + static_cast<std::size_t>(r) * half_rb,
                        src + static_cast<std::size_t>(r) * full_rb, half_rb);
            std::memcpy(buf_h.data() + static_cast<std::size_t>(r) * half_rb,
                        src + static_cast<std::size_t>(r) * full_rb + half_rb, half_rb);
        }
        WeightTensor wt_e; wt_e.name = "eh_e"; wt_e.dtype = t_eh->dtype; wt_e.shape = {H, H}; wt_e.data = buf_e.data(); wt_e.nbytes = buf_e.size();
        WeightTensor wt_h; wt_h.name = "eh_h"; wt_h.dtype = t_eh->dtype; wt_h.shape = {H, H}; wt_h.data = buf_h.data(); wt_h.nbytes = buf_h.size();
        auto ue = mtp_upload_tensor(dev, wt_e, false); if (!ue) return ue.status();
        auto uh = mtp_upload_tensor(dev, wt_h, false); if (!uh) return uh.status();
        qwen4_mtp_.eh_proj_e = std::move(*ue);
        qwen4_mtp_.eh_proj_h = std::move(*uh);
    }

    if (!(st = load_w(pre + "nextn.hc_head_norm.weight", true, qwen4_mtp_.hc_head.norm))) return st;
    if (!(st = load_w(pre + "nextn.hc_head_down.weight", false, qwen4_mtp_.hc_head.down))) return st;
    if (!(st = load_w(pre + "nextn.hc_head_up.weight", false, qwen4_mtp_.hc_head.up))) return st;

    if (!(st = load_w(pre + "hc_attn_norm.weight", true, qwen4_mtp_.hc_attn.norm))) return st;
    if (!(st = load_w(pre + "hc_attn_down_inject.weight", false, qwen4_mtp_.hc_attn.down_inject))) return st;
    if (!(st = load_w(pre + "hc_attn_up.weight", false, qwen4_mtp_.hc_attn.up))) return st;

    if (!(st = load_w(pre + "attn_q.weight", false, qwen4_mtp_.wq))) return st;
    if (!(st = load_w(pre + "attn_k.weight", false, qwen4_mtp_.wk))) return st;
    if (!(st = load_w(pre + "attn_v.weight", false, qwen4_mtp_.wv))) return st;
    if (!(st = load_w(pre + "attn_output.weight", false, qwen4_mtp_.wo))) return st;
    if (!(st = load_w(pre + "attn_q_norm.weight", true, qwen4_mtp_.q_norm))) return st;
    if (!(st = load_w(pre + "attn_k_norm.weight", true, qwen4_mtp_.k_norm))) return st;

    if (!(st = load_w(pre + "hc_ffn_norm.weight", true, qwen4_mtp_.hc_ffn.norm))) return st;
    if (!(st = load_w(pre + "hc_ffn_down_inject.weight", false, qwen4_mtp_.hc_ffn.down_inject))) return st;
    if (!(st = load_w(pre + "hc_ffn_up.weight", false, qwen4_mtp_.hc_ffn.up))) return st;

    if (!(st = load_w(pre + "ffn_gate_inp.weight", true, qwen4_mtp_.moe_router))) return st;
    if (archive.find_tensor(pre + "ffn_gate_shexp.weight")) {
        if (!(st = load_w(pre + "ffn_gate_shexp.weight", false, qwen4_mtp_.shexp_gate))) return st;
        if (!(st = load_w(pre + "ffn_up_shexp.weight", false, qwen4_mtp_.shexp_up))) return st;
        if (!(st = load_w(pre + "ffn_down_shexp.weight", false, qwen4_mtp_.shexp_down))) return st;
        if (archive.find_tensor(pre + "ffn_gate_inp_shexp.weight")) {
            if (!(st = load_w(pre + "ffn_gate_inp_shexp.weight", true, qwen4_mtp_.shexp_gate_inp))) return st;
        }
    }

    // Allocate dedicated 1-layer KV cache for MTP attention.
    auto kk = dev.allocate(kv_bytes, MemDomain::DeviceLocal);
    auto kv = dev.allocate(kv_bytes, MemDomain::DeviceLocal);
    if (!kk || !kv) return Status::out_of_memory("MTP KV cache allocation failed");
    qwen4_mtp_.kv_k = std::move(*kk);
    qwen4_mtp_.kv_v = std::move(*kv);
    qwen4_mtp_.kv_max_seq = max_seq_len;
    qwen4_mtp_.kv_dtype = kv_dtype;
    qwen4_mtp_.dev = &dev;

    // Pinned host staging for token embedding + optional CPU MoE fallback
    if (auto p = dev.allocate(static_cast<std::size_t>(H) * sizeof(float), MemDomain::HostPinned); p && (*p)->host_ptr()) {
        qwen4_mtp_.emb_pin = std::move(*p);
    }

    // Try placing blk.40 MoE experts 100% IN VRAM (0 CPU sync, 1 single CUDA Graph per draft step!):
    //   1) Full exact Q4_0 (432 MiB) when free VRAM >= 630 MiB
    //   2) Q2_K packed (252 MiB, ~35ms parallel pack!) when free VRAM >= 400 MiB (fits RTX 5080 16GB at 8K i8 KV!)
    //   3) Host RAM Q4_0 CPU fallback otherwise (0 MiB VRAM!)
    static const bool disable_gpu_exps = []() {
        const char* v = std::getenv("SI_DISABLE_MTP_GPU_EXPS");
        return v && v[0] == '1';
    }();
    std::string exp_loc_desc;
    const uint64_t fv_before_exps = (dev.info().kind != DeviceKind::Cpu) ? dev.query_free_mem_bytes() : 0u;
    const uint64_t raw_exp_bytes = t_g_exp->nbytes + t_u_exp->nbytes + t_d_exp->nbytes;
    const uint64_t q2k_g_bytes = static_cast<std::size_t>(cfg_.num_experts) * FF * (H >> 8u) * 84u;
    const uint64_t q2k_u_bytes = q2k_g_bytes;
    const uint64_t q2k_d_bytes = static_cast<std::size_t>(cfg_.num_experts) * H  * (FF >> 8u) * 84u;
    const uint64_t q2k_exp_bytes = q2k_g_bytes + q2k_u_bytes + q2k_d_bytes;
    // Put blk.40 experts in VRAM (exact Q4_0 when >=732 MiB free, else Q2_K 252 MiB when >=462 MiB free ->
    // 0.64ms GPU-graphed draft vs 1.58ms CPU draft with identical acceptance rate! Opt-out via SI_DISABLE_MTP_GPU_Q2K=1).
    static const bool enable_gpu_q2k = []() {
        const char* v = std::getenv("SI_DISABLE_MTP_GPU_Q2K");
        return !(v && v[0] == '1');
    }();
    const uint64_t post_exp_reserve = 300ULL * 1024ULL * 1024ULL;
    bool loaded_gpu_exps = false;
    if (!disable_gpu_exps && dev.info().kind != DeviceKind::Cpu && (H & 255u) == 0u && (FF & 255u) == 0u) {
        if (fv_before_exps >= raw_exp_bytes + post_exp_reserve) {
            auto ug = mtp_upload_tensor(dev, *t_g_exp, false);
            auto uu = mtp_upload_tensor(dev, *t_u_exp, false);
            auto ud = mtp_upload_tensor(dev, *t_d_exp, false);
            if (ug && uu && ud) {
                qwen4_mtp_.gpu_gate_exps = std::move(*ug);
                qwen4_mtp_.gpu_up_exps   = std::move(*uu);
                qwen4_mtp_.gpu_down_exps = std::move(*ud);
                loaded_gpu_exps = true;
                exp_loc_desc = "VRAM Q4_0 " + std::to_string(static_cast<int>(raw_exp_bytes / (1024 * 1024))) + " MiB";
            }
        } else if (enable_gpu_q2k && fv_before_exps >= q2k_exp_bytes + (210ULL * 1024ULL * 1024ULL)) {
            auto pg = pack_experts_to_q2_k(*t_g_exp, H,  cfg_.num_experts * FF);
            auto pu = pack_experts_to_q2_k(*t_u_exp, H,  cfg_.num_experts * FF);
            auto pd = pack_experts_to_q2_k(*t_d_exp, FF, cfg_.num_experts * H);
            WeightTensor wg; wg.name = "mtp_g_q2k"; wg.dtype = DType::Q2_K; wg.data = pg.data(); wg.nbytes = pg.size();
            WeightTensor wu; wu.name = "mtp_u_q2k"; wu.dtype = DType::Q2_K; wu.data = pu.data(); wu.nbytes = pu.size();
            WeightTensor wd; wd.name = "mtp_d_q2k"; wd.dtype = DType::Q2_K; wd.data = pd.data(); wd.nbytes = pd.size();
            auto ug = mtp_upload_tensor(dev, wg, false);
            auto uu = mtp_upload_tensor(dev, wu, false);
            auto ud = mtp_upload_tensor(dev, wd, false);
            if (ug && uu && ud) {
                qwen4_mtp_.gpu_gate_exps = std::move(*ug);
                qwen4_mtp_.gpu_up_exps   = std::move(*uu);
                qwen4_mtp_.gpu_down_exps = std::move(*ud);
                loaded_gpu_exps = true;
                exp_loc_desc = "VRAM Q2_K " + std::to_string(static_cast<int>(q2k_exp_bytes / (1024 * 1024))) + " MiB";
            }
        }
    }
    if (!loaded_gpu_exps) {
        auto preload_ram = [&](const WeightTensor& wt) -> const uint8_t* {
            auto buf = std::make_unique_for_overwrite<uint8_t[]>(wt.nbytes);
            std::memcpy(buf.get(), wt.data, wt.nbytes);
            const uint8_t* p = buf.get();
            qwen4_mtp_.ram_bufs.push_back(std::move(buf));
            return p;
        };
        const std::size_t g_rb = dtype_nbytes(t_g_exp->dtype, H);
        const std::size_t u_rb = dtype_nbytes(t_u_exp->dtype, H);
        const std::size_t d_rb = dtype_nbytes(t_d_exp->dtype, FF);
        qwen4_mtp_.host_gate_exps = {preload_ram(*t_g_exp), t_g_exp->dtype, g_rb, static_cast<std::size_t>(FF) * g_rb, true};
        qwen4_mtp_.host_up_exps   = {preload_ram(*t_u_exp), t_u_exp->dtype, u_rb, static_cast<std::size_t>(FF) * u_rb, true};
        qwen4_mtp_.host_down_exps = {preload_ram(*t_d_exp), t_d_exp->dtype, d_rb, static_cast<std::size_t>(H) * d_rb, true};
        if (auto p = dev.allocate(static_cast<std::size_t>(cfg_.num_experts) * sizeof(float), MemDomain::HostPinned); p && (*p)->host_ptr()) {
            qwen4_mtp_.rtr_pin = std::move(*p);
        }
        if (auto p = dev.allocate(static_cast<std::size_t>(H) * sizeof(float), MemDomain::HostPinned); p && (*p)->host_ptr()) {
            qwen4_mtp_.x_pin = std::move(*p);
        }
        if (auto p = dev.allocate(static_cast<std::size_t>(H) * sizeof(float), MemDomain::HostPinned); p && (*p)->host_ptr()) {
            qwen4_mtp_.out_pin = std::move(*p);
        }
        exp_loc_desc = "Host RAM Q4_0 " + std::to_string(static_cast<int>(raw_exp_bytes / (1024 * 1024))) + " MiB";
    }

    // Build 2-bit symmetric ({-3,-1,+1,+3}) + top-128 exact-reranked MTP draft head (~72-136 MiB VRAM, 0.09ms vs 0.60ms!)
    static const bool disable_2bit = []() {
        const char* v = std::getenv("SI_DISABLE_MTP_2BIT");
        return v && v[0] == '1';
    }();
    const bool dhead_dtype_ok = (lm_head_.dtype == DType::Q8_0 || lm_head_.dtype == DType::Q6_K ||
                                 lm_head_.dtype == DType::Q5_K || lm_head_.dtype == DType::Q4_K ||
                                 lm_head_.dtype == DType::Q4_0);
    if (!disable_2bit && lm_head_.buf && dhead_dtype_ok && H == 2048u) {
        const uint64_t fv = dev.query_free_mem_bytes();
        // Leave >= 95 MiB headroom for 63 MiB GDN snapshots + verify scratch!
        const uint64_t reserve = 185ULL * 1024ULL * 1024ULL;
        const std::size_t row_b = (H >> 4u) * sizeof(uint32_t) + (H >> 6u) * sizeof(uint16_t); // 512 + 64 = 576 B/row
        uint32_t v_draft = 0u;
        if (fv > reserve + 36ULL * 1024ULL * 1024ULL) {
            uint32_t cap_v = cfg_.vocab_size;
            if (const char* ev = std::getenv("SI_MTP_VOCAB")) {
                const int iv = std::atoi(ev);
                if (iv >= 32768 && static_cast<uint32_t>(iv) < cap_v) cap_v = static_cast<uint32_t>(iv);
            }
            const uint64_t max_rows = (fv - reserve) / row_b;
            if (max_rows >= cap_v) {
                v_draft = cap_v;
            } else if (max_rows >= 152064u) {
                v_draft = 152064u;  // Covers 100% of Qwen4 core BPE + special tokens (~83.5 MiB)
            } else if (max_rows >= 131072u) {
                v_draft = 131072u;
            } else if (max_rows >= 65536u) {
                v_draft = 65536u;
            }
        }
        if (v_draft > 0u) {
            const std::size_t code_b = static_cast<std::size_t>(v_draft) * (H >> 4u) * sizeof(uint32_t);
            const std::size_t sc_b   = static_cast<std::size_t>(v_draft) * (H >> 6u) * sizeof(uint16_t);
            auto bs = dev.allocate(code_b, MemDomain::DeviceLocal);
            auto bc = dev.allocate(sc_b, MemDomain::DeviceLocal);
            if (bs && bc && dev.op_build_draft_head_1bit(dev.default_stream(), *lm_head_.buf, lm_head_.dtype,
                                                         v_draft, H, **bs, **bc).is_ok()) {
                qwen4_mtp_.dhead_signs = std::move(*bs);
                qwen4_mtp_.dhead_scales = std::move(*bc);
                qwen4_mtp_.dhead_vocab = v_draft;
                qwen4_mtp_.dhead_1bit_ready = true;
                SI_LOG_INFO("Built 2-bit top-128 exact-reranked MTP draft head (vocab=%u/%u, %.1f MiB VRAM)",
                            v_draft, cfg_.vocab_size,
                            static_cast<double>(code_b + sc_b) / (1024.0 * 1024.0));
            }
        }
    }

    qwen4_mtp_.active = true;
    SI_LOG_INFO("Loaded native Qwen4 MTP blk.%u (draft_k=%u, dense=VRAM, 256 experts=%s, KV=%.1f MiB, free_after=%.1f MiB)",
                cfg_.num_layers, mtp_draft_k_, exp_loc_desc.c_str(),
                static_cast<double>(2u * kv_bytes) / (1024.0 * 1024.0),
                static_cast<double>(dev.query_free_mem_bytes()) / (1024.0 * 1024.0));
    return Status::ok();
}

Status TransformerModel::mtp_ensure_gdn_snaps(uint32_t max_m) {
    if (!qwen4_mtp_.dev) return Status::ok();
    Device& dev = *qwen4_mtp_.dev;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    const uint32_t stream_dim = HC * H;

    if (!qwen4_mtp_.gdn_snaps_ready) {
        qwen4_mtp_.gdn_snap_conv.resize(layers_.size());
        qwen4_mtp_.gdn_snap_ssm.resize(layers_.size());
        qwen4_mtp_.gdn_save_qkvz.resize(layers_.size());
        qwen4_mtp_.gdn_save_ba.resize(layers_.size());
        qwen4_mtp_.gdn_save_a.resize(layers_.size());
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            const auto& lw = layers_[l];
            if (lw.is_gdn && lw.gdn_conv_state_dev && lw.gdn_ssm_state_dev) {
                auto sc = dev.allocate(lw.gdn_conv_state_dev->size_bytes(), MemDomain::DeviceLocal);
                auto ss = dev.allocate(lw.gdn_ssm_state_dev->size_bytes(), MemDomain::DeviceLocal);
                if (!sc || !ss) return Status::out_of_memory("MTP GDN state snapshot allocation failed");
                qwen4_mtp_.gdn_snap_conv[l] = std::move(*sc);
                qwen4_mtp_.gdn_snap_ssm[l]  = std::move(*ss);
            }
            if (lw.ple.active && lw.ple.conv_hist_dev && !qwen4_mtp_.ple_snap_conv_hist) {
                auto sp = dev.allocate(lw.ple.conv_hist_dev->size_bytes(), MemDomain::DeviceLocal);
                if (!sp) return Status::out_of_memory("MTP PLE conv_hist snapshot allocation failed");
                qwen4_mtp_.ple_snap_conv_hist = std::move(*sp);
            }
        }
        qwen4_mtp_.gdn_snaps_ready = true;
    }

    for (uint32_t l = 0; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (lw.is_gdn && lw.gdn_conv_state_dev) {
            const uint32_t conv_d = lw.gdn_state.conv_dim;
            const uint32_t nv = lw.gdn_state.n_v_heads;
            const uint32_t hv = lw.gdn_state.head_v_dim;
            const uint32_t R = std::max<uint32_t>(1u, cfg_.gdn_householder_count);
            const uint32_t qkvz_cols = lw.gdn_in_qkvz.buf ? (conv_d + nv * hv) : conv_d;
            const uint32_t ba_cols = lw.gdn_in_ba.buf ? (2u * nv) : (R * nv);
            if (!ensure_scratch(dev, qwen4_mtp_.gdn_save_qkvz[l], static_cast<std::size_t>(max_m) * qkvz_cols * sizeof(float))) {
                return Status::out_of_memory("MTP GDN save qkvz failed");
            }
            if (!ensure_scratch(dev, qwen4_mtp_.gdn_save_ba[l], static_cast<std::size_t>(max_m) * ba_cols * sizeof(float))) {
                return Status::out_of_memory("MTP GDN save ba failed");
            }
            if (!lw.gdn_in_ba.buf && lw.gdn_in_a.buf) {
                if (!ensure_scratch(dev, qwen4_mtp_.gdn_save_a[l], static_cast<std::size_t>(max_m) * nv * sizeof(float))) {
                    return Status::out_of_memory("MTP GDN save a failed");
                }
            }
        }
        if (lw.ple.active) {
            if (!ensure_scratch(dev, qwen4_mtp_.ple_save_pk, static_cast<std::size_t>(max_m) * stream_dim * sizeof(float)) ||
                !ensure_scratch(dev, qwen4_mtp_.ple_save_pv, static_cast<std::size_t>(max_m) * H * sizeof(float)) ||
                !ensure_scratch(dev, qwen4_mtp_.ple_save_h_in, static_cast<std::size_t>(max_m) * stream_dim * sizeof(float))) {
                return Status::out_of_memory("MTP PLE save scratch failed");
            }
        }
    }
    return Status::ok();
}

Status TransformerModel::mtp_snapshot_gdn() {
    if (!qwen4_mtp_.dev) return Status::ok();
    Device& dev = *qwen4_mtp_.dev;
    Stream& s = dev.default_stream();
    Status st = Status::ok();
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (lw.is_gdn && lw.gdn_conv_state_dev && qwen4_mtp_.gdn_snap_conv[l]) {
            if (!(st = dev.copy_buffer(s, *lw.gdn_conv_state_dev, 0, *qwen4_mtp_.gdn_snap_conv[l], 0,
                                       lw.gdn_conv_state_dev->size_bytes()))) return st;
            if (!(st = dev.copy_buffer(s, *lw.gdn_ssm_state_dev, 0, *qwen4_mtp_.gdn_snap_ssm[l], 0,
                                       lw.gdn_ssm_state_dev->size_bytes()))) return st;
        }
        if (lw.ple.active && lw.ple.conv_hist_dev && qwen4_mtp_.ple_snap_conv_hist) {
            if (!pre_uploaded_decode_) qwen4_mtp_.ple_snap_state = ple_state_;
            if (!(st = dev.copy_buffer(s, *lw.ple.conv_hist_dev, 0, *qwen4_mtp_.ple_snap_conv_hist, 0,
                                       lw.ple.conv_hist_dev->size_bytes()))) return st;
        }
    }
    return Status::ok();
}

Status TransformerModel::mtp_rollback_gdn(uint32_t accepted_tokens) {
    if (!qwen4_mtp_.dev) return Status::ok();
    Device& dev = *qwen4_mtp_.dev;
    Stream& s = dev.default_stream();
    auto& sc = scratch_for(dev);
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    Status st = Status::ok();

    // Always restore host-side PLE state outside any CUDA graph!
    std::size_t max_v_dim = 0u;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        const auto& lw = layers_[l];
        if (lw.ple.active && lw.ple.conv_hist_dev && qwen4_mtp_.ple_snap_conv_hist) {
            ple_state_ = qwen4_mtp_.ple_snap_state;
        }
        if (lw.is_gdn) {
            max_v_dim = std::max<std::size_t>(max_v_dim, static_cast<std::size_t>(lw.gdn_state.n_v_heads) * lw.gdn_state.head_v_dim);
        }
    }
    if (accepted_tokens > 0u && max_v_dim > 0u) {
        auto dummy_o = ensure_scratch(dev, sc.gdn_out, static_cast<std::size_t>(std::max<uint32_t>(accepted_tokens, 12u)) * max_v_dim * sizeof(float));
        if (!dummy_o) return dummy_o.status();
    }

    auto run_rb_gpu = [&]() -> Status {
        Status rst = Status::ok();
        for (uint32_t l = 0; l < layers_.size(); ++l) {
            auto& lw = layers_[l];
            if (lw.ple.active && lw.ple.conv_hist_dev && qwen4_mtp_.ple_snap_conv_hist) {
                if (!(rst = dev.copy_buffer(s, *qwen4_mtp_.ple_snap_conv_hist, 0, *lw.ple.conv_hist_dev, 0,
                                            lw.ple.conv_hist_dev->size_bytes()))) return rst;
                if (accepted_tokens > 0u && qwen4_mtp_.ple_save_pk && qwen4_mtp_.ple_save_pv && qwen4_mtp_.ple_save_h_in) {
                    const PleGpuParams pp{
                        .seq_len = accepted_tokens, .hidden_dim = H, .hc_count = HC,
                        .conv_width = ple_state_.conv_width, .dilation = ple_state_.dilation,
                        .rms_eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one,
                    };
                    if (!(rst = dev.op_ple_gate_conv_add(s, *qwen4_mtp_.ple_save_pk, *qwen4_mtp_.ple_save_pv,
                                                         *lw.ple.norm_key_dev, *lw.ple.norm_query_dev,
                                                         *lw.ple.norm_conv_dev, *lw.ple.conv1d_dev,
                                                         *lw.ple.conv_hist_dev, *qwen4_mtp_.ple_save_h_in, pp))) return rst;
                }
            }
            if (lw.is_gdn && lw.gdn_conv_state_dev && qwen4_mtp_.gdn_snap_conv[l]) {
                if (!(rst = dev.copy_buffer(s, *qwen4_mtp_.gdn_snap_conv[l], 0, *lw.gdn_conv_state_dev, 0,
                                            lw.gdn_conv_state_dev->size_bytes()))) return rst;
                if (!(rst = dev.copy_buffer(s, *qwen4_mtp_.gdn_snap_ssm[l], 0, *lw.gdn_ssm_state_dev, 0,
                                            lw.gdn_ssm_state_dev->size_bytes()))) return rst;
                if (accepted_tokens > 0u && qwen4_mtp_.gdn_save_qkvz[l] && qwen4_mtp_.gdn_save_ba[l]) {
                    const uint32_t R = std::max<uint32_t>(1u, cfg_.gdn_householder_count);
                    const uint32_t conv_d = lw.gdn_state.conv_dim;
                    const uint32_t nk = lw.gdn_state.n_k_heads;
                    const uint32_t nv = lw.gdn_state.n_v_heads;
                    const uint32_t hk = lw.gdn_state.head_k_dim;
                    const uint32_t hv = lw.gdn_state.head_v_dim;
                    const uint32_t v_dim = nv * hv;
                    const uint32_t qkvz_cols = lw.gdn_in_qkvz.buf ? (conv_d + v_dim) : conv_d;
                    const uint32_t ba_cols = lw.gdn_in_ba.buf ? (2u * nv) : (R * nv);
                    const GdnGpuParams gp{
                        .seq_len = accepted_tokens, .conv_dim = conv_d, .conv_kernel = lw.gdn_state.conv_kernel,
                        .n_k_heads = nk, .n_v_heads = nv, .head_k_dim = hk, .head_v_dim = hv,
                        .qkvz_stride = qkvz_cols, .ba_stride = ba_cols,
                        .norm_eps = cfg_.rms_norm_eps, .a_is_neg_exp = lw.gdn_a_is_neg_exp,
                        .sigmoid_gate = cfg_.gdn_sigmoid_gate, .tiled_v_heads = cfg_.gdn_tiled_v_heads,
                        .householder_count = R, .decay_min = cfg_.gdn_decay_min,
                        .gate_before_norm = cfg_.gdn_gate_before_norm,
                    };
                    const Buffer* a_sep = (l < qwen4_mtp_.gdn_save_a.size() && qwen4_mtp_.gdn_save_a[l]) ? qwen4_mtp_.gdn_save_a[l].get() : nullptr;
                    if (!(rst = dev.op_gdn_step(s, *qwen4_mtp_.gdn_save_qkvz[l], nullptr, *qwen4_mtp_.gdn_save_ba[l], a_sep,
                                                *lw.gdn_conv_w_dev, lw.gdn_a_log_dev.get(),
                                                lw.gdn_dt_bias_dev.get(), lw.gdn_norm_w_dev.get(),
                                                *lw.gdn_conv_state_dev, *lw.gdn_ssm_state_dev,
                                                *sc.gdn_out, gp))) return rst;
                }
            }
        }
        return Status::ok();
    };

    // CUDA/HIP-graph 30-layer GDN + PLE rollback (slots 10/11/12 for accepted=1,2,3 -> 1 launch instead of 92!)
    if ((accepted_tokens >= 1u && accepted_tokens <= 3u) &&
        single_gpu_graph_eligible_ && dev.supports_decode_graph() && qwen4_mtp_.active) {
        const uint32_t idx = accepted_tokens - 1u;
        const uint32_t rb_slot = 10u + idx;
        int& rgs = qwen4_mtp_.rb_graph_state[idx];
        if (rgs == 2) {
            return dev.launch_decode_graph(0u, rb_slot);
        }
        if (rgs == 1) {
            if (dev.begin_decode_graph_capture(0u, rb_slot).is_ok()) {
                Status cg = run_rb_gpu();
                Status eg = dev.end_decode_graph_capture(rb_slot);
                if (cg.is_ok() && eg.is_ok()) {
                    rgs = 2;
                    return dev.launch_decode_graph(0u, rb_slot);
                }
                rgs = 3;
            } else {
                rgs = 3;
            }
        }
        if (!(st = run_rb_gpu())) return st;
        if (rgs == 0) rgs = 1;
        return Status::ok();
    }
    return run_rb_gpu();
}

Status TransformerModel::mtp_kv_prefill(const Buffer& h_wide, std::span<const int32_t> next_tokens,
                                        uint32_t mtp_pos_offset) {
    if (!qwen4_mtp_.active || !qwen4_mtp_.dev || next_tokens.empty()) return Status::ok();
    Device& dev = *qwen4_mtp_.dev;
    Stream& s = dev.default_stream();
    auto& sc = scratch_for(dev);
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    const uint32_t stream_dim = HC * H;
    const uint32_t n_kvh = cfg_.num_kv_heads;
    const uint32_t hd = cfg_.head_dim;
    const uint32_t kv_dim = n_kvh * hd;
    const uint32_t total_n = static_cast<uint32_t>(next_tokens.size());
    constexpr uint32_t kMaxChunk = 256u;

    Status st = Status::ok();
    for (uint32_t off = 0u; off < total_n; off += kMaxChunk) {
        const uint32_t n = std::min<uint32_t>(kMaxChunk, total_n - off);
        const std::size_t h_bytes = static_cast<std::size_t>(n) * H * sizeof(float);
        const std::size_t st_bytes = static_cast<std::size_t>(n) * stream_dim * sizeof(float);

        auto hn_or = ensure_scratch(dev, qwen4_mtp_.h_norm_b, st_bytes);
        auto er_or = ensure_scratch(dev, qwen4_mtp_.e_raw_b, h_bytes);
        auto en_or = ensure_scratch(dev, qwen4_mtp_.e_norm_b, h_bytes);
        auto ep_or = ensure_scratch(dev, qwen4_mtp_.e_proj_b, h_bytes);
        auto ew_or = ensure_scratch(dev, qwen4_mtp_.e_wide_b, st_bytes);
        auto rh_or = ensure_scratch(dev, qwen4_mtp_.res_hc_b, st_bytes);
        if (!hn_or || !er_or || !en_or || !ep_or || !ew_or || !rh_or) {
            return Status::out_of_memory("MTP kv_prefill scratch failed");
        }

        // Pre-ensure attn scratch before any CUDA graph capture
        auto x_or = ensure_scratch(dev, sc.norm, h_bytes);
        auto inj_or = ensure_scratch(dev, sc.hc_inj, static_cast<std::size_t>(n) * HC * sizeof(float));
        auto kb_or = ensure_scratch(dev, sc.k, static_cast<std::size_t>(n) * kv_dim * sizeof(float));
        auto vb_or = ensure_scratch(dev, sc.v, static_cast<std::size_t>(n) * kv_dim * sizeof(float));
        if (!x_or || !inj_or || !kb_or || !vb_or) return Status::out_of_memory("MTP kv_prefill attn scratch failed");

        // 1. Upload embeddings for next_tokens[off..off+n-1] -> e_raw_b (zero-alloc pinned async when fits!)
        const bool can_graph_kvref =
            (off == 0u) && (n == 1u || n == 2u) && (&h_wide == qwen4_mtp_.last_trunk_h.get()) &&
            single_gpu_graph_eligible_ && dev.supports_decode_graph() && (stats_.mtp_verify_steps >= 2u);
        if (host_tok_embd_.valid()) {
            const bool use_pin = (qwen4_mtp_.verify_emb_pin && qwen4_mtp_.verify_emb_pin->host_ptr() &&
                                  qwen4_mtp_.verify_emb_pin->size_bytes() >= h_bytes);
            std::vector<float> emb_fb;
            float* ep = use_pin ? static_cast<float*>(qwen4_mtp_.verify_emb_pin->host_ptr())
                                : (emb_fb.assign(static_cast<std::size_t>(n) * H, 0.0f), emb_fb.data());
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            for (uint32_t t = 0u; t < n; ++t) {
                const int32_t tid = next_tokens[off + t];
                if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                    dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes,
                                   ep + static_cast<std::size_t>(t) * H, H);
                    if (cfg_.embedding_scale != 1.0f) {
                        for (uint32_t d = 0u; d < H; ++d) ep[static_cast<std::size_t>(t) * H + d] *= cfg_.embedding_scale;
                    }
                } else if (use_pin) {
                    std::memset(ep + static_cast<std::size_t>(t) * H, 0, static_cast<std::size_t>(H) * sizeof(float));
                }
            }
            if (use_pin) {
                if (!(st = dev.copy_to_device_async(s, **er_or, 0, ep, h_bytes))) return st;
            } else {
                if (!(st = dev.copy_to_device(**er_or, 0, ep, h_bytes))) return st;
            }
        } else {
            auto ids_or = ensure_scratch(dev, sc.ids, static_cast<std::size_t>(n) * sizeof(int32_t));
            if (!ids_or) return ids_or.status();
            if (!(st = dev.copy_to_device(**ids_or, 0, next_tokens.data() + off, static_cast<std::size_t>(n) * sizeof(int32_t)))) return st;
            if (!(st = dev.op_embedding(s, *token_embd_.buf, **ids_or, **er_or,
                                        {.tokens = n, .hidden_dim = H, .vocab_size = cfg_.vocab_size,
                                         .weight_dtype = token_embd_.dtype, .scale = cfg_.embedding_scale}))) return st;
        }

        const Buffer* h_src = &h_wide;
        if (off > 0u) {
            if (!(st = dev.copy_buffer(s, h_wide, static_cast<std::size_t>(off) * stream_dim * sizeof(float),
                                       **rh_or, 0, st_bytes))) return st;
            h_src = rh_or->get();
        }
        static const bool grouped_hnorm = []() {
            const char* v = std::getenv("SI_MTP_HNORM_GROUPED");
            return v && v[0] == '1';
        }();

        auto run_kvref_gpu = [&]() -> Status {
            Status kst = Status::ok();
            if (grouped_hnorm) {
                if (!(kst = dev.op_hc_norm(s, *h_src, *qwen4_mtp_.hnorm.buf, **hn_or,
                                           {.tokens = n, .hidden_dim = H, .hc_count = HC,
                                            .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return kst;
            } else {
                if (!(kst = dev.op_rmsnorm(s, *h_src, *qwen4_mtp_.hnorm.buf, **hn_or,
                                           {.rows = n, .cols = stream_dim, .eps = cfg_.rms_norm_eps,
                                            .add_one = cfg_.rms_norm_add_one}))) return kst;
            }
            if (!(kst = dev.op_rmsnorm(s, **er_or, *qwen4_mtp_.enorm.buf, **en_or,
                                       {.rows = n, .cols = H, .eps = cfg_.rms_norm_eps,
                                        .add_one = cfg_.rms_norm_add_one}))) return kst;
            if (!(kst = dev.op_gemm(s, **en_or, *qwen4_mtp_.eh_proj_e.buf, **ep_or,
                                    {.M = n, .N = H, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.eh_proj_e.dtype}))) return kst;
            if (!(kst = dev.op_hc_enter(s, **ep_or, **ew_or, {.tokens = n, .hidden_dim = H, .hc_count = HC}))) return kst;
            if (!(kst = dev.op_gemm(s, **hn_or, *qwen4_mtp_.eh_proj_h.buf, **rh_or,
                                    {.M = n * HC, .N = H, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.eh_proj_h.dtype}))) return kst;
            if (!(kst = dev.op_add(s, **rh_or, **ew_or, **rh_or, {.count = n * stream_dim}))) return kst;
            if (!(kst = run_hc_read(dev, **rh_or, qwen4_mtp_.hc_attn, **x_or, inj_or->get(), n))) return kst;
            if (!(kst = dev.op_gemm(s, **x_or, *qwen4_mtp_.wk.buf, **kb_or,
                                    {.M = n, .N = kv_dim, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.wk.dtype}))) return kst;
            if (!(kst = dev.op_gemm(s, **x_or, *qwen4_mtp_.wv.buf, **vb_or,
                                    {.M = n, .N = kv_dim, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.wv.dtype}))) return kst;
            const QkNormRopeParams rp{
                .tokens = n, .n_q_heads = 0u, .n_kv_heads = n_kvh, .head_dim = hd,
                .pos_offset = mtp_pos_offset + off, .theta = cfg_.rope_theta, .eps = cfg_.rms_norm_eps,
                .neox_style = cfg_.rope_neox, .add_one = cfg_.rms_norm_add_one, .rope_dim = cfg_.rope_dim,
            };
            if (!(kst = dev.op_qk_norm_rope(s, **kb_or, **kb_or, nullptr, qwen4_mtp_.k_norm.buf.get(), rp))) return kst;
            const KvStoreParams ksp{
                .seq_q = n, .n_kv_heads = n_kvh, .head_dim = hd,
                .dst_pos_offset = mtp_pos_offset + off, .kv_dtype = qwen4_mtp_.kv_dtype,
            };
            return dev.op_kv_store(s, **kb_or, **vb_or, *qwen4_mtp_.kv_k, *qwen4_mtp_.kv_v, ksp);
        };

        if (can_graph_kvref) {
            const uint32_t kidx = n - 1u;
            const uint32_t kv_slot = 8u + kidx;
            int& kgs = qwen4_mtp_.kvref_graph_state[kidx];
            if (kgs == 2) {
                if (!(st = dev.launch_decode_graph(mtp_pos_offset + off, kv_slot))) return st;
                continue;
            }
            if (kgs == 1) {
                if (dev.begin_decode_graph_capture(mtp_pos_offset + off, kv_slot).is_ok()) {
                    Status cg = run_kvref_gpu();
                    Status eg = dev.end_decode_graph_capture(kv_slot);
                    if (cg.is_ok() && eg.is_ok()) {
                        kgs = 2;
                        if (!(st = dev.launch_decode_graph(mtp_pos_offset + off, kv_slot))) return st;
                        continue;
                    }
                    kgs = 3;
                } else {
                    kgs = 3;
                }
            }
            if (!(st = run_kvref_gpu())) return st;
            if (kgs == 0) kgs = 1;
            continue;
        }
        if (!(st = run_kvref_gpu())) return st;
    }
    return Status::ok();
}

StatusOr<int32_t> TransformerModel::mtp_draft_step(const Buffer& h_in, int32_t tok_id,
                                                   uint32_t mtp_pos, Buffer& h_out) {
    Device& dev = *qwen4_mtp_.dev;
    Stream& s = dev.default_stream();
    auto& sc = scratch_for(dev);
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    const uint32_t stream_dim = HC * H;
    const uint32_t Q_dim = cfg_.num_heads * cfg_.head_dim;
    const uint32_t n_kvh = cfg_.num_kv_heads;
    const uint32_t hd = cfg_.head_dim;
    const uint32_t kv_dim = n_kvh * hd;
    const uint32_t E = cfg_.num_experts;
    const uint32_t K_top = cfg_.num_experts_per_tok;
    const uint32_t FF = cfg_.moe_intermediate_size > 0 ? cfg_.moe_intermediate_size : cfg_.intermediate_size;
    const uint32_t sff = cfg_.shared_expert_intermediate_size > 0 ? cfg_.shared_expert_intermediate_size : FF;
    const std::size_t h_bytes = static_cast<std::size_t>(H) * sizeof(float);
    const std::size_t st_bytes = static_cast<std::size_t>(stream_dim) * sizeof(float);

    auto hn_or = ensure_scratch(dev, qwen4_mtp_.h_norm_b, st_bytes);
    auto er_or = ensure_scratch(dev, qwen4_mtp_.e_raw_b, h_bytes);
    auto en_or = ensure_scratch(dev, qwen4_mtp_.e_norm_b, h_bytes);
    auto ep_or = ensure_scratch(dev, qwen4_mtp_.e_proj_b, h_bytes);
    auto ew_or = ensure_scratch(dev, qwen4_mtp_.e_wide_b, st_bytes);
    auto rh_or = ensure_scratch(dev, qwen4_mtp_.res_hc_b, st_bytes);
    auto x_or = ensure_scratch(dev, sc.norm, h_bytes);
    auto inj_or = ensure_scratch(dev, sc.hc_inj, static_cast<std::size_t>(HC) * sizeof(float));
    auto qg_or = ensure_scratch(dev, sc.gdn_qkvz, static_cast<std::size_t>(2u * Q_dim) * sizeof(float));
    auto qb_or = ensure_scratch(dev, sc.q, static_cast<std::size_t>(Q_dim) * sizeof(float));
    auto qgb_or = ensure_scratch(dev, sc.q_gate, static_cast<std::size_t>(Q_dim) * sizeof(float));
    auto kb_or = ensure_scratch(dev, sc.k, static_cast<std::size_t>(kv_dim) * sizeof(float));
    auto vb_or = ensure_scratch(dev, sc.v, static_cast<std::size_t>(kv_dim) * sizeof(float));
    auto ao_or = ensure_scratch(dev, sc.gdn_out, static_cast<std::size_t>(Q_dim) * sizeof(float));
    auto po_or = ensure_scratch(dev, sc.proj_out, h_bytes);
    auto rl_or = ensure_scratch(dev, sc.moe_logits, static_cast<std::size_t>(E) * sizeof(float));
    auto mo_or = ensure_scratch(dev, sc.moe_out, h_bytes);
    auto vn_or = ensure_scratch(dev, qwen4_mtp_.verify_norm, h_bytes);
    if (!hn_or || !er_or || !en_or || !ep_or || !ew_or || !rh_or ||
        !x_or || !inj_or || !qg_or || !qb_or || !qgb_or || !kb_or || !vb_or ||
        !ao_or || !po_or || !rl_or || !mo_or || !vn_or) {
        return Status::out_of_memory("MTP draft_step scratch failed");
    }

    const bool has_shexp = (qwen4_mtp_.shexp_gate.buf && qwen4_mtp_.shexp_up.buf && qwen4_mtp_.shexp_down.buf);
    if (has_shexp) {
        const std::size_t sff_b = static_cast<std::size_t>(sff) * sizeof(float);
        if (!ensure_scratch(dev, sc.shexp_gate, sff_b) ||
            !ensure_scratch(dev, sc.shexp_up, sff_b) ||
            !ensure_scratch(dev, sc.shexp_act, sff_b) ||
            !ensure_scratch(dev, qwen4_mtp_.shexp_out_b, h_bytes) ||
            (qwen4_mtp_.shexp_gate_inp.buf && !ensure_scratch(dev, sc.shexp_sg, sizeof(float)))) {
            return Status::out_of_memory("MTP draft_step shexp scratch failed");
        }
    }

    Status st = Status::ok();
    // Always stage input into h_carry when caller passes a different buffer so CUDA Graph Slot 2 has a fixed pointer!
    if (&h_in != qwen4_mtp_.h_carry.get()) {
        if (!(st = dev.copy_buffer(s, h_in, 0, *qwen4_mtp_.h_carry, 0, st_bytes))) return st;
    }

    // Upload token embedding into e_raw_b via zero-alloc pinned host staging!
    if (host_tok_embd_.valid()) {
        std::vector<float> emb_fb;
        float* ep = (qwen4_mtp_.emb_pin && qwen4_mtp_.emb_pin->host_ptr())
                        ? static_cast<float*>(qwen4_mtp_.emb_pin->host_ptr())
                        : (emb_fb.resize(H), emb_fb.data());
        if (tok_id >= 0 && static_cast<uint64_t>(tok_id) < host_tok_embd_.num_rows) {
            const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
            dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tok_id) * host_tok_embd_.row_bytes, ep, H);
            if (cfg_.embedding_scale != 1.0f) {
                for (uint32_t d = 0u; d < H; ++d) ep[d] *= cfg_.embedding_scale;
            }
        } else {
            std::memset(ep, 0, h_bytes);
        }
        if (!(st = dev.copy_to_device(**er_or, 0, ep, h_bytes))) return st;
    } else {
        auto ids_or = ensure_scratch(dev, sc.ids, sizeof(int32_t));
        if (!ids_or) return ids_or.status();
        if (!(st = dev.copy_to_device(**ids_or, 0, &tok_id, sizeof(int32_t)))) return st;
        if (!(st = dev.op_embedding(s, *token_embd_.buf, **ids_or, **er_or,
                                    {.tokens = 1u, .hidden_dim = H, .vocab_size = cfg_.vocab_size,
                                     .weight_dtype = token_embd_.dtype, .scale = cfg_.embedding_scale}))) return st;
    }

    std::vector<float> rl_fb, x_fb, out_fb;
    const bool have_pins = (qwen4_mtp_.rtr_pin && qwen4_mtp_.rtr_pin->host_ptr() &&
                            qwen4_mtp_.x_pin && qwen4_mtp_.x_pin->host_ptr() &&
                            qwen4_mtp_.out_pin && qwen4_mtp_.out_pin->host_ptr());
    float* rl_p  = have_pins ? static_cast<float*>(qwen4_mtp_.rtr_pin->host_ptr()) : (rl_fb.resize(E), rl_fb.data());
    float* x_p   = have_pins ? static_cast<float*>(qwen4_mtp_.x_pin->host_ptr())   : (x_fb.resize(H), x_fb.data());
    float* out_p = have_pins ? static_cast<float*>(qwen4_mtp_.out_pin->host_ptr()) : (out_fb.resize(H), out_fb.data());

    const bool grouped_hnorm = []() {
        const char* v = std::getenv("SI_MTP_HNORM_GROUPED");
        return v && v[0] == '1';
    }();

    auto run_part1 = [&]() -> Status {
        Status s1 = Status::ok();
        if (grouped_hnorm) {
            if (!(s1 = dev.op_hc_norm(s, *qwen4_mtp_.h_carry, *qwen4_mtp_.hnorm.buf, **hn_or,
                                      {.tokens = 1u, .hidden_dim = H, .hc_count = HC,
                                       .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return s1;
        } else {
            if (!(s1 = dev.op_rmsnorm(s, *qwen4_mtp_.h_carry, *qwen4_mtp_.hnorm.buf, **hn_or,
                                      {.rows = 1u, .cols = stream_dim, .eps = cfg_.rms_norm_eps,
                                       .add_one = cfg_.rms_norm_add_one}))) return s1;
        }
        if (!(s1 = dev.op_rmsnorm(s, **er_or, *qwen4_mtp_.enorm.buf, **en_or,
                                  {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps,
                                   .add_one = cfg_.rms_norm_add_one}))) return s1;
        if (!(s1 = dev.op_gemm(s, **en_or, *qwen4_mtp_.eh_proj_e.buf, **ep_or,
                               {.M = 1u, .N = H, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.eh_proj_e.dtype}))) return s1;
        if (!(s1 = dev.op_hc_enter(s, **ep_or, **ew_or, {.tokens = 1u, .hidden_dim = H, .hc_count = HC}))) return s1;
        if (!(s1 = dev.op_gemm(s, **hn_or, *qwen4_mtp_.eh_proj_h.buf, **rh_or,
                               {.M = HC, .N = H, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.eh_proj_h.dtype}))) return s1;
        if (!(s1 = dev.op_add(s, **rh_or, **ew_or, **rh_or, {.count = stream_dim}))) return s1;

        if (!(s1 = run_hc_read(dev, **rh_or, qwen4_mtp_.hc_attn, **x_or, inj_or->get(), 1u))) return s1;
        if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.wq.buf, **qg_or,
                               {.M = 1u, .N = 2u * Q_dim, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.wq.dtype}))) return s1;
        if (!(s1 = dev.op_q_gate_split(s, **qg_or, **qb_or, **qgb_or,
                                       {.tokens = 1u, .n_heads = cfg_.num_heads, .head_dim = hd}))) return s1;
        if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.wk.buf, **kb_or,
                               {.M = 1u, .N = kv_dim, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.wk.dtype}))) return s1;
        if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.wv.buf, **vb_or,
                               {.M = 1u, .N = kv_dim, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.wv.dtype}))) return s1;
        if (!(s1 = dev.op_qk_norm_rope(s, **qb_or, **kb_or, qwen4_mtp_.q_norm.buf.get(), qwen4_mtp_.k_norm.buf.get(),
                                       {.tokens = 1u, .n_q_heads = cfg_.num_heads, .n_kv_heads = n_kvh,
                                        .head_dim = hd, .pos_offset = mtp_pos, .theta = cfg_.rope_theta,
                                        .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                        .add_one = cfg_.rms_norm_add_one, .rope_dim = cfg_.rope_dim}))) return s1;
        if (!(s1 = dev.op_kv_store(s, **kb_or, **vb_or, *qwen4_mtp_.kv_k, *qwen4_mtp_.kv_v,
                                   {.seq_q = 1u, .n_kv_heads = n_kvh, .head_dim = hd,
                                    .dst_pos_offset = mtp_pos, .kv_dtype = qwen4_mtp_.kv_dtype}))) return s1;
        if (!(s1 = dev.op_attention(s, **qb_or, *qwen4_mtp_.kv_k, *qwen4_mtp_.kv_v, **ao_or,
                                    {.seq_q = 1u, .seq_kv = mtp_pos + 1u,
                                     .n_heads = cfg_.num_heads, .n_kv_heads = n_kvh, .head_dim = hd,
                                     .pos_offset = mtp_pos, .scale = 0.0f, .causal = true,
                                     .sliding_window = 0u, .logit_softcap = cfg_.attn_logit_softcapping,
                                     .kv_dtype = qwen4_mtp_.kv_dtype}))) return s1;
        if (!(s1 = dev.op_sigmoid_mul(s, **qgb_or, **ao_or, {.rows = 1u, .cols = Q_dim, .scalar_gate = false}))) return s1;
        if (!(s1 = dev.op_gemm(s, **ao_or, *qwen4_mtp_.wo.buf, **po_or,
                               {.M = 1u, .N = H, .K = Q_dim, .trans_b = true, .b_dtype = qwen4_mtp_.wo.dtype}))) return s1;
        if (!(s1 = run_hc_write(dev, **po_or, **inj_or, **rh_or, 1u))) return s1;

        if (!(s1 = run_hc_read(dev, **rh_or, qwen4_mtp_.hc_ffn, **x_or, inj_or->get(), 1u))) return s1;
        if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.moe_router.buf, **rl_or,
                               {.M = 1u, .N = E, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.moe_router.dtype}))) return s1;
        if (have_pins) {
            if (!(s1 = dev.copy_from_device_async(s, rl_p, **rl_or, 0, static_cast<std::size_t>(E) * sizeof(float)))) return s1;
            if (!(s1 = dev.copy_from_device_async(s, x_p, **x_or, 0, h_bytes))) return s1;
        }
        return Status::ok();
    };

    auto run_shexp_async = [&]() -> Status {
        if (!has_shexp) return Status::ok();
        Status s1 = Status::ok();
        if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.shexp_gate.buf, *sc.shexp_gate,
                               {.M = 1u, .N = sff, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.shexp_gate.dtype}))) return s1;
        if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.shexp_up.buf, *sc.shexp_up,
                               {.M = 1u, .N = sff, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.shexp_up.dtype}))) return s1;
        if (!(s1 = dev.op_silu_mul(s, *sc.shexp_gate, *sc.shexp_up, *sc.shexp_act,
                                   {.count = sff, .gelu = cfg_.use_gelu}))) return s1;
        if (!(s1 = dev.op_gemm(s, *sc.shexp_act, *qwen4_mtp_.shexp_down.buf, *qwen4_mtp_.shexp_out_b,
                               {.M = 1u, .N = H, .K = sff, .trans_b = true, .b_dtype = qwen4_mtp_.shexp_down.dtype}))) return s1;
        if (qwen4_mtp_.shexp_gate_inp.buf) {
            if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.shexp_gate_inp.buf, *sc.shexp_sg,
                                   {.M = 1u, .N = 1u, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.shexp_gate_inp.dtype}))) return s1;
            if (!(s1 = dev.op_sigmoid_mul(s, *sc.shexp_sg, *qwen4_mtp_.shexp_out_b,
                                          {.rows = 1u, .cols = H, .scalar_gate = true}))) return s1;
        }
        return Status::ok();
    };

    auto run_part2 = [&]() -> Status {
        Status s1 = Status::ok();
        if (has_shexp) {
            if (!(s1 = dev.op_add(s, **mo_or, *qwen4_mtp_.shexp_out_b, **mo_or, {.count = H}))) return s1;
        }
        if (!(s1 = run_hc_write(dev, **mo_or, **inj_or, **rh_or, 1u))) return s1;
        if (!(s1 = dev.copy_buffer(s, **rh_or, 0, *qwen4_mtp_.h_carry, 0, st_bytes))) return s1;
        if (!(s1 = run_hc_read(dev, **rh_or, qwen4_mtp_.hc_head, **vn_or, nullptr, 1u))) return s1;
        if (qwen4_mtp_.dhead_1bit_ready) {
            return dev.op_draft_head_1bit_argmax_launch(s, **vn_or, *qwen4_mtp_.dhead_signs, *qwen4_mtp_.dhead_scales,
                                                        *lm_head_.buf, lm_head_.dtype, qwen4_mtp_.dhead_vocab, H);
        }
        auto vl_or = ensure_scratch(dev, qwen4_mtp_.verify_logits, static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float));
        if (!vl_or) return Status::out_of_memory("MTP draft_step logits scratch failed");
        if (!(s1 = dev.op_gemm(s, **vn_or, *lm_head_.buf, **vl_or,
                               {.M = 1u, .N = cfg_.vocab_size, .K = H, .trans_b = true, .b_dtype = lm_head_.dtype}))) return s1;
        return dev.op_argmax_batch_launch(s, **vl_or, 1u, cfg_.vocab_size);
    };

    // Ultra-fast 100%-GPU Single-CUDA-Graph Draft Path (ZERO D2H sync, ZERO CPU MoE, ~0.16ms/draft!)
    if (qwen4_mtp_.gpu_gate_exps.buf && qwen4_mtp_.gpu_up_exps.buf && qwen4_mtp_.gpu_down_exps.buf) {
        auto run_full_gpu_draft = [&]() -> Status {
            Status s1 = Status::ok();
            if (grouped_hnorm) {
                if (!(s1 = dev.op_hc_norm(s, *qwen4_mtp_.h_carry, *qwen4_mtp_.hnorm.buf, **hn_or,
                                          {.tokens = 1u, .hidden_dim = H, .hc_count = HC,
                                           .eps = cfg_.rms_norm_eps, .add_one = cfg_.rms_norm_add_one}))) return s1;
            } else {
                if (!(s1 = dev.op_rmsnorm(s, *qwen4_mtp_.h_carry, *qwen4_mtp_.hnorm.buf, **hn_or,
                                          {.rows = 1u, .cols = stream_dim, .eps = cfg_.rms_norm_eps,
                                           .add_one = cfg_.rms_norm_add_one}))) return s1;
            }
            if (!(s1 = dev.op_rmsnorm(s, **er_or, *qwen4_mtp_.enorm.buf, **en_or,
                                      {.rows = 1u, .cols = H, .eps = cfg_.rms_norm_eps,
                                       .add_one = cfg_.rms_norm_add_one}))) return s1;
            if (!(s1 = dev.op_gemm(s, **en_or, *qwen4_mtp_.eh_proj_e.buf, **ep_or,
                                   {.M = 1u, .N = H, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.eh_proj_e.dtype}))) return s1;
            if (!(s1 = dev.op_hc_enter(s, **ep_or, **ew_or, {.tokens = 1u, .hidden_dim = H, .hc_count = HC}))) return s1;
            if (!(s1 = dev.op_gemm(s, **hn_or, *qwen4_mtp_.eh_proj_h.buf, **rh_or,
                                   {.M = HC, .N = H, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.eh_proj_h.dtype}))) return s1;
            if (!(s1 = dev.op_add(s, **rh_or, **ew_or, **rh_or, {.count = stream_dim}))) return s1;

            if (!(s1 = run_hc_read(dev, **rh_or, qwen4_mtp_.hc_attn, **x_or, inj_or->get(), 1u))) return s1;
            if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.wq.buf, **qg_or,
                                   {.M = 1u, .N = 2u * Q_dim, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.wq.dtype}))) return s1;
            if (!(s1 = dev.op_q_gate_split(s, **qg_or, **qb_or, **qgb_or,
                                           {.tokens = 1u, .n_heads = cfg_.num_heads, .head_dim = hd}))) return s1;
            if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.wk.buf, **kb_or,
                                   {.M = 1u, .N = kv_dim, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.wk.dtype}))) return s1;
            if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.wv.buf, **vb_or,
                                   {.M = 1u, .N = kv_dim, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.wv.dtype}))) return s1;
            if (!(s1 = dev.op_qk_norm_rope(s, **qb_or, **kb_or, qwen4_mtp_.q_norm.buf.get(), qwen4_mtp_.k_norm.buf.get(),
                                           {.tokens = 1u, .n_q_heads = cfg_.num_heads, .n_kv_heads = n_kvh,
                                            .head_dim = hd, .pos_offset = mtp_pos, .theta = cfg_.rope_theta,
                                            .eps = cfg_.rms_norm_eps, .neox_style = cfg_.rope_neox,
                                            .add_one = cfg_.rms_norm_add_one, .rope_dim = cfg_.rope_dim}))) return s1;
            if (!(s1 = dev.op_kv_store(s, **kb_or, **vb_or, *qwen4_mtp_.kv_k, *qwen4_mtp_.kv_v,
                                       {.seq_q = 1u, .n_kv_heads = n_kvh, .head_dim = hd,
                                        .dst_pos_offset = mtp_pos, .kv_dtype = qwen4_mtp_.kv_dtype}))) return s1;
            if (!(s1 = dev.op_attention(s, **qb_or, *qwen4_mtp_.kv_k, *qwen4_mtp_.kv_v, **ao_or,
                                        {.seq_q = 1u, .seq_kv = mtp_pos + 1u,
                                         .n_heads = cfg_.num_heads, .n_kv_heads = n_kvh, .head_dim = hd,
                                         .pos_offset = mtp_pos, .scale = 0.0f, .causal = true,
                                         .sliding_window = 0u, .logit_softcap = cfg_.attn_logit_softcapping,
                                         .kv_dtype = qwen4_mtp_.kv_dtype}))) return s1;
            if (!(s1 = dev.op_sigmoid_mul(s, **qgb_or, **ao_or, {.rows = 1u, .cols = Q_dim, .scalar_gate = false}))) return s1;
            if (!(s1 = dev.op_gemm(s, **ao_or, *qwen4_mtp_.wo.buf, **po_or,
                                   {.M = 1u, .N = H, .K = Q_dim, .trans_b = true, .b_dtype = qwen4_mtp_.wo.dtype}))) return s1;
            if (!(s1 = run_hc_write(dev, **po_or, **inj_or, **rh_or, 1u))) return s1;

            if (!(s1 = run_hc_read(dev, **rh_or, qwen4_mtp_.hc_ffn, **x_or, inj_or->get(), 1u))) return s1;
            if (!(s1 = dev.op_gemm(s, **x_or, *qwen4_mtp_.moe_router.buf, **rl_or,
                                   {.M = 1u, .N = E, .K = H, .trans_b = true, .b_dtype = qwen4_mtp_.moe_router.dtype}))) return s1;
            const MoeFusedParams mp_d{
                .M = 1u, .H = H, .FF = FF, .num_experts = E, .top_k = K_top,
                .norm_topk_prob = cfg_.norm_topk_prob, .gelu = cfg_.use_gelu,
                .gate_dtype = qwen4_mtp_.gpu_gate_exps.dtype,
                .up_dtype   = qwen4_mtp_.gpu_up_exps.dtype,
                .down_dtype = qwen4_mtp_.gpu_down_exps.dtype,
            };
            if (!(s1 = dev.op_moe_fused_ffn(s, **x_or, **rl_or,
                                            *qwen4_mtp_.gpu_gate_exps.buf, *qwen4_mtp_.gpu_up_exps.buf,
                                            *qwen4_mtp_.gpu_down_exps.buf, **mo_or, mp_d))) return s1;
            if (!(s1 = run_shexp_async())) return s1;
            return run_part2();
        };

        const bool can_g = dev.supports_decode_graph() && (stats_.mtp_verify_steps >= 2u);
        bool ran_g = false;
        if (can_g && qwen4_mtp_.draft_graph_state == 2) {
            if (!(st = dev.launch_decode_graph(mtp_pos, 2u))) return st;
            ran_g = true;
        } else if (can_g && qwen4_mtp_.draft_graph_state == 1) {
            if (dev.begin_decode_graph_capture(mtp_pos, 2u).is_ok()) {
                Status cg = run_full_gpu_draft();
                Status eg = dev.end_decode_graph_capture(2u);
                if (cg.is_ok() && eg.is_ok()) {
                    qwen4_mtp_.draft_graph_state = 2;
                    SI_LOG_INFO("MTP Full-GPU Draft CUDA graph captured (single slot 2, 0 CPU sync!)");
                    if (!(st = dev.launch_decode_graph(mtp_pos, 2u))) return st;
                    ran_g = true;
                } else {
                    qwen4_mtp_.draft_graph_state = 3;
                }
            } else {
                qwen4_mtp_.draft_graph_state = 3;
            }
        }
        if (!ran_g) {
            if (!(st = run_full_gpu_draft())) return st;
            if (can_g && qwen4_mtp_.draft_graph_state == 0) qwen4_mtp_.draft_graph_state = 1;
        }
        int32_t best_tok = 0;
        if (!(st = dev.read_argmax_results(s, &best_tok, 1u))) return st;
        if (&h_out != qwen4_mtp_.h_carry.get()) {
            if (!(st = dev.copy_buffer(s, *qwen4_mtp_.h_carry, 0, h_out, 0, st_bytes))) return st;
        }
        return best_tok;
    }

    const bool can_graph_draft = have_pins && dev.supports_decode_graph() && qwen4_mtp_.dhead_1bit_ready && (stats_.mtp_verify_steps >= 2u);
    bool ran_p1_graph = false;
    if (can_graph_draft && qwen4_mtp_.draft_graph_state == 2) {
        if (!(st = dev.launch_decode_graph(mtp_pos, 2u))) return st;
        ran_p1_graph = true;
    } else if (can_graph_draft && qwen4_mtp_.draft_graph_state == 1) {
        if (dev.begin_decode_graph_capture(mtp_pos, 2u).is_ok()) {
            Status c1 = run_part1();
            Status e1 = dev.end_decode_graph_capture(2u);
            if (c1.is_ok() && e1.is_ok()) {
                if (!(st = dev.launch_decode_graph(mtp_pos, 2u))) return st;
                ran_p1_graph = true;
            } else {
                qwen4_mtp_.draft_graph_state = 3;
            }
        } else {
            qwen4_mtp_.draft_graph_state = 3;
        }
    }
    if (!ran_p1_graph) {
        if (!(st = run_part1())) return st;
        if (!have_pins) {
            if (!(st = dev.copy_from_device(rl_p, **rl_or, 0, static_cast<std::size_t>(E) * sizeof(float)))) return st;
            if (!(st = dev.copy_from_device(x_p, **x_or, 0, h_bytes))) return st;
        }
    }
    if (have_pins) {
        if (!(st = s.synchronize())) return st;
    }

    // Launch GPU shared expert (slot 4 graph when captured!) asynchronously while 14700K crunches top-8 Q4_0 experts!
    if (has_shexp) {
        if (can_graph_draft && qwen4_mtp_.draft_graph_state == 2) {
            if (!(st = dev.launch_decode_graph(mtp_pos, 4u))) return st;
        } else if (can_graph_draft && qwen4_mtp_.draft_graph_state == 1 && ran_p1_graph) {
            if (dev.begin_decode_graph_capture(mtp_pos, 4u).is_ok()) {
                Status c4 = run_shexp_async();
                Status e4 = dev.end_decode_graph_capture(4u);
                if (c4.is_ok() && e4.is_ok()) {
                    if (!(st = dev.launch_decode_graph(mtp_pos, 4u))) return st;
                } else {
                    qwen4_mtp_.draft_graph_state = 3;
                    if (!(st = run_shexp_async())) return st;
                }
            } else {
                qwen4_mtp_.draft_graph_state = 3;
                if (!(st = run_shexp_async())) return st;
            }
        } else {
            if (!(st = run_shexp_async())) return st;
        }
    }

    // Softmax top-K routing + parallel 20-thread 14700K AVX-VNNI top-8 Q4_0 MoE (~14.1 MB -> ~0.16ms!)
    {
        float max_l = rl_p[0];
        for (uint32_t e = 1u; e < E; ++e) max_l = std::max(max_l, rl_p[e]);
        double exp_sum = 0.0;
        static thread_local std::vector<std::pair<float, uint32_t>> scored;
        scored.resize(E);
        for (uint32_t e = 0u; e < E; ++e) {
            const float p = std::exp(rl_p[e] - max_l);
            exp_sum += p;
            scored[e] = {p, e};
        }
        std::partial_sort(scored.begin(), scored.begin() + K_top, scored.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        float w_sum = 0.0f;
        uint32_t tids[16];
        float tws[16];
        for (uint32_t k = 0u; k < K_top; ++k) {
            tids[k] = scored[k].second;
            tws[k] = scored[k].first / static_cast<float>(std::max(exp_sum, 1e-12));
            w_sum += tws[k];
        }
        if (cfg_.norm_topk_prob && w_sum > 1e-6f) {
            for (uint32_t k = 0u; k < K_top; ++k) tws[k] /= w_sum;
        }

        static ThreadPool mtp_pool([]() -> std::size_t {
            if (const char* env_t = std::getenv("SI_MTP_THREADS")) {
                const long v = std::strtol(env_t, nullptr, 10);
                if (v > 0) return static_cast<std::size_t>(v);
            }
            std::size_t hw = std::thread::hardware_concurrency();
#if defined(__linux__)
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
                const int cnt = CPU_COUNT(&cpuset);
                if (cnt > 0 && static_cast<std::size_t>(cnt) > hw) hw = static_cast<std::size_t>(cnt);
            }
#endif
            if (hw >= 24u) return 20u;
            return std::max<std::size_t>(4u, std::min<std::size_t>(hw > 0 ? hw : 16u, 20u));
        }());
        const DType gt_dt = qwen4_mtp_.host_gate_exps.dtype;
        const DType up_dt = qwen4_mtp_.host_up_exps.dtype;
        const DType dn_dt = qwen4_mtp_.host_down_exps.dtype;
        const std::size_t gt_rb = qwen4_mtp_.host_gate_exps.row_bytes;
        const std::size_t up_rb = qwen4_mtp_.host_up_exps.row_bytes;
        const std::size_t dn_rb = qwen4_mtp_.host_down_exps.row_bytes;
        const std::size_t gt_eb = qwen4_mtp_.host_gate_exps.exp_bytes;
        const std::size_t up_eb = qwen4_mtp_.host_up_exps.exp_bytes;
        const std::size_t dn_eb = qwen4_mtp_.host_down_exps.exp_bytes;
        const uint8_t* gt_base = qwen4_mtp_.host_gate_exps.data;
        const uint8_t* up_base = qwen4_mtp_.host_up_exps.data;
        const uint8_t* dn_base = qwen4_mtp_.host_down_exps.data;
        const bool use_gelu = cfg_.use_gelu;

        if (gt_dt == DType::Q4_0 && up_dt == DType::Q4_0 && dn_dt == DType::Q4_0 &&
            (H & 31u) == 0u && (FF & 31u) == 0u) {
            static thread_local std::vector<BlockQ8_1> x_q8;
            static thread_local std::vector<BlockQ8_1> act_q8;
            const uint32_t nb_h  = H >> 5u;
            const uint32_t nb_ff = FF >> 5u;
            x_q8.resize(nb_h);
            quantize_row_q8_1(x_p, x_q8.data(), H);
            act_q8.resize(static_cast<std::size_t>(K_top) * nb_ff);
            const BlockQ8_1* xq_ptr = x_q8.data();
            BlockQ8_1* aq_ptr = act_q8.data();

            mtp_pool.parallel_for(static_cast<std::size_t>(K_top) * nb_ff, [&](std::size_t b, std::size_t e) {
                float tmp32[32];
                for (std::size_t bi = b; bi < e; ++bi) {
                    const uint32_t k   = static_cast<uint32_t>(bi / nb_ff);
                    const uint32_t blk = static_cast<uint32_t>(bi % nb_ff);
                    const uint32_t eid = tids[k];
                    const uint8_t* gp = gt_base + static_cast<std::size_t>(eid) * gt_eb + static_cast<std::size_t>(blk * 32u) * gt_rb;
                    const uint8_t* up = up_base + static_cast<std::size_t>(eid) * up_eb + static_cast<std::size_t>(blk * 32u) * up_rb;
                    for (uint32_t j = 0u; j < 32u; j += 4u) {
                        float g4[4], u4[4];
                        const uint8_t* gr0 = gp + static_cast<std::size_t>(j) * gt_rb;
                        const uint8_t* ur0 = up + static_cast<std::size_t>(j) * up_rb;
                        if (j + 4u < 32u) {
                            __builtin_prefetch(gr0 + 4u * gt_rb, 0, 1);
                            __builtin_prefetch(ur0 + 4u * up_rb, 0, 1);
                        }
                        vec_dot_q4_0_q8_1_x4(xq_ptr, gr0, gr0 + gt_rb, gr0 + 2u * gt_rb, gr0 + 3u * gt_rb, H, g4);
                        vec_dot_q4_0_q8_1_x4(xq_ptr, ur0, ur0 + up_rb, ur0 + 2u * up_rb, ur0 + 3u * up_rb, H, u4);
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            const float g = g4[q];
                            if (use_gelu) {
                                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                                tmp32[j + q] = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u4[q];
                            } else {
                                tmp32[j + q] = (g / (1.0f + std::exp(-g))) * u4[q];
                            }
                        }
                    }
                    quantize_row_q8_1(tmp32, &aq_ptr[bi], 32u);
                }
            });

            mtp_pool.parallel_for(H >> 2u, [&](std::size_t bg, std::size_t eg) {
                for (std::size_t g = bg; g < eg; ++g) {
                    const std::size_t r = g << 2u;
                    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t k = 0u; k < K_top; ++k) {
                        const uint32_t eid = tids[k];
                        const uint8_t* r0 = dn_base + static_cast<std::size_t>(eid) * dn_eb + r * dn_rb;
                        if (k + 1u < K_top) {
                            const uint8_t* nr0 = dn_base + static_cast<std::size_t>(tids[k + 1u]) * dn_eb + r * dn_rb;
                            __builtin_prefetch(nr0, 0, 1);
                            __builtin_prefetch(nr0 + 2u * dn_rb, 0, 1);
                        }
                        float d4[4];
                        vec_dot_q4_0_q8_1_x4(aq_ptr + static_cast<std::size_t>(k) * nb_ff,
                                             r0, r0 + dn_rb, r0 + 2u * dn_rb, r0 + 3u * dn_rb, FF, d4);
                        const float w = tws[k];
                        acc4[0] += w * d4[0]; acc4[1] += w * d4[1];
                        acc4[2] += w * d4[2]; acc4[3] += w * d4[3];
                    }
                    out_p[r + 0u] = acc4[0]; out_p[r + 1u] = acc4[1];
                    out_p[r + 2u] = acc4[2]; out_p[r + 3u] = acc4[3];
                }
            });
        } else {
            static thread_local std::vector<float> act_f32;
            act_f32.resize(static_cast<std::size_t>(K_top) * FF);
            float* act_ptr = act_f32.data();
            mtp_pool.parallel_for(static_cast<std::size_t>(K_top) * FF, [&](std::size_t b, std::size_t e) {
                for (std::size_t idx = b; idx < e; ++idx) {
                    const uint32_t k = static_cast<uint32_t>(idx / FF);
                    const uint32_t r = static_cast<uint32_t>(idx % FF);
                    const uint32_t eid = tids[k];
                    const float g = vec_dot_quant_f32(gt_dt, x_p, gt_base + static_cast<std::size_t>(eid) * gt_eb + static_cast<std::size_t>(r) * gt_rb, H);
                    const float u = vec_dot_quant_f32(up_dt, x_p, up_base + static_cast<std::size_t>(eid) * up_eb + static_cast<std::size_t>(r) * up_rb, H);
                    if (use_gelu) {
                        constexpr float kSqrt2OverPi = 0.7978845608028654f;
                        act_ptr[idx] = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g))) * u;
                    } else {
                        act_ptr[idx] = (g / (1.0f + std::exp(-g))) * u;
                    }
                }
            });
            mtp_pool.parallel_for(H, [&](std::size_t br, std::size_t er) {
                for (std::size_t r = br; r < er; ++r) {
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < K_top; ++k) {
                        const uint32_t eid = tids[k];
                        acc += tws[k] * vec_dot_quant_f32(dn_dt, act_ptr + static_cast<std::size_t>(k) * FF,
                                                          dn_base + static_cast<std::size_t>(eid) * dn_eb + r * dn_rb, FF);
                    }
                    out_p[r] = acc;
                }
            });
        }
    }

    if (!(st = dev.copy_to_device(**mo_or, 0, out_p, h_bytes))) return st;

    bool ran_p2_graph = false;
    if (can_graph_draft && qwen4_mtp_.draft_graph_state == 2) {
        if (!(st = dev.launch_decode_graph(mtp_pos, 3u))) return st;
        ran_p2_graph = true;
    } else if (can_graph_draft && qwen4_mtp_.draft_graph_state == 1 && ran_p1_graph) {
        if (dev.begin_decode_graph_capture(mtp_pos, 3u).is_ok()) {
            Status c2 = run_part2();
            Status e2 = dev.end_decode_graph_capture(3u);
            if (c2.is_ok() && e2.is_ok()) {
                qwen4_mtp_.draft_graph_state = 2;
                SI_LOG_INFO("MTP Draft CUDA graphs captured (slots 2/3/4)");
                if (!(st = dev.launch_decode_graph(mtp_pos, 3u))) return st;
                ran_p2_graph = true;
            } else {
                qwen4_mtp_.draft_graph_state = 3;
            }
        } else {
            qwen4_mtp_.draft_graph_state = 3;
        }
    }
    if (!ran_p2_graph) {
        if (!(st = run_part2())) return st;
        if (can_graph_draft && qwen4_mtp_.draft_graph_state == 0) {
            qwen4_mtp_.draft_graph_state = 1;
        }
    }

    int32_t best_tok = 0;
    if (!(st = dev.read_argmax_results(s, &best_tok, 1u))) return st;
    if (&h_out != qwen4_mtp_.h_carry.get()) {
        if (!(st = dev.copy_buffer(s, *qwen4_mtp_.h_carry, 0, h_out, 0, st_bytes))) return st;
    }
    return best_tok;
}

StatusOr<std::vector<int32_t>> TransformerModel::generate_qwen4_mtp(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    Device& dev = *qwen4_mtp_.dev;
    Stream& s = dev.default_stream();
    const uint32_t H = cfg_.hidden_size;
    const uint32_t HC = cfg_.hc_count;
    const uint32_t stream_dim = HC * H;
    const std::size_t row_bytes = static_cast<std::size_t>(stream_dim) * sizeof(float);
    const uint32_t max_k = std::min<uint32_t>(mtp_draft_k_, 5u);
    const bool enable_suffix = []() {
        const char* v = std::getenv("SI_DISABLE_SUFFIX_DRAFT");
        return !(v && v[0] == '1');
    }();
    // Cap suffix depth cleanly to available VRAM headroom so Q2_K GPU experts + GDN snaps + verify graphs never OOM!
    uint32_t max_suf_k = 0u;
    if (enable_suffix) {
        const uint64_t fv_gen = (dev.info().kind != DeviceKind::Cpu) ? dev.query_free_mem_bytes() : (1ULL << 30);
        if (fv_gen >= 280ULL * 1024ULL * 1024ULL)      max_suf_k = 11u;
        else if (fv_gen >= 140ULL * 1024ULL * 1024ULL) max_suf_k = 5u;
        else                                           max_suf_k = max_k;
    }
    if (const char* ev = std::getenv("SI_SUFFIX_MAX_K")) {
        const int v = std::atoi(ev);
        if (v >= 0 && v <= 15) max_suf_k = static_cast<uint32_t>(v);
    }
    const uint32_t max_m = std::max<uint32_t>(max_k + 1u, max_suf_k + 1u);

    reset_kv();
    Sampler sampler(sampler_cfg);
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

    // 1. Prefill trunk chunk-by-chunk, updating MTP KV cache on positions 0..L-2 and keeping h_trunk[L-1]!
    Timer t_prefill;
    uint32_t max_prefill_chunk = 512u;
    if (dev.info().kind != DeviceKind::Cpu) {
        const uint64_t fv = dev.query_free_mem_bytes();
        if (fv >= 420ULL * 1024ULL * 1024ULL) max_prefill_chunk = 1024u;
        else if (fv >= 260ULL * 1024ULL * 1024ULL) max_prefill_chunk = 512u;
        else if (fv >= 140ULL * 1024ULL * 1024ULL) max_prefill_chunk = 256u;
        else max_prefill_chunk = 128u;
    }
    if (const char* env_chunk = std::getenv("SI_PREFILL_CHUNK")) {
        const int v = std::atoi(env_chunk);
        if (v >= 64 && v <= 8192) max_prefill_chunk = static_cast<uint32_t>(v);
    }
    auto last_h_or = ensure_scratch(dev, qwen4_mtp_.last_trunk_h, static_cast<std::size_t>(max_m) * row_bytes);
    auto carry_or  = ensure_scratch(dev, qwen4_mtp_.h_carry, row_bytes);
    if (!last_h_or || !carry_or) return Status::out_of_memory("MTP carry scratch failed");

    const std::size_t L = prompt_tokens.size();
    Device* last_dev = nullptr;
    BufferPtr last_chunk_h;
    uint32_t last_chunk_len = 0u;
    Status st = Status::ok();
    for (std::size_t off = 0u; off < L; ) {
        const uint32_t chunk = static_cast<uint32_t>(std::min<std::size_t>(max_prefill_chunk, L - off));
        auto tr_or = forward_trunk(prompt_tokens.subspan(off, chunk), static_cast<uint32_t>(off));
        if (!tr_or) return tr_or.status();
        last_dev = tr_or->first;
        last_chunk_h = tr_or->second;
        last_chunk_len = chunk;
        // Feed MTP KV for all rows whose next token (off + i + 1 < L) is already known!
        const uint32_t kv_n = (off + chunk < L) ? chunk : (chunk > 0u ? (chunk - 1u) : 0u);
        if (kv_n > 0u) {
            if (!(st = mtp_kv_prefill(*last_chunk_h, prompt_tokens.subspan(off + 1u, kv_n),
                                      static_cast<uint32_t>(off)))) return st;
        }
        off += chunk;
    }
    // Save final prompt trunk hidden state h_trunk[L-1] into qwen4_mtp_.last_trunk_h[0]!
    if (!(st = dev.copy_buffer(s, *last_chunk_h, static_cast<std::size_t>(last_chunk_len - 1u) * row_bytes,
                               *qwen4_mtp_.last_trunk_h, 0, row_bytes))) return st;
    auto logits_or = run_lm_head_last(last_dev, *last_chunk_h, last_chunk_len);
    if (!logits_or) return logits_or.status();
    stats_.prefill_ms = t_prefill.elapsed_ms();

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    uint32_t pos = static_cast<uint32_t>(L);
    int32_t anchor = sampler.sample(*logits_or);

    Timer t_decode;
    generated.push_back(anchor);
    ++stats_.generated_tokens;
    if (on_token) on_token(anchor);
    if (anchor == cfg_.eos_token_id || generated.size() >= max_new_tokens ||
        (gen_cancel_ && gen_cancel_->load(std::memory_order_relaxed))) {
        stats_.decode_ms = t_decode.elapsed_ms();
        return generated;
    }

    // Release prefill-sized DeviceScratch & MTP scratch (can be 60-250 MiB on 256-4K prompts!)
    // BEFORE trim_prefill_scratch() calls cudaMemPoolTrimTo(pool, 0) so VRAM is returned before GDN snaps & graphs!
    last_chunk_h.reset();
    {
        auto& esc = scratch_for(dev);
        esc.h_a.reset(); esc.h_b.reset(); esc.norm.reset(); esc.post_norm.reset();
        esc.qg.reset(); esc.q.reset(); esc.q_gate.reset(); esc.k.reset(); esc.v.reset(); esc.attn_out.reset();
        esc.gdn_qkvz.reset(); esc.gdn_ba.reset(); esc.gdn_out.reset(); esc.proj_out.reset();
        esc.moe_logits.reset(); esc.moe_out.reset(); esc.ple_emb.reset();
        esc.hc_n.reset(); esc.hc_lo_inj.reset(); esc.hc_lo.reset(); esc.hc_gate.reset(); esc.hc_x.reset();
        esc.hc_inj.reset(); esc.hc_inj_b.reset(); esc.gate.reset(); esc.up.reset(); esc.act.reset();
        esc.shexp_gate.reset(); esc.shexp_up.reset(); esc.shexp_act.reset(); esc.shexp_out.reset();
        qwen4_mtp_.h_norm_b.reset(); qwen4_mtp_.e_raw_b.reset(); qwen4_mtp_.e_norm_b.reset();
        qwen4_mtp_.e_proj_b.reset(); qwen4_mtp_.e_wide_b.reset(); qwen4_mtp_.res_hc_b.reset();
    }
    dev.trim_prefill_scratch();
    if (!(st = mtp_ensure_gdn_snaps(max_m))) return st;
    auto vn_or = ensure_scratch(dev, qwen4_mtp_.verify_norm, static_cast<std::size_t>(max_m) * H * sizeof(float));
    auto vl_or = ensure_scratch(dev, qwen4_mtp_.verify_logits, static_cast<std::size_t>(max_m) * cfg_.vocab_size * sizeof(float));
    if (!vn_or || !vl_or) return Status::out_of_memory("MTP verify logits scratch failed");
    // Pre-size decode/verify/kvref scratch to max_m once so multi-slot CUDA graphs (slots 1, 5, 6, 8, 9, 10, 11) never reallocate!
    {
        auto& esc = scratch_for(dev);
        const std::size_t max_h_b  = static_cast<std::size_t>(max_m) * H * sizeof(float);
        const std::size_t max_st_b = static_cast<std::size_t>(max_m) * row_bytes;
        const std::size_t max_kv_b = static_cast<std::size_t>(max_m) * cfg_.num_kv_heads * cfg_.head_dim * sizeof(float);
        if (host_tok_embd_.valid()) {
            (void)ensure_scratch(dev, esc.h_a, max_st_b);
            if (!qwen4_mtp_.verify_emb_pin || qwen4_mtp_.verify_emb_pin->size_bytes() < max_h_b) {
                if (auto p = dev.allocate(max_h_b, MemDomain::HostPinned); p && (*p)->host_ptr()) {
                    qwen4_mtp_.verify_emb_pin = std::move(*p);
                }
            }
        } else {
            (void)ensure_scratch(dev, esc.ids, static_cast<std::size_t>(max_m) * sizeof(int32_t));
        }
        if (ple_layer_count_ == 1u && ple_table_.valid()) {
            const std::size_t max_ple_b = static_cast<std::size_t>(max_m) * ple_state_.embed_dim() * sizeof(float);
            (void)ensure_scratch(dev, esc.ple_emb, max_ple_b);
            if (!qwen4_mtp_.verify_ple_pin || qwen4_mtp_.verify_ple_pin->size_bytes() < max_ple_b) {
                if (auto p = dev.allocate(max_ple_b, MemDomain::HostPinned); p && (*p)->host_ptr()) {
                    qwen4_mtp_.verify_ple_pin = std::move(*p);
                }
            }
        }
        std::size_t max_q_dim = static_cast<std::size_t>(cfg_.num_heads) * cfg_.head_dim;
        std::size_t max_qkvz_cols = static_cast<std::size_t>(stream_dim);
        std::size_t max_v_dim = max_q_dim;
        std::size_t max_ba_cols = 64u;
        for (const auto& lw : layers_) {
            if (lw.is_gdn) {
                const std::size_t vd = static_cast<std::size_t>(lw.gdn_state.n_v_heads) * lw.gdn_state.head_v_dim;
                const std::size_t qcols = lw.gdn_in_qkvz.buf ? (lw.gdn_state.conv_dim + vd) : lw.gdn_state.conv_dim;
                const std::size_t bacols = std::max<std::size_t>(2u * lw.gdn_state.n_v_heads,
                    static_cast<std::size_t>(std::max<uint32_t>(1u, cfg_.gdn_householder_count)) * lw.gdn_state.n_v_heads);
                max_qkvz_cols = std::max(max_qkvz_cols, qcols);
                max_v_dim = std::max(max_v_dim, vd);
                max_ba_cols = std::max(max_ba_cols, bacols);
            }
        }
        const std::size_t max_q_b = static_cast<std::size_t>(max_m) * max_q_dim * sizeof(float);
        const std::size_t max_qkvz_b = static_cast<std::size_t>(max_m) * max_qkvz_cols * sizeof(float);
        const std::size_t max_ba_b = static_cast<std::size_t>(max_m) * max_ba_cols * sizeof(float);
        const std::size_t max_v_b = static_cast<std::size_t>(std::max<uint32_t>(max_m, 12u)) * std::max<std::size_t>(max_v_dim, H) * sizeof(float);
        const std::size_t max_mlog_b = static_cast<std::size_t>(max_m) * std::max<uint32_t>(1u, cfg_.num_experts) * sizeof(float);
        if (!ensure_scratch(dev, esc.h_b, max_st_b) ||
            !ensure_scratch(dev, esc.norm, max_h_b) ||
            !ensure_scratch(dev, esc.post_norm, max_h_b) ||
            !ensure_scratch(dev, esc.hc_n, max_st_b) ||
            !ensure_scratch(dev, esc.hc_gate, max_st_b) ||
            !ensure_scratch(dev, esc.hc_lo, static_cast<std::size_t>(max_m) * std::max<uint32_t>(1u, cfg_.hc_low_rank) * sizeof(float)) ||
            !ensure_scratch(dev, esc.hc_lo_inj, static_cast<std::size_t>(max_m) * (cfg_.hc_low_rank + HC) * sizeof(float)) ||
            !ensure_scratch(dev, esc.hc_inj, static_cast<std::size_t>(max_m) * HC * sizeof(float)) ||
            !ensure_scratch(dev, esc.hc_inj_b, static_cast<std::size_t>(max_m) * HC * sizeof(float)) ||
            !ensure_scratch(dev, esc.qg, 2u * max_q_b) ||
            !ensure_scratch(dev, esc.q, max_q_b) ||
            !ensure_scratch(dev, esc.q_gate, std::max(max_q_b, max_v_b)) ||
            !ensure_scratch(dev, esc.k, max_kv_b) ||
            !ensure_scratch(dev, esc.v, max_kv_b) ||
            !ensure_scratch(dev, esc.attn_out, max_q_b) ||
            !ensure_scratch(dev, esc.gdn_qkvz, max_qkvz_b) ||
            !ensure_scratch(dev, esc.gdn_ba, max_ba_b) ||
            !ensure_scratch(dev, esc.gdn_out, max_v_b) ||
            !ensure_scratch(dev, esc.proj_out, max_h_b) ||
            !ensure_scratch(dev, esc.moe_logits, max_mlog_b) ||
            !ensure_scratch(dev, esc.moe_out, max_h_b) ||
            !ensure_scratch(dev, esc.moe_shortcut, max_h_b) ||
            !ensure_scratch(dev, esc.h_a, max_st_b) ||
            !ensure_scratch(dev, esc.ids, static_cast<std::size_t>(max_m) * sizeof(int32_t)) ||
            !ensure_scratch(dev, esc.lm_norm, max_h_b) ||
            !ensure_scratch(dev, esc.logits, static_cast<std::size_t>(max_m) * cfg_.vocab_size * sizeof(float)) ||
            (ple_table_.valid() && !ensure_scratch(dev, esc.ple_emb, static_cast<std::size_t>(max_m) * ple_state_.embed_dim() * sizeof(float))) ||
            !ensure_scratch(dev, qwen4_mtp_.h_norm_b, max_st_b) ||
            !ensure_scratch(dev, qwen4_mtp_.e_raw_b, max_h_b) ||
            !ensure_scratch(dev, qwen4_mtp_.e_norm_b, max_h_b) ||
            !ensure_scratch(dev, qwen4_mtp_.e_proj_b, max_h_b) ||
            !ensure_scratch(dev, qwen4_mtp_.e_wide_b, max_st_b) ||
            !ensure_scratch(dev, qwen4_mtp_.res_hc_b, max_st_b)) {
            return Status::out_of_memory("MTP decode scratch pre-sizing failed");
        }
        const uint32_t sff = (cfg_.shared_expert_intermediate_size > 0u) ? cfg_.shared_expert_intermediate_size : cfg_.moe_intermediate_size;
        if (sff > 0u && qwen4_mtp_.shexp_gate.buf) {
            const std::size_t max_sff_b = static_cast<std::size_t>(max_m) * sff * sizeof(float);
            if (!ensure_scratch(dev, esc.shexp_gate, max_sff_b) ||
                !ensure_scratch(dev, esc.shexp_up, max_sff_b) ||
                !ensure_scratch(dev, esc.shexp_act, max_sff_b) ||
                !ensure_scratch(dev, esc.shexp_out, max_h_b) ||
                !ensure_scratch(dev, qwen4_mtp_.shexp_out_b, max_h_b) ||
                !ensure_scratch(dev, esc.shexp_sg, static_cast<std::size_t>(max_m) * sizeof(float))) {
                return Status::out_of_memory("MTP decode shexp scratch pre-sizing failed");
            }
        }
    }

    std::vector<int32_t> batch_toks;
    batch_toks.reserve(max_m);
    std::vector<int32_t> target_toks(max_m, 0);

    // Zero-VRAM Hybrid Suffix/N-gram Index (0.002ms lookup, 0 MiB VRAM, 100% lossless greedy!)
    std::vector<int32_t> hist;
    hist.reserve(prompt_tokens.size() + max_new_tokens);
    hist.insert(hist.end(), prompt_tokens.begin(), prompt_tokens.end());
    hist.push_back(anchor);
    float suf_acc_ema = 0.50f;
    auto find_suffix_draft = [&](uint32_t cap_k, std::vector<int32_t>& out_draft) -> bool {
        if (cap_k < 2u || hist.size() < 4u) return false;
        const std::size_t n = hist.size();
        const int32_t last0 = hist[n - 1u];
        const int32_t last1 = hist[n - 2u];
        const std::size_t scan_beg = (n > 8192u) ? (n - 8192u) : 1u;
        uint32_t best_match_len = 0u;
        std::size_t best_pos = 0u;
        for (std::size_t i = n - 2u; i > scan_beg; --i) {
            if (hist[i] == last0 && hist[i - 1u] == last1) {
                uint32_t ml = 2u;
                while (ml < 8u && i >= ml && hist[i - ml] == hist[n - 1u - ml]) ++ml;
                const std::size_t avail = (n - 1u) - i;
                if (avail >= 2u && ml > best_match_len) {
                    best_match_len = ml;
                    best_pos = i;
                    if (ml >= 6u && avail >= cap_k) break;
                }
            }
        }
        const std::size_t best_avail = (best_match_len > 0u) ? ((n - 1u) - best_pos) : 0u;
        uint32_t eff_cap = 0u;
        if (best_match_len >= 5u && best_avail >= 4u) {
            eff_cap = cap_k; // Full M=12 Slot 5 CUDA Graph on strong structural / verbatim match!
        } else if (best_match_len >= 4u || (best_match_len == 3u && suf_acc_ema >= 0.40f)) {
            eff_cap = std::min<uint32_t>(cap_k, max_k); // Zero-cost 0.002ms draft hitting M=3 Slot 1 CUDA Graph!
        }
        if (eff_cap >= 2u) {
            const uint32_t take = static_cast<uint32_t>(std::min<std::size_t>(eff_cap, best_avail));
            if (take >= 2u) {
                for (uint32_t j = 1u; j <= take; ++j) out_draft.push_back(hist[best_pos + j]);
                return true;
            }
        }
        return false;
    };

    const bool prof_mtp = []() {
        const char* v = std::getenv("SI_PROFILE_MTP");
        return v && v[0] == '1';
    }();
    double t_draft = 0.0, t_snap = 0.0, t_vtrunk = 0.0, t_vlm = 0.0, t_rb = 0.0, t_kvref = 0.0;
    uint64_t suf_steps = 0u, suf_acc = 0u, suf_drafted = 0u;
    // Adaptive K=1/2 MTP selector (when --mtp 2): uses Slot 6 (M=2, ~6.4ms) when r1 acceptance is low
    // (Prose) and Slot 1 (M=3, ~8.1ms) when r1 acceptance is high (Code/JSON), with periodic probing!
    const bool enable_adaptive_k = (max_k == 2u) && []() {
        const char* v = std::getenv("SI_DISABLE_ADAPTIVE_MTP");
        return !(v && v[0] == '1');
    }();
    float p0_ema = 0.70f;
    float p01_ema = 0.45f;
    uint32_t mtp_k_cur = max_k;
    uint32_t mtp_non_suf_steps = 0u;
    uint32_t mtp_k1_streak = 0u;

    while (generated.size() < max_new_tokens) {
        const uint32_t rem = max_new_tokens - static_cast<uint32_t>(generated.size());
        const uint32_t cap_rem = rem > 0u ? (rem - 1u) : 0u;
        const uint32_t cap_kv  = (pos + 2u < qwen4_mtp_.kv_max_seq) ? (qwen4_mtp_.kv_max_seq - pos - 2u) : 0u;
        const uint32_t max_allowed_k = std::min<uint32_t>(cap_rem, cap_kv);
        if (max_allowed_k == 0u) {
            int32_t one[1] = {anchor};
            auto l_or = forward(one, pos);
            if (!l_or) return l_or.status();
            int32_t nxt = sampler.sample(*l_or);
            generated.push_back(nxt);
            ++stats_.generated_tokens;
            if (on_token) on_token(nxt);
            break;
        }

        // 2. Hybrid Draft: Try 0.002ms Suffix/N-gram Match first (up to max_suf_k=11), else GPU blk.40 MTP!
        Timer tm;
        batch_toks.clear();
        batch_toks.push_back(anchor);
        bool used_suffix = false;
        const uint32_t suf_cap = std::min<uint32_t>(max_suf_k, max_allowed_k);
        if (suf_cap >= 2u && find_suffix_draft(suf_cap, batch_toks)) {
            used_suffix = true;
            // Save h_trunk[pos-1] into h_carry before verify overwrites last_trunk_h so MTP KV stays 100% synced!
            if (!(st = dev.copy_buffer(s, *qwen4_mtp_.last_trunk_h, 0, *qwen4_mtp_.h_carry, 0, row_bytes))) return st;
            ++suf_steps;
        } else {
            uint32_t desired_k = max_k;
            if (enable_adaptive_k && mtp_non_suf_steps >= 4u) {
                if (mtp_k_cur == 1u && mtp_k1_streak >= 16u) {
                    desired_k = 2u; // Periodic probe in case generation shifts from prose -> code/JSON
                    mtp_k1_streak = 0u;
                } else {
                    desired_k = mtp_k_cur;
                }
            }
            const uint32_t k_mtp = std::min<uint32_t>(desired_k, max_allowed_k);
            for (uint32_t r = 0u; r < k_mtp; ++r) {
                const Buffer& h_src = (r == 0u) ? *qwen4_mtp_.last_trunk_h : *qwen4_mtp_.h_carry;
                auto d_or = mtp_draft_step(h_src, batch_toks[r], pos - 1u + r, *qwen4_mtp_.h_carry);
                if (!d_or) return d_or.status();
                batch_toks.push_back(*d_or);
            }
        }
        const uint32_t k_draft = static_cast<uint32_t>(batch_toks.size()) - 1u;
        if (prof_mtp) { (void)dev.synchronize(); t_draft += tm.elapsed_ms(); tm.reset(); }
        stats_.mtp_drafted_tokens += k_draft;
        if (used_suffix) suf_drafted += k_draft;
        ++stats_.mtp_verify_steps;

        // 3. Snapshot GDN + PLE state, run ONE batched trunk verify pass on [anchor, d_1..d_K]!
        //    Uses Multi-Slot CUDA Graph: slot 1 for M == max_k+1 (MTP), slot 6 for M == 2 (Adaptive K=1), slot 5 for Suffix!
        const uint32_t M = k_draft + 1u;
        const uint32_t mtp_graph_target_m = max_k + 1u;
        const uint32_t suf_graph_target_m = (max_suf_k >= 2u) ? (max_suf_k + 1u) : 0u;
        const bool is_slot1 = (M == mtp_graph_target_m);
        const bool is_slot6 = (!is_slot1 && max_k >= 2u && M == 2u);
        const bool is_slot5 = (!is_slot1 && !is_slot6 && suf_graph_target_m > 0u && M == suf_graph_target_m);
        const uint32_t v_slot = is_slot5 ? 5u : (is_slot6 ? 6u : 1u);
        int& vg_state = is_slot5 ? qwen4_mtp_.suf_graph_state : (is_slot6 ? qwen4_mtp_.verify1_graph_state : qwen4_mtp_.verify_graph_state);
        uint32_t& vg_m = is_slot5 ? qwen4_mtp_.suf_graph_m : (is_slot6 ? qwen4_mtp_.verify1_graph_m : qwen4_mtp_.verify_graph_m);
        const uint64_t s5_min_vram = (M <= 6u) ? (64ULL * 1024ULL * 1024ULL) : (160ULL * 1024ULL * 1024ULL);
        const bool slot5_ok = is_slot5 && (vg_state == 2 || dev.query_free_mem_bytes() >= s5_min_vram);
        const bool can_graph_verify =
            single_gpu_graph_eligible_ && dev.supports_decode_graph() &&
            (is_slot1 || is_slot6 || slot5_ok) && (ple_layer_count_ <= 1u);

        auto pre_upload_verify_inputs = [&]() -> Status {
            auto& esc = scratch_for(dev);
            const std::size_t in_h_bytes = static_cast<std::size_t>(M) * H * sizeof(float);
            if (host_tok_embd_.valid()) {
                auto ha_or = ensure_scratch(dev, esc.h_a, in_h_bytes);
                if (!ha_or) return ha_or.status();
                const bool use_ep = (qwen4_mtp_.verify_emb_pin && qwen4_mtp_.verify_emb_pin->host_ptr() &&
                                     qwen4_mtp_.verify_emb_pin->size_bytes() >= in_h_bytes);
                std::vector<float> emb_fb;
                float* ep = use_ep ? static_cast<float*>(qwen4_mtp_.verify_emb_pin->host_ptr())
                                   : (emb_fb.assign(static_cast<std::size_t>(M) * H, 0.0f), emb_fb.data());
                const auto* tb = static_cast<const uint8_t*>(host_tok_embd_.data);
                for (uint32_t m = 0u; m < M; ++m) {
                    const int32_t tid = batch_toks[m];
                    if (tid >= 0 && static_cast<uint64_t>(tid) < host_tok_embd_.num_rows) {
                        dequantize_row(host_tok_embd_.dtype, tb + static_cast<uint64_t>(tid) * host_tok_embd_.row_bytes,
                                       ep + static_cast<std::size_t>(m) * H, H);
                        if (cfg_.embedding_scale != 1.0f) {
                            for (uint32_t d = 0u; d < H; ++d) ep[static_cast<std::size_t>(m) * H + d] *= cfg_.embedding_scale;
                        }
                    } else if (use_ep) {
                        std::memset(ep + static_cast<std::size_t>(m) * H, 0, static_cast<std::size_t>(H) * sizeof(float));
                    }
                }
                if (use_ep) {
                    if (!(st = dev.copy_to_device_async(s, **ha_or, 0, ep, in_h_bytes))) return st;
                } else {
                    if (!(st = dev.copy_to_device(**ha_or, 0, ep, in_h_bytes))) return st;
                }
            } else {
                auto ids_or = ensure_scratch(dev, esc.ids, static_cast<std::size_t>(M) * sizeof(int32_t));
                if (!ids_or) return ids_or.status();
                if (!(st = dev.copy_to_device(**ids_or, 0, batch_toks.data(), static_cast<std::size_t>(M) * sizeof(int32_t)))) return st;
            }
            if (ple_layer_count_ == 1u && ple_table_.valid()) {
                const uint32_t ple_ed = ple_state_.embed_dim();
                const std::size_t ple_bytes = static_cast<std::size_t>(M) * ple_ed * sizeof(float);
                auto pe_or = ensure_scratch(dev, esc.ple_emb, ple_bytes);
                if (!pe_or) return pe_or.status();
                const bool use_pp = (qwen4_mtp_.verify_ple_pin && qwen4_mtp_.verify_ple_pin->host_ptr() &&
                                     qwen4_mtp_.verify_ple_pin->size_bytes() >= ple_bytes);
                std::vector<float> ple_fb;
                float* pp = use_pp ? static_cast<float*>(qwen4_mtp_.verify_ple_pin->host_ptr())
                                   : (ple_fb.assign(static_cast<std::size_t>(M) * ple_ed, 0.0f), ple_fb.data());
                ple_hash_and_gather_f32(ple_state_, ple_table_, std::span<const int32_t>(batch_toks.data(), M),
                                        cfg_.ple_layer_multipliers, cfg_.ple_head_vocab_sizes,
                                        cfg_.ple_head_offsets, pp);
                if (use_pp) {
                    if (!(st = dev.copy_to_device_async(s, **pe_or, 0, pp, ple_bytes))) return st;
                } else {
                    if (!(st = dev.copy_to_device(**pe_or, 0, pp, ple_bytes))) return st;
                }
            }
            return Status::ok();
        };

        bool is_capturing_verify = false;
        auto run_verify_body = [&]() -> Status {
            if (!(st = mtp_snapshot_gdn())) return st;
            if (prof_mtp && !is_capturing_verify) { (void)dev.synchronize(); t_snap += tm.elapsed_ms(); tm.reset(); }
            mtp_saving_gdn_inputs_ = true;
            mtp_saved_gdn_seq_ = M;
            auto vtr_or = forward_trunk(std::span<const int32_t>(batch_toks.data(), M), pos);
            mtp_saving_gdn_inputs_ = false;
            if (!vtr_or) return vtr_or.status();
            if (!(st = dev.copy_buffer(s, *vtr_or->second, 0, *qwen4_mtp_.last_trunk_h, 0,
                                       static_cast<std::size_t>(M) * row_bytes))) return st;
            if (prof_mtp && !is_capturing_verify) { (void)dev.synchronize(); t_vtrunk += tm.elapsed_ms(); tm.reset(); }
            if (!(st = run_hc_read(dev, *vtr_or->second, output_hc_, *qwen4_mtp_.verify_norm, nullptr, M))) return st;
            if (!(st = dev.op_gemm(s, *qwen4_mtp_.verify_norm, *lm_head_.buf, *qwen4_mtp_.verify_logits,
                                   {.M = M, .N = cfg_.vocab_size, .K = H, .trans_b = true, .b_dtype = lm_head_.dtype}))) return st;
            if (dev.op_argmax_batch_launch(s, *qwen4_mtp_.verify_logits, M, cfg_.vocab_size).is_ok()) {
                qwen4_mtp_.verify_has_batched_argmax = true;
            } else {
                qwen4_mtp_.verify_has_batched_argmax = false;
            }
            return Status::ok();
        };

        bool ran_verify_graph = false;
        if (can_graph_verify && vg_state == 2 && vg_m == M) {
            qwen4_mtp_.ple_snap_state = ple_state_;
            if (!(st = kv_cache_.ensure_blocks_for(pos + M))) return st;
            if (!(st = pre_upload_verify_inputs())) return st;
            if (!(st = dev.launch_decode_graph(pos, v_slot))) return st;
            kv_cache_.advance(M);
            if (prof_mtp) { (void)dev.synchronize(); t_vtrunk += tm.elapsed_ms(); tm.reset(); }
            ran_verify_graph = true;
        } else if (can_graph_verify && vg_state == 1) {
            qwen4_mtp_.ple_snap_state = ple_state_;
            if (!(st = kv_cache_.ensure_blocks_for(pos + M))) return st;
            if (!(st = pre_upload_verify_inputs())) return st;
            if (dev.begin_decode_graph_capture(pos, v_slot).is_ok()) {
                pre_uploaded_decode_ = true;
                is_capturing_verify = true;
                Status cap_st = run_verify_body();
                is_capturing_verify = false;
                pre_uploaded_decode_ = false;
                Status end_st = dev.end_decode_graph_capture(v_slot);
                if (cap_st.is_ok() && end_st.is_ok()) {
                    vg_state = 2;
                    vg_m = M;
                    SI_LOG_INFO("MTP Verify CUDA graph captured (slot=%u, M=%u, pos=%u)", v_slot, M, pos);
                    if (!(st = dev.launch_decode_graph(pos, v_slot))) return st;
                    ran_verify_graph = true;
                } else {
                    vg_state = 3;
                    SI_LOG_WARN("MTP Verify CUDA graph capture failed (slot=%u, M=%u): %s",
                                v_slot, M, (!cap_st ? cap_st.message() : end_st.message()).c_str());
                }
            } else {
                vg_state = 3;
            }
        }
        if (!ran_verify_graph) {
            if (can_graph_verify && vg_state == 0) {
                qwen4_mtp_.ple_snap_state = ple_state_;
                if (!(st = pre_upload_verify_inputs())) return st;
                pre_uploaded_decode_ = true;
                st = run_verify_body();
                pre_uploaded_decode_ = false;
                if (!st) return st;
                vg_state = 1;
            } else {
                if (!(st = run_verify_body())) return st;
            }
        }

        if (qwen4_mtp_.verify_has_batched_argmax) {
            if (!(st = dev.read_argmax_results(s, target_toks.data(), M))) return st;
        } else {
            for (uint32_t m = 0u; m < M; ++m) {
                auto a_or = dev.op_argmax_offset(s, *qwen4_mtp_.verify_logits,
                                                 static_cast<std::size_t>(m) * cfg_.vocab_size, cfg_.vocab_size);
                if (!a_or) return a_or.status();
                target_toks[m] = *a_or;
            }
        }
        if (prof_mtp) { t_vlm += tm.elapsed_ms(); tm.reset(); }

        // 4. Exact greedy lossless acceptance check!
        uint32_t n_accept = 0u;
        while (n_accept < k_draft && target_toks[n_accept] == batch_toks[n_accept + 1u]) {
            ++n_accept;
        }
        stats_.mtp_accepted_tokens += n_accept;
        if (used_suffix) {
            suf_acc += n_accept;
            const float r = k_draft > 0u ? (static_cast<float>(n_accept) / static_cast<float>(k_draft)) : 0.0f;
            suf_acc_ema = 0.75f * suf_acc_ema + 0.25f * r;
        } else if (enable_adaptive_k) {
            ++mtp_non_suf_steps;
            p0_ema = 0.80f * p0_ema + 0.20f * ((n_accept >= 1u) ? 1.0f : 0.0f);
            if (k_draft >= 2u) {
                p01_ema = 0.80f * p01_ema + 0.20f * ((n_accept >= 2u) ? 1.0f : 0.0f);
            } else {
                ++mtp_k1_streak;
            }
            if (mtp_non_suf_steps >= 4u) {
                const float gain_ratio = p01_ema / (1.0f + p0_ema);
                if (mtp_k_cur == 2u && gain_ratio < 0.24f) {
                    mtp_k_cur = 1u;
                    mtp_k1_streak = 0u;
                } else if (mtp_k_cur == 1u && gain_ratio > 0.28f) {
                    mtp_k_cur = 2u;
                    mtp_k1_streak = 0u;
                }
            }
        }

        // 5. Emit all accepted tokens + 1 bonus/corrected token!
        bool hit_eos = false;
        const uint32_t emit_cnt = std::min<uint32_t>(n_accept + 1u, rem);
        for (uint32_t i = 0u; i < emit_cnt; ++i) {
            const int32_t tok = target_toks[i];
            generated.push_back(tok);
            hist.push_back(tok);
            ++stats_.generated_tokens;
            if (on_token) on_token(tok);
            if (tok == cfg_.eos_token_id) {
                hit_eos = true;
                break;
            }
        }
        if (hit_eos || generated.size() >= max_new_tokens) break;

        // 6. Exact KV + GDN + PLE rollback when n_accept < k_draft!
        kv_cache_.set_seq_len(pos + n_accept + 1u);
        if (n_accept < k_draft) {
            if (!(st = mtp_rollback_gdn(n_accept + 1u))) return st;
            // Also restore ple_state_.tok_hist accurately for accepted tokens!
            if (ple_layer_count_ > 0u && ple_table_.valid()) {
                for (uint32_t i = 0u; i <= n_accept; ++i) {
                    const int32_t t_acc = batch_toks[i];
                    if (ple_state_.tok_hist.size() >= 1u) {
                        for (std::size_t j = 0u; j + 1u < ple_state_.tok_hist.size(); ++j) {
                            ple_state_.tok_hist[j] = ple_state_.tok_hist[j + 1u];
                        }
                        ple_state_.tok_hist.back() = t_acc;
                    }
                }
            }
        }
        if (prof_mtp) { (void)dev.synchronize(); t_rb += tm.elapsed_ms(); tm.reset(); }

        // 7. Refresh MTP KV for accepted trunk positions (including pos-1 when suffix draft skipped blk.40!)
        if (used_suffix) {
            int32_t anc_arr[1] = {anchor};
            if (!(st = mtp_kv_prefill(*qwen4_mtp_.h_carry, std::span<const int32_t>(anc_arr, 1u), pos - 1u))) return st;
        }
        if (n_accept > 0u) {
            if (!(st = mtp_kv_prefill(*qwen4_mtp_.last_trunk_h,
                                      std::span<const int32_t>(target_toks.data(), n_accept), pos))) return st;
        }
        // Move h_trunk[pos + n_accept] (row n_accept) to row 0 of qwen4_mtp_.last_trunk_h for next step's draft round 0!
        if (n_accept > 0u) {
            if (!(st = dev.copy_buffer(s, *qwen4_mtp_.last_trunk_h, static_cast<std::size_t>(n_accept) * row_bytes,
                                       *qwen4_mtp_.last_trunk_h, 0, row_bytes))) return st;
        }
        if (prof_mtp) { (void)dev.synchronize(); t_kvref += tm.elapsed_ms(); }
        anchor = target_toks[n_accept];
        pos += n_accept + 1u;
    }

    if (prof_mtp && stats_.mtp_verify_steps > 0) {
        const double ns = static_cast<double>(stats_.mtp_verify_steps);
        SI_LOG_INFO("MTPProfile (%llu steps, suf=%llu acc=%llu/%llu): draft=%.2fms snap=%.2fms vtrunk=%.2fms vlm=%.2fms rb=%.2fms kvref=%.2fms | total=%.2fms/step",
                    static_cast<unsigned long long>(stats_.mtp_verify_steps),
                    static_cast<unsigned long long>(suf_steps),
                    static_cast<unsigned long long>(suf_acc),
                    static_cast<unsigned long long>(suf_drafted),
                    t_draft / ns, t_snap / ns, t_vtrunk / ns, t_vlm / ns, t_rb / ns, t_kvref / ns,
                    (t_draft + t_snap + t_vtrunk + t_vlm + t_rb + t_kvref) / ns);
    }

    stats_.decode_ms = t_decode.elapsed_ms();
    return generated;
}


StatusOr<std::vector<int32_t>> TransformerModel::generate_suffix_spec(
    std::span<const int32_t> prompt_tokens,
    uint32_t max_new_tokens,
    const SamplerConfig& sampler_cfg,
    const std::function<void(int32_t)>& on_token) {
    Device& dev = *plan_.embed_device;
    Stream& s = dev.default_stream();
    const uint32_t H = cfg_.hidden_size;
    uint32_t max_suf_k = 4u;
    if (const char* ev = std::getenv("SI_NEMO_SUFFIX_K")) {
        const int v = std::atoi(ev);
        if (v >= 2 && v <= 6) max_suf_k = static_cast<uint32_t>(v);
    }
    const uint32_t max_m = max_suf_k + 1u;

    reset_kv();
    Sampler sampler(sampler_cfg);
    stats_.prompt_tokens = static_cast<uint32_t>(prompt_tokens.size());

    Timer t_prefill;
    auto logits_or = forward(prompt_tokens, 0);
    if (!logits_or) return logits_or.status();
    stats_.prefill_ms = t_prefill.elapsed_ms();

    dev.trim_prefill_scratch();
    qwen4_mtp_.dev = &dev;
    Status st = Status::ok();
    bool snaps_inited = false;

    std::vector<int32_t> generated;
    generated.reserve(max_new_tokens);
    std::vector<int32_t> hist;
    hist.reserve(prompt_tokens.size() + max_new_tokens);
    hist.insert(hist.end(), prompt_tokens.begin(), prompt_tokens.end());

    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
    int32_t anchor = sampler.sample(*logits_or);

    Timer t_decode;
    generated.push_back(anchor);
    hist.push_back(anchor);
    ++stats_.generated_tokens;
    if (on_token) on_token(anchor);
    if (anchor == cfg_.eos_token_id || generated.size() >= max_new_tokens) {
        stats_.decode_ms = t_decode.elapsed_ms();
        return generated;
    }

    std::vector<int32_t> batch_toks;
    batch_toks.reserve(max_m);
    std::vector<int32_t> target_toks(max_m, 0);

    auto find_suffix = [&](uint32_t cap_k, std::vector<int32_t>& out) -> bool {
        if (cap_k < 2u || hist.size() < 6u) return false;
        const std::size_t n = hist.size();
        const int32_t last0 = hist[n - 1u];
        const int32_t last1 = hist[n - 2u];
        const std::size_t scan_beg = (n > 8192u) ? (n - 8192u) : 1u;
        uint32_t best_ml = 0u;
        std::size_t best_pos = 0u;
        for (std::size_t i = n - 2u; i > scan_beg; --i) {
            if (hist[i] == last0 && hist[i - 1u] == last1) {
                uint32_t ml = 2u;
                while (ml < 8u && i >= ml && hist[i - ml] == hist[n - 1u - ml]) ++ml;
                const std::size_t avail = (n - 1u) - i;
                if (avail >= 2u && ml > best_ml) {
                    best_ml = ml;
                    best_pos = i;
                    if (ml >= 5u && avail >= cap_k) break;
                }
            }
        }
        // On host-offloaded MoE (NemoChonk), rejected drafts cost extra DDR5 reads: require >=5-token match (~75-95% acc)!
        if (best_ml >= 5u) {
            const uint32_t take = static_cast<uint32_t>(std::min<std::size_t>(cap_k, (n - 1u) - best_pos));
            if (take >= 2u) {
                for (uint32_t j = 1u; j <= take; ++j) out.push_back(hist[best_pos + j]);
                return true;
            }
        }
        return false;
    };

    while (generated.size() < max_new_tokens) {
        const uint32_t rem = max_new_tokens - static_cast<uint32_t>(generated.size());
        const uint32_t cap_k = std::min<uint32_t>(max_suf_k, rem > 0u ? (rem - 1u) : 0u);
        batch_toks.clear();
        batch_toks.push_back(anchor);
        const bool do_spec = (cap_k >= 2u && pos + cap_k + 1u < kv_cache_.max_seq_len() &&
                              find_suffix(cap_k, batch_toks));
        if (!do_spec) {
            int32_t one[1] = {anchor};
            auto l_or = forward(one, pos);
            if (!l_or) return l_or.status();
            int32_t nxt = sampler.sample(*l_or);
            generated.push_back(nxt);
            hist.push_back(nxt);
            ++stats_.generated_tokens;
            if (on_token) on_token(nxt);
            if (nxt == cfg_.eos_token_id) break;
            anchor = nxt;
            ++pos;
            continue;
        }

        if (!snaps_inited) {
            if (!(st = mtp_ensure_gdn_snaps(max_m))) return st;
            auto vn_or = ensure_scratch(dev, qwen4_mtp_.verify_norm, static_cast<std::size_t>(max_m) * H * sizeof(float));
            auto vl_or = ensure_scratch(dev, qwen4_mtp_.verify_logits, static_cast<std::size_t>(max_m) * cfg_.vocab_size * sizeof(float));
            if (!vn_or || !vl_or) return Status::out_of_memory("Suffix spec verify scratch failed");
            snaps_inited = true;
        }
        const uint32_t k_draft = static_cast<uint32_t>(batch_toks.size()) - 1u;
        const uint32_t M = k_draft + 1u;
        stats_.mtp_drafted_tokens += k_draft;
        ++stats_.mtp_verify_steps;

        if (!(st = mtp_snapshot_gdn())) return st;
        mtp_saving_gdn_inputs_ = true;
        mtp_saved_gdn_seq_ = M;
        auto vtr_or = forward_trunk(std::span<const int32_t>(batch_toks.data(), M), pos);
        mtp_saving_gdn_inputs_ = false;
        if (!vtr_or) return vtr_or.status();

        if (cfg_.is_hc() && cfg_.hc_static) {
            if (!(st = run_static_hc_read(dev, *vtr_or->second, *hc_head_read_.buf, *output_norm_.buf, *qwen4_mtp_.verify_norm, M))) return st;
        } else if (cfg_.is_hc()) {
            if (!(st = run_hc_read(dev, *vtr_or->second, output_hc_, *qwen4_mtp_.verify_norm, nullptr, M))) return st;
        } else {
            if (!(st = dev.op_rmsnorm(s, *vtr_or->second, *output_norm_.buf, *qwen4_mtp_.verify_norm,
                                      {.rows = M, .cols = H, .eps = cfg_.rms_norm_eps,
                                       .add_one = cfg_.final_norm_add_one}))) return st;
        }
        if (!(st = dev.op_gemm(s, *qwen4_mtp_.verify_norm, *lm_head_.buf, *qwen4_mtp_.verify_logits,
                               {.M = M, .N = cfg_.vocab_size, .K = H, .trans_b = true,
                                .alpha = lm_head_.tensor_scale * cfg_.output_multiplier, .b_dtype = lm_head_.dtype}))) return st;
        if (dev.op_argmax_batch_launch(s, *qwen4_mtp_.verify_logits, M, cfg_.vocab_size).is_ok()) {
            if (!(st = dev.read_argmax_results(s, target_toks.data(), M))) return st;
        } else {
            for (uint32_t mi = 0u; mi < M; ++mi) {
                auto a_or = dev.op_argmax_offset(s, *qwen4_mtp_.verify_logits,
                                                 static_cast<std::size_t>(mi) * cfg_.vocab_size, cfg_.vocab_size);
                if (!a_or) return a_or.status();
                target_toks[mi] = *a_or;
            }
        }

        uint32_t n_accept = 0u;
        while (n_accept < k_draft && target_toks[n_accept] == batch_toks[n_accept + 1u]) {
            ++n_accept;
        }
        stats_.mtp_accepted_tokens += n_accept;

        bool hit_eos = false;
        const uint32_t emit_cnt = std::min<uint32_t>(n_accept + 1u, rem);
        for (uint32_t i = 0u; i < emit_cnt; ++i) {
            const int32_t tok = target_toks[i];
            generated.push_back(tok);
            hist.push_back(tok);
            ++stats_.generated_tokens;
            if (on_token) on_token(tok);
            if (tok == cfg_.eos_token_id) {
                hit_eos = true;
                break;
            }
        }
        if (hit_eos || generated.size() >= max_new_tokens) break;

        kv_cache_.set_seq_len(pos + n_accept + 1u);
        if (n_accept < k_draft) {
            if (!(st = mtp_rollback_gdn(n_accept + 1u))) return st;
        }
        anchor = target_toks[n_accept];
        pos += n_accept + 1u;
    }

    stats_.decode_ms = t_decode.elapsed_ms();
    return generated;
}

} // namespace si
