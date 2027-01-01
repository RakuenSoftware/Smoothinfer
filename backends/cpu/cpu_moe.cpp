#include "cpu/cpu_kernels.h"
#include "smoothinfer/quant.h"
#include "smoothinfer/simd_math.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace si::cpu {

namespace {

struct MoeTokW {
    uint32_t tok;
    float w;
};

struct MoeFusedCtx {
    const MoeFusedParams& p;
    uint32_t M = 0u;
    uint32_t H = 0u;
    uint32_t FF = 0u;
    uint32_t E = 0u;
    uint32_t K_top = 0u;
    std::size_t n_pairs = 0u;

    const float* x_f32 = nullptr;
    float* out_f32 = nullptr;
    const uint8_t* gt_raw = nullptr;
    const uint8_t* up_raw = nullptr;
    const uint8_t* dn_raw = nullptr;

    std::size_t gt_rb = 0u;
    std::size_t up_rb = 0u;
    std::size_t dn_rb = 0u;
    std::size_t gt_eb = 0u;
    std::size_t up_eb = 0u;
    std::size_t dn_eb = 0u;

    bool has_shexp = false;
    uint32_t SFF = 0u;
    DType sh_dt = DType::F32;
    const uint8_t* sh_gt_raw = nullptr;
    const uint8_t* sh_up_raw = nullptr;
    const uint8_t* sh_dn_raw = nullptr;
    std::size_t sh_rb_h = 0u;
    std::size_t sh_rb_ff = 0u;
    bool sh_s2_need_q8 = false;
    uint32_t nb_sff = 0u;
    float sh_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    bool s1_need_q8 = false;
    bool s2_need_q8 = false;
    uint32_t nb_h = 0u;
    uint32_t nb_ff = 0u;

    const int32_t* ids_ptr = nullptr;
    const float* w_ptr = nullptr;
    const BlockQ8_1* x_q8_all = nullptr;
    const BlockQ8_1* x_q8_lo_all = nullptr;
    bool s1_nvfp4_dual = false;
    bool s2_nvfp4_dual = false;
    bool sh_s2_nvfp4_dual = false;
};

struct MoeCsrView {
    const uint32_t* active_eids = nullptr;
    std::size_t n_active = 0u;
    const uint32_t* exp_off = nullptr;
    const uint32_t* exp_cnt = nullptr;
    const MoeTokW* exp_toks = nullptr;
};

inline bool moe_uses_q8_act(DType dt, uint32_t k) noexcept {
    if ((k & 31u) != 0u) return false;
    if (dt == DType::NVFP4) return (k & 63u) == 0u;
    if (dt == DType::MXFP4) return true;
    if (dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::Q4_K ||
        dt == DType::Q5_K || dt == DType::Q6_K ||
        dt == DType::IQ2_XXS || dt == DType::IQ2_XS || dt == DType::IQ2_S ||
        dt == DType::IQ3_XXS || dt == DType::IQ4_XS) {
        return (k % dtype_block_elements(dt)) == 0u;
    }
    return false;
}

inline void moe_dot_x4(DType dt, const float* af, const BlockQ8_1* aq,
                       const uint8_t* base, std::size_t rb, uint32_t r0, uint32_t k,
                       float o4[4], const BlockQ8_1* aq_lo = nullptr) noexcept {
    const uint8_t* p0 = base + static_cast<std::size_t>(r0) * rb;
    const uint8_t* p1 = p0 + rb;
    const uint8_t* p2 = p1 + rb;
    const uint8_t* p3 = p2 + rb;
    if (aq && dt == DType::NVFP4 && (k & 63u) == 0u) {
        if (aq_lo) {
            const BlockQ8_1* a2[4] = {aq, aq_lo, nullptr, nullptr};
            float o2[4][4];
            vec_dot_nvfp4_q8_1_4x4(a2, 2u, p0, p1, p2, p3, k, o2);
            for (int c = 0; c < 4; ++c) o4[c] = o2[0][c] + o2[1][c];
            return;
        }
        vec_dot_nvfp4_q8_1_x4(aq, p0, p1, p2, p3, k, o4);
        return;
    }
    if (aq && dt == DType::MXFP4 && (k & 31u) == 0u) {
        vec_dot_mxfp4_q8_1_x4(aq, p0, p1, p2, p3, k, o4);
        return;
    }
    if (aq && moe_uses_q8_act(dt, k) &&
        vec_dot_q8_1_quant_x4_simd(dt, aq, p0, p1, p2, p3, k, o4)) {
        return;
    }
    if (vec_dot_quant_f32_x4(dt, af, p0, p1, p2, p3, k, o4)) {
        return;
    }
    o4[0] = vec_dot_quant_f32(dt, af, p0, k);
    o4[1] = vec_dot_quant_f32(dt, af, p1, k);
    o4[2] = vec_dot_quant_f32(dt, af, p2, k);
    o4[3] = vec_dot_quant_f32(dt, af, p3, k);
}

inline float moe_apply_nongated(float v, float cap) noexcept {
    return si::simd::relu_clamp_sqr_f32(v, cap);
}

Status moe_route_topk(const MoeFusedParams& p, uint32_t M, uint32_t E, uint32_t K_top,
                      const Buffer& router_logits, const Buffer* router_bias,
                      std::vector<int32_t>& out_ids, std::vector<float>& out_w) {
    const std::size_t n_pairs = static_cast<std::size_t>(M) * K_top;
    out_ids.resize(n_pairs);
    out_w.resize(n_pairs);
    if (p.preselected_topk) {
        std::memcpy(out_ids.data(), router_logits.host_ptr(), n_pairs * sizeof(int32_t));
        std::memcpy(out_w.data(), router_bias->host_ptr(), n_pairs * sizeof(float));
        return Status::ok();
    }

    const auto* rl_all = static_cast<const float*>(router_logits.host_ptr());
    const auto* bias_p = router_bias ? static_cast<const float*>(router_bias->host_ptr()) : nullptr;
    if (!rl_all) return Status::invalid_argument("cpu:0 op_moe_fused_ffn null router_logits");

    static thread_local std::vector<std::pair<float, uint32_t>> scored;
    static thread_local std::vector<float> probs;
    if (scored.capacity() < E) scored.reserve(E);
    if (probs.size() < E) probs.resize(E);

    for (uint32_t m = 0u; m < M; ++m) {
        const float* rl = rl_all + static_cast<std::size_t>(m) * E;
        scored.clear();
        if (p.sigmoid_gating) {
            for (uint32_t e = 0u; e < E; ++e) {
                const float pr = 1.0f / (1.0f + std::exp(-rl[e]));
                probs[e] = pr;
                const float sel = (p.router_bias_on_logits ? rl[e] : pr) + (bias_p ? bias_p[e] : 0.0f);
                scored.emplace_back(sel, e);
            }
        } else {
            float mx = rl[0];
            for (uint32_t e = 1u; e < E; ++e) mx = std::max(mx, rl[e]);
            float psum = 0.0f;
            for (uint32_t e = 0u; e < E; ++e) {
                probs[e] = std::exp(rl[e] - mx);
                psum += probs[e];
            }
            const float inv_p = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
            for (uint32_t e = 0u; e < E; ++e) {
                probs[e] *= inv_p;
                scored.emplace_back(probs[e], e);
            }
        }
        std::partial_sort(scored.begin(), scored.begin() + K_top, scored.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < K_top; ++k) wsum += probs[scored[k].second];
        const float denom = p.norm_topk_prob
            ? (p.sigmoid_gating ? std::max(wsum, 6.103515625e-5f) : (wsum > 0.0f ? wsum : 1.0f))
            : 1.0f;
        const float w_mult = p.weights_scale / denom;
        for (uint32_t k = 0u; k < K_top; ++k) {
            const uint32_t eid = scored[k].second;
            float w = probs[eid] * w_mult;
            if (p.post_topk_expert_scale && bias_p) w *= bias_p[eid];
            int32_t out_id = static_cast<int32_t>(eid);
            if (p.ep_count > 0u) {
                const uint32_t rel = eid - p.ep_start;
                out_id = (rel < p.ep_count) ? static_cast<int32_t>(rel) : -1;
            }
            out_ids[static_cast<std::size_t>(m) * K_top + k] = out_id;
            out_w[static_cast<std::size_t>(m) * K_top + k] = w;
        }
    }
    return Status::ok();
}

void moe_quantize_input_q8_1(ThreadPool& pool, const float* x_f32,
                             uint32_t M, uint32_t H, uint32_t nb_h,
                             bool dual_15b,
                             std::vector<BlockQ8_1>& tl_xq8,
                             std::vector<BlockQ8_1>& tl_xq8_lo,
                             const BlockQ8_1*& out_hi,
                             const BlockQ8_1*& out_lo) {
    tl_xq8.resize(static_cast<std::size_t>(M) * nb_h);
    BlockQ8_1* hi_mut = tl_xq8.data();
    BlockQ8_1* lo_mut = nullptr;
    if (dual_15b) {
        tl_xq8_lo.resize(static_cast<std::size_t>(M) * nb_h);
        lo_mut = tl_xq8_lo.data();
    }
    auto q_row = [&](std::size_t m) {
        if (dual_15b) {
            quantize_row_q8_1_dual_15bit(x_f32 + m * H, hi_mut + m * nb_h, lo_mut + m * nb_h, H);
        } else {
            quantize_row_q8_1(x_f32 + m * H, hi_mut + m * nb_h, H);
        }
    };
    if (M >= 4u) {
        pool.parallel_for(M, [&](std::size_t b, std::size_t e) {
            for (std::size_t m = b; m < e; ++m) q_row(m);
        });
    } else {
        for (uint32_t m = 0u; m < M; ++m) q_row(m);
    }
    out_hi = hi_mut;
    out_lo = lo_mut;
}

// Decode / tiny-batch path (M <= 4): parallelize routed + shared expert 4-row tiles in 2 barriers with zero locks.
void run_moe_decode_m4(ThreadPool& pool, const MoeFusedCtx& ctx) {
    static thread_local std::vector<float> tl_act;
    static thread_local std::vector<BlockQ8_1> tl_act_q8;
    static thread_local std::vector<BlockQ8_1> tl_act_q8_lo;
    static thread_local std::vector<float> tl_sh_act;
    static thread_local std::vector<BlockQ8_1> tl_sh_act_q8;
    static thread_local std::vector<BlockQ8_1> tl_sh_act_q8_lo;

    const auto& p = ctx.p;
    tl_act.resize(ctx.n_pairs * ctx.FF);
    if (ctx.s2_need_q8) tl_act_q8.resize(ctx.n_pairs * ctx.nb_ff);
    if (ctx.s2_nvfp4_dual) tl_act_q8_lo.resize(ctx.n_pairs * ctx.nb_ff);
    if (ctx.has_shexp) {
        tl_sh_act.resize(static_cast<std::size_t>(ctx.M) * ctx.SFF);
        if (ctx.sh_s2_need_q8) tl_sh_act_q8.resize(static_cast<std::size_t>(ctx.M) * ctx.nb_sff);
        if (ctx.sh_s2_nvfp4_dual) tl_sh_act_q8_lo.resize(static_cast<std::size_t>(ctx.M) * ctx.nb_sff);
    }
    float*     act_ptr          = tl_act.data();
    BlockQ8_1* act_q8_ptr       = ctx.s2_need_q8 ? tl_act_q8.data() : nullptr;
    BlockQ8_1* act_q8_lo_ptr    = ctx.s2_nvfp4_dual ? tl_act_q8_lo.data() : nullptr;
    float*     sh_act_ptr       = ctx.has_shexp ? tl_sh_act.data() : nullptr;
    BlockQ8_1* sh_act_q8_ptr    = ctx.sh_s2_need_q8 ? tl_sh_act_q8.data() : nullptr;
    BlockQ8_1* sh_act_q8_lo_ptr = ctx.sh_s2_nvfp4_dual ? tl_sh_act_q8_lo.data() : nullptr;

    const std::size_t ff4 = (ctx.FF + 3u) >> 2u;
    const std::size_t sff4 = ctx.has_shexp ? ((ctx.SFF + 3u) >> 2u) : 0u;
    const std::size_t routed_tasks = ctx.n_pairs * ff4;
    const std::size_t total_s1_tasks = routed_tasks + static_cast<std::size_t>(ctx.M) * sff4;

    pool.parallel_for(total_s1_tasks, [&](std::size_t b, std::size_t e) {
        for (std::size_t task = b; task < e; ++task) {
            if (task < routed_tasks) {
                const std::size_t pi = task / ff4;
                const uint32_t r0 = static_cast<uint32_t>((task % ff4) << 2u);
                const int32_t eid = ctx.ids_ptr[pi];
                if (eid < 0) continue;
                const uint32_t m = static_cast<uint32_t>(pi / ctx.K_top);
                const float* af = ctx.x_f32 + static_cast<std::size_t>(m) * ctx.H;
                const BlockQ8_1* aq = ctx.x_q8_all ? (ctx.x_q8_all + static_cast<std::size_t>(m) * ctx.nb_h) : nullptr;
                const BlockQ8_1* aq_lo = ctx.x_q8_lo_all ? (ctx.x_q8_lo_all + static_cast<std::size_t>(m) * ctx.nb_h) : nullptr;
                const uint8_t* u_e = ctx.up_raw + static_cast<std::size_t>(eid) * ctx.up_eb;
                const uint8_t* g_e = p.non_gated ? nullptr : (ctx.gt_raw + static_cast<std::size_t>(eid) * ctx.gt_eb);
                float* dst = act_ptr + pi * ctx.FF + r0;
                if (r0 + 4u <= ctx.FF) {
                    float u4[4];
                    moe_dot_x4(p.up_dtype, af, aq, u_e, ctx.up_rb, r0, ctx.H, u4, aq_lo);
                    if (p.non_gated) {
                        for (int j = 0; j < 4; ++j) dst[j] = moe_apply_nongated(u4[j], p.relu_clamp);
                    } else {
                        float g4[4];
                        moe_dot_x4(p.gate_dtype, af, aq, g_e, ctx.gt_rb, r0, ctx.H, g4, aq_lo);
                        fast_silu_mul_x4(g4, u4, dst, p.gelu);
                    }
                } else {
                    for (uint32_t r = r0; r < ctx.FF; ++r) {
                        const float uv = vec_dot_quant_f32(p.up_dtype, af, u_e + static_cast<std::size_t>(r) * ctx.up_rb, ctx.H);
                        if (p.non_gated) {
                            dst[r - r0] = moe_apply_nongated(uv, p.relu_clamp);
                        } else {
                            const float gv = vec_dot_quant_f32(p.gate_dtype, af, g_e + static_cast<std::size_t>(r) * ctx.gt_rb, ctx.H);
                            dst[r - r0] = activate_gate_mul(gv, uv, p.gelu);
                        }
                    }
                }
            } else {
                const std::size_t stask = task - routed_tasks;
                const uint32_t m = static_cast<uint32_t>(stask / sff4);
                const uint32_t r0 = static_cast<uint32_t>((stask % sff4) << 2u);
                const float* af = ctx.x_f32 + static_cast<std::size_t>(m) * ctx.H;
                const BlockQ8_1* aq = ctx.x_q8_all ? (ctx.x_q8_all + static_cast<std::size_t>(m) * ctx.nb_h) : nullptr;
                const BlockQ8_1* aq_lo = ctx.x_q8_lo_all ? (ctx.x_q8_lo_all + static_cast<std::size_t>(m) * ctx.nb_h) : nullptr;
                float* dst = sh_act_ptr + static_cast<std::size_t>(m) * ctx.SFF + r0;
                if (r0 + 4u <= ctx.SFF) {
                    float u4[4], g4[4];
                    moe_dot_x4(ctx.sh_dt, af, aq, ctx.sh_up_raw, ctx.sh_rb_h, r0, ctx.H, u4, aq_lo);
                    moe_dot_x4(ctx.sh_dt, af, aq, ctx.sh_gt_raw, ctx.sh_rb_h, r0, ctx.H, g4, aq_lo);
                    fast_silu_mul_x4(g4, u4, dst, p.gelu);
                } else {
                    for (uint32_t r = r0; r < ctx.SFF; ++r) {
                        const float uv = vec_dot_quant_f32(ctx.sh_dt, af, ctx.sh_up_raw + static_cast<std::size_t>(r) * ctx.sh_rb_h, ctx.H);
                        const float gv = vec_dot_quant_f32(ctx.sh_dt, af, ctx.sh_gt_raw + static_cast<std::size_t>(r) * ctx.sh_rb_h, ctx.H);
                        dst[r - r0] = activate_gate_mul(gv, uv, p.gelu);
                    }
                }
            }
        }
    });

    if (ctx.s2_need_q8 || ctx.sh_s2_need_q8) {
        const std::size_t q_routed = ctx.s2_need_q8 ? ctx.n_pairs : 0u;
        const std::size_t q_total = q_routed + (ctx.sh_s2_need_q8 ? ctx.M : 0u);
        const std::size_t q_elems = (ctx.s2_need_q8 ? ctx.n_pairs * ctx.FF : 0u) +
                                    (ctx.sh_s2_need_q8 ? static_cast<std::size_t>(ctx.M) * ctx.SFF : 0u);
        auto quant_one = [&](std::size_t qi) {
            if (qi < q_routed) {
                if (ctx.ids_ptr[qi] < 0) return;
                if (act_q8_lo_ptr) {
                    quantize_row_q8_1_dual_15bit(act_ptr + qi * ctx.FF,
                                                 act_q8_ptr + qi * ctx.nb_ff,
                                                 act_q8_lo_ptr + qi * ctx.nb_ff, ctx.FF);
                } else {
                    quantize_row_q8_1(act_ptr + qi * ctx.FF, act_q8_ptr + qi * ctx.nb_ff, ctx.FF);
                }
            } else {
                const std::size_t m = qi - q_routed;
                if (sh_act_q8_lo_ptr) {
                    quantize_row_q8_1_dual_15bit(sh_act_ptr + m * ctx.SFF,
                                                 sh_act_q8_ptr + m * ctx.nb_sff,
                                                 sh_act_q8_lo_ptr + m * ctx.nb_sff, ctx.SFF);
                } else {
                    quantize_row_q8_1(sh_act_ptr + m * ctx.SFF, sh_act_q8_ptr + m * ctx.nb_sff, ctx.SFF);
                }
            }
        };
        if (q_elems >= 16384u) {
            pool.parallel_for(q_total, [&](std::size_t b, std::size_t e) {
                for (std::size_t qi = b; qi < e; ++qi) quant_one(qi);
            });
        } else {
            for (std::size_t qi = 0u; qi < q_total; ++qi) quant_one(qi);
        }
    }

    const std::size_t h4 = (ctx.H + 3u) >> 2u;
    pool.parallel_for(static_cast<std::size_t>(ctx.M) * h4, [&](std::size_t b, std::size_t e) {
        for (std::size_t task = b; task < e; ++task) {
            const uint32_t m = static_cast<uint32_t>(task / h4);
            const uint32_t d0 = static_cast<uint32_t>((task % h4) << 2u);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const bool full4 = (d0 + 4u <= ctx.H);
            for (uint32_t k = 0u; k < ctx.K_top; ++k) {
                const std::size_t pi = static_cast<std::size_t>(m) * ctx.K_top + k;
                const int32_t eid = ctx.ids_ptr[pi];
                if (eid < 0) continue;
                const float w = ctx.w_ptr[pi];
                const uint8_t* d_e = ctx.dn_raw + static_cast<std::size_t>(eid) * ctx.dn_eb;
                const float* af = act_ptr + pi * ctx.FF;
                const BlockQ8_1* aq = act_q8_ptr ? (act_q8_ptr + pi * ctx.nb_ff) : nullptr;
                const BlockQ8_1* aq_lo = act_q8_lo_ptr ? (act_q8_lo_ptr + pi * ctx.nb_ff) : nullptr;
                if (full4) {
                    float o4[4];
                    moe_dot_x4(p.down_dtype, af, aq, d_e, ctx.dn_rb, d0, ctx.FF, o4, aq_lo);
                    acc[0] += w * o4[0]; acc[1] += w * o4[1];
                    acc[2] += w * o4[2]; acc[3] += w * o4[3];
                } else {
                    for (uint32_t d = d0; d < ctx.H; ++d) {
                        acc[d - d0] += w * vec_dot_quant_f32(p.down_dtype, af, d_e + static_cast<std::size_t>(d) * ctx.dn_rb, ctx.FF);
                    }
                }
            }
            if (ctx.has_shexp) {
                const float sw = ctx.sh_scale[m];
                const float* sh_af = sh_act_ptr + static_cast<std::size_t>(m) * ctx.SFF;
                const BlockQ8_1* sh_aq = sh_act_q8_ptr ? (sh_act_q8_ptr + static_cast<std::size_t>(m) * ctx.nb_sff) : nullptr;
                const BlockQ8_1* sh_aq_lo = sh_act_q8_lo_ptr ? (sh_act_q8_lo_ptr + static_cast<std::size_t>(m) * ctx.nb_sff) : nullptr;
                if (full4) {
                    float o4[4];
                    moe_dot_x4(ctx.sh_dt, sh_af, sh_aq, ctx.sh_dn_raw, ctx.sh_rb_ff, d0, ctx.SFF, o4, sh_aq_lo);
                    acc[0] += sw * o4[0]; acc[1] += sw * o4[1];
                    acc[2] += sw * o4[2]; acc[3] += sw * o4[3];
                } else {
                    for (uint32_t d = d0; d < ctx.H; ++d) {
                        acc[d - d0] += sw * vec_dot_quant_f32(ctx.sh_dt, sh_af, ctx.sh_dn_raw + static_cast<std::size_t>(d) * ctx.sh_rb_ff, ctx.SFF);
                    }
                }
            }
            float* od = ctx.out_f32 + static_cast<std::size_t>(m) * ctx.H + d0;
            const uint32_t rem = std::min<uint32_t>(4u, ctx.H - d0);
            for (uint32_t j = 0u; j < rem; ++j) od[j] += acc[j];
        }
    });
}

// Group tokens by expert in a zero-alloc thread_local CSR and sort active experts in LPT order.
MoeCsrView moe_build_csr_lpt(const MoeFusedCtx& ctx) {
    static thread_local std::vector<uint32_t> tl_exp_cnt;
    static thread_local std::vector<uint32_t> tl_exp_off;
    static thread_local std::vector<uint32_t> tl_exp_cur;
    static thread_local std::vector<MoeTokW>  tl_exp_toks;
    static thread_local std::vector<uint32_t> tl_active_eids;

    tl_exp_cnt.assign(ctx.E, 0u);
    for (std::size_t pi = 0u; pi < ctx.n_pairs; ++pi) {
        const int32_t eid = ctx.ids_ptr[pi];
        if (eid >= 0 && static_cast<uint32_t>(eid) < ctx.E) {
            ++tl_exp_cnt[static_cast<uint32_t>(eid)];
        }
    }
    tl_exp_off.resize(static_cast<std::size_t>(ctx.E) + 1u);
    tl_active_eids.clear();
    uint32_t csr_tot = 0u;
    for (uint32_t e = 0u; e < ctx.E; ++e) {
        tl_exp_off[e] = csr_tot;
        const uint32_t c = tl_exp_cnt[e];
        if (c > 0u) tl_active_eids.push_back(e);
        csr_tot += c;
    }
    tl_exp_off[ctx.E] = csr_tot;
    tl_exp_cur.assign(tl_exp_off.begin(), tl_exp_off.begin() + ctx.E);
    tl_exp_toks.resize(csr_tot);
    for (uint32_t m = 0u; m < ctx.M; ++m) {
        for (uint32_t k = 0u; k < ctx.K_top; ++k) {
            const std::size_t pi = static_cast<std::size_t>(m) * ctx.K_top + k;
            const int32_t eid = ctx.ids_ptr[pi];
            if (eid < 0 || static_cast<uint32_t>(eid) >= ctx.E) continue;
            const uint32_t ue = static_cast<uint32_t>(eid);
            tl_exp_toks[tl_exp_cur[ue]++] = {m, ctx.w_ptr[pi]};
        }
    }

    // LPT ordering (heaviest experts first) paired with strict 1-expert atomic work stealing
    // prevents multi-heavy-expert static chunk clumping on Thread 0.
    std::sort(tl_active_eids.begin(), tl_active_eids.end(), [&](uint32_t a, uint32_t b) {
        return tl_exp_cnt[a] > tl_exp_cnt[b];
    });

    return MoeCsrView{
        tl_active_eids.data(),
        tl_active_eids.size(),
        tl_exp_off.data(),
        tl_exp_cnt.data(),
        tl_exp_toks.data(),
    };
}

// Compute Stage 1 (Gate+Up+Act) and Stage 2 (Down) for one active expert over all its routed tokens.
void run_moe_expert_prefill(const MoeFusedCtx& ctx, uint32_t eid,
                            const MoeTokW* toks, std::size_t nt,
                            uint32_t mb_s1, uint32_t mb_s2,
                            std::vector<float>& act_buf,
                            std::vector<BlockQ8_1>& act_q8_buf,
                            std::vector<float>& local_o,
                            float* my_accum,
                            std::mutex& merge_mu) {
    const auto& p = ctx.p;
    if (act_buf.size() < nt * ctx.FF) act_buf.resize(nt * ctx.FF);
    const std::size_t s2_stride = ctx.s2_nvfp4_dual ? (2u * ctx.nb_ff) : ctx.nb_ff;
    if (ctx.s2_need_q8 && act_q8_buf.size() < nt * s2_stride) act_q8_buf.resize(nt * s2_stride);
    if (!my_accum && local_o.size() < nt * ctx.H) local_o.resize(nt * ctx.H);

    const uint8_t* u_e = ctx.up_raw + static_cast<std::size_t>(eid) * ctx.up_eb;
    const uint8_t* g_e = p.non_gated ? nullptr : (ctx.gt_raw + static_cast<std::size_t>(eid) * ctx.gt_eb);
    const uint8_t* d_e = ctx.dn_raw + static_cast<std::size_t>(eid) * ctx.dn_eb;

    // Stage 1: Gate + Up + Act (unified mx4 weight reuse up to 16 tokens across quant dtypes when nt >= 2)
    uint32_t r0 = 0u;
    if (mb_s1 > 0u && nt >= 2u) {
        const bool dual_s1 = ctx.s1_nvfp4_dual && (p.up_dtype == DType::NVFP4) && (p.non_gated || p.gate_dtype == DType::NVFP4);
        const uint32_t step_s1 = dual_s1 ? std::max<uint32_t>(1u, mb_s1 >> 1u) : mb_s1;
        for (; r0 + 4u <= ctx.FF; r0 += 4u) {
            const uint8_t* u0 = u_e + static_cast<std::size_t>(r0) * ctx.up_rb;
            const uint8_t* g0 = p.non_gated ? nullptr : (g_e + static_cast<std::size_t>(r0) * ctx.gt_rb);
            for (std::size_t tb = 0u; tb < nt; tb += step_s1) {
                const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(step_s1, nt - tb));
                const BlockQ8_1* arows[16];
                uint32_t eff_mc = mc;
                if (dual_s1) {
                    eff_mc = mc * 2u;
                    for (uint32_t j = 0u; j < mc; ++j) {
                        const std::size_t off = static_cast<std::size_t>(toks[tb + j].tok) * ctx.nb_h;
                        arows[2u * j + 0u] = ctx.x_q8_all + off;
                        arows[2u * j + 1u] = ctx.x_q8_lo_all + off;
                    }
                } else {
                    for (uint32_t j = 0u; j < mc; ++j) {
                        arows[j] = ctx.x_q8_all + static_cast<std::size_t>(toks[tb + j].tok) * ctx.nb_h;
                    }
                }
                float umx[16][4];
                vec_dot_q8_1_quant_mx4_simd(p.up_dtype, arows, eff_mc, u0, u0 + ctx.up_rb, u0 + 2u * ctx.up_rb, u0 + 3u * ctx.up_rb, ctx.H, umx);
                if (p.non_gated) {
                    for (uint32_t j = 0u; j < mc; ++j) {
                        float* dst = act_buf.data() + (tb + j) * ctx.FF + r0;
                        if (dual_s1) {
                            for (int c = 0; c < 4; ++c) dst[c] = moe_apply_nongated(umx[2u * j][c] + umx[2u * j + 1u][c], p.relu_clamp);
                        } else {
                            for (int c = 0; c < 4; ++c) dst[c] = moe_apply_nongated(umx[j][c], p.relu_clamp);
                        }
                    }
                } else {
                    float gmx[16][4];
                    vec_dot_q8_1_quant_mx4_simd(p.gate_dtype, arows, eff_mc, g0, g0 + ctx.gt_rb, g0 + 2u * ctx.gt_rb, g0 + 3u * ctx.gt_rb, ctx.H, gmx);
                    for (uint32_t j = 0u; j < mc; ++j) {
                        if (dual_s1) {
                            float g4[4], u4[4];
                            for (int c = 0; c < 4; ++c) {
                                g4[c] = gmx[2u * j][c] + gmx[2u * j + 1u][c];
                                u4[c] = umx[2u * j][c] + umx[2u * j + 1u][c];
                            }
                            fast_silu_mul_x4(g4, u4, act_buf.data() + (tb + j) * ctx.FF + r0, p.gelu);
                        } else {
                            fast_silu_mul_x4(gmx[j], umx[j], act_buf.data() + (tb + j) * ctx.FF + r0, p.gelu);
                        }
                    }
                }
            }
        }
    } else {
        for (; r0 + 4u <= ctx.FF; r0 += 4u) {
            for (std::size_t ti = 0u; ti < nt; ++ti) {
                const uint32_t m = toks[ti].tok;
                const float* af = ctx.x_f32 + static_cast<std::size_t>(m) * ctx.H;
                const BlockQ8_1* aq = ctx.x_q8_all ? (ctx.x_q8_all + static_cast<std::size_t>(m) * ctx.nb_h) : nullptr;
                const BlockQ8_1* aq_lo = ctx.x_q8_lo_all ? (ctx.x_q8_lo_all + static_cast<std::size_t>(m) * ctx.nb_h) : nullptr;
                float u4[4];
                moe_dot_x4(p.up_dtype, af, aq, u_e, ctx.up_rb, r0, ctx.H, u4, aq_lo);
                float* dst = act_buf.data() + ti * ctx.FF + r0;
                if (p.non_gated) {
                    for (int c = 0; c < 4; ++c) dst[c] = moe_apply_nongated(u4[c], p.relu_clamp);
                } else {
                    float g4[4];
                    moe_dot_x4(p.gate_dtype, af, aq, g_e, ctx.gt_rb, r0, ctx.H, g4, aq_lo);
                    fast_silu_mul_x4(g4, u4, dst, p.gelu);
                }
            }
        }
    }
    for (; r0 < ctx.FF; ++r0) {
        for (std::size_t ti = 0u; ti < nt; ++ti) {
            const float* af = ctx.x_f32 + static_cast<std::size_t>(toks[ti].tok) * ctx.H;
            const float uv = vec_dot_quant_f32(p.up_dtype, af, u_e + static_cast<std::size_t>(r0) * ctx.up_rb, ctx.H);
            act_buf[ti * ctx.FF + r0] = p.non_gated
                ? moe_apply_nongated(uv, p.relu_clamp)
                : activate_gate_mul(vec_dot_quant_f32(p.gate_dtype, af, g_e + static_cast<std::size_t>(r0) * ctx.gt_rb, ctx.H), uv, p.gelu);
        }
    }

    if (ctx.s2_need_q8) {
        for (std::size_t ti = 0u; ti < nt; ++ti) {
            if (ctx.s2_nvfp4_dual) {
                quantize_row_q8_1_dual_15bit(act_buf.data() + ti * ctx.FF,
                                             act_q8_buf.data() + ti * s2_stride,
                                             act_q8_buf.data() + ti * s2_stride + ctx.nb_ff, ctx.FF);
            } else {
                quantize_row_q8_1(act_buf.data() + ti * ctx.FF, act_q8_buf.data() + ti * s2_stride, ctx.FF);
            }
        }
    }

    // Stage 2: Down projection with unified mx4 weight reuse up to 16 tokens across all nt tokens
    uint32_t d0 = 0u;
    if (mb_s2 > 0u && nt >= 2u) {
        const uint32_t step_s2 = ctx.s2_nvfp4_dual ? std::max<uint32_t>(1u, mb_s2 >> 1u) : mb_s2;
        for (; d0 + 4u <= ctx.H; d0 += 4u) {
            const uint8_t* p0 = d_e + static_cast<std::size_t>(d0) * ctx.dn_rb;
            for (std::size_t tb = 0u; tb < nt; tb += step_s2) {
                const uint32_t mc = static_cast<uint32_t>(std::min<std::size_t>(step_s2, nt - tb));
                const BlockQ8_1* arows[16];
                uint32_t eff_mc = mc;
                if (ctx.s2_nvfp4_dual) {
                    eff_mc = mc * 2u;
                    for (uint32_t j = 0u; j < mc; ++j) {
                        arows[2u * j + 0u] = act_q8_buf.data() + (tb + j) * s2_stride;
                        arows[2u * j + 1u] = act_q8_buf.data() + (tb + j) * s2_stride + ctx.nb_ff;
                    }
                } else {
                    for (uint32_t j = 0u; j < mc; ++j) arows[j] = act_q8_buf.data() + (tb + j) * s2_stride;
                }
                float omx[16][4];
                vec_dot_q8_1_quant_mx4_simd(p.down_dtype, arows, eff_mc, p0, p0 + ctx.dn_rb, p0 + 2u * ctx.dn_rb, p0 + 3u * ctx.dn_rb, ctx.FF, omx);
                if (my_accum) {
                    for (uint32_t j = 0u; j < mc; ++j) {
                        const float w = toks[tb + j].w;
                        float* dst = my_accum + static_cast<std::size_t>(toks[tb + j].tok) * ctx.H + d0;
                        if (ctx.s2_nvfp4_dual) {
                            for (int c = 0; c < 4; ++c) dst[c] += (omx[2u * j][c] + omx[2u * j + 1u][c]) * w;
                        } else {
                            for (int c = 0; c < 4; ++c) dst[c] += omx[j][c] * w;
                        }
                    }
                } else {
                    for (uint32_t j = 0u; j < mc; ++j) {
                        const float w = toks[tb + j].w;
                        float* dst = local_o.data() + (tb + j) * ctx.H + d0;
                        if (ctx.s2_nvfp4_dual) {
                            for (int c = 0; c < 4; ++c) dst[c] = (omx[2u * j][c] + omx[2u * j + 1u][c]) * w;
                        } else {
                            for (int c = 0; c < 4; ++c) dst[c] = omx[j][c] * w;
                        }
                    }
                }
            }
        }
    } else {
        for (; d0 + 4u <= ctx.H; d0 += 4u) {
            for (std::size_t ti = 0u; ti < nt; ++ti) {
                const float* af = act_buf.data() + ti * ctx.FF;
                const BlockQ8_1* aq = ctx.s2_need_q8 ? (act_q8_buf.data() + ti * s2_stride) : nullptr;
                const BlockQ8_1* aq_lo = ctx.s2_nvfp4_dual ? (act_q8_buf.data() + ti * s2_stride + ctx.nb_ff) : nullptr;
                float o4[4];
                moe_dot_x4(p.down_dtype, af, aq, d_e, ctx.dn_rb, d0, ctx.FF, o4, aq_lo);
                const float w = toks[ti].w;
                if (my_accum) {
                    float* dst = my_accum + static_cast<std::size_t>(toks[ti].tok) * ctx.H + d0;
                    for (int c = 0; c < 4; ++c) dst[c] += o4[c] * w;
                } else {
                    float* dst = local_o.data() + ti * ctx.H + d0;
                    for (int c = 0; c < 4; ++c) dst[c] = o4[c] * w;
                }
            }
        }
    }
    for (; d0 < ctx.H; ++d0) {
        for (std::size_t ti = 0u; ti < nt; ++ti) {
            const float v = vec_dot_quant_f32(p.down_dtype, act_buf.data() + ti * ctx.FF, d_e + static_cast<std::size_t>(d0) * ctx.dn_rb, ctx.FF);
            if (my_accum) my_accum[static_cast<std::size_t>(toks[ti].tok) * ctx.H + d0] += v * toks[ti].w;
            else          local_o[ti * ctx.H + d0] = v * toks[ti].w;
        }
    }

    if (!my_accum) {
        std::lock_guard<std::mutex> lk(merge_mu);
        for (std::size_t ti = 0u; ti < nt; ++ti) {
            float* gdst = ctx.out_f32 + static_cast<std::size_t>(toks[ti].tok) * ctx.H;
            const float* lsrc = local_o.data() + ti * ctx.H;
            for (uint32_t d = 0u; d < ctx.H; ++d) gdst[d] += lsrc[d];
        }
    }
}

// Prefill path (M > 4): group tokens by expert via CSR + LPT 1-expert atomic work stealing
// and lock-free per-worker accumulators when total footprint fits in L3 (<= 16 MiB).
void run_moe_prefill_csr(ThreadPool& pool, const MoeFusedCtx& ctx) {
    const auto& p = ctx.p;
    const MoeCsrView csr = moe_build_csr_lpt(ctx);

    const uint32_t mb_s1 = (ctx.x_q8_all != nullptr)
        ? std::min(q8_1_mx4_max_m(p.up_dtype, ctx.H),
                   p.non_gated ? 16u : q8_1_mx4_max_m(p.gate_dtype, ctx.H))
        : 0u;
    const uint32_t mb_s2 = ctx.s2_need_q8 ? q8_1_mx4_max_m(p.down_dtype, ctx.FF) : 0u;

    const std::size_t n_workers = std::min(csr.n_active, pool.num_threads());
    const std::size_t mh_elems = static_cast<std::size_t>(ctx.M) * ctx.H;
    const bool use_lockfree_accum = (n_workers > 1u) && (n_workers * mh_elems * sizeof(float) <= (16u << 20u));
    static thread_local std::vector<float> tl_worker_accum;
    if (use_lockfree_accum && tl_worker_accum.size() < n_workers * mh_elems) {
        tl_worker_accum.resize(n_workers * mh_elems);
    }
    float* worker_accum_all = use_lockfree_accum ? tl_worker_accum.data() : nullptr;

    std::atomic<std::size_t> next_exp{0u};
    std::mutex merge_mu;
    pool.parallel_for_static(n_workers, [&](std::size_t wid, std::size_t) {
        static thread_local std::vector<float> act_buf;
        static thread_local std::vector<BlockQ8_1> act_q8_buf;
        static thread_local std::vector<float> local_o;
        float* my_accum = use_lockfree_accum ? (worker_accum_all + wid * mh_elems) : nullptr;
        if (my_accum) std::memset(my_accum, 0, mh_elems * sizeof(float));
        while (true) {
            const std::size_t idx = next_exp.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= csr.n_active) break;
            const uint32_t eid = csr.active_eids[idx];
            run_moe_expert_prefill(ctx, eid,
                                   csr.exp_toks + csr.exp_off[eid],
                                   csr.exp_cnt[eid],
                                   mb_s1, mb_s2,
                                   act_buf, act_q8_buf, local_o,
                                   my_accum, merge_mu);
        }
    });

    if (use_lockfree_accum) {
        pool.parallel_for(ctx.M, [&](std::size_t b, std::size_t e) {
            for (std::size_t m = b; m < e; ++m) {
                float* gdst = ctx.out_f32 + m * ctx.H;
                for (std::size_t wid = 0u; wid < n_workers; ++wid) {
                    const float* src = worker_accum_all + wid * mh_elems + m * ctx.H;
                    for (uint32_t d = 0u; d < ctx.H; ++d) gdst[d] += src[d];
                }
            }
        });
    }
}

} // namespace

Status moe_fused_ffn_cpu(ThreadPool& pool,
                         const Buffer& x, const Buffer& router_logits,
                         const Buffer& gate_exps, const Buffer& up_exps,
                         const Buffer& down_exps, Buffer& out,
                         const MoeFusedParams& p,
                         const Buffer* shexp_gate,
                         const Buffer* shexp_up,
                         const Buffer* shexp_down,
                         const Buffer* shexp_gate_inp,
                         const Buffer* router_bias) {
    const bool any_shexp = (shexp_gate || shexp_up || shexp_down || shexp_gate_inp);
    const bool has_shexp = (shexp_gate && shexp_up && shexp_down && p.shexp_ff > 0u);
    // Fuse shared expert across all cores for M <= 4 (decode & tiny-batch verify); for M > 4
    // fall back to multi-core packed mx4 GEMM to avoid single-worker straggler tails on hybrid P+E CPUs.
    if (any_shexp && (!has_shexp || p.M > 4u || p.shexp_dtype == DType::NVFP4_SPLIT)) {
        return Status::unimplemented("cpu:0 op_moe_fused_ffn fused shared expert supports M<=4");
    }
    if (p.M == 0u || p.H == 0u || p.FF == 0u || p.num_experts == 0u || p.top_k == 0u) {
        return Status::ok();
    }
    if (p.preselected_topk && !router_bias) {
        return Status::invalid_argument("cpu:0 op_moe_fused_ffn preselected_topk requires top_w in router_bias");
    }
    if (p.up_dtype == DType::NVFP4_SPLIT || p.down_dtype == DType::NVFP4_SPLIT ||
        (!p.non_gated && p.gate_dtype == DType::NVFP4_SPLIT)) {
        return Status::unimplemented("cpu:0 op_moe_fused_ffn NVFP4_SPLIT stacked experts unsupported");
    }

    MoeFusedCtx ctx{p};
    ctx.x_f32 = static_cast<const float*>(x.host_ptr());
    ctx.out_f32 = static_cast<float*>(out.host_ptr());
    ctx.up_raw = static_cast<const uint8_t*>(up_exps.host_ptr());
    ctx.dn_raw = static_cast<const uint8_t*>(down_exps.host_ptr());
    ctx.gt_raw = p.non_gated ? nullptr : static_cast<const uint8_t*>(gate_exps.host_ptr());
    ctx.has_shexp = has_shexp;
    ctx.sh_gt_raw = has_shexp ? static_cast<const uint8_t*>(shexp_gate->host_ptr()) : nullptr;
    ctx.sh_up_raw = has_shexp ? static_cast<const uint8_t*>(shexp_up->host_ptr()) : nullptr;
    ctx.sh_dn_raw = has_shexp ? static_cast<const uint8_t*>(shexp_down->host_ptr()) : nullptr;
    const auto* sh_gi_f32 = (has_shexp && shexp_gate_inp)
        ? static_cast<const float*>(shexp_gate_inp->host_ptr()) : nullptr;

    if (!ctx.x_f32 || !ctx.out_f32 || !ctx.up_raw || !ctx.dn_raw || (!p.non_gated && !ctx.gt_raw) ||
        (has_shexp && (!ctx.sh_gt_raw || !ctx.sh_up_raw || !ctx.sh_dn_raw)) ||
        (has_shexp && shexp_gate_inp && !sh_gi_f32)) {
        return Status::invalid_argument("cpu:0 op_moe_fused_ffn null buffer");
    }

    ctx.M = p.M;
    ctx.H = p.H;
    ctx.FF = p.FF;
    ctx.E = p.num_experts;
    ctx.K_top = std::min(p.top_k, ctx.E);
    ctx.n_pairs = static_cast<std::size_t>(ctx.M) * ctx.K_top;

    static thread_local std::vector<int32_t> tl_ids;
    static thread_local std::vector<float> tl_w;
    if (Status st = moe_route_topk(p, ctx.M, ctx.E, ctx.K_top, router_logits, router_bias, tl_ids, tl_w); !st) {
        return st;
    }
    ctx.ids_ptr = tl_ids.data();
    ctx.w_ptr = tl_w.data();

    ctx.gt_rb = p.non_gated ? 0u : dtype_nbytes(p.gate_dtype, ctx.H);
    ctx.up_rb = dtype_nbytes(p.up_dtype, ctx.H);
    ctx.dn_rb = dtype_nbytes(p.down_dtype, ctx.FF);
    ctx.gt_eb = ctx.gt_rb * ctx.FF;
    ctx.up_eb = ctx.up_rb * ctx.FF;
    ctx.dn_eb = ctx.dn_rb * ctx.H;

    ctx.SFF = has_shexp ? p.shexp_ff : 0u;
    ctx.sh_dt = p.shexp_dtype;
    ctx.sh_rb_h = has_shexp ? dtype_nbytes(ctx.sh_dt, ctx.H) : 0u;
    ctx.sh_rb_ff = has_shexp ? dtype_nbytes(ctx.sh_dt, ctx.SFF) : 0u;
    ctx.sh_s2_need_q8 = has_shexp && moe_uses_q8_act(ctx.sh_dt, ctx.SFF);
    ctx.nb_sff = ctx.SFF >> 5u;
    if (has_shexp && sh_gi_f32) {
        for (uint32_t m = 0u; m < ctx.M; ++m) {
            const float* xm = ctx.x_f32 + static_cast<std::size_t>(m) * ctx.H;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < ctx.H; ++d) dot += xm[d] * sh_gi_f32[d];
            ctx.sh_scale[m] = 1.0f / (1.0f + std::exp(-dot));
        }
    }

    ctx.s1_need_q8 = moe_uses_q8_act(p.up_dtype, ctx.H) ||
                     (!p.non_gated && moe_uses_q8_act(p.gate_dtype, ctx.H)) ||
                     (has_shexp && moe_uses_q8_act(ctx.sh_dt, ctx.H));
    ctx.s2_need_q8 = moe_uses_q8_act(p.down_dtype, ctx.FF);
    const bool nv_hi = cpu_nvfp4_hi_prec_enabled();
    ctx.s1_nvfp4_dual = nv_hi && (ctx.H & 63u) == 0u &&
                        (p.up_dtype == DType::NVFP4 || (!p.non_gated && p.gate_dtype == DType::NVFP4) ||
                         (has_shexp && ctx.sh_dt == DType::NVFP4));
    ctx.s2_nvfp4_dual = nv_hi && (ctx.FF & 63u) == 0u && (p.down_dtype == DType::NVFP4);
    ctx.sh_s2_nvfp4_dual = nv_hi && has_shexp && (ctx.SFF & 63u) == 0u && (ctx.sh_dt == DType::NVFP4);
    ctx.nb_h = ctx.H >> 5u;
    ctx.nb_ff = ctx.FF >> 5u;

    static thread_local std::vector<BlockQ8_1> tl_xq8;
    static thread_local std::vector<BlockQ8_1> tl_xq8_lo;
    if (ctx.s1_need_q8) {
        moe_quantize_input_q8_1(pool, ctx.x_f32, ctx.M, ctx.H, ctx.nb_h, ctx.s1_nvfp4_dual,
                                tl_xq8, tl_xq8_lo, ctx.x_q8_all, ctx.x_q8_lo_all);
    }

    if (!p.accumulate_out) {
        std::memset(ctx.out_f32, 0, static_cast<std::size_t>(ctx.M) * ctx.H * sizeof(float));
    }

    if (ctx.M <= 4u) {
        run_moe_decode_m4(pool, ctx);
    } else {
        run_moe_prefill_csr(pool, ctx);
    }
    return Status::ok();
}

} // namespace si::cpu
