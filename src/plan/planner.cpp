#include "plan/planner.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <sstream>

#include "comm/comm_group.h"
#include "comm/transfer.h"

namespace si {

namespace {

int kind_priority(DeviceKind k) noexcept {
    switch (k) {
        case DeviceKind::DiscreteGpu:   return 3;
        case DeviceKind::IntegratedGpu: return 2;
        case DeviceKind::Npu:           return 1;
        case DeviceKind::Cpu:           return 0;
    }
    return 0;
}

double effective_bw_gbps(const Device& d) noexcept {
    const auto& info = d.info();
    if (info.bw_read_gbps > 0.0) return info.bw_read_gbps;
    if (info.kind == DeviceKind::DiscreteGpu) {
        if (info.arch == "xe_hpg")  return 300.0;  // Intel Arc Alchemist (A380..A770)
        if (info.arch == "xe2_hpg") return 450.0;  // Intel Arc Battlemage (B570/B580)
        if (info.arch == "gfx906")  return 800.0;  // AMD Vega-20 HBM2 (MI50/MI60/Radeon VII)
        if (info.arch == "gfx1010" || info.arch == "gfx1030") return 400.0;
        if (info.arch == "sm_60" || info.arch == "sm_61" || info.arch == "pascal") return 320.0;
        if (info.arch == "sm_100" || info.arch == "sm_103" || info.arch == "sm_120" || info.arch == "sm_121" || info.arch == "blackwell") return 850.0;
        return 500.0;
    }
    if (info.kind == DeviceKind::IntegratedGpu) {
        // Desktop display iGPUs (e.g. Intel UHD 770 Xe-LP, 32 EUs) sustain ~15-20 GB/s vs ~50-90 GB/s desktop CPU.
        if (info.arch == "xe_lp")   return 18.0;
        if (info.arch == "xe_lpg")  return 50.0;
        if (info.arch == "xe2_lpg") return 80.0;
        if (info.arch == "gfx1150") return 160.0;
        return 60.0;
    }
    return 30.0;
}

double device_score(const Device& d) noexcept {
    const auto& info = d.info();
    const double mem_gib = static_cast<double>(info.mem_avail_bytes) / (1024.0 * 1024.0 * 1024.0);
    // Score combines bandwidth (decode speed) and available memory capacity.
    return std::max(1.0, effective_bw_gbps(d)) * std::sqrt(std::max(1.0, mem_gib));
}

} // namespace

std::string PlacementPlan::summary() const {
    std::ostringstream ss;
    ss << "PlacementPlan [" << parallel_mode << "]: " << layers.size() << " layer(s), "
       << active_devices.size() << " active device(s), "
       << cross_device_cuts << " cross-device cut(s)\n";
    if (embed_device) ss << "  embed   -> " << embed_device->info().id << "\n";

    // Compress contiguous layer ranges on the same attn/ffn device.
    std::size_t i = 0;
    while (i < layers.size()) {
        std::size_t j = i + 1;
        while (j < layers.size() &&
               layers[j].attn_device == layers[i].attn_device &&
               layers[j].ffn_device == layers[i].ffn_device &&
               layers[j].expert_devices == layers[i].expert_devices) {
            ++j;
        }
        ss << "  layers [" << i << ".." << (j - 1) << "] -> ";
        if (!layers[i].tp_shards.empty()) {
            ss << "Hetero-TP(";
            for (std::size_t s = 0; s < layers[i].tp_shards.size(); ++s) {
                const auto& sh = layers[i].tp_shards[s];
                if (s > 0) ss << " + ";
                ss << sh.device->info().id << "[q=" << sh.q_head_count
                   << ",kv=" << sh.kv_head_count;
                if (sh.gdn_v_head_count > 0) ss << ",gdn_v=" << sh.gdn_v_head_count;
                if (sh.ffn_count > 0) ss << ",ffn=" << sh.ffn_count;
                if (sh.moe_ffn_count > 0) ss << ",moe=" << sh.moe_ffn_count;
                ss << "]";
            }
            ss << ")";
        } else {
            ss << layers[i].attn_device->info().id;
        }
        if (layers[i].prefill_gemm_device) {
            ss << " (NPU prefill GEMM: " << layers[i].prefill_gemm_device->info().id
               << ", M>=" << layers[i].npu_prefill_thresh << ")";
        }
        if (!layers[i].expert_devices.empty()) {
            std::map<std::string, uint32_t> exp_counts;
            for (Device* ed : layers[i].expert_devices) exp_counts[ed->info().id]++;
            ss << " (MoE experts:";
            for (const auto& [did, cnt] : exp_counts) {
                ss << " " << did << "=" << cnt;
            }
            ss << ")";
        }
        if (j < layers.size() && layers[j].attn_device != layers[i].attn_device) {
            const auto path = TransferEngine::select_path(*layers[i].attn_device, *layers[j].attn_device);
            ss << "  ==[" << transfer_path_name(path) << "]==>";
        }
        ss << "\n";
        i = j;
    }

    if (!tp_lm_head_shards.empty()) {
        ss << "  lm_head -> TP(";
        for (std::size_t s = 0; s < tp_lm_head_shards.size(); ++s) {
            if (s > 0) ss << " + ";
            ss << tp_lm_head_shards[s].device->info().id << "[v=" << tp_lm_head_shards[s].vocab_count << "]";
        }
        ss << ")\n";
    } else if (lm_head_device) {
        ss << "  lm_head -> " << lm_head_device->info().id << "\n";
    }
    return ss.str();
}

StatusOr<PlacementPlan> PlacementPlanner::plan(const ModelConfig& cfg,
                                               const std::vector<Device*>& candidates,
                                               const PlacementOptions& opts) {
    // Filter to devices supporting Milestone 0/1 core compute ops, and separately note GEMM-capable NPUs.
    std::vector<Device*> usable;
    Device* gemm_npu = nullptr;
    for (Device* d : candidates) {
        if (!d) continue;
        if (d->info().kind == DeviceKind::Npu && (d->info().supported_ops & OpBit::Gemm) != 0) {
            if (!gemm_npu) gemm_npu = d;
        }
        if ((d->info().supported_ops & OpBit::CoreM0) == OpBit::CoreM0) {
            usable.push_back(d);
        }
    }
    if (usable.empty()) {
        return Status::not_found("No compute-capable devices available for placement");
    }

    if (!opts.preserve_device_order && opts.split_ratios.empty()) {
        // Deduplicate Vulkan GPUs that alias a native GPU backend (cuda/hip/xpu) on the exact
        // same physical GPU so auto-placement never splits a single GPU 50/50 in PP mode!
        auto is_native_gpu = [](const Device* d) {
            const auto& bn = d->info().backend_name;
            return (d->info().kind == DeviceKind::DiscreteGpu || d->info().kind == DeviceKind::IntegratedGpu) &&
                   (bn == "cuda" || bn == "hip" || bn == "xpu");
        };
        std::vector<Device*> deduped;
        deduped.reserve(usable.size());
        for (Device* d : usable) {
            bool shadowed = false;
            if (d->info().backend_name == "vulkan" &&
                (d->info().kind == DeviceKind::DiscreteGpu || d->info().kind == DeviceKind::IntegratedGpu)) {
                for (Device* other : usable) {
                    if (other == d || !is_native_gpu(other) || other->info().kind != d->info().kind) continue;
                    const bool same_arch = (!d->info().arch.empty() && d->info().arch == other->info().arch);
                    const bool same_igpu_grp = (d->info().kind == DeviceKind::IntegratedGpu &&
                                                d->info().coherent_host_group_id != 0 &&
                                                d->info().coherent_host_group_id == other->info().coherent_host_group_id);
                    const bool same_vendor_idx = (!d->info().vendor.empty() && d->info().vendor == other->info().vendor &&
                                                  d->info().device_index == other->info().device_index);
                    if (same_arch || same_igpu_grp || same_vendor_idx) {
                        shadowed = true;
                        break;
                    }
                }
            }
            if (!shadowed) deduped.push_back(d);
        }
        usable = std::move(deduped);

        std::sort(usable.begin(), usable.end(), [](const Device* a, const Device* b) {
            const int pa = kind_priority(a->info().kind);
            const int pb = kind_priority(b->info().kind);
            if (pa != pb) return pa > pb;
            return device_score(*a) > device_score(*b);
        });
    }

    // Determine per-device layer allocation ratios.
    std::vector<double> ratios;
    if (!opts.split_ratios.empty()) {
        const std::size_t n = std::min(usable.size(), opts.split_ratios.size());
        usable.resize(n);
        ratios.assign(opts.split_ratios.begin(), opts.split_ratios.begin() + static_cast<std::ptrdiff_t>(n));
    } else if (usable.size() == 1) {
        ratios = {1.0};
    } else {
        // Default single-host auto heuristic: distinguish discrete GPUs from integrated GPUs so a
        // desktop host with 1 dGPU + 1 iGPU + CPU (e.g. RTX 5080 + Intel UHD 770 + i7-14700K) does NOT
        // split fit-in-VRAM models onto the slower iGPU, and fills dGPU VRAM first on oversized dense models
        // before spilling overflow to the faster host-RAM accelerator (iGPU vs CPU).
        uint32_t num_dgpus = 0, num_igpus = 0;
        for (const Device* d : usable) {
            if (d->info().kind == DeviceKind::DiscreteGpu) ++num_dgpus;
            else if (d->info().kind == DeviceKind::IntegratedGpu) ++num_igpus;
        }
        if (num_dgpus >= 2 || (num_dgpus == 0 && num_igpus >= 2)) {
            // Multi-dGPU (or multi-iGPU with no dGPU): distribute proportionally across peer GPUs.
            const DeviceKind target_kind = (num_dgpus >= 2) ? DeviceKind::DiscreteGpu : DeviceKind::IntegratedGpu;
            std::vector<Device*> gpus;
            for (Device* d : usable) {
                if (d->info().kind == target_kind) gpus.push_back(d);
            }
            usable = std::move(gpus);
            ratios.reserve(usable.size());
            for (const Device* d : usable) ratios.push_back(device_score(*d));
        } else {
            // Single primary GPU (dGPU or iGPU) + optional secondary iGPU / CPU:
            //   - Regime 1 (All-in-VRAM): if primary GPU fits the model (or MoE, which uses our 3-tier
            //     VRAM -> RAM -> NVMe expert hierarchy on the GPU), keep everything on the primary GPU.
            //   - Regime 2/3 for oversized dense models: fill primary GPU first, then spill overflow layers
            //     to the faster host-RAM-backed accelerator (secondary iGPU if faster & fits overflow, else CPU).
            Device* gpu = usable[0];
            Device* igpu = nullptr;
            Device* cpu = nullptr;
            for (std::size_t i = 1; i < usable.size(); ++i) {
                if (!igpu && usable[i]->info().kind == DeviceKind::IntegratedGpu) igpu = usable[i];
                if (!cpu  && usable[i]->info().kind == DeviceKind::Cpu)           cpu  = usable[i];
            }
            const bool is_gpu = (gpu->info().kind == DeviceKind::DiscreteGpu ||
                                 gpu->info().kind == DeviceKind::IntegratedGpu);
            const uint64_t gpu_avail = is_gpu ? gpu->query_free_mem_bytes() : 0u;
            const double h = static_cast<double>(cfg.hidden_size);
            // Quantized weight estimate (exact compressed B/param when known; else ~0.75 B/param).
            // CUDA compacts uniform BlockNVFP4 (40B/64 = 0.625) into planar+swizzled NVFP4 (36B/64 = 0.5625).
            // Note: token_embd auto-stays in Host RAM when VRAM is tight, so only count lm_head on GPU when tight!
            double bpp = (cfg.weight_bytes_per_param > 0.0f)
                             ? static_cast<double>(cfg.weight_bytes_per_param)
                             : 0.75;
            if (gpu->info().backend_name == "cuda" && std::abs(bpp - 0.625) < 1e-4) {
                bpp = 0.5625;
            }
            // Per-layer exact dense parameter sum (handles Gemma 4 sliding hd=256 vs global hd=512,
            // shared-KV layers without wk/wv, attn_k_eq_v, and double-wide MLP layers!).
            double layer_params = 0.0;
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                const double lhd  = static_cast<double>(cfg.layer_hd(l));
                const double lqd  = static_cast<double>(cfg.num_heads) * lhd;
                const double lkvd = static_cast<double>(cfg.layer_num_kv_heads(l)) * lhd;
                const double lff  = static_cast<double>(cfg.layer_dense_ffn(l));
                const double attn_gate_p = cfg.separate_attn_gate ? lqd : 0.0;
                const double kv_mult = !cfg.layer_has_kv(l)
                    ? 0.0
                    : ((cfg.attn_k_eq_v && cfg.is_full_attn_layer(l)) ? 1.0 : 2.0);
                layer_params += h * (lqd + attn_gate_p + kv_mult * lkvd + lqd) + 3.0 * h * lff;
                if (cfg.gemma4_ple_dim > 0u) {
                    layer_params += 2.0 * h * static_cast<double>(cfg.gemma4_ple_dim);
                }
            }
            const bool is_hip = (gpu->info().backend_name == "hip");
            const bool is_cuda_compact_nvfp4 = (gpu->info().backend_name == "cuda" &&
                                                std::abs(static_cast<double>(cfg.weight_bytes_per_param) - 0.625) < 1e-4);
            double layer_bytes_total = (cfg.total_layer_bytes > 0u)
                ? static_cast<double>(cfg.total_layer_bytes) * (is_cuda_compact_nvfp4 ? (0.5625 / 0.625) : 1.0)
                : (layer_params * bpp);
            double lm_head_bytes = (cfg.lm_head_bytes > 0u)
                ? static_cast<double>(cfg.lm_head_bytes) * (is_cuda_compact_nvfp4 ? (0.5625 / 0.625) : 1.0)
                : (static_cast<double>(cfg.vocab_size) * h * bpp);
            if (is_hip && cfg.lm_head_bytes > 0u) {
                // HIP load-time BF16/F16 -> Q8_0 quantizes 2D lm_head to at most ~1.0625 B/param.
                lm_head_bytes = std::min(lm_head_bytes, static_cast<double>(cfg.vocab_size) * h * 1.0625);
            }
            const double est_dense_bytes = layer_bytes_total + lm_head_bytes;
            const double extra_res = static_cast<double>(opts.extra_vram_reserve_bytes);
            const double fit_headroom = ((gpu_avail >= (12ULL * 1024ULL * 1024ULL * 1024ULL))
                                             ? (768.0 * 1024.0 * 1024.0)
                                             : (static_cast<double>(gpu_avail) * 0.15)) + extra_res;
            if (is_gpu && (cpu || igpu) && !cfg.is_moe() && gpu_avail > 0u &&
                est_dense_bytes + fit_headroom > static_cast<double>(gpu_avail)) {
                // Only when a dense model genuinely overflows VRAM (Regime 2 spill), account for per-layer KV cache
                // (2048 ctx F16; sliding layers bounded by sliding_window on estimate, full 2048 on HIP) plus staging
                // & prefill scratch headroom (1280 MiB CUDA / 1792 MiB HIP) + assistant reserve so load never OOMs.
                double kv_bytes_total = 0.0;
                for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                    if (!cfg.layer_has_kv(l)) continue;
                    const double lkvd = static_cast<double>(cfg.layer_num_kv_heads(l)) * static_cast<double>(cfg.layer_hd(l));
                    const bool is_sw = (cfg.sliding_window > 0u && !cfg.is_full_attn_layer(l));
                    const double kv_toks = (!is_hip && is_sw) ? static_cast<double>(std::min<uint32_t>(2048u, cfg.sliding_window)) : 2048.0;
                    const double kv_mult = (cfg.attn_k_eq_v && cfg.is_full_attn_layer(l)) ? 1.0 : 2.0;
                    kv_bytes_total += kv_mult * lkvd * kv_toks * 2.0;
                }
                const double spill_headroom = ((gpu_avail >= (12ULL * 1024ULL * 1024ULL * 1024ULL))
                                                   ? ((is_hip ? 1792.0 : 1280.0) * 1024.0 * 1024.0)
                                                   : (static_cast<double>(gpu_avail) * 0.15)) + extra_res;
                // Keep lm_head on discrete GPU (850+ GB/s vs ~55 GB/s CPU) when it fits with >= 1 layer,
                // sizing GPU layers from remaining VRAM (weights + per-layer KV) so zero GPU VRAM is stranded!
                const double per_layer_total = layer_bytes_total + kv_bytes_total;
                const double one_layer_b = per_layer_total / std::max<double>(1.0, static_cast<double>(cfg.num_layers));
                const bool keep_lm_on_gpu = (gpu->info().kind == DeviceKind::DiscreteGpu) &&
                                            (static_cast<double>(gpu_avail) >= lm_head_bytes + spill_headroom + one_layer_b);
                const double avail_for_layers = std::max(0.0, static_cast<double>(gpu_avail) - spill_headroom - (keep_lm_on_gpu ? lm_head_bytes : 0.0));
                const double gpu_frac = (per_layer_total > 0.0)
                    ? std::clamp(avail_for_layers / per_layer_total, 0.05, 0.95)
                    : 0.5;
                const double overflow_bytes =
                    std::max(0.0, per_layer_total * (1.0 - gpu_frac)) + (keep_lm_on_gpu ? 0.0 : lm_head_bytes);
                Device* spill = cpu ? cpu : igpu;
                if (igpu && cpu && gpu->info().kind == DeviceKind::DiscreteGpu) {
                    const uint64_t igpu_avail = igpu->query_free_mem_bytes();
                    if (static_cast<double>(igpu_avail) >= overflow_bytes * 1.1 &&
                        effective_bw_gbps(*igpu) > effective_bw_gbps(*cpu)) {
                        spill = igpu;
                    }
                }
                usable = {gpu, spill};
                ratios = {gpu_frac, 1.0 - gpu_frac};
            } else if (opts.enable_apu_hybrid && gpu->info().kind == DeviceKind::IntegratedGpu &&
                       cpu && gpu->info().unified_memory &&
                       gpu->info().coherent_host_group_id != 0 &&
                       gpu->info().coherent_host_group_id == cpu->info().coherent_host_group_id &&
                       effective_bw_gbps(*cpu) > effective_bw_gbps(*gpu)) {
                // Inverted APU hybrid (e.g. Intel i7-14700K CPU > UHD 770 iGPU): keep CPU as primary
                // for full-speed decode & majority prefill, and attach coherent iGPU as co-prefill accelerator.
                usable = {cpu};
                ratios = {1.0};
            } else {
                usable = {gpu};
                ratios = {1.0};
            }
        }
    }

    // Normalize ratios.
    double sum = 0.0;
    for (double& r : ratios) {
        if (r < 0.0) r = 0.0;
        sum += r;
    }
    if (sum <= 0.0) {
        ratios.assign(usable.size(), 1.0 / static_cast<double>(usable.size()));
    } else {
        for (double& r : ratios) r /= sum;
    }

    PlacementPlan plan{};
    plan.layers.resize(cfg.num_layers);

    // Optional cost-based auto decision between Weighted Hetero-TP and Asymmetric PP.
    bool use_hetero_tp = opts.enable_hetero_tp;
    const bool dual_p2p_moe_tp_ok =
        usable.size() == 2 && !cfg.is_hy4_flash() && !cfg.is_inkling2() &&
        (cfg.is_moe() || cfg.is_hc() || (!cfg.layer_is_gdn.empty()) || cfg.arch == "museglimmer" || cfg.arch == "gemma4") &&
        cfg.num_heads >= 2 && (cfg.num_kv_heads == 1 || cfg.num_kv_heads >= 2) &&
        (!(!cfg.layer_is_gdn.empty()) || (cfg.gdn_num_k_heads >= 2 && (cfg.gdn_num_k_heads % 2 == 0) &&
                            cfg.gdn_num_v_heads >= 2 && (cfg.gdn_num_v_heads % 2 == 0)));
    if (!use_hetero_tp && opts.auto_parallel_mode && dual_p2p_moe_tp_ok &&
        usable[0]->can_access_peer(*usable[1])) {
        use_hetero_tp = true;
    } else if (!use_hetero_tp && opts.auto_parallel_mode && usable.size() >= 2 &&
        cfg.num_kv_heads >= usable.size() && !cfg.is_moe()) {
        double ar_us = opts.measured_all_reduce_us;
        if (ar_us < 0.0) {
            CommGroup cg(usable);
            auto probed = cg.probe_all_reduce_us(cfg.hidden_size, 3);
            ar_us = probed ? *probed : 1e6;
        }

        const double h = static_cast<double>(cfg.hidden_size);
        const double qd = static_cast<double>(cfg.num_heads * cfg.head_dim);
        const double kvd = static_cast<double>(cfg.num_kv_heads * cfg.head_dim);
        const double ff = static_cast<double>(cfg.intermediate_size);
        // Per-layer quantized weight footprint using exact compressed B/param when available.
        const double bpp_est = (cfg.weight_bytes_per_param > 0.0f) ? static_cast<double>(cfg.weight_bytes_per_param) : 1.0;
        const double layer_bytes = (h * (qd + 2.0 * kvd + h) + 3.0 * h * ff) * bpp_est;

        // Asymmetric PP decode time (sequential across stages) vs Weighted Hetero-TP (summed BW + 2*L collectives).
        double pp_us = 0.0;
        double sum_bw = 0.0;
        for (std::size_t i = 0; i < usable.size(); ++i) {
            const double bw = std::max(1.0, effective_bw_gbps(*usable[i]));
            sum_bw += bw;
            const double stage_layers = ratios[i] * static_cast<double>(cfg.num_layers);
            pp_us += stage_layers * (layer_bytes / (bw * 1e3));  // bytes / (GB/s * 1e3) == us
        }
        pp_us += static_cast<double>(usable.size() - 1) * (h * 4.0 / 16e3 + 8.0);
        const double tp_us = static_cast<double>(cfg.num_layers) *
                             (layer_bytes / (std::max(1.0, sum_bw) * 1e3) + 2.0 * ar_us);
        use_hetero_tp = (tp_us < pp_us);
    }

    // Dual-GPU P2P Tensor Parallelism (TP=2) for MoE / Hyper-Connection / GDN / GDP / MQA models!
    if (use_hetero_tp && dual_p2p_moe_tp_ok) {
        auto split_2 = [](uint32_t total, uint32_t align) -> std::pair<uint32_t, uint32_t> {
            if (total == 0) return {0u, 0u};
            const uint32_t eff_align = (align > 1u && (total % align) == 0u && total >= 2u * align) ? align : 1u;
            const uint32_t units = total / eff_align;
            const uint32_t u0 = units / 2u;
            const uint32_t u1 = units - u0;
            return {u0 * eff_align, u1 * eff_align};
        };

        auto [gk0, gk1] = split_2(cfg.gdn_num_k_heads, 1u);
        auto [gv0, gv1] = split_2(cfg.gdn_num_v_heads, 1u);
        uint32_t dense_ff_total = cfg.intermediate_size;
        for (uint32_t v : cfg.layer_ffn_len) dense_ff_total = std::max(dense_ff_total, v);
        uint32_t moe_ff_total = cfg.moe_intermediate_size;
        for (uint32_t v : cfg.layer_moe_ffn_len) moe_ff_total = std::max(moe_ff_total, v);
        if (moe_ff_total == 0u) moe_ff_total = dense_ff_total;
        auto [ff0, ff1] = split_2(dense_ff_total, (dense_ff_total % 256u == 0u) ? 256u : 32u);
        auto [mf0, mf1] = split_2(moe_ff_total, (moe_ff_total % 256u == 0u) ? 256u : 32u);
        const uint32_t shexp_ff_total = cfg.parallel_dense_and_moe
            ? dense_ff_total
            : (cfg.shared_expert_intermediate_size > 0u ? cfg.shared_expert_intermediate_size : moe_ff_total);
        auto [sf0, sf1] = split_2(shexp_ff_total,
                                  (shexp_ff_total % 256u == 0u) ? 256u : 32u);
        auto [v0, v1]   = split_2(cfg.vocab_size, 64u);

        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const uint32_t lkvh = cfg.layer_num_kv_heads(l);
            uint32_t q_cnt[2], q_off[2], kv_cnt[2], kv_off[2];
            if (lkvh >= 2u && (cfg.num_heads % lkvh) == 0u) {
                const uint32_t gqa_ratio = cfg.num_heads / lkvh;
                auto [k0, k1] = split_2(lkvh, 1u);
                kv_cnt[0] = k0; kv_cnt[1] = k1;
                kv_off[0] = 0u; kv_off[1] = k0;
                q_cnt[0] = k0 * gqa_ratio; q_cnt[1] = k1 * gqa_ratio;
                q_off[0] = 0u; q_off[1] = q_cnt[0];
            } else {
                // MQA (lkvh == 1, e.g. NemoChonk, Gemma 4 E2B/E4B global): replicate the single KV head, split Q heads 50/50!
                auto [q0, q1] = split_2(cfg.num_heads, 1u);
                q_cnt[0] = q0; q_cnt[1] = q1;
                q_off[0] = 0u; q_off[1] = q0;
                kv_cnt[0] = std::max<uint32_t>(1u, lkvh);
                kv_cnt[1] = std::max<uint32_t>(1u, lkvh);
                kv_off[0] = 0u; kv_off[1] = 0u;
            }
            const uint32_t lff = (l < cfg.layer_ffn_len.size() && cfg.layer_ffn_len[l] > 0u) ? cfg.layer_ffn_len[l] : cfg.intermediate_size;
            auto [lff0, lff1] = (lff > 0u && lff != dense_ff_total)
                ? split_2(lff, (lff % 256u == 0u) ? 256u : 32u)
                : std::pair<uint32_t, uint32_t>{ff0, ff1};

            std::vector<TPShard> shards(2);
            for (std::size_t s = 0; s < 2; ++s) {
                shards[s] = TPShard{
                    .device = usable[s],
                    .kv_head_start = kv_off[s],
                    .kv_head_count = kv_cnt[s],
                    .q_head_start = q_off[s],
                    .q_head_count = q_cnt[s],
                    .ffn_start = (s == 0 ? 0u : lff0),
                    .ffn_count = (s == 0 ? lff0 : lff1),
                    .gdn_k_head_start = (s == 0 ? 0u : gk0),
                    .gdn_k_head_count = (s == 0 ? gk0 : gk1),
                    .gdn_v_head_start = (s == 0 ? 0u : gv0),
                    .gdn_v_head_count = (s == 0 ? gv0 : gv1),
                    .moe_ffn_start = (s == 0 ? 0u : mf0),
                    .moe_ffn_count = (s == 0 ? mf0 : mf1),
                    .shexp_ffn_start = (s == 0 ? 0u : sf0),
                    .shexp_ffn_count = (s == 0 ? sf0 : sf1),
                };
            }
            auto& lp = plan.layers[l];
            lp.layer_index = l;
            lp.attn_device = usable[0];
            lp.ffn_device = usable[0];
            lp.tp_shards = std::move(shards);
        }
        plan.embed_device = usable[0];
        plan.lm_head_device = usable[0];
        plan.tp_lm_head_shards = {
            TPLmHeadShard{usable[0], 0u, v0},
            TPLmHeadShard{usable[1], v0, v1},
        };
        plan.active_devices = {usable[0], usable[1]};
        plan.cross_device_cuts = 0;
        plan.parallel_mode = "hetero_tp";
        return plan;
    }

    // Weighted Heterogeneous Tensor Parallelism (Hetero-TP) across all selected devices.
    if (use_hetero_tp && usable.size() >= 2 && cfg.num_kv_heads >= usable.size() &&
        !cfg.is_moe()) {
        const uint32_t gqa_ratio = cfg.num_heads / std::max<uint32_t>(1, cfg.num_kv_heads);
        std::vector<TPShard> shards;
        shards.reserve(usable.size());

        // Partition KV heads proportionally (at least 1 KV head per shard).
        std::vector<uint32_t> kv_counts(usable.size(), 1);
        uint32_t rem_kv = cfg.num_kv_heads - static_cast<uint32_t>(usable.size());
        uint32_t kv_assigned = 0;
        for (std::size_t i = 0; i < usable.size(); ++i) {
            const uint32_t add = (i + 1 == usable.size())
                ? (rem_kv - kv_assigned)
                : std::min<uint32_t>(
                      static_cast<uint32_t>(std::round(ratios[i] * static_cast<double>(rem_kv))),
                      rem_kv - kv_assigned);
            kv_counts[i] += add;
            kv_assigned += add;
        }

        // Partition FFN intermediate width proportionally (align to 32 if total is multiple of 32).
        const uint32_t ffn_align = (cfg.intermediate_size % 32 == 0 &&
                                    cfg.intermediate_size >= 32 * usable.size())
                                       ? 32u
                                       : 1u;
        const uint32_t ffn_units = cfg.intermediate_size / ffn_align;
        std::vector<uint32_t> ffn_counts(usable.size(), 0);
        uint32_t ffn_assigned = 0;
        for (std::size_t i = 0; i < usable.size(); ++i) {
            const uint32_t u = (i + 1 == usable.size())
                ? (ffn_units - ffn_assigned)
                : std::clamp<uint32_t>(
                      static_cast<uint32_t>(std::round(ratios[i] * static_cast<double>(ffn_units))),
                      1u, ffn_units - ffn_assigned - static_cast<uint32_t>(usable.size() - 1 - i));
            ffn_counts[i] = u * ffn_align;
            ffn_assigned += u;
        }

        uint32_t kv_cur = 0;
        uint32_t ffn_cur = 0;
        for (std::size_t i = 0; i < usable.size(); ++i) {
            shards.push_back(TPShard{
                .device = usable[i],
                .kv_head_start = kv_cur,
                .kv_head_count = kv_counts[i],
                .q_head_start = kv_cur * gqa_ratio,
                .q_head_count = kv_counts[i] * gqa_ratio,
                .ffn_start = ffn_cur,
                .ffn_count = ffn_counts[i],
            });
            kv_cur += kv_counts[i];
            ffn_cur += ffn_counts[i];
        }

        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            auto& lp = plan.layers[l];
            lp.layer_index = l;
            lp.attn_device = usable.front();
            lp.ffn_device = usable.front();
            lp.tp_shards = shards;
        }
        plan.embed_device = usable.front();
        plan.lm_head_device = usable.front();
        for (Device* d : usable) plan.active_devices.push_back(d);
        plan.cross_device_cuts = 0;
        plan.parallel_mode = "hetero_tp";
        return plan;
    }

    // Assign contiguous layer ranges proportional to ratios (Asymmetric Pipeline Parallelism).
    std::vector<uint32_t> counts(usable.size(), 0);
    uint32_t assigned = 0;
    for (std::size_t i = 0; i < usable.size(); ++i) {
        if (i + 1 == usable.size()) {
            counts[i] = cfg.num_layers - assigned;
        } else {
            const uint32_t c = static_cast<uint32_t>(std::round(ratios[i] * static_cast<double>(cfg.num_layers)));
            counts[i] = std::min(c, cfg.num_layers - assigned);
            assigned += counts[i];
        }
    }

    uint32_t cursor = 0;
    for (std::size_t d_idx = 0; d_idx < usable.size(); ++d_idx) {
        for (uint32_t k = 0; k < counts[d_idx] && cursor < cfg.num_layers; ++k, ++cursor) {
            auto& lp = plan.layers[cursor];
            lp.layer_index = cursor;
            lp.attn_device = usable[d_idx];
            lp.ffn_device = usable[d_idx];
        }
    }
    while (cursor < cfg.num_layers) {
        auto& lp = plan.layers[cursor];
        lp.layer_index = cursor;
        lp.attn_device = usable.back();
        lp.ffn_device = usable.back();
        ++cursor;
    }

    // Per-expert heterogeneous MoE placement across devices.
    if (cfg.is_moe()) {
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            auto& lp = plan.layers[l];
            lp.expert_devices.resize(cfg.num_experts);
            if (opts.enable_hybrid_moe && usable.size() >= 2) {
                uint32_t e_cur = 0;
                for (std::size_t d_idx = 0; d_idx < usable.size(); ++d_idx) {
                    const uint32_t ec = (d_idx + 1 == usable.size())
                        ? (cfg.num_experts - e_cur)
                        : std::min<uint32_t>(
                              static_cast<uint32_t>(std::round(ratios[d_idx] * static_cast<double>(cfg.num_experts))),
                              cfg.num_experts - e_cur);
                    for (uint32_t k = 0; k < ec && e_cur < cfg.num_experts; ++k, ++e_cur) {
                        lp.expert_devices[e_cur] = usable[d_idx];
                    }
                }
                while (e_cur < cfg.num_experts) {
                    lp.expert_devices[e_cur++] = usable.back();
                }
            } else {
                std::fill(lp.expert_devices.begin(), lp.expert_devices.end(), lp.ffn_device);
            }
        }
    }

    // Role-specialized Hybrid NPU-Prefill + iGPU-Decode attachment (e.g. Phoenix 780M + XDNA1).
    // Under --apu-hybrid, auto-attach coherent XDNA NPU for 3-way iGPU+NPU+CPU only when the GPU
    // supports zero-copy DMA-BUF (e.g. vulkan:0); on hip:0 (no DMA-BUF, where XDNA BO copies contend
    // on DDR5/45W STAPM), default --apu-hybrid uses the faster 2-way hip:0+cpu:0 split unless
    // --npu-hybrid is also explicitly requested.
    const bool has_dense_ffn_layers = !cfg.is_moe() || cfg.parallel_dense_and_moe ||
                                      (!cfg.layer_moe_ffn_len.empty());
    if ((opts.enable_npu_hybrid || opts.enable_apu_hybrid) && gemm_npu && has_dense_ffn_layers) {
        for (auto& lp : plan.layers) {
            if (lp.attn_device &&
                (opts.enable_npu_hybrid || lp.attn_device->info().supports_dmabuf) &&
                lp.attn_device->info().coherent_host_group_id != 0 &&
                lp.attn_device->info().coherent_host_group_id == gemm_npu->info().coherent_host_group_id) {
                lp.prefill_gemm_device = gemm_npu;
                lp.npu_prefill_thresh = std::max<uint32_t>(1u, opts.npu_prefill_thresh);
            }
        }
    }

    // Zero-copy Unified-G1 Collaborative APU Prefill:
    //   - iGPU-primary + CPU co-prefill (e.g. Radeon 780M WMMA + Zen4 AVX-512 CPU)
    //   - CPU-primary + iGPU co-prefill (e.g. Intel i7-14700K AVX-VNNI + Intel UHD 770 iGPU, including dGPU->CPU spill layers)
    if (opts.enable_apu_hybrid) {
        Device* coherent_cpu = nullptr;
        for (Device* d : candidates) {
            if (d && d->info().kind == DeviceKind::Cpu && d->info().coherent_host_group_id != 0) {
                coherent_cpu = d;
                break;
            }
        }
        if (coherent_cpu) {
            for (auto& lp : plan.layers) {
                if (lp.attn_device &&
                    lp.attn_device != coherent_cpu &&
                    lp.attn_device->info().unified_memory &&
                    lp.attn_device->info().coherent_host_group_id == coherent_cpu->info().coherent_host_group_id) {
                    lp.co_prefill_device = coherent_cpu;
                    lp.co_prefill_cpu_frac = std::clamp(opts.apu_cpu_prefill_frac, 0.05f, 0.50f);
                }
            }
        }
    }

    plan.embed_device = plan.layers.empty() ? usable.front() : plan.layers.front().attn_device;
    plan.lm_head_device = plan.layers.empty() ? usable.back() : plan.layers.back().attn_device;
    // On discrete GPU -> host-RAM (CPU/iGPU) dense spill, keep lm_head on the discrete GPU (saving ~35-70ms/tok on 262K vocab!)
    if (!cfg.is_moe() && usable.size() == 2 &&
        usable[0]->info().kind == DeviceKind::DiscreteGpu &&
        (usable[1]->info().kind == DeviceKind::Cpu || usable[1]->info().kind == DeviceKind::IntegratedGpu) &&
        plan.lm_head_device == usable[1]) {
        const double bpp = (cfg.weight_bytes_per_param > 0.0f) ? static_cast<double>(cfg.weight_bytes_per_param) : 0.75;
        const double lm_b = static_cast<double>(cfg.vocab_size) * static_cast<double>(cfg.hidden_size) * bpp;
        const uint64_t g_avail = usable[0]->query_free_mem_bytes();
        const double headroom = (g_avail >= (12ULL * 1024ULL * 1024ULL * 1024ULL))
                                    ? (768.0 * 1024.0 * 1024.0)
                                    : (static_cast<double>(g_avail) * 0.15);
        if (static_cast<double>(g_avail) >= lm_b + headroom * 1.5) {
            plan.lm_head_device = usable[0];
        }
    }

    // Count cross-device stage cuts and collect unique active devices.
    auto add_active = [&](Device* d) {
        if (d && std::find(plan.active_devices.begin(), plan.active_devices.end(), d) == plan.active_devices.end()) {
            plan.active_devices.push_back(d);
        }
    };
    add_active(plan.embed_device);
    for (std::size_t l = 0; l < plan.layers.size(); ++l) {
        add_active(plan.layers[l].attn_device);
        add_active(plan.layers[l].ffn_device);
        add_active(plan.layers[l].prefill_gemm_device);
        add_active(plan.layers[l].co_prefill_device);
        for (Device* ed : plan.layers[l].expert_devices) add_active(ed);
        if (l > 0 && plan.layers[l].attn_device != plan.layers[l - 1].attn_device) {
            ++plan.cross_device_cuts;
        }
    }
    add_active(plan.lm_head_device);

    if (cfg.is_moe() && opts.enable_hybrid_moe && plan.active_devices.size() > 1) {
        plan.parallel_mode = "hybrid_moe";
    } else if (!plan.layers.empty() && plan.layers.front().co_prefill_device != nullptr &&
               plan.layers.front().prefill_gemm_device != nullptr) {
        plan.parallel_mode = "apu_3way";
    } else if (!plan.layers.empty() && plan.layers.front().co_prefill_device != nullptr) {
        plan.parallel_mode = "apu_hybrid";
    } else if (!plan.layers.empty() && plan.layers.front().prefill_gemm_device != nullptr) {
        plan.parallel_mode = "npu_hybrid";
    } else if (plan.cross_device_cuts > 0) {
        plan.parallel_mode = "pp";
    } else {
        plan.parallel_mode = "single";
    }

    return plan;
}

} // namespace si
