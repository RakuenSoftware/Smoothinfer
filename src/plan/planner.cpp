#include "plan/planner.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <sstream>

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

double device_score(const Device& d) noexcept {
    const auto& info = d.info();
    const double mem_gib = static_cast<double>(info.mem_avail_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double bw = info.bw_read_gbps > 0.0 ? info.bw_read_gbps :
                      (info.kind == DeviceKind::DiscreteGpu ? 500.0 :
                       info.kind == DeviceKind::IntegratedGpu ? 60.0 : 30.0);
    // Score combines bandwidth (decode speed) and available memory capacity.
    return std::max(1.0, bw) * std::sqrt(std::max(1.0, mem_gib));
}

} // namespace

std::string PlacementPlan::summary() const {
    std::ostringstream ss;
    ss << "PlacementPlan: " << layers.size() << " layer(s), "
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
        ss << "  layers [" << i << ".." << (j - 1) << "] -> "
           << layers[i].attn_device->info().id;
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

    if (lm_head_device) ss << "  lm_head -> " << lm_head_device->info().id << "\n";
    return ss.str();
}

StatusOr<PlacementPlan> PlacementPlanner::plan(const ModelConfig& cfg,
                                               const std::vector<Device*>& candidates,
                                               const PlacementOptions& opts) {
    // Filter to devices supporting Milestone 0/1 core compute ops.
    std::vector<Device*> usable;
    for (Device* d : candidates) {
        if (d && (d->info().supported_ops & OpBit::CoreM0) == OpBit::CoreM0) {
            usable.push_back(d);
        }
    }
    if (usable.empty()) {
        return Status::not_found("No compute-capable devices available for placement");
    }

    if (!opts.preserve_device_order && opts.split_ratios.empty()) {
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
        // Default single-host auto heuristic: if all devices are GPU+CPU and the top GPU can
        // comfortably fit the model, prefer primary GPU unless multiple GPUs are present.
        uint32_t num_gpus = 0;
        for (const Device* d : usable) {
            if (d->info().kind == DeviceKind::DiscreteGpu || d->info().kind == DeviceKind::IntegratedGpu) {
                ++num_gpus;
            }
        }
        if (num_gpus >= 2) {
            // Heterogeneous multi-GPU: distribute proportionally across all GPUs!
            std::vector<Device*> gpus;
            for (Device* d : usable) {
                if (d->info().kind == DeviceKind::DiscreteGpu || d->info().kind == DeviceKind::IntegratedGpu) {
                    gpus.push_back(d);
                }
            }
            usable = std::move(gpus);
            ratios.reserve(usable.size());
            for (const Device* d : usable) ratios.push_back(device_score(*d));
        } else {
            // Single GPU + CPU: keep primary GPU for single-device default unless caller passes split_ratios.
            usable.resize(1);
            ratios = {1.0};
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

    plan.embed_device = plan.layers.empty() ? usable.front() : plan.layers.front().attn_device;
    plan.lm_head_device = plan.layers.empty() ? usable.back() : plan.layers.back().attn_device;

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
        for (Device* ed : plan.layers[l].expert_devices) add_active(ed);
        if (l > 0 && plan.layers[l].attn_device != plan.layers[l - 1].attn_device) {
            ++plan.cross_device_cuts;
        }
    }
    add_active(plan.lm_head_device);

    return plan;
}

} // namespace si
