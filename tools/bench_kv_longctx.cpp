#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "hal/registry.h"
#include "runtime/kv_quant.h"
#include "smoothinfer/hal.h"

namespace {

struct BenchConfig {
    std::string device_filter;
    uint32_t n_heads = 32u;
    uint32_t n_kv_heads = 8u;
    uint32_t head_dim = 128u;
    uint32_t seq_q = 1u;
    uint32_t warmup = 3u;
    uint32_t repeats = 9u;
    uint32_t batch = 4u;
    std::vector<uint32_t> contexts = {4096u, 16384u, 32768u, 65536u, 131072u, 262144u, 1048576u};
};

std::vector<uint32_t> parse_u32_list(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(static_cast<uint32_t>(std::strtoul(item.c_str(), nullptr, 10)));
    }
    return out;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * static_cast<double>(v.size() - 1u);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(v.size() - 1u, lo + 1u);
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

} // namespace

int main(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) cfg.device_filter = argv[++i];
        else if (a == "--heads" && i + 1 < argc) cfg.n_heads = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--kv-heads" && i + 1 < argc) cfg.n_kv_heads = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--hd" && i + 1 < argc) cfg.head_dim = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--seq-q" && i + 1 < argc) cfg.seq_q = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--repeats" && i + 1 < argc) cfg.repeats = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--batch" && i + 1 < argc) cfg.batch = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--contexts" && i + 1 < argc) cfg.contexts = parse_u32_list(argv[++i]);
    }

    si::DeviceRegistry reg;
    if (!reg.discover().is_ok()) {
        std::fprintf(stderr, "DeviceRegistry::discover failed\n");
        return 1;
    }

    const si::KVDType dtypes[] = {
        si::KVDType::F16,
        si::KVDType::I8,
        si::KVDType::NVFP4,
        si::KVDType::Q8_NVFP4,
    };

    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    // Deterministic small pattern tiled up to max context (fast setup, realistic nonzero data)
    const uint32_t kPatternTok = 256u;
    std::vector<float> k_pat(static_cast<std::size_t>(kPatternTok) * cfg.n_kv_heads * cfg.head_dim);
    std::vector<float> v_pat(static_cast<std::size_t>(kPatternTok) * cfg.n_kv_heads * cfg.head_dim);
    for (std::size_t i = 0; i < k_pat.size(); ++i) {
        const float x = std::sin(static_cast<float>(i) * 0.173f) * 0.8f;
        const float c = ((i % cfg.head_dim) < 4u) ? 4.0f : 1.0f;
        k_pat[i] = x * c;
        v_pat[i] = std::cos(static_cast<float>(i) * 0.131f) * 0.6f;
    }
    std::vector<float> q_host(static_cast<std::size_t>(cfg.seq_q) * cfg.n_heads * cfg.head_dim);
    for (std::size_t i = 0; i < q_host.size(); ++i) {
        q_host[i] = std::sin(static_cast<float>(i) * 0.217f) * 0.5f;
    }

    for (auto* dev : reg.devices()) {
        if (dev->info().kind == si::DeviceKind::Npu) continue;
        if (!cfg.device_filter.empty() && dev->info().id != cfg.device_filter) continue;

        const bool is_cpu = (dev->info().kind == si::DeviceKind::Cpu);
        const si::MemDomain dom = is_cpu ? si::MemDomain::HostPinned : si::MemDomain::DeviceLocal;
        const uint64_t dev_mem = dev->info().mem_total_bytes;

        std::printf("\n================================================================================\n");
        std::printf("Device: %s (%s) | Mem=%.2f GiB | H=%u KVH=%u HD=%u seq_q=%u\n",
                    dev->info().id.c_str(), dev->info().name.c_str(),
                    static_cast<double>(dev_mem) / (1024.0 * 1024.0 * 1024.0),
                    cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.seq_q);
        std::printf("================================================================================\n");
        std::printf("%-8s | %-9s | %9s | %9s | %9s | %9s | %8s | %s\n",
                    "Context", "KVDType", "KV_MB", "Med_ms", "P95_ms", "Eff_GB/s", "vs_F16", "Status");
        std::printf("---------+-----------+-----------+-----------+-----------+-----------+----------+--------\n");

        auto dq = dev->allocate(q_host.size() * sizeof(float), dom);
        auto do_ = dev->allocate(q_host.size() * sizeof(float), dom);
        if (!dq || !do_) {
            std::printf("  [ERROR] Failed to allocate Q/O\n");
            continue;
        }
        if (is_cpu) std::memcpy((*dq)->host_ptr(), q_host.data(), q_host.size() * sizeof(float));
        else (void)dev->copy_to_device(**dq, 0, q_host.data(), q_host.size() * sizeof(float));

        for (uint32_t ctx : cfg.contexts) {
            // Keep batch smaller at very large contexts so each context finishes quickly
            const uint32_t eff_batch = (ctx >= 262144u) ? 1u : (ctx >= 65536u ? 2u : cfg.batch);
            double f16_med_ms = 0.0;

            for (si::KVDType dt : dtypes) {
                const std::size_t k_str = si::kv_k_head_stride_bytes(dt, cfg.head_dim);
                const std::size_t v_str = si::kv_v_head_stride_bytes(dt, cfg.head_dim);
                const uint64_t k_bytes = static_cast<uint64_t>(ctx) * cfg.n_kv_heads * k_str;
                const uint64_t v_bytes = static_cast<uint64_t>(ctx) * cfg.n_kv_heads * v_str;
                const uint64_t tot_bytes = k_bytes + v_bytes;
                const double kv_mb = static_cast<double>(tot_bytes) / (1024.0 * 1024.0);

                // Avoid OOM crash if KV exceeds 85% of reported device VRAM (or > 8 GiB on host)
                const uint64_t mem_cap = is_cpu ? (8ull << 30) : (dev_mem > 0 ? (dev_mem * 85ull / 100ull) : (8ull << 30));
                if (tot_bytes > mem_cap) {
                    std::printf("%-8u | %-9s | %9.1f | %9s | %9s | %9s | %8s | OOM_CAP\n",
                                ctx, si::kv_dtype_name(dt), kv_mb, "-", "-", "-", "-");
                    std::fflush(stdout);
                    continue;
                }

                auto dk = dev->allocate(k_bytes, dom);
                auto dv = dev->allocate(v_bytes, dom);
                if (!dk || !dv) {
                    std::printf("%-8u | %-9s | %9.1f | %9s | %9s | %9s | %8s | ALLOC_FAIL\n",
                                ctx, si::kv_dtype_name(dt), kv_mb, "-", "-", "-", "-");
                    std::fflush(stdout);
                    continue;
                }

                // Encode 256-token pattern once on host and tile into dk/dv
                const std::size_t pat_k_bytes = static_cast<std::size_t>(kPatternTok) * cfg.n_kv_heads * k_str;
                const std::size_t pat_v_bytes = static_cast<std::size_t>(kPatternTok) * cfg.n_kv_heads * v_str;
                std::vector<uint8_t> k_enc(pat_k_bytes), v_enc(pat_v_bytes);
                si::kv_encode_k_heads(dt, k_pat.data(), k_enc.data(), kPatternTok * cfg.n_kv_heads, cfg.head_dim);
                si::kv_encode_v_heads(dt, v_pat.data(), v_enc.data(), kPatternTok * cfg.n_kv_heads, cfg.head_dim);

                // Tile into a 16MB staging chunk for fast H2D copy
                const uint32_t chunk_toks = std::min<uint32_t>(ctx, std::max<uint32_t>(kPatternTok, 4096u));
                const std::size_t chunk_k = static_cast<std::size_t>(chunk_toks) * cfg.n_kv_heads * k_str;
                const std::size_t chunk_v = static_cast<std::size_t>(chunk_toks) * cfg.n_kv_heads * v_str;
                std::vector<uint8_t> ck(chunk_k), cv(chunk_v);
                for (std::size_t off = 0; off < chunk_k; off += pat_k_bytes) {
                    std::memcpy(ck.data() + off, k_enc.data(), std::min(pat_k_bytes, chunk_k - off));
                }
                for (std::size_t off = 0; off < chunk_v; off += pat_v_bytes) {
                    std::memcpy(cv.data() + off, v_enc.data(), std::min(pat_v_bytes, chunk_v - off));
                }
                bool copy_ok = true;
                for (uint32_t t = 0; t < ctx && copy_ok; t += chunk_toks) {
                    const uint32_t n = std::min(chunk_toks, ctx - t);
                    const std::size_t kb = static_cast<std::size_t>(n) * cfg.n_kv_heads * k_str;
                    const std::size_t vb = static_cast<std::size_t>(n) * cfg.n_kv_heads * v_str;
                    const std::size_t ko = static_cast<std::size_t>(t) * cfg.n_kv_heads * k_str;
                    const std::size_t vo = static_cast<std::size_t>(t) * cfg.n_kv_heads * v_str;
                    if (is_cpu) {
                        std::memcpy(static_cast<uint8_t*>((*dk)->host_ptr()) + ko, ck.data(), kb);
                        std::memcpy(static_cast<uint8_t*>((*dv)->host_ptr()) + vo, cv.data(), vb);
                    } else {
                        if (!dev->copy_to_device(**dk, ko, ck.data(), kb).is_ok() ||
                            !dev->copy_to_device(**dv, vo, cv.data(), vb).is_ok()) {
                            copy_ok = false;
                        }
                    }
                }
                if (!copy_ok) {
                    std::printf("%-8u | %-9s | %9.1f | %9s | %9s | %9s | %8s | COPY_FAIL\n",
                                ctx, si::kv_dtype_name(dt), kv_mb, "-", "-", "-", "-");
                    std::fflush(stdout);
                    continue;
                }
                (void)dev->synchronize();

                si::AttentionParams ap{
                    .seq_q = cfg.seq_q,
                    .seq_kv = ctx,
                    .n_heads = cfg.n_heads,
                    .n_kv_heads = cfg.n_kv_heads,
                    .head_dim = cfg.head_dim,
                    .pos_offset = ctx - cfg.seq_q,
                    .scale = scale,
                    .causal = true,
                    .kv_dtype = dt,
                };

                bool run_ok = true;
                for (uint32_t w = 0; w < cfg.warmup && run_ok; ++w) {
                    if (!dev->op_attention(dev->default_stream(), **dq, **dk, **dv, **do_, ap).is_ok()) run_ok = false;
                }
                if (!run_ok || !dev->synchronize().is_ok()) {
                    std::printf("%-8u | %-9s | %9.1f | %9s | %9s | %9s | %8s | RUN_FAIL\n",
                                ctx, si::kv_dtype_name(dt), kv_mb, "-", "-", "-", "-");
                    std::fflush(stdout);
                    continue;
                }

                // Sanity check finite output
                std::vector<float> o_chk(q_host.size());
                if (is_cpu) std::memcpy(o_chk.data(), (*do_)->host_ptr(), o_chk.size() * sizeof(float));
                else (void)dev->copy_from_device(o_chk.data(), **do_, 0, o_chk.size() * sizeof(float));
                bool finite_ok = true;
                for (float x : o_chk) {
                    if (!std::isfinite(x)) { finite_ok = false; break; }
                }

                std::vector<double> samples_ms;
                samples_ms.reserve(cfg.repeats);
                for (uint32_t r = 0; r < cfg.repeats; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (uint32_t b = 0; b < eff_batch; ++b) {
                        (void)dev->op_attention(dev->default_stream(), **dq, **dk, **dv, **do_, ap);
                    }
                    (void)dev->synchronize();
                    const auto t1 = std::chrono::steady_clock::now();
                    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / eff_batch;
                    samples_ms.push_back(ms);
                }

                const double med_ms = percentile(samples_ms, 0.50);
                const double p95_ms = percentile(samples_ms, 0.95);
                const double gbps = (static_cast<double>(tot_bytes) / 1e9) / (med_ms / 1e3);
                if (dt == si::KVDType::F16) f16_med_ms = med_ms;
                const double spd = (f16_med_ms > 0.0) ? (f16_med_ms / med_ms) : 0.0;

                std::printf("%-8u | %-9s | %9.1f | %9.4f | %9.4f | %9.1f | %7.2fx | %s\n",
                            ctx, si::kv_dtype_name(dt), kv_mb, med_ms, p95_ms, gbps, spd,
                            finite_ok ? "OK" : "NONFINITE");
                std::fflush(stdout);
            }
        }
    }
    return 0;
}
