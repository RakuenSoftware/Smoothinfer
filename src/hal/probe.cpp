#include "hal/probe.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <vector>

#include "core/json.h"
#include "core/log.h"
#include "core/timer.h"

namespace si {

namespace {

namespace fs = std::filesystem;

struct CachedProfile {
    double bw_read_gbps = 0.0;
    double bw_write_gbps = 0.0;
    double tflops_f32 = 0.0;
};

std::string resolve_cache_path(const ProbeOptions& opts) {
    if (!opts.cache_path.empty()) return opts.cache_path;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0]) {
        return (fs::path(xdg) / "smoothinfer" / "device_profiles.json").string();
    }
    if (const char* home = std::getenv("HOME"); home && home[0]) {
        return (fs::path(home) / ".cache" / "smoothinfer" / "device_profiles.json").string();
    }
    return "";
}

std::string profile_key(const DeviceInfo& d) {
    return d.id + "|" + d.arch + "|" + d.name;
}

std::map<std::string, CachedProfile> load_profile_cache(const std::string& path) {
    std::map<std::string, CachedProfile> out;
    if (path.empty()) return out;
    std::ifstream f(path);
    if (!f) return out;
    std::ostringstream ss;
    ss << f.rdbuf();
    auto j = parse_json(ss.str());
    if (!j || !j->is_object()) return out;
    for (const auto& [k, v] : j->as_object()) {
        if (!v.is_object()) continue;
        CachedProfile cp;
        if (const auto* r = v.find("bw_read_gbps")) cp.bw_read_gbps = r->as_double();
        if (const auto* w = v.find("bw_write_gbps")) cp.bw_write_gbps = w->as_double();
        if (const auto* t = v.find("tflops_f32")) cp.tflops_f32 = t->as_double();
        out.emplace(k, cp);
    }
    return out;
}

void save_profile_cache(const std::string& path, const std::map<std::string, CachedProfile>& cache) {
    if (path.empty()) return;
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    std::ofstream f(path);
    if (!f) return;
    f << "{\n";
    bool first = true;
    for (const auto& [k, v] : cache) {
        if (!first) f << ",\n";
        first = false;
        f << "  \"" << k << "\": {"
          << "\"bw_read_gbps\": " << std::fixed << std::setprecision(2) << v.bw_read_gbps
          << ", \"bw_write_gbps\": " << std::fixed << std::setprecision(2) << v.bw_write_gbps
          << ", \"tflops_f32\": " << std::fixed << std::setprecision(4) << v.tflops_f32 << "}";
    }
    f << "\n}\n";
}

} // namespace

Status probe_device(Device& device, const ProbeOptions& options) {
    DeviceInfo& info = device.mutable_info();

    // 1. Streaming memory bandwidth probe using op_add (2 reads + 1 write = 3 * bytes)
    //    when the device supports OpBit::Add, otherwise host<->device copy bandwidth.
    if (options.run_bandwidth_probe && options.bw_probe_bytes >= 4096) {
        const std::size_t bytes = (options.bw_probe_bytes / sizeof(float)) * sizeof(float);
        const uint32_t count = static_cast<uint32_t>(bytes / sizeof(float));

        if ((info.supported_ops & OpBit::Add) != 0) {
            auto a_or = device.allocate(bytes, MemDomain::DeviceLocal);
            auto b_or = device.allocate(bytes, MemDomain::DeviceLocal);
            auto y_or = device.allocate(bytes, MemDomain::DeviceLocal);
            if (a_or && b_or && y_or) {
                std::vector<float> init(count, 1.0f);
                (void)device.copy_to_device(**a_or, 0, init.data(), bytes);
                (void)device.copy_to_device(**b_or, 0, init.data(), bytes);

                AddParams params{.count = count};
                // Warmup
                Status st = device.op_add(device.default_stream(), **a_or, **b_or, **y_or, params);
                if (st && device.synchronize()) {
                    double best_sec = 1e9;
                    const uint32_t iters = std::max<uint32_t>(1, options.iterations);
                    for (uint32_t i = 0; i < iters; ++i) {
                        Timer t;
                        st = device.op_add(device.default_stream(), **a_or, **b_or, **y_or, params);
                        if (!st || !device.synchronize()) break;
                        best_sec = std::min(best_sec, t.elapsed_seconds());
                    }
                    if (best_sec > 0.0 && best_sec < 1e8) {
                        // 2 * bytes read + 1 * bytes written = 3 * bytes total traffic.
                        const double total_gb = (3.0 * static_cast<double>(bytes)) / 1e9;
                        const double total_gbps = total_gb / best_sec;
                        info.bw_read_gbps = total_gbps;
                        info.bw_write_gbps = total_gbps / 3.0;
                    }
                }
            }
        } else {
            // Device without Add kernel (e.g. NPU skeleton): measure host-to-buffer / buffer-to-host copy.
            auto buf_or = device.allocate(bytes, MemDomain::UnifiedShared);
            if (buf_or) {
                std::vector<uint8_t> host(bytes, 0x5A);
                double best_write = 1e9;
                double best_read = 1e9;
                const uint32_t iters = std::max<uint32_t>(1, options.iterations);
                for (uint32_t i = 0; i < iters; ++i) {
                    Timer tw;
                    if (device.copy_to_device(**buf_or, 0, host.data(), bytes)) {
                        best_write = std::min(best_write, tw.elapsed_seconds());
                    }
                    Timer tr;
                    if (device.copy_from_device(host.data(), **buf_or, 0, bytes)) {
                        best_read = std::min(best_read, tr.elapsed_seconds());
                    }
                }
                const double gb = static_cast<double>(bytes) / 1e9;
                if (best_read > 0.0 && best_read < 1e8) info.bw_read_gbps = gb / best_read;
                if (best_write > 0.0 && best_write < 1e8) info.bw_write_gbps = gb / best_write;
            }
        }
    }

    // 2. GEMM throughput probe (uses F16 weights on GPU/NPU when supported to reflect WMMA/Tensor Core peak).
    if (options.run_compute_probe && (info.supported_ops & OpBit::Gemm) != 0) {
        const uint32_t dim = std::max<uint32_t>(64, options.gemm_probe_dim);
        const std::size_t elems = static_cast<std::size_t>(dim) * dim;
        const std::size_t bytes = elems * sizeof(float);
        const bool probe_f16_b = (info.kind != DeviceKind::Cpu) && ((info.supported_quants & QuantBit::F16) != 0);
        const std::size_t b_bytes = probe_f16_b ? (elems * sizeof(uint16_t)) : bytes;

        auto a_or = device.allocate(bytes, MemDomain::DeviceLocal);
        auto b_or = device.allocate(b_bytes, MemDomain::DeviceLocal);
        auto c_or = device.allocate(bytes, MemDomain::DeviceLocal);
        if (a_or && b_or && c_or) {
            std::vector<float> init(elems, 0.01f);
            (void)device.copy_to_device(**a_or, 0, init.data(), bytes);
            if (probe_f16_b) {
                std::vector<uint16_t> init_f16(elems, 0x211Fu); // ~0.01f in FP16
                (void)device.copy_to_device(**b_or, 0, init_f16.data(), b_bytes);
            } else {
                (void)device.copy_to_device(**b_or, 0, init.data(), bytes);
            }

            GemmParams params{
                .M = dim,
                .N = dim,
                .K = dim,
                .trans_b = true,
                .alpha = 1.0f,
                .beta = 0.0f,
                .dtype = DType::F32,
                .b_dtype = probe_f16_b ? DType::F16 : DType::F32,
            };

            Status st = device.op_gemm(device.default_stream(), **a_or, **b_or, **c_or, params);
            if (st && device.synchronize()) {
                double best_sec = 1e9;
                const uint32_t iters = std::max<uint32_t>(1, options.iterations);
                for (uint32_t i = 0; i < iters; ++i) {
                    Timer t;
                    st = device.op_gemm(device.default_stream(), **a_or, **b_or, **c_or, params);
                    if (!st || !device.synchronize()) break;
                    best_sec = std::min(best_sec, t.elapsed_seconds());
                }
                if (best_sec > 0.0 && best_sec < 1e8) {
                    const double flops = 2.0 * dim * dim * dim;
                    info.tflops_f32 = (flops / best_sec) / 1e12;
                }
            }
        }
    }

    SI_LOG_DEBUG("Probed %s: bw_read=%.1f GB/s, tflops_f32=%.3f",
                 info.id.c_str(), info.bw_read_gbps, info.tflops_f32);
    return Status::ok();
}

void probe_all_devices(const std::vector<Device*>& devices, const ProbeOptions& options) {
    const std::string cpath = options.use_cache ? resolve_cache_path(options) : "";
    auto cache = (options.use_cache && !options.force_reprobe)
                     ? load_profile_cache(cpath)
                     : std::map<std::string, CachedProfile>{};
    bool dirty = false;

    for (Device* d : devices) {
        if (!d) continue;
        const std::string key = profile_key(d->info());
        if (options.use_cache && !options.force_reprobe) {
            if (auto it = cache.find(key); it != cache.end() && it->second.bw_read_gbps > 0.0) {
                d->mutable_info().bw_read_gbps = it->second.bw_read_gbps;
                d->mutable_info().bw_write_gbps = it->second.bw_write_gbps;
                d->mutable_info().tflops_f32 = it->second.tflops_f32;
                SI_LOG_DEBUG("Loaded cached profile for %s (bw=%.1f GB/s)",
                             d->info().id.c_str(), it->second.bw_read_gbps);
                continue;
            }
        }
        (void)probe_device(*d, options);
        if (options.use_cache) {
            cache[key] = CachedProfile{
                .bw_read_gbps = d->info().bw_read_gbps,
                .bw_write_gbps = d->info().bw_write_gbps,
                .tflops_f32 = d->info().tflops_f32,
            };
            dirty = true;
        }
    }

    if (dirty && options.use_cache) {
        save_profile_cache(cpath, cache);
    }
}

} // namespace si
