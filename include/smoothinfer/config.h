#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "smoothinfer/qs.h"

namespace si {

struct ProbeOptions {
    bool run_bandwidth_probe = true;
    bool run_compute_probe = true;
    bool use_cache = true;
    bool force_reprobe = false;
    std::string cache_path;  // Empty -> $XDG_CACHE_HOME/smoothinfer/device_profiles.json
    std::size_t bw_probe_bytes = 16ull * 1024ull * 1024ull;  // 16 MiB
    uint32_t gemm_probe_dim = 512;
    uint32_t iterations = 5;
};

struct EngineConfig {
    std::vector<std::string> backend_search_dirs;
    std::vector<std::string> disabled_backends;
    bool allow_cpu_vulkan = false;
    bool verbose = false;
    ProbeOptions probe{};
    QsPolicy qs_policy{};
};

} // namespace si
