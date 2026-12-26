#include "hal/registry.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <set>

#include "core/log.h"
#include "cpu/cpu_backend.h"

namespace si {

namespace fs = std::filesystem;

std::string format_ops_bitmask(uint64_t ops) {
    struct Entry { uint64_t bit; const char* name; };
    static constexpr Entry kEntries[] = {
        {OpBit::Gemm, "gemm"},
        {OpBit::RmsNorm, "rmsnorm"},
        {OpBit::Rope, "rope"},
        {OpBit::SiluMul, "silu_mul"},
        {OpBit::Softmax, "softmax"},
        {OpBit::Attention, "attn"},
        {OpBit::Add, "add"},
        {OpBit::Copy, "copy"},
        {OpBit::Quantize, "quant"},
        {OpBit::MoeRoute, "moe_route"},
    };
    std::string out;
    for (const auto& e : kEntries) {
        if ((ops & e.bit) != 0) {
            if (!out.empty()) out += ",";
            out += e.name;
        }
    }
    return out.empty() ? "none" : out;
}

std::string format_quants_bitmask(uint64_t quants) {
    struct Entry { uint64_t bit; const char* name; };
    static constexpr Entry kEntries[] = {
        {QuantBit::F32, "f32"},
        {QuantBit::F16, "f16"},
        {QuantBit::BF16, "bf16"},
        {QuantBit::FP8_E4M3, "fp8"},
        {QuantBit::I8, "i8"},
        {QuantBit::MXFP4, "mxfp4"},
        {QuantBit::MXFP8, "mxfp8"},
        {QuantBit::NVFP4, "nvfp4"},
        {QuantBit::NVFP4_SPLIT, "nvfp4_split"},
    };
    std::string out;
    for (const auto& e : kEntries) {
        if ((quants & e.bit) != 0) {
            if (!out.empty()) out += ",";
            out += e.name;
        }
    }
    if ((quants & QuantBit::AllGgml) == QuantBit::AllGgml) {
        if (!out.empty()) out += ",";
        out += "ggml_all(19)";
    } else {
        static constexpr Entry kGgml[] = {
            {QuantBit::Q4_0, "q4_0"}, {QuantBit::Q4_1, "q4_1"},
            {QuantBit::Q5_0, "q5_0"}, {QuantBit::Q5_1, "q5_1"},
            {QuantBit::Q8_0, "q8_0"}, {QuantBit::Q2_K, "q2_k"},
            {QuantBit::Q3_K, "q3_k"}, {QuantBit::Q4_K, "q4_k"},
            {QuantBit::Q5_K, "q5_k"}, {QuantBit::Q6_K, "q6_k"},
            {QuantBit::IQ4_NL, "iq4_nl"}, {QuantBit::IQ4_XS, "iq4_xs"},
            {QuantBit::IQ2_XXS, "iq2_xxs"}, {QuantBit::IQ2_XS, "iq2_xs"},
            {QuantBit::IQ2_S, "iq2_s"}, {QuantBit::IQ3_XXS, "iq3_xxs"},
            {QuantBit::IQ3_S, "iq3_s"}, {QuantBit::IQ1_S, "iq1_s"},
            {QuantBit::IQ1_M, "iq1_m"},
        };
        for (const auto& e : kGgml) {
            if ((quants & e.bit) != 0) {
                if (!out.empty()) out += ",";
                out += e.name;
            }
        }
    }
    return out.empty() ? "none" : out;
}

namespace {

bool is_disabled(const EngineConfig& cfg, const std::string& name) {
    return std::find(cfg.disabled_backends.begin(), cfg.disabled_backends.end(), name) !=
           cfg.disabled_backends.end();
}

std::string get_exe_dir() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "";
    buf[n] = '\0';
    return fs::path(buf).parent_path().string();
}

} // namespace

DeviceRegistry::~DeviceRegistry() {
    devices_.clear();
    // Destroy plugins in reverse load order before closing shared objects.
    for (auto it = plugins_.rbegin(); it != plugins_.rend(); ++it) {
        if (it->backend && it->destroy_fn) {
            it->destroy_fn(it->backend);
        }
        if (it->dl_handle) {
            ::dlclose(it->dl_handle);
        }
    }
    plugins_.clear();
    builtin_cpu_backend_.reset();
}

std::vector<std::string> DeviceRegistry::resolve_search_dirs(const EngineConfig& config) const {
    std::vector<std::string> dirs;
    auto push_unique = [&](const std::string& d) {
        if (d.empty()) return;
        std::error_code ec;
        if (!fs::exists(d, ec) || !fs::is_directory(d, ec)) return;
        const std::string canon = fs::weakly_canonical(d, ec).string();
        if (std::find(dirs.begin(), dirs.end(), canon) == dirs.end()) {
            dirs.push_back(canon);
        }
    };

    for (const auto& d : config.backend_search_dirs) {
        push_unique(d);
    }
    if (const char* env = std::getenv("SMOOTHINFER_BACKENDS_DIR")) {
        push_unique(env);
    }
    if (const char* home = std::getenv("SMOOTHINFER_HOME")) {
        push_unique((fs::path(home) / "backends").string());
    }
    const std::string exe_dir = get_exe_dir();
    if (!exe_dir.empty()) {
        push_unique((fs::path(exe_dir) / "backends").string());
        push_unique((fs::path(exe_dir) / ".." / "backends").string());
        push_unique((fs::path(exe_dir) / ".." / "lib" / "smoothinfer" / "backends").string());
    }
#ifdef SI_DEFAULT_BACKENDS_DIR
    push_unique(SI_DEFAULT_BACKENDS_DIR);
#endif
    push_unique("/usr/local/lib/smoothinfer/backends");
    return dirs;
}

Status DeviceRegistry::load_plugin(const std::string& path, const EngineConfig& config) {
    SI_LOG_DEBUG("Attempting to load backend plugin: %s", path.c_str());

    void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        SI_LOG_WARN("Failed to dlopen %s: %s", path.c_str(), ::dlerror());
        return Status::io_error(std::string("dlopen failed for ") + path);
    }

    auto create_fn = reinterpret_cast<si_create_backend_fn>(::dlsym(handle, "si_create_backend"));
    auto destroy_fn = reinterpret_cast<si_destroy_backend_fn>(::dlsym(handle, "si_destroy_backend"));
    if (!create_fn || !destroy_fn) {
        ::dlclose(handle);
        SI_LOG_WARN("Plugin %s missing si_create_backend / si_destroy_backend symbols", path.c_str());
        return Status::invalid_argument("Missing plugin ABI symbols in " + path);
    }

    uint32_t plugin_abi = 0;
    Backend* backend = create_fn(&plugin_abi);
    if (!backend) {
        ::dlclose(handle);
        return Status::internal("si_create_backend returned nullptr for " + path);
    }

    if (plugin_abi != SI_HAL_ABI_VERSION) {
        destroy_fn(backend);
        ::dlclose(handle);
        SI_LOG_WARN("Plugin %s ABI mismatch (got %u, expected %u)",
                    path.c_str(), plugin_abi, SI_HAL_ABI_VERSION);
        return Status::invalid_argument("ABI version mismatch in " + path);
    }

    const std::string bname = backend->name();
    if (is_disabled(config, bname)) {
        SI_LOG_INFO("Skipping disabled backend '%s'", bname.c_str());
        destroy_fn(backend);
        ::dlclose(handle);
        return Status::ok();
    }

    // Avoid loading duplicate backend plugins from overlapping search paths.
    if (std::find(loaded_backend_names_.begin(), loaded_backend_names_.end(), bname) !=
        loaded_backend_names_.end()) {
        destroy_fn(backend);
        ::dlclose(handle);
        return Status::ok();
    }

    Status init_st = backend->initialize();
    if (!init_st) {
        SI_LOG_INFO("Backend '%s' unavailable: %s", bname.c_str(), init_st.to_string().c_str());
        destroy_fn(backend);
        ::dlclose(handle);
        return Status::ok();
    }

    auto devs = backend->devices();
    SI_LOG_INFO("Loaded backend '%s' v%s (%zu device(s)) from %s",
                bname.c_str(), backend->version().c_str(), devs.size(), path.c_str());

    plugins_.push_back(LoadedPlugin{
        .path = path,
        .dl_handle = handle,
        .backend = backend,
        .destroy_fn = destroy_fn,
    });
    loaded_backend_names_.push_back(bname);
    for (Device* d : devs) {
        devices_.push_back(d);
    }
    return Status::ok();
}

Status DeviceRegistry::discover(const EngineConfig& config) {
    if (config.allow_cpu_vulkan) {
        ::setenv("SMOOTHINFER_VK_ALLOW_CPU", "1", 1);
    }

    // 1. Built-in CPU SIMD backend.
    if (!is_disabled(config, "cpu")) {
        builtin_cpu_backend_ = create_cpu_backend();
        Status st = builtin_cpu_backend_->initialize();
        if (!st) {
            return st;
        }
        loaded_backend_names_.push_back(builtin_cpu_backend_->name());
        for (Device* d : builtin_cpu_backend_->devices()) {
            devices_.push_back(d);
        }
        SI_LOG_INFO("Initialized built-in backend 'cpu' (%zu device(s))",
                    builtin_cpu_backend_->devices().size());
    }

    // 2. Dynamically discovered backend plugins (libsi_*.so).
    const auto dirs = resolve_search_dirs(config);
    std::vector<std::string> candidate_files;
    std::set<std::string> seen_basenames;

    for (const auto& dir : dirs) {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.starts_with("libsi_") && fname.ends_with(".so")) {
                if (seen_basenames.insert(fname).second) {
                    candidate_files.push_back(entry.path().string());
                }
            }
        }
    }

    std::sort(candidate_files.begin(), candidate_files.end());
    for (const auto& file : candidate_files) {
        (void)load_plugin(file, config);
    }

    return Status::ok();
}

Device* DeviceRegistry::find_device(const std::string& id) const noexcept {
    for (Device* d : devices_) {
        if (d->info().id == id) return d;
    }
    return nullptr;
}

std::vector<Device*> DeviceRegistry::devices_by_kind(DeviceKind kind) const {
    std::vector<Device*> out;
    for (Device* d : devices_) {
        if (d->info().kind == kind) out.push_back(d);
    }
    return out;
}

} // namespace si
