#pragma once

#include <memory>
#include <string>
#include <vector>

#include "smoothinfer/config.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

struct LoadedPlugin {
    std::string path;
    void* dl_handle = nullptr;
    Backend* backend = nullptr;
    si_destroy_backend_fn destroy_fn = nullptr;
};

class DeviceRegistry {
public:
    DeviceRegistry() = default;
    ~DeviceRegistry();

    DeviceRegistry(const DeviceRegistry&) = delete;
    DeviceRegistry& operator=(const DeviceRegistry&) = delete;

    // Discovers built-in CPU backend and dynamically loads libsi_*.so plugins.
    Status discover(const EngineConfig& config = {});

    const std::vector<Device*>& devices() const noexcept { return devices_; }
    Device* find_device(const std::string& id) const noexcept;
    std::vector<Device*> devices_by_kind(DeviceKind kind) const;

    const std::vector<std::string>& loaded_backends() const noexcept { return loaded_backend_names_; }

private:
    Status load_plugin(const std::string& path, const EngineConfig& config);
    std::vector<std::string> resolve_search_dirs(const EngineConfig& config) const;

    std::unique_ptr<Backend> builtin_cpu_backend_;
    std::vector<LoadedPlugin> plugins_;
    std::vector<std::string> loaded_backend_names_;
    std::vector<Device*> devices_;
};

} // namespace si
