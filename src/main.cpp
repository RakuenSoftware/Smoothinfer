#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "comm/transfer.h"
#include "core/log.h"
#include "hal/probe.h"
#include "hal/registry.h"
#include "smoothinfer/config.h"
#include "smoothinfer/hal.h"

namespace {

std::string format_bytes_gib(uint64_t bytes) {
    char buf[32];
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    std::snprintf(buf, sizeof(buf), "%.1f GiB", gib);
    return buf;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out += c; break;
        }
    }
    return out;
}

void print_usage() {
    std::cout
        << "Smoothinfer " << SI_VERSION_STRING << " — Heterogeneous LLM Inference Engine\n\n"
        << "Usage:\n"
        << "  smoothinfer --devices [options]\n"
        << "  smoothinfer --version\n"
        << "  smoothinfer --help\n\n"
        << "Options:\n"
        << "  --devices             Discover and display heterogeneous compute topology\n"
        << "  --json                Output device topology as JSON (with --devices)\n"
        << "  --no-probe            Skip live memory-bandwidth & GEMM calibration probes\n"
        << "  --backends-dir <dir>  Additional search directory for libsi_*.so plugins\n"
        << "  --disable <backend>   Disable a backend by name (cpu, vulkan, xdna, ...)\n"
        << "  --allow-cpu-vulkan    Include software Vulkan devices (e.g. llvmpipe)\n"
        << "  -v, --verbose         Enable verbose debug logging\n";
}

void print_devices_json(const si::DeviceRegistry& reg) {
    const auto& devs = reg.devices();
    std::cout << "{\n  \"version\": \"" << SI_VERSION_STRING << "\",\n  \"devices\": [\n";
    for (std::size_t i = 0; i < devs.size(); ++i) {
        const auto& d = devs[i]->info();
        std::cout << "    {\n"
                  << "      \"id\": \"" << json_escape(d.id) << "\",\n"
                  << "      \"backend\": \"" << json_escape(d.backend_name) << "\",\n"
                  << "      \"kind\": \"" << si::device_kind_name(d.kind) << "\",\n"
                  << "      \"name\": \"" << json_escape(d.name) << "\",\n"
                  << "      \"vendor\": \"" << json_escape(d.vendor) << "\",\n"
                  << "      \"arch\": \"" << json_escape(d.arch) << "\",\n"
                  << "      \"mem_total_bytes\": " << d.mem_total_bytes << ",\n"
                  << "      \"mem_avail_bytes\": " << d.mem_avail_bytes << ",\n"
                  << "      \"unified_memory\": " << (d.unified_memory ? "true" : "false") << ",\n"
                  << "      \"supports_dmabuf\": " << (d.supports_dmabuf ? "true" : "false") << ",\n"
                  << "      \"coherent_host_group_id\": " << d.coherent_host_group_id << ",\n"
                  << "      \"compute_units\": " << d.compute_units << ",\n"
                  << "      \"clock_mhz\": " << d.clock_mhz << ",\n"
                  << "      \"bw_read_gbps\": " << std::fixed << std::setprecision(2) << d.bw_read_gbps << ",\n"
                  << "      \"tflops_f32\": " << std::fixed << std::setprecision(3) << d.tflops_f32 << ",\n"
                  << "      \"tflops_int8\": " << std::fixed << std::setprecision(2) << d.tflops_int8 << ",\n"
                  << "      \"supported_ops\": \"" << si::format_ops_bitmask(d.supported_ops) << "\",\n"
                  << "      \"supported_quants\": \"" << si::format_quants_bitmask(d.supported_quants) << "\",\n"
                  << "      \"extra_info\": \"" << json_escape(d.extra_info) << "\"\n"
                  << "    }" << (i + 1 < devs.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n  \"interconnect\": [\n";
    bool first = true;
    for (std::size_t i = 0; i < devs.size(); ++i) {
        for (std::size_t j = i + 1; j < devs.size(); ++j) {
            if (!first) std::cout << ",\n";
            first = false;
            const auto path = si::TransferEngine::select_path(*devs[i], *devs[j]);
            std::cout << "    {\"src\": \"" << json_escape(devs[i]->info().id)
                      << "\", \"dst\": \"" << json_escape(devs[j]->info().id)
                      << "\", \"path\": \"" << si::transfer_path_name(path) << "\"}";
        }
    }
    std::cout << "\n  ]\n}\n";
}

void print_devices_table(const si::DeviceRegistry& reg, bool probed) {
    const auto& devs = reg.devices();
    std::cout << "Smoothinfer " << SI_VERSION_STRING << " — Heterogeneous Device Inventory\n";
    std::cout << "Loaded backends:";
    for (const auto& b : reg.loaded_backends()) {
        std::cout << " " << b;
    }
    std::cout << "\n\n";

    std::cout << std::left
              << std::setw(11) << "ID"
              << std::setw(6)  << "Kind"
              << std::setw(12) << "Arch"
              << std::setw(11) << "Memory"
              << std::setw(9)  << "Domain"
              << std::setw(7)  << "Grp"
              << std::setw(12) << "BW(GB/s)"
              << std::setw(12) << "Compute"
              << "Name\n";
    std::cout << std::string(112, '-') << "\n";

    for (const si::Device* dev : devs) {
        const auto& d = dev->info();
        std::ostringstream bw_ss;
        if (probed && d.bw_read_gbps > 0.0) {
            bw_ss << std::fixed << std::setprecision(1) << d.bw_read_gbps;
        } else {
            bw_ss << "-";
        }

        std::ostringstream comp_ss;
        if (d.tflops_f32 > 0.0) {
            comp_ss << std::fixed << std::setprecision(2) << d.tflops_f32 << " TF32";
        } else if (d.tflops_int8 > 0.0) {
            comp_ss << std::fixed << std::setprecision(1) << d.tflops_int8 << " TOPS";
        } else {
            comp_ss << "-";
        }

        const std::string domain_str = d.unified_memory ? (d.supports_dmabuf ? "UMA+DMA" : "UMA")
                                                        : (d.supports_dmabuf ? "VRAM+DMA" : "VRAM");
        const std::string grp_str = d.coherent_host_group_id > 0
                                        ? ("G" + std::to_string(d.coherent_host_group_id))
                                        : "-";

        std::cout << std::left
                  << std::setw(11) << d.id
                  << std::setw(6)  << si::device_kind_name(d.kind)
                  << std::setw(12) << d.arch
                  << std::setw(11) << format_bytes_gib(d.mem_total_bytes)
                  << std::setw(9)  << domain_str
                  << std::setw(7)  << grp_str
                  << std::setw(12) << bw_ss.str()
                  << std::setw(12) << comp_ss.str()
                  << d.name << "\n";
    }

    std::cout << "\nDevice Details:\n";
    for (const si::Device* dev : devs) {
        const auto& d = dev->info();
        std::cout << "  [" << d.id << "] " << d.extra_info << "\n"
                  << "           ops=" << si::format_ops_bitmask(d.supported_ops)
                  << "  dtypes=" << si::format_quants_bitmask(d.supported_quants) << "\n";
    }

    // Zero-copy coherent host groups
    std::map<uint32_t, std::vector<std::string>> groups;
    for (const si::Device* dev : devs) {
        if (dev->info().coherent_host_group_id > 0) {
            groups[dev->info().coherent_host_group_id].push_back(dev->info().id);
        }
    }
    if (!groups.empty()) {
        std::cout << "\nCoherent Zero-Copy Memory Groups:\n";
        for (const auto& [gid, members] : groups) {
            std::cout << "  Group G" << gid << ": ";
            for (std::size_t i = 0; i < members.size(); ++i) {
                if (i > 0) std::cout << " <-> ";
                std::cout << members[i];
            }
            std::cout << "\n";
        }
    }

    // Interconnect matrix
    if (devs.size() > 1) {
        std::cout << "\nInterconnect Transfer Matrix:\n";
        for (std::size_t i = 0; i < devs.size(); ++i) {
            for (std::size_t j = i + 1; j < devs.size(); ++j) {
                const auto path = si::TransferEngine::select_path(*devs[i], *devs[j]);
                std::cout << "  " << std::left << std::setw(10) << devs[i]->info().id
                          << " <-> " << std::setw(10) << devs[j]->info().id
                          << " : " << si::transfer_path_name(path) << "\n";
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool show_devices = false;
    bool json_output = false;
    bool run_probe = true;
    si::EngineConfig config{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--version") {
            std::cout << "smoothinfer " << SI_VERSION_STRING << "\n";
            return 0;
        }
        if (arg == "--devices") {
            show_devices = true;
        } else if (arg == "--json") {
            json_output = true;
        } else if (arg == "--no-probe") {
            run_probe = false;
        } else if (arg == "--allow-cpu-vulkan") {
            config.allow_cpu_vulkan = true;
        } else if (arg == "-v" || arg == "--verbose") {
            config.verbose = true;
            si::set_log_level(si::LogLevel::Debug);
        } else if (arg == "--backends-dir" && i + 1 < argc) {
            config.backend_search_dirs.push_back(argv[++i]);
        } else if (arg == "--disable" && i + 1 < argc) {
            config.disabled_backends.push_back(argv[++i]);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage();
            return 2;
        }
    }

    if (!show_devices) {
        print_usage();
        return 0;
    }

    si::DeviceRegistry registry;
    si::Status st = registry.discover(config);
    if (!st) {
        std::cerr << "Device discovery failed: " << st.to_string() << "\n";
        return 1;
    }

    if (run_probe) {
        si::probe_all_devices(registry.devices(), config.probe);
    }

    if (json_output) {
        print_devices_json(registry);
    } else {
        print_devices_table(registry, run_probe);
    }
    return 0;
}
