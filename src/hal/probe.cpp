#include "hal/probe.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/log.h"
#include "core/timer.h"

namespace si {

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

    // 2. FP32 GEMM throughput probe.
    if (options.run_compute_probe && (info.supported_ops & OpBit::Gemm) != 0) {
        const uint32_t dim = std::max<uint32_t>(64, options.gemm_probe_dim);
        const std::size_t elems = static_cast<std::size_t>(dim) * dim;
        const std::size_t bytes = elems * sizeof(float);

        auto a_or = device.allocate(bytes, MemDomain::DeviceLocal);
        auto b_or = device.allocate(bytes, MemDomain::DeviceLocal);
        auto c_or = device.allocate(bytes, MemDomain::DeviceLocal);
        if (a_or && b_or && c_or) {
            std::vector<float> init(elems, 0.01f);
            (void)device.copy_to_device(**a_or, 0, init.data(), bytes);
            (void)device.copy_to_device(**b_or, 0, init.data(), bytes);

            GemmParams params{
                .M = dim,
                .N = dim,
                .K = dim,
                .trans_b = true,
                .alpha = 1.0f,
                .beta = 0.0f,
                .dtype = DType::F32,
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
    for (Device* d : devices) {
        if (d) (void)probe_device(*d, options);
    }
}

} // namespace si
