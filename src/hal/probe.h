#pragma once

#include "smoothinfer/config.h"
#include "smoothinfer/hal.h"
#include "smoothinfer/status.h"

namespace si {

// Runs lightweight memory-bandwidth and FP32 compute micro-benchmarks on a device
// and populates info.bw_read_gbps, info.bw_write_gbps, and info.tflops_f32.
Status probe_device(Device& device, const ProbeOptions& options = {});

// Probes every device in the slice.
void probe_all_devices(const std::vector<Device*>& devices, const ProbeOptions& options = {});

} // namespace si
