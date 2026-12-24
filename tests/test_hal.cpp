#include <cstdio>
#include <iostream>

#include "comm/transfer.h"
#include "hal/probe.h"
#include "hal/registry.h"

#define SI_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                      \
            return 1;                                                               \
        }                                                                           \
    } while (0)

int main() {
    si::DeviceRegistry reg;
    si::Status st = reg.discover();
    SI_CHECK(st.is_ok());
    SI_CHECK(!reg.devices().empty());

    si::Device* cpu = reg.find_device("cpu:0");
    SI_CHECK(cpu != nullptr);
    SI_CHECK(cpu->info().kind == si::DeviceKind::Cpu);
    SI_CHECK(cpu->info().mem_total_bytes > 0);
    SI_CHECK(cpu->info().coherent_host_group_id == 1);
    SI_CHECK((cpu->info().supported_ops & si::OpBit::CoreM0) == si::OpBit::CoreM0);

    // Same-device transfer path check.
    SI_CHECK(si::TransferEngine::select_path(*cpu, *cpu) == si::TransferPath::SameDevice);

    // Lightweight probe check on CPU.
    si::ProbeOptions po{};
    po.bw_probe_bytes = 1024 * 1024;
    po.gemm_probe_dim = 64;
    po.iterations = 2;
    SI_CHECK(si::probe_device(*cpu, po).is_ok());
    SI_CHECK(cpu->info().bw_read_gbps > 0.0);
    SI_CHECK(cpu->info().tflops_f32 > 0.0);

    std::cout << "Discovered " << reg.devices().size() << " device(s):";
    for (const auto* d : reg.devices()) {
        std::cout << " " << d->info().id << "(" << d->info().arch << ")";
    }
    std::cout << "\nPASS test_hal\n";
    return 0;
}
