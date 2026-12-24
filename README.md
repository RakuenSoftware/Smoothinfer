# Smoothinfer

Clean-sheet C++23 heterogeneous LLM inference engine designed from day one to run across mixed-vendor GPUs, mixed-ISA GPUs, integrated GPUs, NPUs, and CPUs in one unified runtime.

## Target Hardware Topologies

- **Mixed-ISA AMD:** Instinct MI50 (`gfx906`) + RX 7900 XTX (`gfx1100`)
- **Cross-Vendor Discrete:** RX 7900 XTX (`Vulkan`/`HIP`) + NVIDIA RTX 5080 (`CUDA`)
- **dGPU + iGPU + CPU:** NVIDIA RTX 5080 (`CUDA`) + Intel iGPU (`Vulkan`/`XPU`) + CPU SIMD
- **APU + NPU + CPU:** AMD Radeon 780M (`Vulkan`/`HIP`) + AMD XDNA1/2 NPU (`amdxdna`) + CPU (`AVX-512`)

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design specification and milestone roadmap.

## Quick Start

```bash
cmake --preset default
cmake --build --preset default
ctest --preset default
./build/smoothinfer --devices
```

### Build Options

| Option | Default | Description |
|---|---|---|
| `SI_WITH_VULKAN` | `AUTO` | Build the Vulkan compute backend plugin (`libsi_vulkan.so`) |
| `SI_WITH_XDNA` | `AUTO` | Build the AMD XDNA NPU backend plugin (`libsi_xdna.so`) |
| `SI_BUILD_TESTS` | `ON` | Build the CTest verification suite |
