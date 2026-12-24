# Smoothinfer Backends & Deployment Topologies

Smoothinfer's core binary (`smoothinfer`) links against **zero** GPU or NPU vendor libraries. All hardware backends are discovered and loaded dynamically at runtime from `backends/libsi_<name>.so` (override with `SMOOTHINFER_BACKENDS_DIR`).

## Backend Plugins

| Plugin | Device ID | Target Hardware | Build Flag | Zero-Copy / Interconnect |
|---|---|---|---|---|
| Built-in CPU | `cpu:0` | x86-64 AVX-512 / AVX2+FMA / scalar | Always on | Unified host group `G1` |
| `libsi_vulkan.so` | `vulkan:N` | Universal GPU: Radeon 780M, Intel iGPU, RX 7900 XTX, MI50, RTX 5080 | `-DSI_WITH_VULKAN=AUTO` | `DMA-BUF` + Unified `G1` on iGPUs |
| `libsi_cuda.so` | `cuda:N` | NVIDIA Turing..Blackwell (`sm_75`..`sm_120`, RTX 5080) | `-DSI_WITH_CUDA=AUTO` | Direct NVLink/PCIe P2P + pinned host ring |
| `libsi_hip.so` | `hip:N` | Mixed-ISA AMD: MI50 (`gfx906`), 7900 XTX (`gfx1100`), 780M (`gfx1103`), RDNA4 (`gfx1201`) | `-DSI_WITH_HIP=AUTO` | Direct P2P + Unified `G1` on APUs |
| `libsi_xpu.so` | `xpu:N` | Intel iGPU & Arc dGPU via oneAPI SYCL (`icpx`) | `-DSI_WITH_XPU=AUTO` | USM shared `G1` on Intel iGPU |
| `libsi_xdna.so` | `xdna:N` | AMD Phoenix/Strix XDNA1/2 NPU (`/dev/accel/accel*`, `amdxdna`) | `-DSI_WITH_XDNA=AUTO` | `AMDXDNA_BO_SHMEM` + `DMA-BUF` (`G1`) |
| `libsi_intel_npu.so` | `intel_npu:N` | Intel Core Ultra NPU (`/dev/accel/accel*`, `intel_vpu`) | `-DSI_WITH_INTEL_NPU=AUTO` | `DRM_IVPU_BO` + `DMA-BUF` (`G1`) |

---

## Target Heterogeneous Topologies

### 1. Local AMD Phoenix APU (Radeon 780M + XDNA1 NPU + AVX-512 CPU)
```bash
cmake --preset default && cmake --build --preset default
./build/smoothinfer --devices
# Hybrid NPU prefill (zero-copy DMA-BUF shared weights) + Radeon 780M decode:
./build/smoothinfer --serve --model model.gguf --npu-hybrid --npu-prefill-thresh 4 --port 8080
# Asymmetric PP or Weighted Hetero-TP across 780M + CPU:
./build/smoothinfer --serve --model model.gguf --devices-use vulkan:0,cpu:0 --split 0.75,0.25 --tp
```

### 2. Mixed-ISA AMD (Instinct MI50 `gfx906` + RX 7900 XTX `gfx1100`)
```bash
cmake --preset hip-mi50-7900xtx && cmake --build --preset hip-mi50-7900xtx
./build-hip/smoothinfer --serve --model 70b-q4.gguf --devices-use hip:0,hip:1 --split 0.55,0.45
```

### 3. Cross-Vendor Discrete (RX 7900 XTX + NVIDIA RTX 5080)
```bash
cmake --preset cuda-blackwell && cmake --build --preset cuda-blackwell
./build-cuda/smoothinfer --serve --model 70b-q4.gguf --devices-use vulkan:0,cuda:0 --split 0.6,0.4
```

### 4. RTX 5080 + Intel iGPU + CPU (`.253` Hybrid / Fleet)
```bash
cmake --preset cuda-blackwell && cmake --build --preset cuda-blackwell
# Serve main chat LLM on RTX 5080 + embeddings concurrently on Intel iGPU:
./build-cuda/smoothinfer --serve \
  --model main-llm.gguf --devices-use cuda:0 \
  --embed-model embed.gguf --embed-devices vulkan:0 \
  --port 8080
```
