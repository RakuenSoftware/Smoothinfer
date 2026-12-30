# Smoothinfer — Clean-Sheet Heterogeneous LLM Inference Architecture

**Repository:** `https://github.com/RakuenSoftware/Smoothinfer`  
**Language:** C++20/23 (vendor-neutral core + dynamically loaded backend plugins)  
**Design Premise:** Heterogeneous compute across mixed-vendor GPUs, mixed-ISA GPUs, iGPUs, NPUs, and CPUs is the **primary abstraction**, not an afterthought.

---

## 1. Target Hardware Topologies (First-Class From Day 1)

| Topology | Devices Combined in One Engine / Model Run | Interconnect / Memory Model |
|---|---|---|
| **Mixed-ISA AMD** | Instinct MI50 (`gfx906`, 32 GB) + RX 7900 XTX (`gfx1100`, 24 GB) | PCIe + pinned host / P2P where supported; distinct ISAs & per-device kernels |
| **Cross-Vendor Discrete** | RX 7900 XTX (`Vulkan`/`HIP`) + NVIDIA RTX 5080 (`CUDA`, `sm_120`) | PCIe pinned-host double-buffered ring / DMA-BUF |
| **dGPU + iGPU (`.253`)** | NVIDIA RTX 5080 (`CUDA`) + Intel iGPU (`Vulkan`/`SYCL`) + CPU (`AVX-VNNI`) | Discrete GDDR7 + unified DDR5 (zero-copy between Intel iGPU & CPU) |
| **APU + NPU (Local Phoenix)** | AMD Radeon 780M (`gfx1103`, `Vulkan`/`HIP`) + AMD XDNA1 NPU (`amdxdna`, `/dev/accel/accel0`) + CPU (`AVX-512`) | Unified DDR5 + Linux `DMA-BUF` (`AMDXDNA_BO_SHMEM` / `VK_KHR_external_memory_fd`) |
| **Future Intel Core Ultra** | Intel iGPU + Intel NPU (`intel_vpu` / Level Zero NPU) + optional dGPU | Unified RAM + Level Zero / DMA-BUF |

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    API["HTTP / SSE Server (OpenAI /v1/chat/completions, /v1/embeddings + Anthropic /v1/messages)"]
    SCHED["Continuous Batching & Fleet Scheduler (Paged KV, Prefix Cache, Speculative Decode)"]
    LOAD["Zero-Conversion Model Loaders (GGUF mmap + HF Safetensors mmap + Tokenizer/Jinja)"]
    PLAN["Heterogeneous Placement & Cost Planner (VRAM, Bandwidth, TFLOPS, Interconnect Matrix)"]
    EXEC["Heterogeneous DAG Executor (Asymmetric PP, Weighted Hetero-TP, Per-Expert MoE, Role Split)"]
    COMM["Vendor-Agnostic Transfer & Collective Fabric (Zero-Copy / DMA-BUF / P2P / Pinned-Host Ring)"]

    HAL["Pluggable C++23 HAL (Zero Vendor Link Deps in Core)"]

    BVK["libsi_vulkan.so (Universal GPU: 780M, Intel iGPU, 7900XTX, MI50, 5080)"]
    BCU["libsi_cuda.so (Native NVIDIA: sm_75..sm_120 Tensor Cores, FP8/MXFP4)"]
    BHIP["libsi_hip.so (Native AMD: gfx906 MI50, gfx1100/1103 RDNA3, gfx120x)"]
    BXPU["libsi_xpu.so (Native Intel: Level Zero / SYCL / XMX)"]
    BXDNA["libsi_xdna.so (Native AMD XDNA1/2 NPU: /dev/accel/accel0 amdxdna)"]
    BINPU["libsi_intel_npu.so (Native Intel NPU: intel_vpu / L0 Graph)"]
    BCPU["Built-in CPU SIMD (AVX-512 / AVX-VNNI / AVX2+FMA / NEON)"]

    API --> SCHED
    LOAD --> PLAN
    SCHED --> EXEC
    PLAN --> EXEC
    EXEC --> COMM
    EXEC --> HAL
    COMM --> HAL

    HAL --> BVK
    HAL --> BCU
    HAL --> BHIP
    HAL --> BXPU
    HAL --> BXDNA
    HAL --> BINPU
    HAL --> BCPU
```

---

## 3. Core Subsystems

### 3.1 Pluggable Hardware Abstraction Layer (`src/hal/`)

Every physical accelerator is represented uniformly as a `si::Device` belonging to a dynamically loaded `si::Backend` plugin (`$SMOOTHINFER_HOME/backends/libsi_<name>.so`):

- **Device descriptor (`DeviceInfo`):**
  - `id` (e.g. `cuda:0`, `vulkan:0`, `hip:0`, `xdna:0`, `cpu:0`)
  - `kind` (`DiscreteGpu`, `IntegratedGpu`, `Npu`, `Cpu`)
  - `arch` (`sm_120`, `gfx1100`, `gfx906`, `gfx1103`, `xpu_xelp`, `xdna1`, `x86_avx512`, ...)
  - `mem_total_bytes`, `mem_avail_bytes`, `unified_memory` (bool), `coherent_host_group_id` (devices sharing one unified RAM domain get the same group ID so the transfer engine knows copies between them are zero-copy)
  - Measured performance profile (calibrated at startup):
    - `bw_read_gbps` / `bw_write_gbps` (memory bandwidth — governs decode throughput)
    - `tflops_f32`, `tflops_bf16`, `tflops_fp8`, `tflops_int8`, `tflops_w4` (governs prefill throughput)
    - `supported_ops` bitmask & `supported_quants` bitmask
- **Unified Memory Model (`Buffer`):**
  - `MemDomain`: `DeviceLocal`, `UnifiedShared`, `HostPinned`, `DmaBuf`
  - **Linux DMA-BUF zero-copy bridge:** On Phoenix APU (`780M + XDNA1`), `amdxdna` natively supports DMA-BUF (`DRM_IOCTL_PRIME_HANDLE_TO_FD` / `DRM_IOCTL_PRIME_FD_TO_HANDLE`) and Mesa RADV Vulkan supports `VK_KHR_external_memory_fd` (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`).
- **Per-Device Kernel Registry (No Global Family Lock):**
  - Every `Device` resolves its own kernels independently against its own `Backend` + `arch`.

### 3.2 Vendor-Agnostic Transfer & Collective Fabric (`src/comm/`)

Cross-device communication automatically chooses the fastest path for every `(src_device, dst_device)` pair:

1. **Same device:** No-op.
2. **Same `coherent_host_group_id` (e.g., `780M <-> XDNA1 <-> CPU`, or `Intel iGPU <-> CPU`):** Zero-copy pointer / DMA-BUF handoff + lightweight synchronization.
3. **Same vendor with P2P (e.g., `MI50 <-> 7900 XTX` or `2x NVIDIA`):** Direct peer DMA copy / P2P all-reduce.
4. **Cross-vendor discrete (e.g., `7900 XTX <-> RTX 5080`, or `5080 <-> Intel iGPU`):** Double-buffered pinned host staging ring with overlapped DMA transfers and vectorized host reductions.

### 3.3 Heterogeneous Placement Planner & Execution Modes (`src/graph/` & `src/plan/`)

1. **Asymmetric Pipeline Parallelism** (proportional to VRAM & bandwidth)
2. **Weighted Heterogeneous Tensor Parallelism (`Hetero-TP`)**
3. **Heterogeneous MoE Expert Placement (`MoE Router + Multi-Device Expert Pool`)**
4. **Role-Specialized Hybrid & Fleet Execution** (e.g., NPU prefill + iGPU decode, or dGPU main LLM + iGPU/NPU embeddings/drafter)

### 3.4 Zero-Conversion Model Loaders (`src/model/`)

- Direct `mmap` GGUF loader (single-file and sharded) + embedded tokenizer
- Direct `mmap` HuggingFace Safetensors loader + `config.json` / `tokenizer.json` / Jinja templates
- Unified hardware-agnostic model architectures (`src/arch/`)

### 3.5 HTTP/SSE Server (`src/server/`)

- OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`)
- Anthropic (`/v1/messages` native streaming SSE including `thinking` and `tool_use` blocks)
- Operations (`/health`, `/metrics`, `/v1/devices`)

---

## Proposed Post-NVFP4 SmoothQuant & PR #147 Strategy

The [post-NVFP4 SmoothQuant strategy plan](SMOOTHQUANT_STRATEGY.md) and [research evidence ledger](SMOOTHQUANT_RESEARCH.md) separate three post-NVFP4 workstreams: offline SmoothQuant folding for NVFP4 (`W4A4`/`W4A8`), native `S8 × S8 → S32` W8A8 execution on NVIDIA CUDA and Intel CPU/Vulkan/XPU (replacing current SafeTensors F16 inflation), and the independent PR #147 `q8-nvfp4` mixed KV-cache research track. This roadmap is documentation-only and does not change current runtime defaults, HAL ABI, or backend support claims.

The [cross-backend QS implementation proposal](QS_IMPLEMENTATION.md) defines the QS1–QS4 and Auto policies, packed KV execution contract, and the Q4/Q8/FP16 reference matrix. It takes the existing research into backend qualification, with NVFP4 value fidelity as the priority.

---

## 4. Phased Implementation Milestones

### Milestone 0 — Repo Scaffold, Pluggable HAL & Live Local Hardware Discovery
- CMake C++23 project layout + clean `hal.h` backend plugin ABI.
- Built-in CPU SIMD backend (`cpu:0`, AVX-512 / AVX2+FMA / scalar) with core ops (`gemm`, `rmsnorm`, `rope`, `silu_mul`, `softmax`, `attention`, `add`).
- Vulkan compute backend plugin (`libsi_vulkan.so`) with GLSL/SPIR-V shaders and DMA-BUF support.
- AMD XDNA NPU backend plugin (`libsi_xdna.so`) with `/dev/accel/accel*` ioctl discovery, `AMDXDNA_BO_SHMEM`, and DRM PRIME DMA-BUF export/import.
- Transfer fabric foundation + live bandwidth/TFLOPS probes + `smoothinfer --devices` CLI.

### Milestone 1 — Direct GGUF & Safetensors Loaders + Heterogeneous Graph Executor
- Zero-copy `mmap` GGUF + Safetensors loaders and BPE/Unigram tokenizer.
- Heterogeneous DAG executor + Paged KV cache + Asymmetric PP and per-op/per-expert placement.
- End-to-end Llama / Qwen2.5 / Qwen3 (dense & MoE) with parity tests.

### Milestone 2 — OpenAI + Anthropic Streaming Server
- HTTP/1.1 + SSE server, continuous batching, prefix caching, multi-model fleet routing.

### Milestone 3 — Native CUDA Backend & Cross-Vendor Multi-GPU Fabric
- `libsi_cuda.so` (Blackwell `sm_120`..`sm_75`), pipelined collectives, `7900 XTX + 5080` & `MI50 + 7900 XTX` & `.253` (`5080 + Intel iGPU`).

### Milestone 4 — AMD XDNA1/2 NPU Compute Kernels + Native HIP & Intel XPU/NPU Backends
- AIE2 tiled GEMM kernels on `libsi_xdna.so`, native `libsi_hip.so`, `libsi_xpu.so`, `libsi_intel_npu.so`.
