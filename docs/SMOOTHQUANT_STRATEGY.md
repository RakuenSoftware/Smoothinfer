# Post-NVFP4 SmoothQuant & PR #147 Strategy Plan

> **Status:** Proposed post-NVFP4 engineering roadmap and architectural blueprint. **No runtime behavior, HAL ABI, CLI defaults, or backend support claims change in this document.**
>
> **Repository baseline:** `origin/main` at `e5ffdf1` (merge PR #150: `perf(cuda): prewarm rectangular Blackwell NVFP4 TC shapes at init`); PR #147 audited at `d1cdf3d6` (open, unmerged, docs-only).
>
> **Companion evidence ledger:** [SMOOTHQUANT_RESEARCH.md](SMOOTHQUANT_RESEARCH.md) — Complete source-backed audit of PR #147, NVIDIA/Intel/AMD backend execution paths, SmoothQuant mathematics, calibration artifacts, and validation gates.

---

## 1. Executive Summary & Verified Baseline (`origin/main` @ `e5ffdf1`)

A direct audit of `origin/main` (`e5ffdf1`) and PR #147 (`d1cdf3d6`) reveals the exact foundation the active NVIDIA/Intel NVFP4 workstream is building on — and exposes why "moving onto SmoothQuant after NVFP4" must be structured as **three separate, ordered tracks** rather than one conflated effort:

| Domain | Verified state on `origin/main` (`e5ffdf1`) | Strategic implication |
|---|---|---|
| **NVIDIA CUDA NVFP4 (`sm_120+`)** | **Prefill & MoE are already true `W4A4`:** On-device FP32/FP16 → block-16 E2M1 + swizzled UE4M3 activation quantization (`backends/common/ggml_gpu_kernels.h:5372–5535`) feeding `cuBLASLt` `CUDA_R_4F_E2M1` (`backends/cuda/cuda_gemm.cu:193–363`, `M>=3` planar / `M>=32` generic) and `sm_120a` `m16n8k64` MoE MMA (`qwen4_gpu_kernels.h:13975–14685`). **Decode (`M=1..2`) is `W4A16/F32`** coalesced GEMV. | Offline SmoothQuant folding `(X diag(s)^-1)(diag(s) W)` directly targets a real `W4A4` activation-quantization bottleneck on Blackwell prefill/MoE with **zero runtime kernel changes**, provided prefill (`W4A4`) and forced decode (`W4A16`) are measured separately. |
| **Intel CPU NVFP4 (14700K P+E)** | **Tiled prefill is already true `W4A8` (`Q8_1 × NVFP4`):** Zero-alloc 4×4 VNNI/AVX2 tiled GEMM (`backends/cpu/cpu_gemm_quant.cpp:427–430`) + PR #148 `reuse_a_preq` caching (`d067c2c`). **Decode (`M=1`) is `W4A32`** streaming F32 (`:895–897`). | Offline SmoothQuant folding can also reduce `Q8_1` activation outlier distortion during CPU tiled prefill; again, prefill (`W4A8`) and decode (`W4A32`) must be measured separately. |
| **Intel GPU NVFP4 (Vulkan & XPU)** | **All phases are `W4A16/F32`:** Vulkan runs coalesced Wave32 NVFP4 GEMV / multi-row / MoE shaders (`vulkan_gemm_moe.cpp:60–248, 491`, Gen12-tuned in PR #144); XPU decodes NVFP4 to float (`xpu_backend.cpp:921–946`). | Smoothing does not remove activation rounding here; verify non-inferiority on Vulkan/XPU decode before endorsing any folded NVFP4 artifact. |
| **SmoothQuant / vLLM W8A8 checkpoints** | **Format compatibility only (F16 inflation):** `src/model/safetensors.cpp:1115–1172` converts `I8` weights to `F16(q * weight_scale)` and drops `input_scale` / `activation_scale` (`:158–173, 1905–1934`). Even inside mixed `config_groups` checkpoints (`:2395`, e.g., W8A8 attention + NVFP4 MLP/MoE), W8A8 layers inflate to F16. Real `S8×S8→S32` compute currently exists **only for GGML `Q8_0 × Q8_1`** (CUDA S8 MMA, CPU VNNI `dpbusd`, Vulkan `dotPacked4x8EXT`); plain `DType::I8` casts to float on CUDA, CPU, Vulkan, XPU, and HIP; Intel NPU is `OpBit::Copy`-only. | Native W8A8 execution requires preserving signed `I8` weights + per-channel/scalar `weight_scale` + activation scale policy through SafeTensors → slicing → `WeightBuf` → HAL ABI v7 → dedicated `S8×S8→S32` kernels on CUDA, Intel CPU VNNI, and Intel Vulkan (first) / XPU (second). |
| **PR #147 (`q8-nvfp4` mixed KV cache)** | **Open, unmerged, docs-only (`d1cdf3d6`, +244 lines).** Proposes signed INT8 keys + E2M1/E4M3FN NVFP4 values, direct packed attention with zero expanded float history, and optional post-RoPE K/Q diagonal equalization (`T03`/`X03`/`X10`). Meanwhile `origin/main` already ships symmetric `KVDType::I8` and `KVDType::NVFP4` (including `sm_80+` INT8 Tensor Core FA2 in `cuda_attn_dflash.cu:318`). | Keep PR #147 decoupled from weight SmoothQuant. Run its `M0`–`M2` CPU oracle and K/Q equalization + `X05` Four-Over-Six ablations before freezing any KV binary format or wiring HAL/GPU changes (`M3`–`M5`). |

---

## 2. Three-Track Architecture Separation

To prevent conflating weight quantization, activation quantization, backend drift, and KV-cache error:

1. **Track 1 — Offline SmoothQuant Folding for NVFP4 (`W4A4` Blackwell / `W4A8` Intel CPU):**
   - Training-free reparameterization folded offline into `RMSNorm/LayerNorm` + consumer linear weights *before* NVFP4 packing.
   - Zero runtime kernel changes; falsifiable via fast Go/No-Go experiment once a strict two-checkpoint KLD + forced-decode harness exists.
2. **Track 2 — Native W8A8 SmoothQuant Linear Execution (NVIDIA CUDA + Intel CPU VNNI + Intel Vulkan/XPU):**
   - True `S8 × S8 → S32` execution with row/column float epilogues for standalone W8A8 checkpoints (`compressed-tensors` `int-quantized` / vLLM / SmoothQuant) **and** W8A8 attention layers inside mixed W8A8+NVFP4 checkpoints.
   - Reuses NVFP4's proven runtime plumbing (`upload_quantized_weight`, `reuse_a_preq`, plan caching, stream scratch) without reusing NVFP4 numeric/swizzle layouts.
3. **Track 3 — PR #147 (`q8-nvfp4` Mixed KV Cache & K/Q Equalization):**
   - Independent KV-cache track (`M0`–`M7`). Never mix KV format changes into the same A/B test as weight smoothing or W8A8 kernels.

---

## 3. Recommended 5-Stage Path Forward

### Stage 0 — Post-NVFP4 Freeze & Two-Checkpoint Measurement Harness (Prerequisite)

*Blocks Stages 1–4. Eliminates measurement blind spots before touching quantization math or kernels.*

1. **Freeze the NVFP4 handoff baseline:**
   - Pin the merged post-NVFP4 `origin/main` commit, CMake preset, CUDA/driver/cuBLAS versions, and Vulkan/SYCL/driver versions.
   - Record same-checkpoint `--kld` parity (`--kv-dtype f32 --ref-kv-dtype f32`) and warmed prefill/decode tok/s + peak VRAM on RTX 5080 and 14700K/Gen12.
2. **Upgrade `src/runtime/kld.{h,cpp}` & `src/main.cpp` for strict two-checkpoint & forced-decode evaluation:**
   - Today `--kld` (`src/main.cpp:1116–1139`) loads both sides from one `ModelArchive`, `compute_kld_summary` (`src/runtime/kld.cpp:48–114`) silently skips mismatched rows (`continue`), ignores NaN/Inf logits, omits `p99.9` and max-position provenance, and `evaluate_model_kld` (`:128–145`) runs only `forward_logits_batch` (prefill).
   - **Proposed API extensions:**
     - Add CLI `--ref-model <path>` so `--kld` can compare two distinct checkpoints (e.g., unsmoothed NVFP4 vs smoothed NVFP4, or F16 vs native W8A8) on identical tokenizer IDs.
     - Extend `KldSummary` with `double p999_kl`, `uint64_t max_kl_pos`, `uint64_t skipped_rows`, `uint64_t nonfinite_rows`, `double mean_nll_ref`, `double mean_nll_cand`.
     - Add `KldEvalOptions { bool strict_alignment = true; bool fail_on_nonfinite = true; enum Mode { PrefillBatch, ForcedDecode, Both } mode = Both; uint32_t decode_prefix_len = 0; }`.
     - For `ForcedDecode`, prefill the identical prefix on both models, then step one token at a time feeding the **same ground-truth token** into both models (never comparing logits after divergent sampled tokens). Pool total NLL across all valid tokens before exponentiating to PPL.
3. **Add explicit per-layer execution telemetry:**
   - Record counters in `ExecStats` (`src/arch/transformer.h:65–75`) distinguishing `gemm_native_nvfp4_w4a4`, `gemm_native_nvfp4_w4a16`, `gemm_native_w8a8`, and `gemm_f16_compat_fallback` so every CTest and benchmark asserts which kernel actually executed.

---

### Stage 1 — Track 1: Offline SmoothQuant Calibration & Fold Proof (NVFP4 Go/No-Go)

*Fastest high-leverage test after NVFP4 lands; requires zero runtime kernel modifications.*

1. **Narrow initial graph scope:**
   - Start with one dense Llama/Qwen pre-norm model fitting both RTX 5080 and 14700K/Gen12.
   - Fold **only** `RMSNorm → Q/K/V` and `RMSNorm → gate/up` groups where 100% of norm consumers are covered (if any consumer is unadjusted — even one left in float — skip the entire group). Leave `o_proj`, `down_proj`, residual paths, tied weights, MoE, and LoRA to later gated iterations.
2. **Offline calibration & versioned working artifact:**
   - Start strictly from the unquantized F16/BF16 source checkpoint (never requantize an already-packed NVFP4 checkpoint).
   - Run deterministic eval-mode, no-grad teacher forcing (512 samples × up to 512 tokens, padding masked out, document-split into separate calibration / `α`-tune / sealed holdout sets).
   - Persist raw FP32 per-channel activation maxima `a[j]` in a Safetensors sidecar + JSON manifest (base model/config/tokenizer/dataset digests, tensor IDs, complete consumer lists, effective token counts — no Python pickle) so sweeping `α` never re-runs calibration.
3. **Step 1A — Prove float fold equivalence (`folded-float`):**
   - Compute `s[j] = clamp(a[j]^α / max(w[j], 1e-5)^(1-α), min=1e-5)` in FP32, fold `1/s` into upstream norm gamma (and beta for LayerNorm), and multiply consumer `[N, K]` linear weight columns by `s` (leaving linear bias unchanged).
   - Run the Stage 0 harness comparing **unsmoothed F16 vs `folded-float` F16** on prefill and forced decode. Require tight cast-level equivalence and zero nonfinite logits before any quantization.
4. **Step 1B — Pack after folding & sweep `α` against `s = 1`:**
   - Pack `folded-float` through the exact NVFP4 exporter (recomputing block-16 E4M3 micro-scales and global scales *after* folding) and stamp `smoothing="folded"` in the export manifest.
   - Sweep identity (`s = 1`, **not** `α = 0`) vs `α ∈ {0.25, 0.5, 0.6, 0.75, 0.85}` on the tuning split:
     - **Method control:** W8A8 (verifies the calibrator/folder works end to end).
     - **NVFP4 evaluation:** Measure Blackwell `W4A4` prefill and `W4A16` forced decode separately; measure Intel CPU `W4A8` prefill and `W4A32` forced decode separately.
5. **Go / No-Go Gate:**
   - **Go:** Reproducible held-out ΔNLL/KLD and zero-shot task gains on `W4A4`/`W4A8` with decode quality inside predeclared non-inferiority bounds and zero simulation-to-native drift.
   - **No-Go:** If NVFP4 block-16 scaling already absorbs outliers such that folding is neutral or hurts decode, stop Track 1 cleanly and focus directly on Stage 2 (Native W8A8).

---

### Stage 2 — Track 2A: Native W8A8 Data Contract, Loader, HAL ABI v7 & CPU Reference

*Concrete code-level blueprint verified against `origin/main` (`e5ffdf1`).*

#### 2.1 Storage Representation: Planar `I8[N, K]` + Companion `F32[N]` Row Scales

Keep weights as **unmodified contiguous row-major `int8_t[N, K]`** with a **separate companion `float[N]` row-scale vector** (or scalar `tensor_scale` when per-tensor):

- **Zero-copy SafeTensors `mmap`:** `WeightTensor::data` points directly into the mmap'd `.safetensors` `I8` tensor — zero host copy and zero F16 memory blowup at load time.
- **Direct alignment across all backends:** Contiguous `[N, K]` `int8_t` rows satisfy `cuBLASLt` `CUDA_R_8I`, CUDA `mma.sync.aligned.m16n8k32`, Vulkan `dotPacked4x8EXT`, and x86 `vpdpbusd` without interleaving or repacking overhead.
- **Tiny scale footprint:** Per-output-channel scales are only `4 * N` bytes (e.g., 16 KB for `N = 4096`), fitting in L1/L2 cache on every backend.

#### 2.2 Exact Struct & HAL ABI v7 Blueprint

```cpp
// include/smoothinfer/tensor.h (or quant metadata header)
enum class W8A8ActMode : uint8_t {
    None = 0,            // Not a native W8A8 tensor (legacy raw I8 / float fallback)
    DynamicPerToken = 1, // Quantize each row of A[M, K] by max(|A[m,:]|) / 127.0f
    StaticPerTensor = 2, // Quantize A[M, K] using fixed a_static_scale (> 0)
};

// include/smoothinfer/hal.h — bump SI_HAL_ABI_VERSION from 6u to 7u
// Add dedicated capability bit so raw-I8 acceptance is NEVER confused with native W8A8:
//   QuantBit::W8A8_NATIVE = 1ULL << <next_free_bit>;
//
// Extend GemmParams (and GemmMultiOut):
struct GemmParams {
    // ... existing fields (M, N, K, trans_b, alpha, beta, dtype, b_dtype,
    //     reuse_a_preq, ldc, c_col_offset, max_threads, nvfp4_uniform_d) ...
    const Buffer* b_row_scales = nullptr;  // Optional F32[N] per-output-channel weight scales
    float a_static_scale = 0.0f;           // > 0 => StaticPerTensor activation scale
    W8A8ActMode w8a8_act_mode = W8A8ActMode::None;
    uint32_t a_scale_policy_id = 0u;       // Distinct ID for (w8a8_act_mode, a_static_scale)
};
```

*Why `QuantBit::W8A8_NATIVE` is mandatory:* Every backend today sets `QuantBit::I8` (`cpu_backend.cpp:144`, `cuda_backend.cu:63`, `vulkan_backend.cpp:572`, `xpu_backend.cpp:314`, `intel_npu_backend.cpp:160`) even though none of them executes plain `I8` with native integer math. `upload_raw_slice` (`transformer_load.cpp:159`) checks `(supported_quants & dtype_to_quant_bit(src_dt)) != 0`. Using a separate `W8A8_NATIVE` capability bit guarantees unsupported backends cleanly take the explicit F16 compatibility fallback instead of silently casting `I8` to float.

#### 2.3 Exact File-by-File Seam Map & Slicing / Bypass Invariants

| File & exact seam (`origin/main` @ `e5ffdf1`) | Required change & safety invariant |
|---|---|
| `src/model/model_config.h:524–531` (`WeightTensor`) | Add `const float* row_scales = nullptr; uint64_t row_scale_count = 0; float act_scale = 0.0f; W8A8ActMode w8a8_act_mode = W8A8ActMode::None; uint32_t a_scale_policy_id = 0;`. |
| `src/model/safetensors.cpp:1115–1172` (Branch 5 W8A8) & `:158–173, 1905–1934` | For 2D symmetric `I8` with scalar or per-output-channel `weight_scale` (`sc->numel() == 1 || sc->shape.size() == 1 || s_cols == 1`) and no nonzero `weight_zero_point`: emit zero-copy `DType::I8` + attach `row_scales` (FP32 converted if BF16/F16) + attach optional `input_scale` (`StaticPerTensor`) or default `DynamicPerToken`. Keep F16 materialization for K-group scales (`s_cols > 1`), 3D MoE (until Stage 3B), or nonzero zero-points. Reject double-smoothing if checkpoint metadata already declares `smoothing=folded` and a runtime fold is requested. |
| `src/model/loader.cpp:380–412` (`split_qkv_rows`, `split_gate_up_rows`) | **Critical invariant:** When slicing fused QKV or gate+up by `[row_off .. row_off + nrows)`, ALSO slice `wt.row_scales = t.row_scales + row_off` and `wt.row_scale_count = nrows`! Preserve `w8a8_act_mode`, `act_scale`, and `a_scale_policy_id` on every split child. |
| `src/arch/transformer.h:49–63` (`WeightBuf`) | Add `BufferPtr w8_row_scales; float a_static_scale = 0.0f; W8A8ActMode w8a8_act_mode = W8A8ActMode::None; uint32_t a_scale_policy_id = 0;`. |
| `src/arch/transformer_load.cpp:157–250` (`upload_raw_slice`, `upload_tensor`, `upload_row_slice`, `upload_col_slice`) | Gate native `I8` upload on `QuantBit::W8A8_NATIVE` when `wt.w8a8_act_mode != None`; upload `wt.row_scales` into `WeightBuf::w8_row_scales` on the same device. **Slicing rules:** `upload_row_slice` (TP Q/K/V, gate/up) slices `row_scales + row_start` of length `row_count`; `upload_col_slice` (TP `o_proj`, `down_proj`) keeps the **full** `row_scales[0..N)` on every rank while slicing weight columns `[col_start .. col_start + col_count)`. *(Note: for TP dynamic per-token A quantization on column-sharded weights, each rank computes local per-token absmax over its `col_count` slice — valid and higher local precision, slightly different from single-rank global absmax; test both single-rank and TP parity explicitly.)* |
| `src/arch/transformer.cpp:185–235` (`run_linear`) & direct call sites (`transformer_layers.cpp:1166–1171`, `transformer.cpp:1930–1937`, `transformer_tp2.cpp:686–701`) | Forward `b_row_scales`, `a_static_scale`, `w8a8_act_mode`, `a_scale_policy_id` into `GemmParams` at every call site. **Bypass guard:** Inside `run_linear`, disable the NPU DMA-BUF offload (`:185–193`) and CPU-overflow GPU staging (`:195–220`) when `w.w8a8_act_mode != None` unless the target co-processor advertises `QuantBit::W8A8_NATIVE` AND receives `w8_row_scales`. |

#### 2.4 Activation Prequantization Cache-Key Safety (CPU & CUDA)

Both `CpuGemmAPreqCache` (`backends/cpu/cpu_gemm_quant.cpp:323–356`, PR #148) and CUDA's prequant cache (`backends/cuda/cuda_device.h:555–610`) currently match only `(a_ptr, M, K)`.
- **Bug prevented:** Q, K, and V (and gate, up) share the same input float buffer `a_ptr` with `reuse_a_preq = true`, **but** under static per-tensor SmoothQuant they may carry different `input_scale` values!
- **Required fix:** Key cached `I8` activations by `(a_ptr, M, K, w8a8_act_mode, a_scale_policy_id)` (or bit-exact `a_static_scale` when static). Dynamic per-token quantizations share a single `policy_id` and reuse cleanly across Q/K/V and gate/up; distinct static scales automatically miss and re-quantize safely.

#### 2.5 CPU Scalar INT32 Oracle + Intel AVX-VNNI / AVX512-VNNI Kernel

- **Scalar INT32 reference:** Quantize `A[M, K]` to signed `int8_t` clamped to `[-127, 127]` (dynamic per-token `a_scale[m] = amax / 127.0f` or static `a_static_scale`), compute exact `int32_t acc = sum_k a_i8[m, k] * b_i8[n, k]`, and apply `C[m, n] = alpha * a_scale[m] * b_scale[n] * float(acc) + beta * C[m, n]`.
- **Single-pass VNNI sign-compensation optimization (`backends/cpu/`):**
  - Look at existing `vec_dot_q8_0_q8_1_vnni` (`src/model/quant_q8_1.cpp:283–310`): x86 `vpdpbusd` computes `u8 × s8 → s32`, so it XORs `b` with `0x80` (`b_u8 = b_s8 + 128`) and subtracts `128 * sum(a)` every 32 elements.
  - For SmoothQuant W8A8, compute `a_row_sums[m] = sum_{k=0}^{K-1} a_i8[m, k]` **once** inside `CpuGemmAPreqCache::ensure_w8a8_i8(...)`. Then accumulate `vpdpbusd` across the **entire `K` loop** in `int32` registers with **zero per-block horizontal sums and zero per-block float multiplies**, subtracting `128 * a_row_sums[m]` once at the epilogue!
  - Works identically on 256-bit **AVX-VNNI** (Intel 14700K P+E cores without AVX-512) and 512-bit **AVX512-VNNI**.
  - **Exact `int32` overflow bound:** Because `u8 ∈ [0, 255]` (`[-127, 127] + 128`) and `|s8| <= 127`, max product magnitude per element is `255 * 127 = 32,385`. Since `INT32_MAX / 32,385 = 66,310`, a single `int32` lane accumulator is **provably overflow-free for all `K <= 65,536`** (chunk K in 32,768-element tiles if `K > 65,536`).

---

### Stage 3 — Track 2B: Native W8A8 GPU Kernels (NVIDIA CUDA & Intel Vulkan First)

#### 3.1 NVIDIA CUDA (`backends/cuda/cuda_gemm.cu`, `cuda_device.h`)

Insert `try_gemm_w8a8(a, b, c, p, fast_st)` right at the top of `CudaDevice::op_gemm` (`cuda_gemm.cu:442`, before `try_gemm_cublas_dt16` / `try_gemm_cublas_dequant`):

- **On-device A quantizer:** `k_f32_to_i8_per_token` / `k_f32_to_i8_static` writing `int8_t[M, K]` + `float[M]` scales into stream scratch, reusing `reuse_a_preq` when `(a_ptr, M, K, w8a8_act_mode, a_scale_policy_id)` matches.
- **Prefill (`M >= 16`, `K % 16 == 0`):** Benchmark two candidates against the Stage 2 CPU INT32 oracle:
  1. **Custom `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`** adapted from `backends/common/ggml_gpu_kernels.h:3850–3877` — fuses `a_scale[m] * b_scale[n] * alpha * float(acc) + beta * C` directly into the register store epilogue with **zero `INT32` DRAM round-trip** and handles arbitrary `N` without padding!
  2. **`cuBLASLt` INT8 (`CUDA_R_8I` × `CUDA_R_8I` → `CUDA_R_32I`, `CUBLAS_COMPUTE_32I`)** + fused/chained epilogue scaling `I32[M, N]` → `F32[M, N]` (reusing NVFP4's `plan_cache_` and `capturing_graph_` guards from `cuda_gemm.cu:193–229`).
- **Decode (`M = 1..15`):** Benchmark `__dp4a` packed 4×INT8 GEMV (pure `int32` K loop, single float epilogue) against F16 compatibility; keep the faster verified path per `M` threshold rather than forcing Tensor Cores at `M = 1`.
- **Signed `S8 × S8` overflow bound:** Max `|a_i8 * b_i8| = 127 * 127 = 16,129`; `INT32_MAX / 16,129 = 133,144`, so single `int32` accumulation is provably overflow-free for all `K <= 131,072`.

#### 3.2 Intel GPUs — Staged Priority: Vulkan First, XPU Second, NPU Deferred

1. **First — Vulkan `dotPacked4x8EXT` (`backends/vulkan/`):**
   - **Why first:** Smoothinfer already probes `VK_KHR_shader_integer_dot_product` + accelerated 4×8 signed dot (`vulkan_backend.cpp:367–374`), already ships Gen12-tuned SIMD8 SLM-cached `gemm_quant_q8_0_dp4a.comp` (`use_slm` = 4.5 KB at `SPEC_M=16`), and actively optimizes for Intel UHD 770 Xe-LP / Arc (PR #144).
   - **Kernel advantage over `Q8_0`:** Unlike `gemm_quant_q8_0_dp4a.comp` (which converts `dotPacked4x8EXT` to float and multiplies `d0a * ad.x` inside every 32-element block), a SmoothQuant W8A8 shader keeps `int acc0[SPEC_M]`, `int acc1[SPEC_M]` in **pure `int32`** across the entire K loop (`acc0[m] += dotPacked4x8EXT(int(w0), int(aa))`) with **zero per-block scale loads and zero inner-loop float FMAs**, applying `a_scale[m] * b_scale[col] * pc.alpha` once before storing `C`.
   - Gate strictly on `has_dp4a_q8_` + `K % 4 == 0` (and `K <= 131,072`), keeping F16 fallback on GPUs without accelerated `dotPacked4x8EXT`.
2. **Second — Intel XPU (`backends/xpu/`):**
   - Replace the `float(br[k])` cast in `xpu_backend.cpp:896–901` only when a verified SYCL/XMX (`joint_matrix` INT8) or oneMKL/oneDNN integer GEMM path is linked and hardware-verified on Intel Arc/iGPU.
3. **Defer — Intel NPU (`backends/intel_npu/`):**
   - Currently exposes only `OpBit::Copy` and has no `op_gemm` (`intel_npu_backend.cpp:160–164`). Do not advertise `W8A8_NATIVE` until executable NPU GEMM graphs exist.

#### 3.3 Staged Rollout of Complex Topologies

Land dense single-GPU projections first, then stage:
1. Mixed `config_groups` checkpoints (native W8A8 attention + native NVFP4 MLP/MoE in one run),
2. Fused QKV (`op_gemm_multi`) and fused gate+up (`op_fused_gate_up_silu`) with per-output `b_row_scales`,
3. TP2+ row/column sharding (`upload_row_slice` / `upload_col_slice` parity tests),
4. 3D MoE W8A8 experts.

---

### Stage 4 — Track 3: PR #147 (`q8-nvfp4` Mixed KV Cache & K/Q Equalization)

*Independent track after weight NVFP4 / SmoothQuant baselines are settled.*

1. **Keep PR #147 as design spec until `M0`–`M2` pass:** Do not wire mixed K/V strides into `KVCache` or HAL ABI before freezing the binary layout on measured held-out data.
2. **Run `M0`–`M1` locally on CPU:** Reuse Stage 0's strict KLD harness; implement the CPU scalar direct-code `q8-nvfp4` codec + direct attention oracle for Candidate A (legacy-derived) and Candidate B (block-scaled), both 208 B/head/token at `d=128` vs 512 B FP16, verifying golden hex vectors and zero expanded-float K/V allocations.
3. **Run the discriminating `M2` ablation matrix:** On fixed weights (testing F16 weights and NVFP4 weights separately), evaluate:
   - Controls: `FP16/FP16`, legacy `I8/I8`, symmetric `NVFP4/NVFP4`, and unrotated mixed `q8-nvfp4` (Candidates A & B).
   - Cheap wins first: **`X05` Four-Over-Six** (evaluate both `amax/4` and `amax/6` E4M3 micro-scales at zero extra storage) and **`T03`/`X03` bounded post-RoPE diagonal K/Q equalization** (ON vs OFF at identical layout/kernel).
   - Test Hadamard/butterfly rotations (`T01`/`T02`/`X10`) only if cheap scale/equalization fails to hit FP16-equivalence margins (accounting for CarrierKV's finding that naive Hadamard can degrade key retrieval).
4. **Freeze & scale (`M3`–`M5`):** Only after `M2` passes held-out KLD (`mean/p99/p99.9/max`) and long-context task margins within `<1%` decode / `<3%` prefill overhead budgets, freeze exact byte offsets and wire independent K/V strides, HAL ABI negotiation, direct GPU kernels (building on CUDA's existing `sm_80+` INT8 FA2 in `cuda_attn_dflash.cu:318`, Vulkan, HIP, XPU), and bit-preserving packed KV migration.

---

## 4. Validation Split: Local AMD Host vs. Target Hardware

| Stage | Current Host (AMD Radeon iGPU + NPU, no NVIDIA/Intel) | NVIDIA Target (RTX 5080 / Blackwell) | Intel Target (14700K CPU + Gen12/Arc) |
|---|---|---|---|
| **Stage 0** (Strict 2-checkpoint KLD + forced decode + telemetry) | Build & run deterministic CTests | Freeze NVFP4 `W4A4`/`W4A16` baseline | Freeze NVFP4 `W4A8`/Vulkan baseline |
| **Stage 1** (Offline SmoothQuant calibration + fold parity + NVFP4 Go/No-Go) | Calibration tool, `folded-float` parity, W8A8 control | Real Blackwell `W4A4` prefill & `W4A16` decode sweep | Real 14700K `W4A8` prefill & Vulkan decode sweep |
| **Stage 2** (Scaled-I8 loader + HAL ABI v7 + CPU scalar INT32 reference) | Full loader, slicing, double-fold, scalar INT32 CTests | Reference cross-check | AVX-VNNI W8A8 CTests & benchmarks |
| **Stage 3** (CUDA + Intel Vulkan/XPU native W8A8 kernels) | Static / compile checks only | `mma.sync` / `cuBLASLt` prefill + `dp4a` decode parity & tok/s | Vulkan `dotPacked4x8EXT` (1st) & XPU SYCL (2nd) parity & tok/s |
| **Stage 4** (PR #147 `q8-nvfp4` KV `M0`–`M2` before `M3`–`M5`) | `M0`–`M1` CPU direct-code oracle & golden fixtures | `M2`–`M4` GPU direct KV + `sm_80+` INT8 FA2 benchmarks | `M2`–`M4` Vulkan/CPU direct KV benchmarks |

---

## 5. Non-Negotiable Engineering Guardrails

1. **Never infer executed precision from checkpoint dtype:** Every native W8A8 and NVFP4 test must assert execution telemetry (`native_w8a8`, `native_nvfp4_w4a4`, etc.), not merely successful model load.
2. **Never silently double-smooth:** Stamp folded artifacts `smoothing="folded"` in their manifest and fail closed if runtime smoothing encounters an already-folded checkpoint.
3. **Never share prequantized `I8` activations across mismatched static `input_scale`s:** Key both `CpuGemmAPreqCache` and CUDA prequant caches by `(ptr, M, K, w8a8_act_mode, a_scale_policy_id)`.
4. **Never slice fused weights without slicing `row_scales`:** `split_qkv_rows`, `split_gate_up_rows`, and `upload_row_slice` must slice `row_scales` identically to weight rows; `upload_col_slice` must retain all `N` `row_scales`.
5. **Never mix prefill and decode or weights and KV in one A/B claim:** Report prefill (`W4A4`/`W4A8`) and forced decode (`W4A16`/`W4A32`) separately, and keep PR #147 KV experiments isolated from weight SmoothQuant.
6. **Preserve explicit F16 compatibility fallback:** Keep `F16(q * weight_scale)` loading for unsupported scale layouts (K-group scales, nonzero zero-points) and backends without `QuantBit::W8A8_NATIVE`.
