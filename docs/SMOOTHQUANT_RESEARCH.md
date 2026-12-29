# Post-NVFP4 SmoothQuant & PR #147 — Research Evidence Ledger

> **Status:** Read-only research synthesis supporting [SMOOTHQUANT_STRATEGY.md](SMOOTHQUANT_STRATEGY.md). No runtime code was modified and no NVIDIA or Intel hardware benchmarks were run on this host.
>
> **Audited Git snapshots:** `origin/main` deep line-level audit at `5d4e7df59e5043241176bf031deff6a144467642` (merge PR #149) and verified current against `e5ffdf1a63eb4884eb82abde72f713341810e455` (merge PR #150); PR #147 head `d1cdf3d6abf812b2d46e5f86a47c7fc93f4c41b1` vs base `8ac50b6e4e580faf35bafd19777df746163b941b` (#146).

---

## 1. PR #147 Audit (`RakuenSoftware/Smoothinfer#147`)

### 1.1 Verified Status & Exact Diff
- **GitHub & Git state:** Open, unmerged (`state=open`, `merged=false`). Remote `refs/pull/147/head` resolves to `d1cdf3d6abf812b2d46e5f86a47c7fc93f4c41b1`. `git merge-base --is-ancestor d1cdf3d6 origin/main` returns `1`; first-parent history after PR #146 (`8ac50b6e`) contains PR #148 (`88ee6d0`, CPU `reuse_a_preq`), PR #149 (`5d4e7df`, MoE runner refactor), and PR #150 (`e5ffdf1`, Blackwell NVFP4 TC shape prewarm) — not PR #147.
- **Diff inventory (`git diff --stat 8ac50b6e...d1cdf3d6`):** 244 additions, 0 deletions, **documentation-only**:
  - `docs/ARCHITECTURE.md` (+6)
  - `docs/KV_Q8_NVFP4.md` (+89)
  - `docs/KV_Q8_NVFP4_RESEARCH.md` (+149)
  - Zero C++/CUDA/HIP/GLSL/SYCL changes, zero builds, zero benchmark measurements.

### 1.2 What PR #147 Proposes vs. What It Does Not Cover
- **Proposed `q8-nvfp4` KV profile:** Fixed signed INT8 keys + E2M1 NVFP4 values with per-16 E4M3FN micro-scales and an outer scale; independent K/V strides; direct packed attention (including prefill) with **no expanded floating-point historical K/V tensors even in registers**; bit-preserving migration across tiers/TP shards; explicit error refusal rather than silent fallback.
- **Candidate layouts (neither frozen):** Candidate A (legacy-derived) and Candidate B (block-scaled) both total **208 B per KV head/token at `d=128`** vs FP16's 512 B (2.46× nominal bandwidth ceiling) and legacy `I8/I8`'s 264 B, excluding system/page overhead.
- **Unmeasured targets:** FP16-equivalent task fidelity, 2–3× attention-only acceleration vs optimized FP16, and 4M-context validation (bounded by actual model limits) are explicitly declared as unmeasured objectives. PR #147 explicitly notes that NVFP4-vs-Q8 max-KLD superiority has **not** been traced to a controlled KV comparison.
- **Exact overlap with SmoothQuant:** Restricted to the attention/KV domain — fixed per-layer/logical-head post-RoPE transforms `K' = K T_K`, `Q' = Q T_K^{-T}`, `V' = V T_V` (undoing `T_V` once after attention reduction), including bounded diagonal equalization (`T03`), static post-RoPE per-channel K scales absorbed into Q (`X03`), partial butterflies (`X10`), and zero-extra-bit Four-Over-Six E4M3 V-scale search (`X05`).
- **What is outside PR #147:** Model-weight W8A8 SmoothQuant execution and offline SmoothQuant folding for NVFP4 model weights.

---

## 2. Backend & Loader Execution Audit (`origin/main` @ `5d4e7df` / `e5ffdf1`)

### 2.1 Why SmoothQuant Today Is Format Compatibility, Not Native W8A8

| Pipeline step | Exact source evidence (`origin/main`) | Observed behavior |
|---|---|---|
| **SafeTensors import** | `src/model/safetensors.cpp:1115–1172` (Branch 5), `:158–173`, `:1905–1934`, `:2393–2426` | Recognizes 2D/3D `I8` `<prefix>.weight` + `<prefix>.weight_scale`, computes elementwise `f16(q * weight_scale)`, emits `DType::F16`, and skips auxiliary `input_scale`, `input_global_scale`, `activation_scale`, and `weight_zero_point`. Mixed `config_groups` (`:2395`) natively pack NVFP4 (`:953–989`) while inflating W8A8 groups to F16. |
| **Existing test fixture** | `tests/test_model_formats.cpp:745–760, 841–852` | Supplies `k_proj.input_scale`, explicitly asserts it is absent after loading, and runs CPU float forward. ONNX `MatMulInteger` (`src/model/onnx.cpp:784–833`) similarly dequantizes `(q - zp) * scale` into F16. |
| **Archive & slicing** | `src/model/model_config.h:524–531`, `src/model/loader.cpp:380–412` | `WeightTensor` holds only scalar `tensor_scale`. `split_qkv_rows` and `split_gate_up_rows` slice raw bytes by `row_off * row_bytes` with no companion per-row scale slicing. |
| **Runtime upload & dispatch** | `src/arch/transformer.h:49–63`, `src/arch/transformer_load.cpp:157–250, 596–612, 1293–1309, 1366–1369`, `src/arch/transformer.cpp:185–235, 1930–1937`, `src/arch/transformer_layers.cpp:1166–1180, 1568–1572`, `src/arch/transformer_ffn.cpp:430–465`, `src/arch/transformer_tp2.cpp:686–701` | `WeightBuf` carries only scalar `tensor_scale`. `run_linear` has NPU DMA-BUF (`:185–193`) and CPU-overflow GPU-staging (`:195–220`) bypasses. Fused QKV, LM head, and TP rank-local GEMMs bypass `run_linear` directly to `op_gemm`. |
| **HAL ABI 6** | `include/smoothinfer/hal.h:15, 73–139, 640–710`, `src/hal/registry.cpp:178–184` | `SI_HAL_ABI_VERSION = 6u`. `GemmParams.dtype` is shared for A and C (F32); `b_dtype` has no W8A8 scale descriptor; `upload_quantized_weight` takes only `(dt, src, rows, cols, domain)`. `QuantBit::I8` does not distinguish raw-byte float casting from native `S8×S8→S32`. |

### 2.2 Per-Backend Execution Reality: Real Integer Compute vs. Float Casting

| Backend | Plain `DType::I8` behavior | Real integer compute already in tree | NVFP4 behavior on `origin/main` (`e5ffdf1`) |
|---|---|---|---|
| **NVIDIA CUDA** | Casts `float(int8_byte)` (code 12) in `ggml_gpu_kernels.h:5249–5265, 9949–9957`. Zero hits for `CUDA_R_8I` or `COMPUTE_32I` across the repository. | **GGML `Q8_0 × Q8_1` only:** `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`ggml_gpu_kernels.h:3850–3877, 10047–10075`, `CC >= 8`, `M >= 13`, `K % 64 == 0`), plus `sm_80+` INT8 Tensor Core FA2 for I8/NVFP4 KV (`cuda_attn_dflash.cu:318`). | **Blackwell `W4A4` prefill & MoE** (`cuda_gemm.cu:193–363`, `qwen4_gpu_kernels.h:13975–14685`, PR #150 shape prewarm); **`W4A16/F32` decode** (`M=1..2`). |
| **Intel / x86 CPU** | `CpuDevice::op_gemm` casts plain `I8` bytes to float (`src/model/quant.cpp:2425–2429`). | **GGML `Q8_1 × Q8_0` & block quants:** AVX512-VNNI / AVX-VNNI `dpbusd` with `-128*sum(a)` sign compensation (`src/model/quant_q8_1.cpp:283–310`), plus PR #148 `CpuGemmAPreqCache` (`cpu_gemm_quant.cpp:323–356`). | **`W4A8` (`Q8_1 × NVFP4`) tiled prefill** (`cpu_gemm_quant.cpp:427–430`); **`W4A32` decode** (`:895–897`). |
| **Intel GPU (Vulkan)** | Plain `I8` shader (code 26) sign-extends to float + `fma` (`gemm_quant.comp:958–968`). | **GGML `Q8_0` / K-quants:** `dotPacked4x8EXT` gated on Vulkan 1.3 + `shaderIntegerDotProduct` + accelerated 4×8 dot (`vulkan_backend.cpp:367–374`, `vulkan_gemm_moe.cpp:105–144`, `gemm_quant_q8_0_dp4a.comp:96–109`, Gen12 SLM-tuned). | **`W4A16/F32`** Wave32 coalesced decode GEMV, multi-row, and MoE shaders (`vulkan_gemm_moe.cpp:60–248, 491`). |
| **Intel XPU (SYCL)** | Casts `float(br[k])` into float accumulation (`xpu_backend.cpp:823–901, 993–1002`); no oneMKL/oneDNN INT8 GEMM linked (`backends/xpu/CMakeLists.txt:15–26`). | None for linear GEMM. | **`W4A32`** float decode (`xpu_backend.cpp:921–946`). |
| **Intel NPU** | Advertises `QuantBit::I8 | F16` and `tflops_int8`, but sets only `OpBit::Copy` and defines no `op_gemm` (`intel_npu_backend.cpp:131–164`). | None (planner ignores NPUs without `OpBit::Gemm`, `src/plan/planner.cpp:129–140`). | None. |
| **AMD HIP & XDNA** | HIP passes `cuda_int8_mma=false` and runs plain `I8` via common float code 12 (`hip_backend.hip:1870–1882`). XDNA AIE2 tiles execute `BF16→F32`, converting `I8` through float before BF16 packing (`xdna_backend.cpp:1470–1510, 2134–2149`). | HIP has separate GGML packed/Q8_1 kernels and RDNA3 FP16 WMMA; XDNA has no deployed INT8 silicon GEMM. | HIP has native RDNA3 NVFP4/NVFP4_SPLIT GEMV & WMMA; XDNA converts via float to BF16. |

---

## 3. SmoothQuant Mathematics, NVFP4 Transfer & Calibration Protocol

### 3.1 Algorithm & Primary Literature Limits
- **Reparameterization (Xiao et al., ICML 2023, §4, Eqs. 3–4):** For `X[T, K]` and `W[K, N]` (or PyTorch `[N, K]` column scaling), define `a[j] = max_tokens |X[:, j]|`, `w[j] = max_out |W[:, j]|`, and `s[j] = a[j]^α / w[j]^(1 - α)` (upstream reference `smooth.py` floors weight maxima and `s` at `1e-5`). Then `(X diag(s)^-1)(diag(s) W) = X W` holds identically before rounding.
  - **Control caveat:** `α = 0` is **not** the unsmoothed baseline (`s = 1 / w`); always use `s = 1` (identity / skip) as the unsmoothed control.
  - **Multi-consumer folding:** Fold `1/s` into upstream LayerNorm (gamma & beta) or RMSNorm (gamma) and `s` into columns of **every** consumer sharing that normalized input (taking elementwise max of `w[j]` across all consumers; linear biases stay unchanged). Omitting even one consumer invalidates the fold.
- **Original SmoothQuant vs. NVFP4 PTQ evidence:**
  - Upstream SmoothQuant O1/O2/O3 evaluated per-tensor INT8 weights + dynamic/static INT8 activations + quantized attention BMMs (and `ppl_eval.py` used per-output-channel weights + dynamic per-token activations).
  - Independent NVFP4 PTQ evidence (Castro et al., §5.1 Table 1) evaluated **emulated W4A4** on Llama-3.1-8B-Instruct at tuned `α = 0.6`: NVFP4 absmax RTN averaged `74.73`, SmoothQuant `75.70`, FP16 `78.93` (their real-kernel Table 2 has no SmoothQuant row). Because NVFP4 uses small 16-element E2M1 blocks with E4M3 micro-scales + a global scale, SmoothQuant gains on W8A8 cannot be assumed to transfer automatically to NVFP4 — especially for `W4A16`, where activations remain float and smoothing only alters weight quantization error.

### 3.2 Offline Calibration & Artifact Contract
- **Calibration capture:** Start strictly from the unquantized F16/BF16 source checkpoint (never requantize an already-rounded NVFP4 checkpoint). Run deterministic eval-mode, no-grad teacher forcing with padding masked out, seeded 512 samples × up to 512 tokens, with strict document-level partitioning between calibration, `α`-tuning, and sealed holdout sets.
- **Working calibration artifact:** Versioned JSON manifest + FP32 Safetensors sidecar (no pickle) storing immutable base model/config/tokenizer/dataset/split/seed digests, stable tensor/graph IDs, producer and complete consumer lists, effective token counts, raw `a[j]`, and audit `w[j]`/`s[j]`. Keeping raw `a[j]` allows sweeping `α` without rerunning the float model.
- **Deployable export artifacts:**
  1. `folded-float` checkpoint (for Stage 1 fold-equivalence verification), and
  2. `folded-packed` checkpoint packed **after** folding (recomputing NVFP4 micro/global scales or post-fold static INT8 activation scales from the folded basis). Manifest stamps `smoothing="none"|"folded"`, layer include/exclude lists, exporter revision, activation policy, and scale/rounding rules. Runtime must fail closed on mismatched shapes or double-fold attempts.

### 3.3 Five-Phase Validation Matrix & Current `--kld` Gap
- **Verified `--kld` limitation (`src/main.cpp:1116–1139`, `src/runtime/kld.cpp:48–145`):** Loads both models from one `ModelArchive`, skips mismatched rows silently, does not reject nonfinite logits, omits `p99.9` and max-position provenance, and exercises `forward_logits_batch` (prefill) without forced one-token decode.
- **Validation phases (gates, not claims of current support):**
  - **Phase 0 (Freeze):** Pin merged NVFP4 commit/drivers; run same-checkpoint `--kld` backend parity on NVIDIA and Intel with `f32` KV; log executed operand formats and fallback rates.
  - **Phase 1 (Prove fold):** Synthetic `XW` vs `(X/s)(sW)` + fused/shared/zero-channel/double-fold tests; unsmoothed F16 vs `folded-float` F16 on identical prefill + forced-decode tokens.
  - **Phase 2 (Sweep & control):** W8A8 unsmoothed vs smoothed as algorithm control; NVFP4 `W4A16` and `W4A4` separately across `s=1` and `α ∈ {0.25, 0.5, 0.6, 0.75, 0.85}` on tune split; check per-layer clipping/underflow and sensitivity across independent calibration seeds.
  - **Phase 3 (Native held-out quality):** Paired unsmoothed vs smoothed real packed exports on NVIDIA and Intel across short/long/chunked prefill and forced serial decode; WikiText-2 pooled ΔNLL/PPL ratio + `mean/p95/p99/p99.9/max` KL + top-1 agreement + pinned zero-shot tasks (e.g., HellaSwag, PIQA, WinoGrande) with paired document bootstrap CIs and predeclared non-inferiority/improvement margins.
  - **Phase 4 (Performance & isolated feature matrix):** Warmed repeated runs measuring TTFT, prefill tok/s, decode tok/s / ITL (`p50`/`p95`), peak VRAM/RAM, and execution telemetry; test `weights (plain/smoothed) × KV (FP16/I8/NVFP4/q8-nvfp4)` as a separate post-weight grid.
