# SmoothQuant (PR #151) & Native Q8/NVFP4 KV Cache (PR #147) — Empirical Results & Ablations

Branch: `feat/nvfp4-fp-kv-smoothquant`  
Authoritative specifications: `docs/SMOOTHQUANT_STRATEGY.md` (PR #151), `docs/SMOOTHQUANT_RESEARCH.md`, and PR #147 (`docs/KV_Q8_NVFP4.md`, `docs/KV_Q8_NVFP4_RESEARCH.md`).

---

## 1. Non-Negotiable Invariants Verified

- **Fixed Mixed KV Layout (`KVDType::Q8_NVFP4 = 9`, `--kv-dtype q8-nvfp4`):**
  - Key plane: symmetric per-head `INT8` (`4 + d` bytes = `132 B` at `d = 128`).
  - Value plane: packed `NVFP4` (`E2M1` + `E4M3FN` block-16 micro-scales + `FP32` outer head scale = `76 B` at `d = 128`).
  - Total: **`208 B/head/token`** (`2.46×` smaller than `512 B` `FP16/FP16`), zero per-token residual metadata.
- **Zero Expanded FP16/FP32 Historical KV Execution:** Direct packed integer/tensor execution across all 5 vendor backends (`cpu`, `cuda`, `hip`, `vulkan`, `xpu`), including all fallback paths; `xdna` and `intel_npu` implement no KV/attention operators.
- **Portable Bit-Identical Cache Migration:** Verified `PagedKVCache::copy_from` byte-for-byte (`13,312 B` = `208 B/head/tok`) across `cpu:0 -> cuda:0`, `cpu:0 -> hip:0`, `cpu:0 -> vulkan:0`, and `cpu:0 -> xpu:0`.
- **Fail-Closed Double-Smoothing Guard & HAL ABI v7:** `SI_HAL_ABI_VERSION = 7u`, `QuantBit::W8A8_NATIVE = (1ull << 28)`, policy-keyed A-quantization caches, and fail-closed `smoothing="folded"` validation across offline folding and runtime loading.

---

## 2. Long-Context KV Attention Benchmarks (`4K–1M`, Steps 2, 5 & 7)

Workload: `H = 32, KVH = 8, HD = 128` (`tools/bench_kv_longctx.cpp`), comparing `f16` (`512 B/hd`), `i8` (`264 B/hd`), `nvfp4` (`152 B/hd`), and `q8-nvfp4` (`208 B/hd`).

### 2.1 Decode (`seq_q = 1`) Across All 5 Backends

| Backend / Hardware | Context | KV Working Set (`f16` / `q8-nvfp4`) | Regime | `f16` (ms) | `i8` (ms) | `nvfp4` (ms) | `q8-nvfp4` (ms) | `q8-nvfp4` vs `f16` |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **CUDA** RTX 5080 (`sm_120a`, 64 MB L2) | 4K | 16 / 6.5 MB | L2-resident | 0.0333 | 0.0347 | 0.0359 | **0.0343** | `0.97×` (no reg.) |
| **CUDA** RTX 5080 (`sm_120a`) | 16K | 64 / 26 MB | L2 boundary | 0.0935 | 0.0835 | 0.0849 | **0.0794** | **`1.18×`** |
| **CUDA** RTX 5080 (`sm_120a`) | 64K | 256 / 104 MB | VRAM-bound | 0.4152 | 0.2999 | 0.2826 | **0.2650** | **`1.57×`** |
| **CUDA** RTX 5080 (`sm_120a`) | 256K | 1024 / 416 MB | VRAM-bound | 1.5716 | 1.1156 | 1.0686 | **0.9848** | **`1.60×`** |
| **CUDA** RTX 5080 (`sm_120a`) | **1M** | **4096 / 1664 MB** | **VRAM-bound** | 6.3348 | 4.3236 | 4.1586 | **3.8184** (`457 GB/s`) | **`1.66×`** (`5.95×` vs pre-opt) |
| **HIP** Radeon 780M (`gfx1103`) | 16K | 64 / 26 MB | Memory-bound | — | — | — | — | **`1.93×`** |
| **HIP** Radeon 780M (`gfx1103`) | 256K | 1024 / 416 MB | Memory-bound | — | — | — | — | **`1.62×`** |
| **HIP** Radeon 780M (`gfx1103`) | **1M** | **4096 / 1664 MB** | **Memory-bound** | 63.15 | — | — | **40.32** (`43.3 GB/s`) | **`1.57×`** (`4.09×` vs pre-opt) |
| **Vulkan** Radeon 780M (RADV) | 4K–256K | 16–1024 MB | Memory-bound | — | — | — | — | **`1.93×–3.63×`** |
| **Vulkan** Intel UHD 770 (ANV) | 4K | 16 / 6.5 MB | Memory-bound | 15.0270 | 15.6949 | 2.7939 | **2.5998** | **`5.78×`** |
| **Vulkan** Intel UHD 770 (ANV) | 16K | 64 / 26 MB | Memory-bound | 63.8373 | 65.0582 | 11.0064 | **10.2717** | **`6.21×`** |
| **CPU** AMD 7840HS (AVX-512, L2-tiled `kTileKv=2048`) | 4K–262K | 16–1024 MB | L3/DRAM | 72.85 @ 262K | — | — | **39.38** @ 262K | **`1.71×–2.11×`** |
| **CPU** Intel i7-14700K (AVX2, `attention_fp_batch_range_avx2`) | 16K | 64 / 26 MB | L3/DRAM | 5.9520 | 2.7173 | 3.2900 | **3.1325** | **`1.90×`** |
| **CPU** Intel i7-14700K (AVX2) | 64K | 256 / 104 MB | DRAM-bound | 29.1701 | 18.5957 | 12.7575 | **12.8622** | **`2.27×`** (`2.66×` vs scalar) |
| **CPU** Intel i7-14700K (AVX2) | **1M** | **4096 / 1664 MB** | **DRAM-bound** | 562.1636 | 400.1011 | 189.7122 | **227.1172** | **`2.48×`** |
| **XPU** Intel UHD 770 (`xpu:0` Level-Zero, Split-K SIMD16) | 4K | 16 / 6.5 MB | Memory-bound | — | — | — | **1.90** | **`22.2×`** vs pre-opt |
| **XPU** Intel UHD 770 (`xpu:0` Level-Zero, Split-K SIMD16) | 64K | 256 / 104 MB | Memory-bound | 576.9 | — | — | **32.30** | **`17.86×`** (`21.2×` vs pre-opt) |

**Root-cause diagnosis of initial CUDA 1M decode regression (`22.58 ms -> 3.82 ms`, `5.95×` speedup):**  
`cuobjdump -res-usage` and SASS inspection isolated four compounding causes in `k_attention_splitk_gqa`:
1. `target_splits` capped at 16 (`128` CTAs on 84 SMs) and hardcoded `GQA_GT8 = true` (`REG:118`, 2 CTAs/SM).
2. `reduce_head` allocated `ms[32]/ls[32]/sc[32]` (`STACK:384` bytes/thread spill).
3. `pack_w4` + `kv_transpose_4x4_u8` + dynamic `s0_arr[16]` spilled registers and cost ~60 instructions per 16 MACs.
4. `V[kv_base_v] -> __shfl_sync -> V[kv_base_v+1]` serialized a 400-cycle GDDR7 stall per token.

Fixing all four (`REG:118 -> 48`, `STACK:384 -> 0`, `kTileK=16`, 8-warp `split2`, `ScaleShift X01`, `X08` 15-bit `Q`, single-transaction 19-word coalesced V / 33-word K loads, `X12` software-pipelined full-tile fast path, and up to 128 splits) produced the `5.95×` CUDA and `4.09×` HIP speedups.

### 2.2 CUDA RTX 5080 Prefill (`seq_q = 512`, Step 7 Pipelined NVFP4 Loader + `X08` 15-bit `Q`)

| Context | `f16` (ms) | `i8` (ms) | `nvfp4` Before → After (ms) | `q8-nvfp4` `X08=OFF` (ms) | `q8-nvfp4` `X08=ON` (default, ms) | `q8-nvfp4` vs `f16` |
|---:|---:|---:|---:|---:|---:|---:|
| 4K | 0.7895 | 0.5243 (`1.51×`) | 1.0793 → **0.7327** (`1.08×`) | **0.6005** (`1.32×`) | **0.6689** | **`1.18×`** |
| 16K | 3.6489 | 2.1136 (`1.73×`) | 4.3872 → **2.9672** (`1.23×`) | **2.4088** (`1.52×`) | **2.6966** | **`1.35×`** |
| 32K | 7.3364 | 4.5692 (`1.61×`) | 8.8167 → **5.9388** (`1.24×`) | **5.1368** (`1.43×`) | **5.6773** | **`1.29×`** |

Pipelining all 4 tokens' global `K`/`V` header, E4M3 scale, and nibble loads before unpacking cut `nvfp4` prefill latency `1.48×` and `q8-nvfp4` prefill latency `1.25×–1.41×`, while enabling `X08` 15-bit `Q` by default cut real-model `Muse-30B-NVFP4` ForcedDecode KL by **`1.90×`** (`0.0227 -> 0.0119`) at only ~11% prefill overhead.

---

## 3. Isolated KV Fidelity & Long-Context Retrieval (Steps 3, 4 & 7)

All real-model KV comparisons used identical loaded weights via zero-reload `evaluate_model_kv_kld` (`--kv-dtype <cand> --ref-kv-dtype f16` on identical devices).

### 3.1 `Muse-Glimmer-1.5-30B-NVFP4` (52-Layer MoE, RTX 5080)

- **Isolated KV KLD (`ref = f16`):**
  - `f16`: `mean_kl = 0.000000`, `Top-1 = 100.0%`.
  - `i8`: ForcedDecode `mean_kl = 0.004665`, `max_kl = 0.024602`, `Top-1 = 98.32%`.
  - `nvfp4`: ForcedDecode `mean_kl = 0.019755`, `max_kl = 0.110926`.
  - `q8-nvfp4` (baseline online): ForcedDecode `mean_kl = 0.008550`, `max_kl = 0.109150`.
  - `q8-nvfp4` (Step 4 exact `{sc6, sc6_ceil, sc4, sc4_ceil}` MSE): ForcedDecode **`mean_kl = 0.00705`**, **`p99.9 = 0.0305`**, **`max_kl = 0.03068`** (**`3.56×` lower tail error**).
  - Step 7 `X08` 15-bit `Q` in CUDA prefill (`cuda:0,cpu:0`, 53 Prefill + 21 ForcedDecode): `HI_PREC_Q=OFF` ForcedDecode `mean_kl = 0.022684, max = 0.161367` → **`HI_PREC_Q=ON` `mean_kl = 0.011946` (`1.90×` lower), `max = 0.068355` (`2.36×` lower), `Top-1 = 100.0%`** (Prefill Top-1 `92.45% → 94.34%`).
- **Needle-in-a-Haystack Retrieval (chat-templated):**
  - **4K context (50% depth, code `749281`)**: `100%` exact recall across `f16`, `i8`, `nvfp4`, and `q8-nvfp4`.
  - **16K context (20% depth, code `385194`)**: `100%` exact recall across `f16`, `i8`, `nvfp4`, and `q8-nvfp4`.

### 3.2 `gemma-4-12B-it` BF16 (48-Layer Unscaled Softcap, `scale = 1.0`)

- `f16`: `0.000000` KL / `100.0%` Top-1.
- `nvfp4`: ForcedDecode `mean_kl = 0.7116`, `Top-1 = 69.6%`, `PPL = 1.61×`.
- `q8-nvfp4`: ForcedDecode `mean_kl = 0.2494` (`2.85×` better than `nvfp4`), Top-1 progressed **`71.7%` (baseline) → `80.43%` (Step 4 `{sc6,sc6_ceil,sc4,sc4_ceil}`) → `82.14%` (Step 7 `X08` CUDA prefill)**.

### 3.3 M2 Reference-Metric Fix (`tests/test_kv_q8_nvfp4.cpp`)

Original M2 compared `FP16/FP16` against `F32` on near-uniform logits (`std ~ 0.08`), producing `98.4%` Top-1 on `FP16` despite `2.5e-8` KL due to `1e-5` argmax ties. Fixed to peaked LLM-scale logits (`W * 8.0 / sqrt(dim)`) against `B00 FP16/FP16` (`mean_kl = 0.000000, Top-1 = 100.0%`, with `F32->FP16` floor `2.52e-8` printed separately). Calibrated `Q8_NVFP4 + SOAR+T03+C` cut KL `1.60×` (`0.00712 -> 0.00446`) and beat `I8/I8` Top-1 (`92.2%` vs `90.6%`) under fixed NVFP4 weights.

---

## 4. PR #147 Fidelity, Transform & Transient-Precision Ablations (Steps 4 & 7)

Reproducible harness: `tools/ablate_q8_nvfp4_fidelity.cpp` (fixed `208 B/hd`, strict separate calibration/eval splits across 3 regimes: A = Heavy K/V + Q outliers + sink; B = Unseen `3×–8×` distribution shift; C = Gemma 4 unscaled softcap `scale=1.0, cap=50`).

| Experiment / Variant | Regime A (`mean_kl` / gain) | Regime B Shift (`mean_kl` / gain) | Regime C Softcap (`mean_kl` / gain) | Decision |
|---|---:|---:|---:|---|
| `0. Baseline Q8/NVFP4 (F32 Q,P)` | `0.004066` (`1.00×`) | `0.009290` (`1.00×`) | `0.152235` (`1.00×`) | Baseline |
| `Step 4: +X05+X07 Sens-Weighted 4/6` | `1.12×` | `1.28×` | `1.15×` | **Accepted** (calibrated profile) |
| `Step 4: +X02 SOAR + T03 + X04 Centering` | `3.12×–3.98×` (no Q-out) | **`4.77×`** (`0.001949`) | **`3.70×`** (`0.041146`) | **Accepted** (`Q8NVFP4CalibProfile`) |
| `Step 4: Online {sc6,sc6_ceil,sc4,sc4_ceil}` | Tail-safe `≤ std MSE` | Prevents E4M3 clip | `3.56×` lower `max_kl` on Muse-30B | **Deployed across all 5 backends** |
| `Step 4: Blind 1.03x V headroom / 0.95 clip` | `0.69×–0.98×` | — | — | **Rejected (dominated)** |
| `T01_V_H128` (V-only full 128-dim FWHT) | `0.003378` (`1.20×`) | `0.002265` (`4.10×`) | `0.132711` (`1.15×`) | **Accepted (offline foldable into `v_proj`/`o_proj`)** |
| `Step 4 + T01_V_H128` | **`0.000735` (`5.53×`, 99.2% Top-1)** | **`0.001549` (`6.00×`)** | **`0.015861` (`9.60×`, 98.4% Top-1)** | **Best joint fidelity candidate** |
| `T01_K_H128` (K-only Hadamard) | `0.003012` (`1.35×`) | `0.009584` (`0.97×`, max `0.218`) | `0.084038` (`1.81×`) | **Rejected under shift (CarrierKV caution confirmed)** |
| `T02_V_H16` (block-16 local FWHT on V) | `0.008319` (`0.49×`) | `0.009691` (`0.96×`) | `0.226613` (`0.67×`) | **Rejected (dominated across all 3 regimes)** |
| `X10_V_PERM` (standalone static V sort) | `0.005047` (`0.81×`) | `0.010114` (`0.92×`) | `0.151287` (`1.01×`) | **Rejected standalone** (`1.08×` only w/ Step 4) |
| `P0. Prefill Q_i8 + P_u8` | `0.004219` (`0.96×`) | `0.011023` (`0.84×`) | `0.325576` (`0.47×`) | Old CUDA prefill |
| `P1. Prefill Q_i15 (X08) + P_u8` | **`0.003382` (`1.20×`)** | **`0.010314` (`0.90×`)** | **`0.155565` (`0.98×`, `2.09×` vs P0)** | **Accepted & deployed in CUDA prefill** |
| `P2. Prefill Q_i8 + P_u16 (X09)` | `0.004337` (`0.94×`) | `0.011165` (`0.83×`) | `0.325532` (`0.47×`) | **Rejected (zero gain over P0)** |
| `X13/X19` 1M-Token 128-Split Reduction | `seq_kv = 1,048,576`, `splits = 128` | `max_abs = 6.570e-05` | `rel_l2 = 4.286e-05` vs FP64 oracle | **Verified numerically stable** |

---

## 5. Step 6 SmoothQuant Multi-Domain Calibration & Per-Group `α` Validation

Tooling: `tools/smoothquant_fold.py` (`build-corpus`, `calibrate --optimize-alpha`, `fold --alpha-mode per-group`), regression-tested by `tests/test_smoothquant_fold.py`.

- **Corpus (`build-corpus`):** `256` calibration lines harvested across `559` multi-domain files (`prose_docs: 450`, `cpp_gpu: 171`, `shaders: 74`, `python: 4` + synthetic prose/math/JSON/dialogue); `32` strictly disjoint validation lines across `140` unseen files (`file_overlap = 0`, `line_overlap = 0`).
- **48-Layer `gemma-4-12B-it` BF16 Calibration (`160` samples, `37,788` effective tokens, `96` groups, `0` skipped, `1m43s` on RTX 5080):**
  - Observed `max_outlier_ratio = 650.47×` (nearly `2×` higher than an 8-sample subset at `334.2×`).
  - Per-group MSE reduction: `W8A8` geomean **`8.38×`** (up to `505.04×`, `α ∈ [0.45..0.85]`, mean `0.63`); `NVFP4` balanced geomean **`1.39×`** (up to `12.39×`, `α ∈ [0.45..0.85]`, mean `0.66`; `W4A4` selected identity `α = 0.00` on clean FFN layers).
- **Strictly Held-Out Multi-Domain Validation (`147` Prefill + `83` ForcedDecode `M=1` positions, `ref = gemma-4-12B-it` BF16, `f16_compat = 0` on all runs):**

| Format | Mode | Prefill Mean KL | Prefill Max KL | Prefill Top-1 | ForcedDecode Mean KL | ForcedDecode Max KL | ForcedDecode Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **W8A8** (`native_w8a8=984`) | `identity (s=1)` | 1.2739 | 26.660 | 67.35% | 0.9094 | 23.572 | 77.11% |
| **W8A8** | `global α=0.75` | **0.6923** | 9.581 | 73.47% | **0.3758** | **7.807** | **83.13%** |
| **W8A8** | `per-group (mean 0.63)` | 0.7341 | **7.201** | **74.15%** | 0.5070 (med **0.030**) | 8.768 | 77.11% |
| **NVFP4** (`w4a4=184, w4a16=656`) | `identity (s=1)` | **1.8690** | 20.235 | 57.82% | **1.0164** | 21.337 | **77.11%** |
| **NVFP4** | `global α=0.35` *(rejected)* | 2.0454 | 19.174 | 55.10% | 1.2379 | 18.661 | 72.29% |
| **NVFP4** | `per-group (mean 0.66)` | 1.8832 (med **0.640**) | 22.796 | **61.90%** | 1.1661 (PPL **1.287**) | **16.817** | 75.90% |
| **Mixed W8A8+NVFP4** (`w8a8=552, w4a16=288`) | `identity (s=1)` | 1.6388 | **18.758** | 65.99% | 1.0833 | 23.510 | 74.70% |
| **Mixed W8A8+NVFP4** | `global α=0.50` | 1.5235 | 24.012 | 63.95% | 0.6630 | 19.883 | **81.93%** |
| **Mixed W8A8+NVFP4** | **`per-group (attn W8A8 + FFN NVFP4)`** | **1.4401** | 24.246 | **71.43%** | **0.5922** (`1.83×` cut) | **6.933** (`3.39×` cut) | 79.52% |

---

## 6. Step 8 Final 5-Backend Revalidation & Hardware Limitations

### 6.1 Live Verified Regression Suites (All Exit 0)

| Host / Hardware | Backends Exercised | Suites Passing (100%) |
|---|---|---|
| Local AMD Phoenix APU (Ryzen 7 7840HS + Radeon 780M `gfx1103`) | `cpu:0` (AVX-512), `hip:0` (`gfx1103`), `vulkan:0` (RADV) | `test_kv_q8_nvfp4`, `test_smoothquant_w8a8`, `test_kv_quant_splitk_qknorm`, `test_nvfp4_gemma4_moe`, `test_vulkan_parity`, `test_model_formats`, `test_smoothquant_fold.py` |
| Remote CT 121 (i7-14700K + RTX 5080 `sm_120a` + UHD 770) | `cuda:0` (`sm_120a`), `vulkan:0` (Mesa ANV), `cpu:0` (AVX2/AVX-VNNI) | `test_kv_q8_nvfp4`, `test_smoothquant_w8a8`, `test_kv_quant_splitk_qknorm`, `test_nvfp4_gemma4_moe`, `test_vulkan_parity`, `test_model_formats` |
| Remote CT 129 (oneAPI 2026.3 SYCL UHD 770) | `xpu:0` (Level-Zero), `xpu:1` (OpenCL), `cpu:0` | `test_kv_q8_nvfp4`, `test_smoothquant_w8a8`, `test_kv_quant_splitk_qknorm` |

*(Step 8 caught and fixed a real parity gap in `backends/cpu/cpu_attention.cpp`: `attention_fp_batch_range_avx2` Phase 2 lacked the 30-bit split P-weight precision used by `attention_fp_batch_range_avx512` under `HI_PREC_Q`, causing `Gemma4 NVFP4 E2E` on Intel AVX2 hosts to cross `rel = 0.10495`. Matching AVX-512's 30-bit split restored full parity and brought CT 121 to 6/6 pass.)*

### 6.2 Offline Multi-ISA Compile Verification & Physical Hardware Limitations

- **Offline ROCm Clang (`hipcc`) Multi-ISA Verification (all exit 0):**
  - `OFFLINE_HIP_OK: gfx906` (AMD Instinct MI50)
  - `OFFLINE_HIP_OK: gfx1100` (AMD Radeon RX 7900 XTX)
  - `OFFLINE_HIP_OK: gfx1201` (AMD RDNA4)
  - `OFFLINE_HIP_OK: gfx942` (AMD Instinct MI300X / CDNA3)
  - `OFFLINE_HIP_OK: gfx950` (AMD Instinct MI350 / CDNA4)
- **Hardware Limitations:** No physical AMD Instinct MI50 (`gfx906`), Radeon RX 7900 XTX (`gfx1100`), RDNA4 (`gfx1201`), CDNA3/4 (`gfx942`/`gfx950`), or Apple Metal devices are attached to the available test hosts; HIP execution was verified live on Radeon 780M (`gfx1103`) and offline-compiled for all 5 additional AMD ISAs above.
