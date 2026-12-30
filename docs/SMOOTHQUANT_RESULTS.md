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

---

## 7. Planar `FP16/32` (`Q8_0`) Key Layout + `NV4_soarLS` Value Upgrade Across All 5 Backends

### 7.1 Physical Layout & Bit-Exact Encoding Contract

- **Primary `KVDType::Q8_NVFP4` Key Layout (Planar `FP16` per 32 elements):** `[n_blk32 × uint16_t IEEE-754 FP16 scales, 4B-aligned][head_dim × int8_t contiguous payload]`:
  - `HD=64`: `4 + 64 = 68 B` K + `40 B` V = **`108 B/head/tok`** (`2.37×` vs `256 B` FP16)
  - `HD=128`: `8 + 128 = 136 B` K + `76 B` V = **`212 B/head/tok`** (`2.42×` vs `512 B` FP16)
  - `HD=256`: `16 + 256 = 272 B` K + `148 B` V = **`420 B/head/tok`** (`2.44×` vs `1024 B` FP16)
  - `HD=512`: `32 + 512 = 544 B` K + `292 B` V = **`836 B/head/tok`** (`2.45×` vs `2048 B` FP16)
  - `KVDType::I8` (`--kv-dtype i8`) remains **unchanged** (`4 B FP32 + head_dim B int8 = 132 B` @ `d=128`).
  - Hardware alignment: `k=32` matches `mma.m16n8k32.s8` 1:1 in CUDA prefill (no K re-quantization), maps to a single 5-shuffle warp butterfly (`XOR 1,2,4` → multiply `FP16/32` scale → `XOR 8,16`) in CUDA/HIP Split-K decode (`0` stack/local spills), and aligns 1:1 with AVX-512 32-byte int8 loads.
- **Online Value Upgrade (`NV4_soarLS`, zero extra KV bytes, zero attention-loop overhead):** On every 16-element NVFP4 value block, each candidate encoding scale `{sc6, sc6_ceil, sc4, sc4_ceil}` also evaluates the decoupled least-squares E4M3FN stored scale `ls_c = f32_to_fp8_e4m3_pos((num / den) / head_scale)` over the same winning nibbles, selecting the lowest-MSE `(stored_scale, nibbles)` pair identically across CPU, CUDA, HIP, Vulkan, and Intel XPU.
- **Vulkan Split-K DP4A Exact Phase 2 + `X08` 15-bit `Q`:** Replaced 7-bit `wh0` P-quantization + 4×4 transpose in `attention_splitk_gqa_dp4a.comp` with exact integer `int8` × `fma(pw * s_veff, float(v_i8), o)` plus `X08` 15-bit `Q`, cutting Vulkan decode parity error across `HD=64–512` by `200×` (`0.000881 → 0.000002–0.000004`) and matching CUDA/HIP Split-K precision.

### 7.2 Resolution of `FP32/64` vs `FP16/32` Anomaly & Online V Ablation (1,416 Real Tokens, 48-Layer `gemma-4-12B-it` BF16)

Evaluated across `1,416` real held-out assistant tokens spanning `16` domains on 48-layer `gemma-4-12B-it` BF16 (`ref_nll = 5.218`, `ref_ppl = 184.66`, RTX 5080):

| Configuration (16-Domain Held-Out, 1,416 Tokens) | K-Only Mean KL | K-Only Max KL | Combined Mean KL | Combined p99 KL | Combined Max KL | Top-1 | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `K:FP32/HD + V:NV4_x05` (Legacy, `208 B`) | 0.011906 | 7.167 | 0.1169 | 1.241 | 14.31 | 89.2% | Superseded |
| `K:FP32/64 + V:NV4_x05` (Control, `212 B`) | 0.008820 | 6.997 | 0.1072 | 1.333 | 14.12 | 89.1% | Control (285-tok anomaly was 1-tok V noise) |
| `K:FP16/32 + V:NV4_x05` (`212 B`) | **0.002084** (`5.71×` vs HD, `4.23×` vs 64) | **0.4815** (`14.5×` lower) | 0.1116 (med **0.01145**) | 1.153 | 14.08 | **90.0%** | Strong K winner |
| **`K:FP16/32 + V:NV4_soarLS` (Shipped Primary, `212 B`)** | **0.002084** | **0.4815** | **0.088488** (`1.26×` vs `x05`) | **0.946722** (`1.22×`) | **7.257974** (`1.94×`) | **90.0%** | **Production Primary** |
| `K:FP16/32 + V:RHT+soarLS` (Full Hadamard V) | 0.002084 | 0.4815 | 0.2310 *(2.6× worse)* | — | — | 83.9% | **Rejected** (destroys `v_norm` block sparsity) |

### 7.3 Real-Model Isolated KV KLD on 52-Layer `Muse-Glimmer-1.5-30B-NVFP4` (RTX 5080, `ref = f16`)

`--model /opt/models/Muse-Glimmer-1.5-30B-NVFP4 --devices-use cuda:0 --ref-devices cuda:0 --kld --kld-mode both --ref-kv-dtype f16` (`115` prefill + `58` forced-decode `M=1` positions, `0` nonfinite, `f16_compat = 0`):

| KV Dtype | Bytes/hd (`d=128`) | Prefill Mean KL | Prefill p99 KL | Prefill Max KL | Prefill Top-1 | Decode `M=1` Mean KL | Decode `M=1` p99 KL | Decode `M=1` Max KL | Decode `M=1` Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nvfp4` | 152 B (`3.37×`) | 0.081225 | 0.300887 | 1.121439 | 85.22% | 0.027765 | 0.166131 | 0.219160 | 91.38% |
| `i8` | 264 B (`1.94×`) | 0.053728 | 0.296298 | 0.359651 | 86.09% | 0.005564 | 0.045968 | 0.063026 | 98.28% |
| **`q8-nvfp4` (`FP16/32 + SOAR-LS`)** | **212 B (`2.42×`)** | **0.053211** | **0.208660** | **0.233765** | **87.83%** | **0.008782** | **0.041891** | **0.045610** | **98.28%** |

*(On real 52-layer `Muse-Glimmer-1.5-30B-NVFP4`, `q8-nvfp4` uses `20%` less KV memory than `i8` while **outperforming `i8`** on prefill mean/p99/max KL and Top-1, matching `i8` at `98.28%` Top-1 in forced decode `M=1`, and beating `i8` on decode p99/max KL! On 48-layer `gemma4-12b-fp8.rad` hybrid `HD=256/512` unscaled `scale=1.0` prefill, `q8-nvfp4` achieved `70.59%` Top-1 vs `67.65%` for `i8` and `41.18%` for `nvfp4`.)*

### 7.4 Controlled Ablation Matrix Retaining `FP32/64` and `FP16/16` Controls (`tools/ablate_q8_nvfp4_fidelity.cpp`)

| Variant | Regime A Mean KL (vs Base) | Regime B Shift Mean KL (vs Base) | Regime C Unscaled Softcap Mean KL (vs Base) |
|---|---:|---:|---:|
| `0. Legacy FP32/HD + NV4_std (208 B)` | 0.004066 (`1.00×`) | 0.009290 (`1.00×`) | 0.152235 (`1.00×`) |
| `C1. Ctrl FP32/64 + NV4_x05 (212 B)` | 0.003407 (`1.19×`) | 0.009978 (`0.93×`) | 0.137930 (`1.10×`) |
| `K0. Primary FP16/32 + NV4_x05 (212 B)` | 0.003492 (`1.16×`) | 0.009912 (`0.94×`) | 0.123909 (`1.23×`) |
| **`K1. Primary FP16/32 + SOAR-LS (212 B)`** | **0.003414 (`1.19×`)** | **0.008655 (`1.07×`)** | **0.123284 (`1.23×`)** |
| `C2. Ctrl FP16/16 + SOAR-LS (220 B)` | 0.003378 (`1.20×`) | 0.008444 (`1.10×`) | 0.125119 (`1.22×`) |
| `K2. Primary FP16/32 + SOAR-LS + T03` | **0.002866 (`1.42×`)** | **0.008502 (`1.09×`)** | **0.077402 (`1.97×`)** |
| `K3. Primary + SOAR+Sens46+T03+Cen` | 0.004053 (`1.00×`) | **0.001981 (`4.69×`)** | **0.038836 (`3.92×`)** |
| `P0. Primary Prefill Q_i8 + P_u8` | 0.004031 (`1.01×`) | 0.009470 (`0.98×`) | 0.276501 (`0.55×`) |
| **`P1. Primary Prefill Q_i15(X08) + P_u8`** | **0.003364 (`1.21×`)** | **0.008714 (`1.07×`)** | **0.122649 (`1.24×`)** |

### 7.5 Multi-Head-Dimension (`HD = 64, 128, 256, 512`) Decode & Prefill Benchmarks Across All 5 Backends

Measured via `tools/bench_kv_longctx.cpp` (`H=32, KVH=8`, `q8-nvfp4` vs `f16`, 100% `OK` finite outputs):

| Backend / Device | Workload | `HD=64` (`q8-nvfp4` / `vs_F16`) | `HD=128` (`q8-nvfp4` / `vs_F16`) | `HD=256` (`q8-nvfp4` / `vs_F16`) | `HD=512` (`q8-nvfp4` / `vs_F16`) |
|---|---|---:|---:|---:|---:|
| **CUDA `cuda:0` (RTX 5080 `sm_120a`)** | Decode `128K` (`seq_q=1`) | `0.869 ms` (`0.47×`) | **`0.515 ms` (`1.58×`)** | **`0.846 ms` (`1.65×`)** | **`1.128 ms` (`2.58×`)** |
| **CUDA `cuda:0` (RTX 5080 `sm_120a`)** | Decode `1M` (`seq_q=1`) | — | **`3.875 ms` (`1.60×`, `459 GB/s`)** | — | — |
| **CUDA `cuda:0` (RTX 5080 `sm_120a`)** | Prefill `4K` (`seq_q=512`) | `0.621 ms` (`0.57×`) | **`0.737 ms` (`1.07×`)** | **`1.175 ms` (`1.06×`)** | `27.91 ms` (`0.12×`) |
| **HIP `hip:0` (Radeon 780M `gfx1103`)** | Decode `16K` / `32K` (`seq_q=1`) | `1.22 ms` (`1.07×`) / `1.65 ms` | **`0.835 ms` (`2.16×`)** / `1.73 ms` | `2.41 ms` / **`2.17 ms` (`2.13×`)** | **`2.11 ms` (`2.81×`)** / **`3.77 ms` (`3.08×`)** |
| **HIP `hip:0` (Radeon 780M `gfx1103`)** | Prefill `2K` (`seq_q=512`) | **`6.33 ms` (`1.25×`)** | `10.88 ms` (`0.93×`) | `19.58 ms` (`0.76×`) | `96.21 ms` (`0.42×`) |
| **Vulkan `vulkan:0` (Radeon 780M RADV)** | Decode `16K` / `32K` (`seq_q=1`) | **`0.994 ms` (`2.57×`)** / `1.71 ms` | **`0.959 ms` (`4.34×`)** / **`1.89 ms` (`3.35×`)** | **`1.20 ms` (`5.25×`)** / **`2.55 ms` (`4.07×`)** | **`2.30 ms` (`6.97×`)** / **`3.94 ms` (`8.02×`)** |
| **Vulkan `vulkan:0` (Radeon 780M RADV)** | Prefill `2K` (`seq_q=512`) | **`6.44 ms` (`1.11×`)** | `16.75 ms` (`0.65×`) | `33.63 ms` (`0.53×`) | **`63.81 ms` (`1.51×`)** |
| **Vulkan `vulkan:0` (Intel UHD 770 ANV)** | Decode `16K` (`seq_q=1`) | **`6.26 ms` (`113.7×`)** | **`7.27 ms` (`8.75×`)** | **`12.95 ms` (`9.45×`)** | **`116.1 ms` (`1.28×`)** |
| **Vulkan `vulkan:0` (Intel UHD 770 ANV)** | Prefill `1K` (`seq_q=256`) | **`75.2 ms` (`6.33×`)** | **`84.6 ms` (`7.86×`)** | **`151.8 ms` (`7.90×`)** | **`1626 ms` (`1.16×`)** |
| **Intel XPU `xpu:0` (UHD 770 Level-Zero)** | Decode `16K` (`seq_q=1`) | `107.3 ms` (`0.73×`) | **`9.32 ms` (`15.61×`)** | `414.1 ms` (`0.68×`) | `831.2 ms` (`0.66×`) |
| **Intel XPU `xpu:0` (UHD 770 Level-Zero)** | Prefill `1K` (`seq_q=128`) | **`255.0 ms` (`1.04×`)** | **`497.0 ms` (`1.03×`)** | `981.3 ms` (`0.99×`) | **`1950 ms` (`1.02×`)** |
| **CPU `cpu:0` (Ryzen 7 7840HS AVX-512)** | Decode `16K` (`seq_q=1`) | **`0.885 ms` (`3.61×`)** | **`2.57 ms` (`1.84×`)** | **`4.50 ms` (`2.56×`)** | **`6.79 ms` (`2.90×`)** |
| **CPU `cpu:0` (Ryzen 7 7840HS AVX-512)** | Prefill `2K` (`seq_q=512`) | **`32.3 ms` (`1.44×`)** | **`54.0 ms` (`1.59×`)** | **`103.0 ms` (`2.05×`)** | **`192.2 ms` (`5.44×`)** |
| **CPU `cpu:0` (i7-14700K AVX2)** | Decode `16K` (`seq_q=1`) | **`1.79 ms` (`1.06×`)** | **`3.23 ms` (`1.74×`)** | **`7.17 ms` (`2.28×`)** | **`14.24 ms` (`1.64×`)** |

### 7.6 5-Backend + 5-Offline-ISA Parity Revalidation Summary

- **Decode max abs diff vs CPU across ALL `HD ∈ {64, 128, 256, 512}`:** `cuda:0` (`2e-6–3e-6`), `hip:0` (`2e-6–4e-6`), `vulkan:0` RADV (`2e-6–4e-6`), `vulkan:0` Intel ANV (`2e-6–3e-6`), `xpu:0` Level-Zero (`2e-6`), `xpu:1` OpenCL (`2e-6`).
- **Bit-preserving `PagedKVCache::copy_from`:** `13,568 bytes` (`212 B/head/tok`) verified bit-identical `cpu:0 → {cuda:0, hip:0, vulkan:0, xpu:0}`.
- **Suites passing 100%:** `test_kv_q8_nvfp4`, `test_kv_quant_splitk_qknorm`, `test_smoothquant_w8a8`, `test_nvfp4_gemma4_moe`, `test_vulkan_parity`, `test_model_formats`, `test_tier23_awq_gdn_lora_kld`, `tests/test_smoothquant_fold.py`, plus offline `hipcc` compiles for `gfx906`, `gfx1100`, `gfx1201`, `gfx942`, and `gfx950`.

---

## 8. Blackwell `sm_120a` Native FP4 Audit, SM120 Hybrid FP4 Attention Kernel, Cross-Backend Optimization & Versioned `SIKV` v2

### 8.1 Blackwell `sm_120a` SASS Disassembly Audit (`cuobjdump -sass` on `libsi_cuda.so`)

Every CUDA NVFP4 execution path in `libsi_cuda.so` (CUDA 13.5, `sm_120a`, RTX 5080) was audited directly via `cuobjdump -sass` (verified by actual SASS opcodes rather than dispatch labels):

| Execution Path | Kernel / Library | Observed `sm_120a` SASS Opcodes | Native FP4 TC (`OMMA`)? | Finding / Action |
|---|---|---|---|---|
| **Dense `NVFP4` GEMM (`M >= 16` planar / `M >= 32` dequant)** | `cuBLASLt` (`CUDA_R_4F_E2M1 + VEC16_UE4M3`) | `cuBLASLt` FP4 TC cubins + `F2FP.SATFINITE.E2M1.F32` | **Yes** | Optimal zero-weight-copy native FP4 TC for planar weights; `M=1..15` uses hardware `F2FP.F16.E2M1.UNPACK_B` coalesced GEMV (bandwidth-bound). |
| **GGML Mixed-Precision MoE (`Q4_K`/`IQ3_XXS`/etc.)** | `k_moe_grouped_nvfp4_mma_{gate_up_mixed,down_ff512}` | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | **Yes** | Already native Blackwell FP4 MMA (`126–512` `OMMA` per kernel). |
| **MXFP4 Non-Gated MoE** | `k_moe_grouped_mxfp4_mma_{up_relu_sqr,down}` | `OMMA.SF.16864.F32.E2M1.E2M1.E8` | **Yes** | Already native Blackwell MXFP4 MMA. |
| **Pure `DType::NVFP4` Grouped MoE (`cuda_moe_hc_gdn.cu:1025`)** | `k_moe_grouped_nvfp4_f16_tc_{gate_up,down}` | `F2FP.F16.E2M1.UNPACK_B:16`, `HMMA.16816.F32:32` | **No (FP16 `HMMA`)** | **Unnecessary FP16 conversion on Blackwell**: `BlockNVFP4` (`float d` + 4×`UE4M3` + 8×`u32` nibbles per 64 elems) is unpacked to `__half` and run on FP16 `HMMA` instead of native `OMMA.SF.16864` with per-K-block FP32 `d` scaling. Flagged as a concrete Blackwell follow-up. |
| **`Q8_NVFP4` (`KV_DT=9`) Attention (Before)** | `k_attention_prefill_fa2_i8_tc` / `k_attention_splitk_gqa` | `IMMA.16832.S8.S8`, `IMMA.16832.U8.S8` / `dp4a` | **No (INT8 `IMMA`)** | Unpacked canonical NVFP4 `V` to `int8` via `unpack_nv4_rep`. |
| **Symmetric `NVFP4/NVFP4` (`KV_DT=5`) Attention (Before)** | `k_attention_prefill_fa2_i8_tc` / `k_attention_prefill_fa2_fp8_fp4_tc` | `IMMA.16832.S8.S8` + `IMMA.16832.U8.S8` (and unused `QMMA.16832.F32.E4M3.E4M3`) | **No (INT8 `IMMA` / FP8 `QMMA`)** | Even `fa2_fp8_fp4_tc` emitted FP8 `QMMA` (not FP4 `OMMA`) and was not routed for `KV_DT=5/9`. |
| **`Q8_NVFP4` & `NVFP4` Attention (After — SM120 Hybrid)** | `k_attention_prefill_fa2_sm120_fp4` (`backends/cuda/cuda_attn_sm120_fp4.cu`) | `KV_DT=9`: `IMMA.16832.S8.S8` (QK) + **`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`** (PV); `KV_DT=5`: **100% `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`** (QK + PV, zero `IMMA`) | **Yes (Verified via `cuobjdump -sass`)** | Emits `8–32` `OMMA` per tile (`X09`) and `16–64` `OMMA` (`Dual-FP4`), plus `F2FP.SATFINITE.{E2M1,E4M3}` and `F2FP.F16.{E2M1,E4M3}`. |

### 8.2 SM120 Native FP4 Hybrid Attention Kernel & Canonical Scale-Orientation Analysis

Canonical packed KV (`212 B/head/tok` @ `HD=128`: `136 B` planar FP16/32 Q8_0 K + `76 B` SOAR-LS NVFP4 V) stores `V[t, d] = g_t * s_{t, d>>4} * q_{t, d}` with per-token FP32 outer scale `g_t` and per-16-channel `UE4M3` inner scales `s_{t, b}` along `D`. Because `PV = P @ V` contracts along the **token axis (`K = 64`)** rather than `D`, native `OMMA.SF.16864` `sfb` only supplies one `UE4M3` scale per 16 tokens per channel—so absorbing arbitrary per-token `s_{t, b}` into `B` would require a lossy online second quantization of historical `V` (prohibited).

**Zero-Re-Quantization Exact Scale Folding (`k_attention_prefill_fa2_sm120_fp4`):**
- Raw canonical `V` nibbles `q_{t, d}` are transposed 8×8 in registers via `__byte_perm` (`0.44` ops/elem) and fed **bit-for-bit untouched** as `B` with unit `sfb = 0x38383838u` (`4 × UE4M3(1.0)`).
- Each 16-channel block `b = d >> 4` shares the exact per-token scale `w_{t, b} = g_t * s_{t, b}` across two `N=8` tiles (`nt = 2b, 2b+1`). We fold `w_{t, b}` into the FP32 softmax probabilities `P_tilde_b[q, t] = P[q, t] * g_t * s_{t, b}` and quantize along the `K=64` token axis in `4 × 16`-token micro-blocks using hardware `F2FP.SATFINITE.{E4M3,E2M1}` with peak-`4.0` scaling (reduces worst-case E2M1 step from `1/6 = 16.7%` to `1/8 = 12.5%`):
  - **Mode 1 (`X09`, `DUAL_P=false`):** FP32 outer scale + `4 × UE4M3` hardware inner scales (`1 OMMA` per `N`-tile).
  - **Mode 2 (`Dual-FP4`, `DUAL_P=true`):** Two-pass residual `P = P_hi + P_lo` (`2 OMMA` per `N`-tile), cutting worst-case probability error to `(1/8)^2 = 1.56%` (`~7.5`-bit effective floating-point mantissa) with FP32 accumulation and tight `r0`/`r1` register recycling.
- **Architectural Tradeoff Quantified:** Preserving untouched canonical `V` with exact per-16-channel scales requires quantizing `P_tilde_b` `HD/16` times per 64-token tile (`4×` at `HD=64`, `8×` at `HD=128`, `16×` at `HD=256`, `8×`/warp at `HD=512` `kSplitD4`), whereas `fa2_i8_tc` quantizes `P` once per 32-token tile at the cost of collapsing `V`'s `UE4M3` scales into a per-token/quarter `int8` scale.

### 8.3 Blackwell RTX 5080 (`sm_120a`) A/B Comparison: Native SM120 FP4 vs Optimized INT8 TC vs FP16

#### Throughput, Occupancy, Register Pressure & Isolated Error (`H=32, KVH=8`, `SI_CUDA_FA2_SM120_FP4_MODE={0,1,2}`)

| Workload | `HD` | KV Mode | `INT8 TC` (`MODE=0`) | `SM120 FP4 X09` (`MODE=1`) | `SM120 FP4 Dual-P` (`MODE=2`) | `F16` Ref | `sm120_fp4` Regs / CTAs/SM (`X09` / `Dual`) |
|---|---:|---|---:|---:|---:|---:|---|
| **Prefill (`sq=512, ctx=4096`)** | `64` | `q8-nvfp4` | `0.611 ms` (`0.58×`) | **`0.423 ms` (`1.44×` vs I8)** | **`0.571 ms` (`1.07×` vs I8)** | `0.355 ms` | `128 / 128` (`2` CTAs/SM) |
| **Prefill (`sq=512, ctx=4096`)** | `64` | `nvfp4` | `0.635 ms` (`0.56×`) | **`0.420 ms` (`1.51×` vs I8)** | **`0.554 ms` (`1.15×` vs I8)** | `0.355 ms` | `128 / 128` (`2` CTAs/SM) |
| **Prefill (`sq=512, ctx=4096`)** | `128` | `q8-nvfp4` | **`0.694 ms` (`1.14×` vs F16)** | `0.733 ms` (`1.08×` vs F16) | `1.062 ms` (`0.74×` vs F16) | `0.791 ms` | `128 / 128` (`2` CTAs/SM, spills) |
| **Prefill (`sq=512, ctx=4096`)** | `128` | `nvfp4` | `0.716 ms` (`1.11×` vs F16) | **`0.662 ms` (`1.19×` vs F16)** | `0.946 ms` (`0.84×` vs F16) | `0.791 ms` | `128 / 128` (`2` CTAs/SM, spills) |
| **Prefill (`sq=512, ctx=4096`)** | `256` | `q8-nvfp4` | **`1.031 ms` (`1.21×` vs F16, `66.6 TF`)** | `1.290 ms` (`0.97×` vs F16) | `2.622 ms` (`0.48×` vs F16) | `1.247 ms` | `255 / 255` (`1` CTA/SM) |
| **Prefill (`sq=512, ctx=4096`)** | `256` | `nvfp4` | `1.278 ms` (`0.98×` vs F16) | **`1.270 ms` (`0.98×` vs F16)** | `2.675 ms` (`0.47×` vs F16) | `1.247 ms` | `255 / 255` (`1` CTA/SM) |
| **Prefill (`sq=512, ctx=4096`)** | `512` | `q8-nvfp4` | `5.518 ms` (`0.63×` vs F16) | **`4.536 ms` (`1.22×` vs I8)** | `5.678 ms` (`0.61×` vs F16) | `3.475 ms` | `250 / 250` (`1` CTA/SM, `0 B` spills) |
| **Prefill (`sq=512, ctx=4096`)** | `512` | `nvfp4` | `7.417 ms` (`0.47×` vs F16) | **`4.226 ms` (`1.76×` vs I8)** | **`5.395 ms` (`1.37×` vs I8)** | `3.475 ms` | `226 / 242` (`1` CTA/SM, `0 B` spills) |
| **Batched Decode (`sq=16, ctx=32K`)** | `64` | `q8-nvfp4` | `0.436 ms` (`3.34×` vs F16) | **`0.356 ms` (`4.09×` vs F16)** | `0.485 ms` (`3.00×` vs F16) | `1.455 ms` | `128 / 128` (`2` CTAs/SM) |
| **Batched Decode (`sq=16, ctx=32K`)** | `128` | `q8-nvfp4` | **`0.488 ms` (`3.77×` vs F16)** | `0.608 ms` (`3.04×` vs F16) | `0.858 ms` (`2.15×` vs F16) | `1.841 ms` | `128 / 128` (`2` CTAs/SM) |
| **Batched Decode (`sq=16, ctx=32K`)** | `256` | `q8-nvfp4` | **`0.755 ms` (`5.21×` vs F16)** | `1.399 ms` (`2.81×` vs F16) | `2.100 ms` (`1.87×` vs F16) | `3.931 ms` | `255 / 255` (`1` CTA/SM) |
| **Single-Token Decode (`sq=1, ctx=131K`)** | `64 / 128 / 256 / 512*` | `q8-nvfp4` | **`0.316 / 0.375 / 0.840 / 0.587 ms`** | *(uses half-warp `dp4a`)* | *(uses half-warp `dp4a`)* | `0.405 / 0.812 / 1.419 / 1.496 ms` | **`359 / 592 / 524 / 747 GB/s`** (`1.28× / 2.17× / 1.69× / 2.55×` vs F16; `*65K` @ `HD=512`) |

#### Isolated Execution Error (`sq=64, ctx=256`, vs FP32 CPU on Quantized KV) & Real-Model Isolated KV KLD (`ref = f16`)

| Metric / Model | `INT8 TC` (`MODE=0`) | `SM120 FP4 X09` (`MODE=1`) | `SM120 FP4 Dual-P` (`MODE=2`) |
|---|---:|---:|---:|
| **Isolated Error (`q8-nvfp4`, `HD=64/128/256/512` RMSE)** | `0.00036 / 0.00033 / 0.00034 / 0.00039` | `0.00619 / 0.00661 / 0.00711 / 0.00804` | `0.00054 / 0.00055 / 0.00058 / 0.00058` |
| **Isolated `test_kv_q8_nvfp4` `pre65` `max_diff` (`64..512`)** | `0.0070–0.0111` (**PASS**) | `0.1305–0.1539` (1/8 E2M1 step) | **`0.0089–0.0128`** (**PASS**, 11× tighter than X09) |
| **`Muse-Glimmer-1.5-30B-NVFP4` (100% `cuda:0`, 52L, `HD=128`, 109 pos)** | `mean=0.0717`, `Top-1=82.57%`, `PPL=1.083` | `mean=0.0729`, **`Top-1=88.07%`**, **`PPL=1.044`** | `mean=0.0736`, **`Top-1=88.07%`**, **`PPL=1.045`** |
| **`Qwen4-35B-A3B` (40L GDN+Attn, `HD=256`, 351 pos)** | `mean=0.0738`, `p99=0.625`, `max=0.806`, `Top-1=90.03%` | `mean=0.0995` *(+35%)*, `p99=1.322` *(2.1×)*, `max=2.303` *(2.9×)* | **`mean=0.0660`** *(−11% vs I8)*, `med=0.00126` *(2.6× lower)*, **`Top-1=91.45%`** |
| **`Gemma-4-12B-FP8` (48L, `HD=256+512`, `scale=1.0`, 23 pos)** | **`mean=0.5073`**, `max=1.226` *(15-bit `HI_PREC_Q` fits!)* | `mean=0.7228`, `max=2.296` *(8-bit Q at HD=256)* | `mean=1.0596`, `max=3.290` *(8-bit Q at HD=256)* |

**Empirically Calibrated Auto Dispatch Policy (`SI_CUDA_FA2_SM120_FP4_MODE` unset):**
- **Blackwell `sm_120a`/`sm_121a` (`has_fp4_mma_`):** Routes `HD == 64` (`KV_DT=9` or `KV_DT=5` scaled) and `HD == 512, KV_DT == 5` (`nvfp4`, `1.37×` faster than INT8) to **`k_attention_prefill_fa2_sm120_fp4` (`DUAL_P=true`)**; retains optimized **INT8 TC (`k_attention_prefill_fa2_i8_tc`)** for `HD == 128`, `HD == 256` (preserving 15-bit `HI_PREC_Q` for `scale=1.0` Gemma-4 and `1.5×–2.5×` throughput advantage over `Dual-P`), and `HD == 512, KV_DT == 9`; retains half-warp dual-token 15-bit-Q `dp4a` (`k_attention_splitk_gqa`) for `seq_q == 1` single-token decode.
- **Pre-Blackwell GPUs (`!has_fp4_mma_`):** Retain optimized INT8 TC (`fa2_i8_tc`) and half-warp `dp4a` decode unconditionally.
- `SI_CUDA_FA2_SM120_FP4_MODE={0,1,2}` remains exposed for deterministic A/B verification (`0`=INT8, `1`=SM120 FP4 X09, `2`=SM120 FP4 Dual-P).

### 8.4 Cross-Backend Optimizations, Algebraic `SOAR-LS`, Intel XPU Multi-HD & Versioned `SIKV` v2

1. **18-Variant `gemma-4-12B-it` BF16 NVFP4 V Ablation (48L, `T=638`, `V=262,144`, RTX 5080):**
   - Confirmed unweighted algebraic `SOAR-LS` (`{sc6, sc6c, sc4, sc4c} + LS`) achieves **`mean_KL=0.5155`**, `max=9.153`, `Top-1=69.75%` — **beating legacy `I8/I8`** (`mean_KL=0.5652`, `max=20.842`), and fixed a **`2.17×` regression** caused by CPU `kv_quant.cpp`'s prior weighted heuristic (`mean_KL=1.121–1.205`). All 14 speculative extra variants (`soarLS2`, `soarGLS`, `soarWide`, `head_l2`, `head_half`, `sc3c`, `phase4`, etc.) were empirically dominated and rejected.
2. **Zero-Second-Loop Algebraic `SOAR-LS` Across All 5 Backends:**
   - Implemented register-cached `bx[16]` + algebraic `sum_xx - 2*s*sum_xq + s^2*sum_qq` scoring in CPU, CUDA/HIP, Vulkan GLSL, and Intel XPU SYCL (golden FNV-1a `V_x05=0x98f881a9` preserved).
   - RTX 5080 `op_kv_store` (`seq=4096, KVH=8`): `HD=64: 0.081 ms (252 GB/s)`, `HD=128: 0.085 ms (475 GB/s)`, `HD=256: 0.095 ms (851 GB/s)`, **`HD=512: 0.164 ms (986 GB/s)`**.
3. **CUDA Half-Warp Dual-Token 15-bit-Q Decode (`HD=64/128`, `KV_DT=5/9`) & `HD=512` 4-Way K-Split FA2 INT8 Prefill:**
   - RTX 5080 `HD=64` decode improved from `0.869 ms (0.47×)` to **`0.316 ms (1.28× vs F16, 359 GB/s)`** (`max_diff=3e-6`); `HD=128` improved from `0.515 ms (1.58×)` to **`0.375 ms (2.17× vs F16, 592 GB/s)`** (`max_diff=3e-6`).
   - RTX 5080 `HD=512` `q8-nvfp4` prefill (`sq=512, ctx=4096`) improved `5.1×` from `27.91 ms` to **`5.518 ms`** (full-range `[-120, 120]` exact-multiple `unpack_nv4_rep` + per-quarter `s_vsc[32][4]`).
4. **Intel XPU Multi-HD (`HD=64/128/256/512`) Split-K SIMD16 Decode + Multi-Q Tiled Prefill (`xpu:0`, UHD 770 Level-Zero, CT 129):**
   - **Decode (`seq_q=1, ctx=8192/4096, H=32, KVH=8`):** `HD=64: 2.695 ms (14.50× vs F16)`, `HD=128: 4.633 ms (15.47× vs F16)`, `HD=256: 8.597 ms (16.25× vs F16)`, `HD=512: 15.529 ms (8.80× vs F16)`.
   - **Prefill (`seq_q=128, ctx=512, H=32, KVH=8`):** `HD=64: 7.854 ms (15.45× vs F16)`, `HD=128: 47.104 ms (4.83× vs F16)`, `HD=256: 101.504 ms (4.47× vs F16)`, `HD=512: 777.086 ms (1.15× vs F16)`.
5. **Versioned Fail-Closed `SIKV` v2 KV Binary Layout Metadata (`include/smoothinfer/tensor.h`, `src/runtime/kv_cache.{h,cpp}`, `tests/test_kv_q8_nvfp4.cpp` M6):**
   - Persists explicit `KVBinaryLayoutDescriptor` (`format_version=2`, `layout_version=2` for `Q8_NVFP4` planar FP16/32, `k_head_stride`, `v_head_stride`) on disk and validates exact layout identity on `load_from_file` and heterogeneous `copy_from`, fail-closed rejecting legacy v1 (`208 B`) and mismatched-stride blobs (`M6` PASS across `cpu:0`, `cuda:0`, `hip:0`, `vulkan:0`, `xpu:0`, `xpu:1` with `hetero_diff = 0.000000–0.000002`).
6. **Hardware Verification Scope Note:**
   - **Live hardware verified (100% PASS across 31/31 CTest, `test_kv_q8_nvfp4`, `test_kv_quant_splitk_qknorm`, `test_smoothquant_fold.py`):** AMD Ryzen 7 7840HS (AVX-512), Intel i7-14700K (AVX2), NVIDIA RTX 5080 (`sm_120a`), AMD Radeon 780M (`gfx1103` ROCm HIP + RADV Vulkan), and Intel UHD 770 (ANV Vulkan + oneAPI 2026.3 XPU Level-Zero/OpenCL).
   - **Physical AMD MI50 (`gfx906`) and RX 7900 XTX (`gfx1100`) hardware were not physically attached in this test environment**; all 5 target AMD GPU ISAs (`gfx906`, `gfx1100`, `gfx1201`, `gfx942`, `gfx950`) were verified via offline `hipcc --offload-arch=<isa>` compilation (`5/5 PASS`) alongside live `gfx1103` execution.

---

## 9. P0–P3 Qualification: Blackwell Multi-Plane FP4 (`W4A4`/`W4A8`/`W4A12`), Activation-Weighted `SOAR-LS v2`, Hetero KV & Full-Model Telemetry

### 9.1 Blackwell `sm_120a` Single/Double/Triple-FP4 Prefill Optimization (`Muse-Glimmer-1.5-30B-NVFP4`, RTX 5080 16 GB)

To achieve native FP4 Tensor Core prefill throughput alongside FP16/Q8-equivalent fidelity on canonical `NVFP4` weights, we implemented a unified multi-plane activation decomposition (`L=1` Single-FP4 `W4A4`, `L=2` Double-FP4 `W4A8_FP4`, `L=3` Triple-FP4 `W4A12_FP4`, default `L=3`) with two major Blackwell runtime improvements:

1. **Direct Single-Allocation Host-Staged NVFP4 Weight Loader (`upload_concat_nvfp4_weights`):**
   - Validates uniform per-part `BlockNVFP4.d` and `N % 128 == 0` **before** any GPU allocation, allocates each concatenated projection (`Q+G+K+V`, `Q+K+V`, `Gate+Up`) **once**, and streams packed nibbles (`qs`) plus `128×4`-swizzled `UE4M3` scales (`sf`) directly into final GPU offsets via bounded 2-slot `<= 8 MiB` pinned host staging, returning zero-copy RAII sub-views (`parent_ = cat_buf`).
   - Eliminates temporary GPU concatenation buffers and runtime `cudaMemPoolTrimTo` workarounds: post-load VRAM at `max_seq=16384` (`q8-nvfp4`) drops `-448 MiB` to **`15,197 MiB` (`706 MiB` free)**, and peak prefill VRAM holds at **`15,521–15,553 MiB` (`350–382 MiB` free)** while keeping `chunk=1024` via `Device::reusable_scratch_bytes()`.
2. **Fused Norm -> Multi-Plane `nvfp4_a_` Prequantization (Wave B2):**
   - Warp-convergent 4-lane fused kernels (`k_postnorm_add_rmsnorm_nvfp4<1/2/3>`, `k_add_rmsnorm_nvfp4<1/2/3>`, `k_rmsnorm_nvfp4<1/2/3>`) emit L2-bypass `__stcs` FP16 normalized outputs and pre-swizzled multi-plane `nvfp4_a_` planes in one pass (using peak-`6.0` scaling for `L=1` and peak-`4.0` residual decomposition for `L>=2`), reused directly across `op_fused_ffn_nvfp4`, `op_fused_qkvg_cat_nvfp4`, `op_gemm`, and `op_gemm_multi`.

#### `Muse-Glimmer-1.5-30B-NVFP4` Prefill Scaling & Real-Model Fidelity (`cuda:0`, `max_seq=16384`, `q8-nvfp4`, Zero Overrides)

| Mode (`SI_CUDA_NVFP4_GEMM_LEVELS`) | `PP256` | `PP512` | `PP1024` | `PP2048` | `PP4096` | `PP8192` | `PP16384` | `mean_KL` vs `W4A16` | `Top-1` vs `W4A16` | `PPL` (`ref=4.5784`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Triple-FP4 (`L=3`, default, `W4A12_FP4`)** | `3,410` | `3,999` | **`4,131.4`** | `4,020` | `3,904` | `3,753` | **`3,536`** | **`0.000015`** | **`100.00%`** | **`4.5773`** | `15,553 MiB` |
| **Double-FP4 (`L=2`, `W4A8_FP4`)** | `4,830` | `5,748` | **`5,884.1`** | `5,688` | `5,433` | `5,144` | **`4,744`** | **`0.000702`** | **`99.22%`** | `4.5781` | `15,521 MiB` |
| **Single-FP4 (`L=1`, `W4A4`)** | `8,519` | `9,971` | **`10,000.5`** | `9,451` | `8,756` | `8,055` | **`7,070`** | `0.031138` | `90.59%` | `4.7026` | `15,551 MiB` |

- **Hardware Ceiling Analysis (`M=1024`, `L=3`):** Trunk execution is `243.5 ms` (`4,205 tok/s`; wall `247.86 ms` = `4,131.4 tok/s`), dominated by dense `NVFP4` GEMM (`173.5 ms` vs pure `cuBLASLt` floor `154.4 ms`), attention projections (`46.9 ms`), HC/norms (`11.9 ms`), and SDPA (`11.2 ms`), with the RTX 5080 pinned at **`359.3–360.0 W` / `360 W` TDP** (within ~4–6% of the physical hardware/cuBLASLt ceiling).
- **`FFN_F16=0` vs `FFN_F16=1` Check:** Fused `NVFP4` FFN down-projection preserves full precision (`mean_KL = 0.000015` vs `0.000013` with FP16 FFN). Default `cuda:0+cpu:0` placement places `52/52` layers on `cuda:0` with identical throughput.

### 9.2 Cross-Backend CPU `W4A15_I8` (Dense + MoE) & Activation-Weighted `SOAR-LS v2` Alpha Optimization (P2)

1. **CPU Unified 15-Bit Dual-Plane `W4A15_I8` Dense & MoE (`backends/cpu/cpu_kernels.h`, `cpu_gemm_quant.cpp`, `cpu_moe.cpp`):**
   - Extracted shared `cpu_nvfp4_hi_prec_enabled()` and `quantize_row_q8_1_dual_15bit()` and upgraded both CPU MoE decode (`run_moe_decode_m4`) and prefill (`run_moe_prefill_csr` Stages 1 & 2) to reuse unpacked `NVFP4` weights in registers across both `Q8_1` activation planes (`vec_dot_nvfp4_q8_1_4x4` / `vec_dot_q8_1_quant_mx4_simd`).
   - Resolved the AVX2 `Gemma4 NVFP4 E2E kv=nvfp4` parity threshold on CT 121 (i7-14700K) and kept all CPU/CUDA/Vulkan parity tests green across `L=1/2/3`.
2. **Activation-Weighted `SOAR-LS v2` & `w4a8-soar` / `w4a12-soar` SmoothQuant Alpha (`tools/smoothquant_fold.py`, `tests/test_smoothquant_fold.py`):**
   - Added activation-energy-weighted (`E[h_s^2]`) 6-candidate `SOAR-LS v2` (`fq_nvfp4_soar`), multi-plane activation fake-quantization (`fq_nvfp4_multi`, `L=2/3`), downstream QK-norm/V attention proxy, and `--nvfp4-alpha-objective {balanced,w4a4,w4a16,w4a8-soar,w4a12-soar}` (retaining `"balanced"` as default for backward compatibility).
   - **Verified Synthetic Channel-Outlier Sweep (`tests/test_smoothquant_fold.py`):**
     - `w4a4`: MSE `0.00255`
     - `w4a16` (RTN): MSE `0.00152`
     - Unweighted `SOAR-LS v2` (diagnostic control): MSE `0.00160` (high-activation outlier clipping)
     - **Activation-Weighted `w4a8-soar`:** MSE **`0.00112`** (`alpha=0.4`, `-26.3%` vs RTN `w4a16`, `-56.1%` vs `w4a4`)
     - **Activation-Weighted `w4a12-soar`:** MSE **`0.00104`** (`alpha=0.2`, **`-31.6%`** vs RTN `w4a16`, **`-59.2%`** vs `w4a4`)

### 9.3 Expanded Real-Model Fidelity & Long-Context Needle-in-a-Haystack Retrieval (P2.5, RTX 5080)

| Model | Placement | KV Mode | Evaluation | Result | Prefill Speed |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B-IQ3_XXS.gguf`** | `cuda:0,cpu:0` | `q8-nvfp4` vs `f16` | Forced-decode `M=1` KLD | `mean_KL=0.029466`, `med=0.010357`, `Top-1=90.53%` | — |
| **`Qwen4-35B-A3B-IQ3_XXS.gguf`** | `cuda:0,cpu:0` | `q8-nvfp4` | 4K Multi-Depth Needle (`15/50/85%`) | **3 / 3 PASS** | `8,473–9,901 tok/s` |
| **`gemma-4-12B-it`** (chat-templated) | `cuda:0,cpu:0` | `q8-nvfp4` | 4K Multi-Depth Needle (`15/50/85%`) | **3 / 3 PASS** | — |
| **`gemma4-12b-fp8.rad`** (chat-templated) | `cuda:0` | `q8-nvfp4` | 4K Multi-Depth Needle (`15/50/85%`) | **3 / 3 PASS** | `4,840–5,845 tok/s` |
| **`Muse-Glimmer-1.5-30B-NVFP4`** (`L=2`) | `cuda:0` | `q8-nvfp4` | 16K Multi-Depth Needle (`15/50/85%`) | **3 / 3 PASS** | `4,521–4,661 tok/s` |

### 9.4 End-to-End Heterogeneous KV Qualification (P3.1 — M7)

- **Zero-Requantization Cross-TP `PagedKVCache::copy_from` (`src/runtime/kv_cache.cpp`):** Added a dedicated same-dtype cross-TP-shard raw packed head-slice gather/scatter path so redistributing KV across differing TP topologies (`TP1 <-> TP2`) preserves 100% bit-identical packed `SIKV` v2 bytes with zero FP32 dequantization or re-encoding (matching `save_to_file`/`load_from_file`).
- **M7 Qualification Suite (`tests/test_kv_q8_nvfp4.cpp`):** Verified across heterogeneous device pairs (`vulkan:0 <-> cpu:0` and `hip:0 <-> vulkan:0` on AMD 7840HS+780M, `cuda:0 <-> vulkan:0` on RTX 5080 + UHD 770, and `xpu:0 <-> xpu:1` on Intel UHD 770 oneAPI):
  1. **Disaggregated Prefill -> Decode Migration:** 32-token prefill on `dev0` -> raw `copy_from` wire transfer (`exact 212 B/head/tok`, bit-identical prefix bytes) -> 4-token decode continuation on `dev1` -> attention parity `max_diff <= 4e-6` vs single-device control.
  2. **Prefix Sharing Across Divergent Branches:** 16-token prefix forked to `dev0` and `dev1` with divergent suffixes, confirming 100% bit-identical shared K/V prefix bytes with zero requantization.
  3. **Production `TP1 -> TP2 -> TP1` Head-Slice Redistribution:** 4 KV heads split to `2+2` across `dev0 + dev1` via `PagedKVCache::copy_from`, round-tripped back to `TP1` with 100% bit-identical bytes and `max_diff <= 4e-6` sharded attention parity.
  4. **Storage Audit:** Exact `136 B/head/tok` K + `76 B/head/tok` V = `212 B/head/tok` `total_kv_bytes()`, zero expanded FP historical KV buffers in `PagedKVCache` or any backend.

### 9.5 Full-Model End-to-End Throughput, TTFT, ITL, Memory & Power Benchmarks (P3.2, RTX 5080)

All runs measured warm on RTX 5080 (`cuda:0`, 16 GB VRAM, 360 W TDP) with 64 autoregressive decode tokens per prompt length and continuous 40 ms `nvidia-smi` power/VRAM telemetry:

#### `Muse-Glimmer-1.5-30B-NVFP4` (`52L`, `HD=128`)

| Config (`KV` / `L` / `max_seq`) | Prompt | `TTFT (ms)` | `Prefill (tok/s)` | `Decode (tok/s)` | `ITL p50 (ms)` | `ITL p95 (ms)` | Load / Peak VRAM | Prefill `W` (avg/pk) | Decode `W` (avg/pk) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q8-nvfp4` / `L=3` / `16384` | `512` | `126.75` | `4,039.5` | `49.51` | `20.177` | `20.375` | `15,197 / 15,393 MiB` | `134.8 / 135 W` | `247.2 / 282 W` |
| `q8-nvfp4` / `L=3` / `16384` | `4096` | `1,045.82` | `3,916.6` | `48.55` | `20.537` | `20.808` | `15,197 / 15,553 MiB` | `359.9 / 363 W` | `296.1 / 358 W` |
| `q8-nvfp4` / `L=3` / `16384` | `16320` | `4,612.33` | `3,538.3` | `47.01` | `21.223` | `21.499` | `15,197 / 15,553 MiB` | `360.0 / 362 W` | `299.9 / 359 W` |
| `q8-nvfp4` / `L=2` / `16384` | `512` | `88.91` | `5,758.9` | `49.46` | `20.183` | `20.382` | `15,197 / 15,361 MiB` | `129.1 / 145 W` | `231.3 / 265 W` |
| `q8-nvfp4` / `L=2` / `16384` | `4096` | `755.81` | `5,419.3` | `48.40` | `20.629` | `20.782` | `15,197 / 15,521 MiB` | `353.3 / 361 W` | `298.4 / 360 W` |
| `q8-nvfp4` / `L=2` / `16384` | `16320` | `3,452.33` | `4,727.2` | `47.05` | `21.225` | `21.451` | `15,197 / 15,521 MiB` | `356.3 / 360 W` | `298.0 / 351 W` |
| `q8-nvfp4` / `L=1` / `16384` | `512` | `52.37` | `9,776.2` | `49.43` | `20.190` | `20.440` | `15,197 / 15,359 MiB` | `101.6 / 102 W` | `216.4 / 263 W` |
| `q8-nvfp4` / `L=1` / `16384` | `4096` | `470.98` | `8,696.7` | `48.36` | `20.611` | `20.914` | `15,197 / 15,551 MiB` | `305.9 / 321 W` | `286.7 / 331 W` |
| `q8-nvfp4` / `L=1` / `16384` | `16320` | `2,324.79` | `7,020.0` | `46.95` | `21.263` | `21.488` | `15,197 / 15,551 MiB` | `330.7 / 340 W` | `283.7 / 325 W` |
| `f16` / `L=3` / `4160`* | `512` | `126.62` | `4,043.5` | `51.85` | `19.238` | `19.434` | `15,069 / 15,233 MiB` | `137.5 / 154 W` | `259.0 / 293 W` |
| `f16` / `L=3` / `4160`* | `4096` | `1,064.24` | `3,848.7` | `49.39` | `20.212` | `20.412` | `15,069 / 15,393 MiB` | `359.6 / 361 W` | `299.0 / 346 W` |

*\*`f16` KV at `max_seq=4160` already consumes `15,069 MiB` load / `15,393 MiB` peak on 16 GB VRAM (cannot fit `8K`/`16K`), whereas `q8-nvfp4` fits full `16,384` context at `15,197 MiB` load / `15,553 MiB` peak and runs faster at `PP4096` (`3,916.6` vs `3,848.7 tok/s`).*

#### `Llama-3.1-8B-Q4_K_M` (`32L`, `KVH=8`, `HD=128`, `max_seq=16448`)

| KV Mode | Prompt | `TTFT (ms)` | `Prefill (tok/s)` | `Decode (tok/s)` | `ITL p50 (ms)` | `ITL p95 (ms)` | Load / Peak VRAM | Prefill `W` (avg/pk) | Decode `W` (avg/pk) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f16` | `512` | `55.16` | `9,281.7` | `147.81` | `6.753` | `6.773` | `7,357 / 7,553 MiB` | `87.5 / 87 W` | `134.0 / 175 W` |
| `f16` | `4096` | `425.21` | `9,632.9` | `127.86` | `7.808` | `7.831` | `7,357 / 7,969 MiB` | `299.4 / 311 W` | `303.1 / 311 W` |
| `f16` | `16384` | `2,827.04` | `5,795.5` | `88.03` | `11.360` | `11.384` | `7,357 / 7,969 MiB` | `270.8 / 304 W` | `238.7 / 244 W` |
| `i8` | `512` | `54.61` | `9,376.4` | `147.89` | `6.748` | `6.788` | `6,365 / 6,561 MiB` | `72.5 / 72 W` | `135.1 / 181 W` |
| `i8` | `4096` | `386.36` | `10,601.6` | `132.52` | `7.535` | `7.551` | `6,365 / 6,977 MiB` | `304.8 / 320 W` | `326.4 / 334 W` |
| `i8` | `16384` | `2,140.28` | `7,655.1` | `98.50` | `10.153` | `10.166` | `6,365 / 6,977 MiB` | `346.1 / 356 W` | `314.9 / 338 W` |
| `nvfp4` | `512` | `56.65` | `9,038.7` | `145.53` | `6.860` | `6.879` | `5,917 / 6,113 MiB` | `74.1 / 74 W` | `134.1 / 171 W` |
| `nvfp4` | `4096` | `438.71` | `9,336.4` | `135.91` | `7.342` | `7.361` | `5,917 / 6,529 MiB` | `310.6 / 326 W` | `324.1 / 334 W` |
| `nvfp4` | `16384` | `2,966.50` | `5,523.0` | `110.07` | `9.077` | `9.095` | `5,917 / 6,529 MiB` | `316.2 / 337 W` | `288.8 / 301 W` |
| **`q8-nvfp4`** | `512` | `57.35` | `8,927.3` | `136.27` | `7.329` | `7.355` | **`6,173 / 6,337 MiB`** | `88.5 / 89 W` | `136.2 / 188 W` |
| **`q8-nvfp4`** | `4096` | `425.06` | `9,636.2` | `128.90` | `7.742` | `7.761` | **`6,173 / 6,753 MiB`** | `303.6 / 330 W` | `318.0 / 331 W` |
| **`q8-nvfp4`** | `16384` | **`2,581.20`** | **`6,347.4`** | **`108.02`** | **`9.250`** | **`9.271`** | **`6,173 / 6,753 MiB`** | `338.7 / 351 W` | `299.5 / 317 W` |

- At `16K` context on `Llama-3.1-8B-Q4_K_M`, `q8-nvfp4` delivers **`+22.7%` faster decode (`108.02` vs `88.03 tok/s`)**, **`+9.5%` faster prefill TTFT (`2.58 s` vs `2.83 s`)**, and **`-1,216 MiB` lower peak VRAM** vs `f16`, while also outperforming `i8` in decode (`+9.7%`, `9.25` vs `10.15 ms` ITL) with `-224 MiB` less VRAM.

#### `gemma4-12b-fp8.rad` (`48L`, Hybrid `HD=256/512`, `max_seq=4160`)

| KV Mode | Prompt | `TTFT (ms)` | `Prefill (tok/s)` | `Decode (tok/s)` | `ITL p50 (ms)` | `ITL p95 (ms)` | Load / Peak VRAM | Prefill `W` (avg/pk) | Decode `W` (avg/pk) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f16` | `512` | `88.70` | `5,772.3` | `58.57` | `17.047` | `17.283` | `14,045 / 14,273 MiB` | `116.6 / 117 W` | `194.0 / 229 W` |
| `f16` | `4096` | `633.95` | `6,461.1` | `56.98` | `17.528` | `17.728` | `14,045 / 14,817 MiB` | `325.0 / 348 W` | `279.4 / 336 W` |
| **`q8-nvfp4`** | `512` | `92.45` | `5,537.9` | `55.97` | `17.812` | `18.066` | **`13,245 / 13,473 MiB`** | `109.3 / 122 W` | `190.5 / 219 W` |
| **`q8-nvfp4`** | `4096` | `696.51` | `5,880.8` | `55.45` | `17.975` | `18.249` | **`13,245 / 14,017 MiB`** | `317.1 / 333 W` | `262.0 / 329 W` |

*Notes:* Full-model weights were only mounted on the RTX 5080 testbed (CT 121); the local AMD 7840HS + 780M host and Intel UHD 770 XPU container (CT 129) were verified with the full C++/Python kernel, parity, and heterogeneous KV regression suites (no local full-model weights mounted). Offline AMD `hipcc` compilation (`gfx906`, `gfx1100`, `gfx1201`, `gfx942`, `gfx950`) verifies buildability only and is not a substitute for physical hardware qualification on unattached AMD GPUs.
