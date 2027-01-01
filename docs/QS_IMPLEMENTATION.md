# QS across backends

We have enough evidence to retain QS1 through QS4 as candidates. The work now is to make the same precision policy and packed KV cache executable on NVIDIA, AMD, Intel and CPU, with one definition of the numbers each backend consumes. A device's instruction set determines how we perform an operation. It must not determine what QS3 means. We will develop one packed integer algorithm as the portable implementation, targeting Vega20 through RDNA3 and Pascal through Ada. Native FP4 and FP8 matrix operations accelerate that contract where available.

The priority is NVFP4 values. We will keep Q8_0 and FP16 keys while we improve V. We want FP16-equivalent fidelity, and we want to know where we stand against Q4 and Q8 at every step. A 2–3x attention speedup over FP16 remains a research objective. Neither speed nor fidelity is assumed from the storage size.

## 1. Starting point and scope

This proposal is based on [main at 970c86a](https://github.com/RakuenSoftware/Smoothinfer/commit/970c86a759a8a4fb6ff1780653303645cc663896) and the [experimental branch at d170f10](https://github.com/RakuenSoftware/Smoothinfer/commit/d170f1082a1652fd97994b78c24feddc05586e67), inspected on 30 December 2026. Main already contains the mixed formats and explicit QS1–QS4 CLI presets. The branch is one commit ahead and adds the adaptive QS-Auto policy, among other CUDA changes. In both, the CLI currently sets a CUDA-specific activation-level environment variable. That is the seam to remove from the public policy.

[PR #147](https://github.com/RakuenSoftware/Smoothinfer/pull/147) defines the original KV research contract. [PR #151](https://github.com/RakuenSoftware/Smoothinfer/pull/151) and the [SmoothQuant strategy](SMOOTHQUANT_STRATEGY.md) cover offline weight folding and W8A8 separately. The [results ledger](SMOOTHQUANT_RESULTS.md) records the experiments that led here. This proposal takes their work into qualification, supersedes earlier candidate mixed-layout sizes for this purpose, and leaves weight calibration and general model loading intact.

One result worth keeping in view: the ledger's earlier Muse-30B RTX 5080 test (section 7.3, 115 prefill and 58 forced-decode positions, FP16 KV reference) records mixed KV mean decode KL of 0.008782 against I8's 0.005564, but max KL of 0.045610 against 0.063026. A lower maximum does not imply a lower mean. Those are historical, reported measurements before subsequent encoder and kernel changes, not qualification of the current branch. The later Gemma-4 experiments reported by the implementation team also vary with chat templating and V-store sensitivity. Reproduce them from the valid BF16 checkpoint. The broken FP8 checkpoint and a nonzero FP16-versus-FP16 baseline cannot establish equivalence.

The plan covers the following five attention and GEMM backends: CPU, CUDA, HIP, Vulkan and XPU. It does not claim that every device has FP4 matrix instructions, or even a packed integer dot instruction. XDNA and other HAL plugins may advertise these operations when qualified; they are outside the first implementation gate. We are not introducing MXFP4/MXFP8, new weight formats, or NVFP4 keys as production defaults in this work.

## 2. QS is a policy, independent of the cache codec

We need to distinguish three decisions. The storage codec determines the historical K and V bytes. The GEMM policy determines activation precision for NVFP4 weights. The attention policy determines the accuracy of the transient QK and PV operations. Today parts of these decisions live in CUDA-specific dispatch.

| Requested policy | K | V | NVFP4-weight activation target | KV bytes per head/token, d=128 |
|---|---|---|---|---:|
| QS1 | Planar Q8_0 | NVFP4 | L1 (single FP4 plane) | 212 |
| QS2 | Planar Q8_0 | NVFP4 | L2 (base plus one residual plane) | 212 |
| QS3 | Planar Q8_0 | NVFP4 | L3 (base plus two residual planes) | 212 |
| QS4 | FP16 | NVFP4 | L3 | 332 |
| QS-Auto | Planar Q8_0 | NVFP4 | L1–L3, selected per operation within a qualified policy | 212 |

QS4 is an explicit choice. Auto does not switch the cache to QS4 or change the precision of already-written pages. The branch's C223 policy is the first Auto candidate: L3 for M <= 32, lm_head, FFN down, output/general projections, L2 for norm input, gate/up and QKV at larger M. The branch's role ablation is not evidence that L1 is universally unsuitable. Requalify it on other architectures and use it only where it earns its cost.

No QS preset is the new default. Retain the existing no-preset behaviour, explicit KV selection, and legacy numerical modes. Resolve argument precedence and incompatible options once at configuration time. A requested QS level may use a higher-accuracy implementation if the resolved plan says so and the user can see it. Do not silently downgrade it. For non-NVFP4 weights, the activation-plane choice is inapplicable; the requested cache and attention policy still apply. Report both the request and actual operations. A Q4_K_M model does not become an NVFP4 weight model when QS3 is selected.

Q and P precision are independent of L1/L2/L3 dense activation precision. Start with the qualified high-precision Q and Triple-P attention from the branch. A backend can use FP32 probability arithmetic, for example, in place of three explicitly quantized passes. Show its error against the same oracle. Single-P and Dual-P remain research controls, not automatic consequences of selecting QS1 and QS2.

## 3. Q4 and Q8 are mandatory references

The comparison needs to include formats we could use instead of NVFP4. Smoothinfer currently exposes I4R and I8 KV modes. Neither is the same thing as GGML Q4_0 or Q8_0. I4R rotates the input with FWHT and uses a per-head FP32 scale. I8 uses a per-head FP32 scale. The mixed key codec uses a planar FP16 scale per 32 channels.

| KV reference | K/V bytes, d=128 | Total | FP16 / total | Purpose |
|---|---:|---:|---:|---|
| FP32/FP32 | 512 / 512 | 1024 | 0.50x | Arithmetic oracle |
| FP16/FP16 | 256 / 256 | 512 | 1.00x | Primary fidelity and speed reference |
| Q8_0/Q8_0 | 136 / 136 | 272 | 1.88x | Blockwise 8-bit KV reference |
| I8/I8 (existing) | 132 / 132 | 264 | 1.94x | Per-head 8-bit KV reference |
| Q4_0/Q4_0 | 72 / 72 | 144 | 3.56x | Plain blockwise 4-bit KV reference |
| I4R/I4R (existing) | 68 / 68 | 136 | 3.76x | Rotated 4-bit KV reference |
| NVFP4/NVFP4 (existing RTN) | 76 / 76 | 152 | 3.37x | Same-bit floating-point control |
| QS1–3 / Auto | 136 / 76 | 212 | 2.42x | Mixed format |
| QS4 | 256 / 76 | 332 | 1.54x | Isolate value error with FP16 K |

These sizes are calculated from the strides in [tensor.h](../include/smoothinfer/tensor.h) and the 18/34-byte GGML weight block definitions, not measured allocations. Q4_0 and Q8_0 reference KV codecs are proposed test work: they are not standalone KV enum variants at the inspected revision. Use the existing weight codec's signed Q4_0 convention (including signed scale, biased nibble and nibble ordering) and Q8_0 block definition. Pin the rounding and tie behaviour against the existing codec. Include a separate planar Q8_0-numerical control using exactly the mixed K codec (quantize with the rounded FP16 scale); the interleaved weight codec may choose codes using a different scale rounding order. Do not assume their bytes or error are identical.

Build the references in the test harness first, with a CPU FP32 attention oracle. For performance claims, implement the corresponding direct packed attention control on each measured backend, using a comparably tuned kernel. A scalar reference is sufficient for a storage-quality claim, not a throughput comparison. Mark timings unsupported until that backend has a fair control. Q4_0/Q8_0 need not become new public production KV presets to make this work.

Hold weights, activation arithmetic, prompts, positions and attention schedule fixed for isolated KV comparisons. For every candidate report against FP16, both 4-bit references and both 8-bit references. Add mixed K/V controls: FP16/Q4_0, FP16/Q8_0, Q4_0/FP16, Q8_0/FP16, Q8_0/Q4_0, I8/FP16 and FP16/I8. They distinguish whether the gain is in the key, value, or weighting operation. Run the existing NVFP4 RTN and SOAR-V controls too.

Separate weight experiments from this matrix. On a common BF16/FP16 source checkpoint, compare existing Q4_0/Q4_K_M and Q8_0 *weight* quantization, W8A8 SmoothQuant, NVFP4 W4A16 and each FP4 activation precision, with FP16 KV fixed. The same source weights, calibration split and tokenizer must be used. On an already-quantized NVFP4 checkpoint we can isolate activation error against its exact W4A16 arithmetic; we cannot infer its loss relative to original BF16 or call another quantized checkpoint a matched weight reference. Report end-to-end QS results separately. Weight-only KLD is not KV-cache KLD.

A smaller format only earns its place if you can see what the saved bytes buy. Publish the absolute K/V storage, allocation overhead, throughput and KLD alongside ratios. Q4 is the low-memory comparator; Q8 is the practical higher-fidelity comparator. Neither is a substitute for the FP16 target.

## 4. One physical representation

For supported head dimensions d in {64, 128, 256, 512}, let align4(n) round bytes up to four. Preserve the existing numerical formats and separate strides.

- **Planar Q8 K.** FP16 scales for each 32-channel block, padded to align4(2 ceil(d/32)), then align4(d) signed bytes. For a finite input block, compute amax/127, round the scale to FP16, form codes using that stored scale and clamp to [-127,127]. A zero scale yields zero codes. Define the rounding mode and nonfinite/overflow path in the codec contract.
- **FP16 K.** 2d bytes of IEEE binary16. No K rotation or additional quantization is implied by QS4.
- **NVFP4 V.** FP32 outer factor g for each token/head, align4(ceil(d/16)) bytes of nonnegative finite E4M3FN micro-scales s, then align4(ceil(d/2)) bytes of E2M1 nibbles. For channel j, Vhat[t,j] = g[t] s[t,floor(j/16)] c[t,j]. Each c is in {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}. Canonicalise zero and padding according to the agreed golden codec; verify the nibble order from the existing implementation.

| Head dimension | Q8 K | FP16 K | NVFP4 V | QS1–3 | QS4 | FP16 pair |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 68 | 128 | 40 | 108 | 168 | 256 |
| 128 | 136 | 256 | 76 | 212 | 332 | 512 |
| 256 | 272 | 512 | 148 | 420 | 660 | 1024 |
| 512 | 544 | 1024 | 292 | 836 | 1316 | 2048 |

At d=128, QS4 saves 180 bytes per head/token (35.16% of FP16 KV); QS1–3 save 300 (58.59%). Those percentages concern K/V payload only. The model weights, graph workspace, allocator and non-attention state are not compressed by changing KV. Sum the actual attention layers and KV heads, their window lengths, page occupancy, TP replication and metadata to get model capacity. Do not multiply by recurrent or GDN-only layers.

Preserve the SIKV v2 layout metadata and independent strides in [kv_cache.cpp](../src/runtime/kv_cache.cpp). Check actual encoder/version fields from the base revision. Where an encoding or transform changes interpretation, add an explicit compatibility identity, and bump the relevant version if required. The old 208-byte mixed format cannot be read as 212-byte data. A better encoder that writes the same valid representation needs reproducibility metadata, not necessarily a new binary format.

The codec owns the normative codebook, scale representation, rounding, saturation, padding and golden vectors. An encoder writes the cache once, after the model's required K/Q normalisation, RoPE and V normalisation. Preserve partial RoPE, sliding windows, attention softcap, GQA and model-specific K=V semantics; a shared source tensor does not make unequal packed K and V representations aliasable. An encoder can use FP32 temporary arithmetic on new tokens. It may not read and requantize the historical cache to improve a later kernel.

## 5. The attention operation must preserve the value codes

Let z[q,t] be the model's scaled QK score after the required mask and logit transforms. P[q,t] = softmax_t(z[q,t]). For a 16-channel V block b:

```text
O[q,j] = sum_t P[q,t] * g[t] * s[t,b] * c[t,j],  j in block b
a[q,t,b] = P[q,t] * g[t] * s[t,b]
O[q,j] = sum_t a[q,t,b] * c[t,j]
```

This last expression is the backend contract. It explains the difficulty with native FP4 hardware. The cache's micro-scales group channels, but PV contracts across tokens. Giving the MMA an arbitrarily re-scaled B matrix does not preserve that expression. Section 8.2 of the results ledger documents the scale-orientation problem and the Blackwell solution.

Blackwell can transpose the raw packed nibbles into its B operand, supply unit B scales, fold the original factors into the transient A operand and use residual FP4 planes for A. The mathematical fold is exact; quantizing a is not. Measure that additional error separately from the V storage error, and accumulate in FP32. Keep online-softmax maxima, normalisers and split-K merge statistics in FP32, with a stable rescale when a new maximum arrives. The denominator remains the sum of the original softmax numerators, not the value-scaled or quantized ones. Handle all-masked tiles without NaNs.

### The portable primitive is a packed four-way integer dot

Signed byte dot products are the common instruction across much of the hardware we want to support. We can use them without changing the NVFP4 representation. Each raw E2M1 code maps exactly to a signed integer d = 2c in [-12,12]; the negative-zero code maps to zero. This uses one signed byte per coefficient in a register, with no new scale or rounding of historical V.

```text
E2M1 nibble:    0  1  2  3  4  5  6   7   8   9   A   B   C   D   E    F
d = 2c:         0  1  2  3  4  6  8  12   0  -1  -2  -3  -4  -6  -8  -12

lambda[q,t,b] = P[q,t] * g[t] * s[t,b] / 2
O[q,j] = sum_t lambda[q,t,b] * d[t,j]
```

The cache still holds eight FP4 codes per 32-bit word. Load that word, losslessly map groups of four codes into instruction-local byte operands, and consume them immediately. A bit permutation or a small register codebook avoids a second quantizer. Do not write the decoded bytes back to memory. This is different from mapping V to Q8 with newly chosen scales: we retain its original FP32 outer factor and E4M3FN micro-scales. For an identical cache, the codebook mapping has zero numerical error. The complete attention calculation still has to be qualified.

The integer dot needs integer operands on both sides. For PV, each token and V channel block has its own lambda, so it cannot be pulled outside the dot as a single original V scale. For a small token tile, choose a transient coefficient scale delta for each query and V channel block, form signed integer coefficients u by rounding lambda/delta, and apply delta to the integer dot in FP32. Study both a single signed byte and a higher-precision residual representation. The same coefficient tile can be reused across the 16 channels sharing its scales. QK uses its existing independent per-32 K scales; it does not share PV's scale orientation.

For a signed 15-bit coefficient control, for example, set u = 128h + l, with h in [-128,127] and l in [0,127]. A signed byte dot on each digit followed by 128 dot(h,d) + dot(l,d) reconstructs the integer dot exactly. The reconstruction of lambda remains approximate because u was rounded. Use independent residual scales if they produce lower error at comparable cost; they require separate scaled accumulators. Bound every integer partial sum and reconstruction before selecting the tile length (a 64-token signed-byte dot with |d| <= 12 and |u_byte| <= 128 has magnitude at most 98,304). Promote or flush in FP32 before overflow, and retain the original online-softmax denominator. Quantizing the coefficient must never quantize that denominator.

Start against the same packed-code FP32 FMA reference, with lambda formed and accumulated in FP32. Measure exact codebook fidelity first, then coefficient error, then whole-model quality and throughput. Single-byte, two-digit and other residual coefficient candidates must earn their place on the Q4/Q8/FP16 comparisons. A packed register FMA may remain faster or more faithful in decode, where an integer PV dot must form and gather coefficients across tokens. We will not force integer PV for a shape that loses.

The portable signed-byte primitive also gives the implementation of Q8 K a direct integer-dot path and gives packed NVFP4 weights a common codebook mapping. For weight GEMM, apply the corresponding scale at every original weight block boundary; the activation arithmetic still has its own L1/L2/L3 qualification and exact-activation control. The shared primitive does not require the same tile shape for all three operations.

Native INT4 and FP8 are optional alternatives to the common signed-byte primitive. For INT4, d = a + 8b with a in [-7,7] and b in {-1,0,1}; this needs up to two dots, still with the original scale factors. For FP8, every E2M1 codebook value is exactly representable in E4M3 (including on devices with a different supported FP8 bias); use the correct device encoding and retain the outer and micro-scales separately. Both are instruction-local operand preparations. Neither proves less total error or higher speed than the portable path. Keep them as capability-selected specialisations, alongside native FP4, rather than new cache formats.

For Q8 K, compute dot products per 32-channel block and apply its stored scale before summing across blocks. Do not combine different block scales into a per-head scale. If Q is transiently quantized, measure the error of Q against a matched FP32 QK control, including scale=1, softcap and large head dimensions. For FP16 K, use the backend's qualified floating-point dot path.

The permissible line is precise:

- **Lossless operand preparation.** Packed bit permutations, transposes, scale exchange, integer code extraction and exact instruction-local decoding into registers are allowed. A hardware FMA may consume a scalar or vector of decoded codebook values and its original scale, with no second quantizer. Decode only the operand being consumed.
- **No expanded historical operand.** Do not materialize V as INT8, FP16 or FP32 tiles in global memory, shared memory, LDS, SLM or persistent scratch. Do not expand K into a historical floating-point tensor either. No shadow cache, regenerated scales or lossy historical V-to-I8 requantization. A register-local exact integer codebook operand is permitted as above, not an I8 KV representation. Packed staging is allowed. FP32 output accumulators and transient Q/P operands are not historical KV.
- **No hidden compatibility path.** A kernel that expands historical V into a tile or requantizes it does not satisfy this contract just because the cache allocation is 4-bit. Retain such a path only as a labelled historical research control, outside qualified QS dispatch. Explicit cross-dtype cache conversion remains a separate user-requested operation and requires new destination metadata.

Audit all paths, including fallback, short-sequence, speculative multi-query verify and prefill. The CPU reference may decode one head or a tiny test tensor for the oracle in the test process. That does not grant the runtime permission to materialize historical KV.

## 6. The HAL owns capabilities and execution policy

Use the existing pluggable HAL in [hal.h](../include/smoothinfer/hal.h). Put QS resolution in the runtime and planner, rather than in CUDA, or a CLI call to set a CUDA environment variable. The model graph submits operations with the resolved policy. The backend selects a kernel that implements it.

Introduce typed requests and capability queries as part of the next compatible HAL evolution. The following sketch describes semantics, not an agreed ABI:

```cpp
struct PrecisionPolicy {
    KvFormatId kv;
    ActivationPrecision nvfp4_act; // L1, L2, L3, exact or adaptive
    AttentionPrecision attention; // QK and PV error contract
    PolicyVersion version;
};
struct PackedAttentionRequest {
    KvFormatId format;
    Shape shape; // hd, Q heads, KV heads, sequence, strides, page layout
    AttentionPrecision precision;
    AttentionFeatures features; // mask, softcap, scale, window, split, GQA
};
struct QualifiedKernel {
    bool supported;
    bool preserves_packed_history;
    ArithmeticClass arithmetic;
    PrecisionClass effective_precision;
    ScratchCost scratch;
    KernelIdentifier id;
};
```

The actual descriptors should extend GemmParams, AttentionParams, KvStoreParams and QkNormRopeParams where appropriate, and reuse existing device and scheduler types. Negotiate plugin ABI/version before enabling new operations. Do not hard-code vendor names in the transformer or memory planner. Capabilities are per device, operation, shape, dtype, mask and precision level, with explicit support for decode, verify and prefill. Advertise signed four-byte vector dot support (including mixed-sign variants where useful), integer matrix shape support, FP8 and FP4 matrix support, wave/subgroup geometry, codebook operand preparation and register/scratch limits. Packed-code FP32 FMA is the portable numerical control. Report the chosen primitive and actual Q/P precision independently of the selected QS level. Capability detection, not a vendor or generation name, determines dispatch.

Resolve the entire execution topology before committing the cache. If a device cannot execute the request, choose a qualified compatible kernel or replan that operation onto a capable device with an explicit placement decision. If neither exists, refuse the requested profile on that topology. Report the reason. A fallback is useful if it obeys the numerical and packed-storage contract, even if it is slower. Record the speed separately.

Precision changes must invalidate activation scratch reuse keys (pointer/generation, shape, role, scale policy, encoder version, number of planes, layout, device and stream/event ownership). The existing fused RMSNorm, Gate/Up, QKV and projection paths must consume the same typed policy. No caller assumes a buffer has three planes because an environment variable was changed.

## 7. Backend work

Develop the portable packed algorithm in shared code first, with thin backend primitives and independent tuning for decode and prefill. Reuse the common CUDA/HIP implementation in [attn_gpu_kernels.h](../backends/common/attn_gpu_kernels.h); keep equivalent Vulkan, XPU and CPU primitives under the same test vectors. Share the signed-code table, exact scale fold, coefficient digit/residual policy, overflow bounds, reduction contract and test fixtures. Backend differences should be in instruction selection, wave geometry, tile sizes, scheduling and lossless packed operand layout. Avoid maintaining a separate mathematical algorithm for every architecture.

Keep the existing native Blackwell kernel and the fastest correct current packed paths as controls. Native FP4, FP8, and integer matrix implementations can replace a portable primitive at dispatch time when they meet the quality, memory and throughput gates.

### Coverage target

The useful commonality is the four-way signed integer dot, which Vega20 and GeForce Pascal (SM 6.1) already have. The following are ISA capabilities or candidates, not claims that Smoothinfer already supports every shape, driver or hardware generation.

| Device family | Common primitive | Optional accelerator / exception |
|---|---|---|
| AMD Vega20 (gfx906, MI50/Radeon VII) | v_dot4_i32_i8 | Native packed INT4 vector dot; no FP4 MMA |
| AMD RDNA1 (gfx101x) | Packed signed dot on supporting devices | gfx1010 lacks the dot instructions; use packed FP32 FMA there. Probe exact ISA. |
| AMD RDNA2 (gfx103x) | v_dot4_i32_i8 | v_dot8_i32_i4 for exact two-component INT4 research |
| AMD RDNA3/3.5 (gfx11) | Signed byte dot | INT8/INT4 WMMA, packed FP16 control |
| AMD RDNA4 (gfx12) | Signed byte dot | INT8/INT4 WMMA, exact FP8 operand mapping |
| AMD CDNA3/4 | Signed byte dot | FP8 MFMA; CDNA4 scaled FP4 with correct original scale orientation |
| NVIDIA Pascal (SM 6.1, e.g. GTX 1080) | dp4a | SM 6.0 (GP100) lacks dp4a; use packed FP32 FMA |
| NVIDIA Volta (SM 7.0) | dp4a | FP16 Tensor Core operand mapping control |
| NVIDIA Turing (SM 7.5) | dp4a | INT8/INT4 matrix dot |
| NVIDIA Ampere (SM 8.x, RTX 3000) | dp4a | INT8/INT4 matrix dot |
| NVIDIA Ada (SM 8.9, RTX 4000) | dp4a | INT8/INT4 matrix dot, exact FP8 mapping |
| NVIDIA Blackwell (SM 12.x) | dp4a control | Native FP4 with the existing scale fold |
| Intel GPU/CPU, other devices | Packed signed dot if advertised | SIMD/DPAS/vector dot as available; FP32 FMA fallback |

Sources for the ISA decisions (reviewed 30 December 2026): LLVM's [gfx906 instruction reference](https://releases.llvm.org/20.1.0/docs/AMDGPU/AMDGPUAsmGFX906.html), [AMDGPU target feature exceptions](https://releases.llvm.org/20.1.0/docs/AMDGPUUsage.html), and [RDNA2 instruction reference](https://releases.llvm.org/18.1.8/docs/AMDGPU/AMDGPUAsmGFX1030.html); AMD's [RDNA3 WMMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html), [RDNA4 WMMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html), [CDNA3 MFMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cdna/cdna3-dense-mfma-builtins.html) and [CDNA4 MFMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cdna/cdna4-dense-mfma-builtins.html) references; NVIDIA's [PTX ISA target notes](https://docs.nvidia.com/cuda/parallel-thread-execution/) for dp4a, integer MMA and FP8/FP4 MMA.

There is a toolchain constraint as well as an ISA constraint. CUDA 13 dropped offline compilation and library support for Pascal and Volta ([CUDA 13 release notes](https://docs.nvidia.com/cuda/archive/13.0.2/pdf/CUDA_Toolkit_Release_Notes.pdf)). Build the legacy CUDA backend targets with a pinned CUDA 12.x toolchain and compatible runtime/driver, separately from the native Blackwell build where necessary. Guard newer instructions and APIs at compile time. Audit the ROCm compiler/runtime support for gfx906 and gfx101x on the actual hosts and keep the Vulkan path available where its device features support the contract. Do not conflate a compiler accepting a target with a supported runtime or measured performance. Mark compile-only and unavailable devices separately.

### Backend integration

| Backend | Packed attention | NVFP4 weight GEMM |
|---|---|---|
| NVIDIA CUDA, Blackwell where qualified | Existing SM120 OMMA scale fold, Triple-P reference, packed register-direct decode, tile/occupancy tuning | Native FP4 MMA / cuBLASLt residual planes, preserve existing fused kernels |
| NVIDIA CUDA, other architectures | Shared signed-code DP4A path; optional INT MMA / FP8; warp exchange and packed FP32 FMA control | Direct packed W4A16 or shared exact codebook dot; qualify high-precision transient integer/matrix alternatives |
| AMD HIP | Shared signed-code dot on Vega20 and supporting RDNA devices, wave/half-wave exchange, optional WMMA/MFMA, packed LDS and GQA reuse | Shared packed NVFP4 dot and DType::NVFP4_SPLIT support; optional integer WMMA/MFMA and scale-aware residual arithmetic |
| Vulkan (AMD RADV, Intel ANV, NVIDIA as available) | Common nibble codec, subgroup shuffle and packed dot when advertised, vendor-specific subgroup/tile choices behind shader dispatch | Packed shader dot/WMMA/cooperative matrix where supported; no required extension on every device |
| Intel XPU | SYCL subgroups, packed codebook, dp4a and joint matrix/DPAS where available; no assumption of FP4 MMA on UHD 770 | SIMD/DPAS packed weights, per-role high-precision activation path |
| CPU | Scalar oracle then AVX2, AVX-VNNI, AVX-512/VNNI where supported; F16C scale decode, vector registers and stable reduction | Direct packed SIMD and exact scaled integer codebook dots; small-M and large-M dispatch |

For Vega20 through RDNA3, the first useful target is the shared signed-byte path with no lossy V conversion. Measure the register lifetime and LDS traffic of v_perm_b32-style extraction where available, a packed signed-code implementation, and register FMA with per-block scaling. Reuse the same fixtures on Pascal through Ada; tune warp and wave scheduling separately. A 32-channel INT8 MMA can match the Q8 K block boundary; the corresponding PV implementation must still account for each token's scale. We may find that the SIMD path is faster at decode and a matrix path wins at prefill. Do not force them to use the same kernel.

For Blackwell, preserve the native FP4 prefill as the specialised implementation to standardize against, including the scale fold and existing tuning. Qualify the common signed-byte path on Blackwell as a comparison and a shape-specific fallback where justified. Measure whether improved register scheduling, packed staging and Q/P reuse reduce its cost at HD=64/128/256/512. For older NVIDIA devices, apply the same software execution contract as AMD and Intel where the instruction set permits it. The hardware-specific high-precision activation implementations need not carry literal FP4 planes where another transient representation is equivalent and qualified. Retain the logical L1/L2/L3 reference encodings in tests and disclose the actual arithmetic used.

For GEMM, let A_L = sum_{i=1..L} A_i, each A_i a scaled FP4 encoding of the residual left by previous planes. Accumulate sum_i W_hat A_i with the correct independently stored scales, measuring against W_hat A in W4A16/FP32 reference arithmetic. That equation permits an implementation to fuse passes or reuse a packed activation. It does not permit silently rounding the weights or conflating A with permanent cache data. Measure FP16 intermediate scratch separately from activation quantization. Dense, grouped MoE, lm_head, fused FFN and projection paths all qualify under the same policy. W8A8 SmoothQuant continues to use its existing separate contract.

## 8. Improving NVFP4 V without adding bytes

The current SOAR-LS v3 candidate uses online least-squares code/scale selection and outer candidates amax/2688 and amax/1792 in [kv_quant.cpp](../src/runtime/kv_quant.cpp). The same format can represent many different code assignments. We should improve those assignments before widening K or inventing a new format.

For fixed codebook assignments c and nonnegative weights w, the continuous optimum for a scalar s is

```text
s* = sum_j w_j v_j c_j / sum_j w_j c_j^2
```

when the denominator is nonzero and the numerator is positive. With a fixed outer factor, use the effective input divided by that factor to solve for each micro-scale. Snap to legal E4M3FN candidates, evaluate the actual stored scales, then refine the outer FP32 factor closed-form against the fixed micro-scales and codes. Treat zero inputs, zero denominator, finite range and clipping explicitly. A lower continuous objective is not proof of a lower objective after scale snapping and code selection. Use deterministic tie-breaking across implementations.

Run the following experiments with the same 76-byte V at d=128:

| Experiment | Candidate | What would justify keeping it |
|---|---|---|
| V01 | RTN, 4-over-6, SOAR-LS v1/v2/v3 with candidate/rounding order frozen | Establish byte-exact and per-model score baseline |
| V02 | Alternate discrete scale candidates, local joint code/scale search and outer refinement | Lower held-out KV and model error, acceptable encode time |
| V03 | Channel weighting based on held-out activation/attention and output-projection sensitivity | Benefit beyond unweighted MSE on several domains; no outlier regression |
| V04 | Norm-preserving and spike-aware objectives, especially Gemma-4 v_norm | Improved attention output and full-model tail KL rather than lower raw MSE alone |
| V05 | Optional calibrated per-head/channel factors; only invertible transforms | No new per-token bytes, explicit profile identity, net quality benefit after all overhead |
| V06 | Packed kernel loss isolation, exact P vs Single/Dual/Triple-P and transient Q controls | Separate codec error from execution error |
| V07 | Training-free error feedback or code assignment refined against block/output loss | Offline or append-local work only, no historical re-encoding or extra cache planes |

For V03, independent reconstruction MSE is an approximation. The output error for fixed P is (P Delta V) times the output projection, so cross-token covariance and projection sensitivity can change which errors matter. Use calibration-only data to estimate nonnegative weights or a small block metric. Validate against actual attention outputs and logits, and account for the per-token encoder cost. Preserve raw V for offline analysis only.

A rotation is not automatically safe just because it is orthogonal. With a fixed orthogonal R on the channel axis, Q' = QR and K' = KR preserve QK scores in exact arithmetic if they share the basis after the relevant RoPE. V' = VR preserves the attention output only if the corresponding inverse is applied or folded into the correct output projection. Q/K equalisation uses reciprocal scaling and must preserve the same dot product. Softcap, partial RoPE, head mapping and residuals matter. No per-token untracked rotations. Full Hadamard on V regressed the earlier Gemma evaluation; keep it as a negative control and revisit only with a specific hypothesis and fresh evidence. Default to identity transforms.

Select modifications on a calibration cohort and freeze them before the held-out runs. Test the chosen encoder bit-for-bit on all five backends and keep the previous version as a comparison. No model-specific calibration must be required merely to execute QS.

## 9. Packed cache across memory tiers

A page has one versioned format and one transformation profile, independent of who wrote it. GPU, host, mapped or pinned RAM, and any NVMe tier can transport the same bytes. Placement may pack or gather complete head slices and change the physical device layout losslessly, but must preserve the logical representation and the ability to export canonical bytes. The scheduler accounts for both K and V strides and alignment, including per-layer head dimensions, GQA, windows and capacity. No device-local FP16 copy.

Extend existing PagedKVCache copy, save/load, prefix sharing, fork and disaggregation tests for every QS policy. Exercise CUDA -> HIP/Vulkan, CPU -> GPU, XPU and cross-TP redistribution when routes and live hardware exist, including split prefill/decode, append after transfer, eviction/reload, and prefix sharing between QS1/2/3 with identical codec and transform identity. Changing GEMM policy does not alter the decoder's interpretation of the packed cache, but it can change the activations produced during prefill. Prefix reuse must still key on the complete model, token sequence, model execution/precision policy and profile that produced the cache. Never equate prefixes solely because their strides match.

Same-format transfers must preserve bytes. QS3 -> QS4 is a format change; it requires an explicitly requested conversion or a fresh prefill. FP16 keys reconstructed from Q8 do not restore lost precision. Refuse mismatched metadata, unknown versions and unsupported formats before using the data. Track transfer bytes, staging residency, device synchronisation, page faults and actual effective bandwidth. The compressed wire path is part of the gain.

## 10. Measuring fidelity and speed

### Establish the reference first

Use two distinct numerical oracles: FP32 arithmetic with exact values or values decoded from a specified packed representation (isolates arithmetic); the same model and arithmetic with FP16 KV (isolates storage). For NVFP4 model weights compare exact W4A16/FP32 against L1/L2/L3, then compare complete deployed profiles. Keep weight and activation policy fixed for the pure KV table.

Run FP16 against FP16 before any QS comparison, using the same backend/device placement, seeds, token positions, prompt template, chunking, attention shapes and precision. Forced decode consumes the same teacher-forced continuation in each run, so a different generated token cannot contaminate the next measurement. A nontrivial self-comparison floor (including hybrid GDN models) invalidates an equivalence claim below that floor; diagnose it, or report only differences the harness can resolve. A checkpoint that does not generate coherently in the reference does not qualify anything.

Use real BF16 Gemma-4-12B-it (scale=1, HD=256/512, v_norm), Muse-Glimmer-1.5-30B-NVFP4 (NVFP4 dense projections), Llama-3.1-8B and Qwen4-35B-A3B (hybrid recurrent/attention). Pin exact checkpoint hash, weight dtype and model configuration. Evaluate at least 2,000 held-out scored positions per architecture across independent documents and multiple domains, including chat and relevant raw-text controls; use longer samples for tail estimates. Separate calibration from evaluation by document, not by individual adjacent tokens. Report counts and confidence intervals per model, domain, context bucket and prefill vs decode.

Compute KL(reference || candidate) over the full vocabulary in stable higher-precision arithmetic from the same logits. Report mean, median, p90/p99/p99.9 where supported by sample size, maximum and its input, Top-1, Top-k, PPL and PPL ratio, nonfinite count. At tensor level report K/V relative MSE, attention-output relative L2 and maximum absolute error, QK score error, log-sum-exp and online-softmax error. No claim that KLD losses add across K, V, Q or P; factorised ablations locate sensitivity but interactions can cancel or amplify errors. Compare paired runs and use document- or prompt-level resampling, not independent-token assumptions.

Layer gates: identical-code arithmetic parity against the packed CPU oracle; quality against FP16; then comparison against the Q4 and Q8 controls. Set acceptance margins and the confidence interval method before viewing final held-out data, per workload, from the repeatability floor and application tolerances. An arbitrary fixed KL cutoff or a better max KL on a short run does not establish FP16-equivalent fidelity. Require finite results and no material regression in tail, Top-1, PPL, retrieval or task correctness. If the V ceiling misses this target, record the gap and continue research. Do not lower the target to call it done.

Run generation tests separately: 4K/8K/16K/32K and longer supported contexts, multi-depth needle retrieval (including beginning/middle/end), repeated retrieval, multi-turn chat, math and executable code checks. Use fixed generation budgets sufficient to finish reasoning and record truncated answers separately. Exact-output agreement is evidence for that prompt, not proof of distributional equivalence.

### Measure the operation that consumes the bytes

| Dimension | Minimum test coverage |
|---|---|
| HD | 64, 128, 256, 512 |
| Q shape | M=1 decode, speculative/verify M=2–16, prefill M=32/128/512/1024 |
| Context | short, 4K, 16K, 64K, 128K, 256K, 1M where memory permits |
| Head layout | MHA, GQA 2/4/8 and real model head counts; partial pages and non-multiple tiles |
| Semantics | standard scale, scale=1, softcap, partial RoPE, sliding/global layers, ragged and masked rows |
| Storage | FP16, Q4_0, I4R, Q8_0, I8, symmetric NVFP4, QS1–4, Auto; fixed activation policy for pure attention |
| Arithmetic | exact packed reference, high-precision Q/P and research alternatives |
| Residency | matched fully resident, then controlled tier spill/transfer cases |

Use warm-up and interleaved repeated timings, with synchronized device events for isolated kernels. Record median, p95 and dispersion, device clocks, power/thermal state, toolchain/driver, compiler flags, actual selected kernel, launch occupancy, register spills, instruction counts and packed memory traffic. Report encode/store cost separately and amortised with attention. Compare effective used-byte bandwidth with measured physical traffic, cacheline sectors and hardware bandwidth; distinguish compute-bound prefill from bandwidth-bound decode. Inspect SASS/ISA or SPIR-V, register and scratch metadata, and allocator traces for expanded-history violations. No claim of native hardware MMA without a matching instruction audit.

For full inference, use production prefill with final-token logits, time to first token, tokens/s, inter-token latency p50/p95, 64-token or longer decode, peak and resident VRAM/RAM, power and joules/token. The all-position logits and host transfers used by the KLD harness are not production prefill. Keep page capacities and model placement fixed where possible; report OOMs and run separate equal-memory tests to show the benefit of fitting a larger context. Never claim kernel acceleration from a baseline that spilled weights to another device.

The 2–3x attention objective applies to measured attention latency with matched arithmetic and resident buffers on favourable long-context, bandwidth-bound shapes. A 2.42x payload compression at d=128 does not imply 2.42x end-to-end speed. For example, QS3 and QS4 differ by 120 KV bytes per head/token. The model weights and fixed costs remain. Use measured weight/KV traffic and time fractions to explain full-model results. Keep prefill and decode results separate, and identify any slower shape rather than averaging it away.

### Portable execution ablations

Run the following on each available generation, against the same stored bytes and the FP16, Q4 and Q8 references. Use the same values for the exact-code arithmetic controls even if a faster kernel chooses a different tile shape.

| Experiment | Candidate | Gate |
|---|---|---|
| PINT01 | Exact signed-code table including signed zero and legal scale classes; FP32 FMA reference | Exhaust all 16 nibbles, byte positions, sign combinations and scales. Identical reconstruction of the stored V, no scale regeneration. |
| PINT02 | Four-way signed byte dot, one transient coefficient plane | Separate QK/PV error, overflow and real-model KLD against exact P/Q. Measure registers, loads and spills. |
| PINT03 | Two-digit 15-bit coefficients or independent residual planes | Compare integer reconstruction and tail KL to PINT02; count preparation cost, dot passes and FP32 scale epilogue. |
| PINT04 | Packed signed-code FP32 FMA, optional INT4, INT8 matrix, FP8 and native FP4 | Matched cache, P/Q and shapes; retain specialised kernels only where they improve the measured fidelity/speed tradeoff. |
| PINT05 | Cross-architecture parity and heterogeneous continuation | Compile/ISA audit on advertised targets; live execution separately. No expanded history in memory, no new destination codec, no failure hidden by a vendor fallback. |

Include adversarial coefficient ranges, tiny scales, large v_norm, masked rows, all supported head dimensions and long-context accumulations. For an integer dot, test both the quantized coefficient oracle and exact FP32 coefficient oracle: the former isolates implementation errors and the latter measures the approximation that matters to model output. Publish per-shape results, rather than assuming a common primitive produces uniform speed across GPU generations.

### Qualification reports

Every backend/model report must identify both requested and effective policy; compiler and hardware identity; implementation commit; exact tensor/layout; prompts, tokens and hashes; stage, kernel and placement; sample counts; raw logs and machine-readable metrics; verified code and tests. Include absolute numerical differences and ratios to FP16, Q4 and Q8. Label historical or unverified numbers as such. Keep raw artifacts append-only and mark suspect runs and superseding results. An unsupported shape, missing device, OOM or failed fidelity gate belongs in the report.

## 11. Implementation sequence

Each work package ends in a reviewable commit with regression coverage and a record of what is still unsupported. Start on the current main integration point; incorporate the feature-branch changes through the normal review flow rather than duplicating them. Retain known-good kernels until their replacements pass.

| Milestone | Work and source seams | Exit evidence |
|---|---|---|
| M0: reference freeze | Inspect main and d170f10, reproduce the reported measurements, correct stale format comments and benchmark labels; pin fixtures. Extend tools/ablate_q8_nvfp4_fidelity.cpp, tools/bench_kv_longctx.cpp and KLD runner. | FP16 self-control, Q4_0/Q8_0 codec goldens, I4R/I8 controls, matched reference tables; no new default. |
| M1: canonical codec | Consolidate format descriptors, strides, SOAR-LS v3 and codebook in include/smoothinfer/tensor.h and src/runtime/kv_quant.cpp. Define golden data, encoder and layout IDs. | Golden bytes, exhaustively test 16 E2M1 codes and legal scale classes; zero, sign, tails, outliers, tiny scales, nonfinite handling, round-trip and corruption tests. |
| M2: policy and HAL | Move CLI preset resolution from src/main.cpp environment manipulation into typed runtime/config policy. Extend HAL capabilities/params and the graph/placement negotiation. | Tests for all explicit modes, Auto, unsupported devices, conflicts, no-preset compatibility and independent Q/P precision; same request across devices; logged resolution. |
| M3: portable packed attention | CPU scalar and SIMD reference, shared signed-byte codebook/dot primitive and FP32 FMA control; CUDA (Pascal through Ada), HIP (Vega20 through RDNA3/4), Vulkan and XPU; reuse current Blackwell native path. Audit backends/common/attn_gpu_kernels.h, backends/cuda/cuda_attn_sm120_fp4.cu and cuda_attn_dflash.cu, HIP dispatch, Vulkan shaders including quant_common.glsl, XPU backend and CPU attention. | All head dimensions and attention semantics pass packed arithmetic parity, PINT01–05, code/ISA audit and scratch audit. No historical expansion. Direct packed Q4/Q8 benchmark paths. |
| M4: V fidelity | Execute V01–V07, factorised K/V/Q/P ablations, held-out tests. Keep Q8 and FP16 K fixed. | New encoder only if it improves held-out quality and tails without memory expansion or an unjustified encoding/prefill cost. Publish comparison to FP16, Q4 and Q8, including failures. |
| M5: cross-backend GEMM | Move precision decisions into typed requests and qualify packed NVFP4 weights, transient activation policies and fused scratch accounting across five backends. Preserve SmoothQuant W8A8 and non-NVFP4 weight paths. | L1/L2/L3 per-op and full-model errors against W4A16, Q4/Q8 weight controls where original checkpoint available; M=1–1024 dense/MoE latency, no silent fallback. |
| M6: heterogeneous KV | Test versioned pages, raw TP head redistribution, prefix identity, residency and transfers in src/runtime/kv_cache.cpp and the existing comm/placement machinery. | Bit-exact same-format transfer, continuation parity, mixed-device coverage, measured bytes and memory, explicit failure on incompatible versions. |
| M7: tuning and Auto | Tune prefill and decode independently, register/warp/subgroup tiling, packed vector loads, GQA sharing and stable split-K reductions. Requalify C223 and finer calibrated role/shape policies. | Pareto tables for every profile vs FP16/Q4/Q8, unchanged codec bytes; no default chosen; slower or unsupported paths reported. |
| M8: release qualification | Run full CTest and extended tests, including tests/test_kv_q8_nvfp4.cpp M0–M8, test_kv_quant_splitk_qknorm, test_nvfp4_gemma4_moe, test_smoothquant_w8a8, tests/test_smoothquant_fold.py, and new policy/codec tests. | Live matrix on available CPU (AMD Zen 4 / Intel AVX2-VNNI), RTX 5080 CUDA, Radeon 780M HIP/RADV and Intel UHD 770 ANV/XPU; extend to available Vega20, RDNA1/2, Pascal, Volta, Turing, Ampere and Ada targets. Live results on each generation are required before certifying it. Record legacy toolchain compatibility, compile-only coverage and unavailable hardware separately. |

M0, M1 and M2 establish the reference, storage and request contract before further tuning. M3 and M4 can proceed together once the contract is frozen, using the CPU oracle to avoid attributing backend arithmetic error to the codec. There is no need to delay V fidelity until the GEMM work is complete. Any later change to the codec, numerical policy or kernel invalidates the corresponding qualification result and requires a rerun.

The first delivery is standardisation, not a declaration that all four tiers are optimal. QS3 and QS4 must be viable on hardware that has no FP4 MMA, and QS1 and QS2 must have the same meaning on that hardware. The common signed-byte primitive is the primary engineering target for those devices. Native low-precision matrix instructions are optimisations of that common contract, not prerequisites. If Q8 remains more faithful for a model, retain that finding and the Q8 option. If a 4-bit format beats a QS mode on the workload that matters, show it. We have useful preliminary results, but the gap between NVFP4 V storage and FP16-equivalent fidelity is the work that remains.
