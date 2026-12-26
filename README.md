# Smoothinfer

Clean-sheet C++23 heterogeneous LLM inference engine designed from day one to run across mixed-vendor GPUs, mixed-ISA GPUs, integrated GPUs, NPUs, and CPUs in one unified runtime.

## Target Hardware Topologies

- **Mixed-ISA AMD:** Instinct MI50 (`gfx906`) + RX 7900 XTX (`gfx1100`)
- **Cross-Vendor Discrete:** RX 7900 XTX (`Vulkan`/`HIP`) + NVIDIA RTX 5080 (`CUDA`)
- **dGPU + iGPU + CPU:** NVIDIA RTX 5080 (`CUDA`) + Intel iGPU (`Vulkan`/`XPU`) + CPU SIMD
- **APU + NPU + CPU:** AMD Radeon 780M (`Vulkan`/`HIP`) + AMD XDNA1/2 NPU (`amdxdna`) + CPU (`AVX-512`)

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design specification and milestone roadmap.

## Supported Model Formats

Smoothinfer auto-detects model containers via magic bytes, directory markers, direct `.index.json` / shard-1 paths, and file extensions (`--model` / `--inspect` / `--serve` / `--mmproj` / `--lora` / `--cvec`), skipping companion `mmproj*` files during directory auto-selection:

- **GGUF** (`.gguf`, single & multi-shard `*-00001-of-0000N.gguf`, incl. **Unsloth Dynamic (UD)** mixed per-layer/per-projection quants): all 19 native GGML quants (`Q4_0`..`Q8_0`, `Q2_K`..`Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_S`, `IQ1_M`) + native `MXFP4` (39), `NVFP4` (40), `MXFP8` (46), and `I8` — **all natively accelerated on both CPU & Vulkan GPU** — plus extended `Q8_1` (9), `Q8_K` (15), `I16` (25), `I64` (27), `F64` (28), `TQ1_0` (34), `TQ2_0` (35), `Q1_0` (41), `Q2_0` (42).
- **MXFP4 / vLLM / HuggingFace Safetensors** (`.safetensors`, `model.safetensors.index.json`, sharded directories):
  - **Zero-loss native `MXFP4`**: OpenAI `*_blocks`/`*_scales` (2D & 3D MoE + `gpt-oss` expert biases), vLLM `compressed-tensors` (`mxfp4-pack-quantized`), AMD Quark `mxfp4`, and **MLX `mxfp4`** (`U8` & `F8_E8M0` scales).
  - **vLLM & GPU quant formats**: `compressed-tensors` (single & **multi-group dynamic** `config_groups`: `nvfp4-pack-quantized`, `pack-quantized` W2/W4/W8A16 2D & 3D MoE, `int-quantized` W8A8), NVIDIA ModelOpt (`nvfp4`/`fp4`, 2D & 3D MoE `mxfp8`), **Marlin** pre-packed INT4 (`B` + `s`), FP8 (`E4M3` & `E5M2`, 2D & 3D MoE incl. DeepSeek/Unsloth blockwise `weight_scale_inv`), **AWQ, GPTQ & AutoRound** (2/3/4/8-bit, `auto_awq`/`auto_gptq`, `config.json` & `quantize_config.json`), **EETQ** (INT8), **EXL2** (mixed 2..8-bit + `q_invperm`), **EXL3** (`trellis` + `mul1` + Hadamard-128/256), **HQQ** (1/2/3/4/8-bit), **BitsAndBytes** (NF4/FP4 single & double-quant, LLM.int8 `SCB`), **BitNet b1.58** (`U8` packed ternary + `weight_scale`), **Optimum-Quanto** (INT4/INT8 `_data`/`_scale`/`_shift`), **MLX** (`nvfp4` + 2/3/4/5/6/8-bit affine dense & 3D MoE `switch_mlp`), Mistral `params.json` + native consolidated naming, Mixtral `block_sparse_moe`, HF/DeepSeek/Qwen/Llama-4 shared-expert & router naming, VLM `text_config` + `language_model.*` prefixes, vLLM `w13_weight`/`w2_weight`, and fused `qkv_proj`/`wqkv`/`attn_qkv`/`gate_up_proj`/`ffn_gate_up`/3D MoE splitting.
- **Smooth-Radiance `.rad` v2**: zero-copy `plain`, zero-loss native `MXFP4`, general `affine` codecs & transforms (`fwhtN`, `perm`, `givens`), and embedded `RadVocabHeader`.
- **Basalt `.basalt` v2 & v3** (single-file & multi-part `-01.basalt`/`-02.basalt`): `meta`, `gguf` (incl. `F8_E4M3` type 44 & `NVFP4_PLANES` type 45), `dense`/`dense.index`, dense `stq`/`stq.layout`, `experts`/`experts.layout` (v5–v8 incl. NVFP4, EXL3 `160+2K`, and STQ-Trellis `PAIR1` W16/W18 `192..227`), embedded `vision/mmproj` GGUF, and `tokenizer/*`.
- **Strata `.strata` v1.x & Pack Directories**: 4 KiB & 16 KiB ZSTD containers (`S1_25`..`S8_K` + Hadamard-64, `SF4`, `MX8`, `GGUF_RAW`, native GGML trunk formats) and `strata pack map v1` virtual directories (`dense.bin` + `experts.bin`).
- **ONNX `.onnx`** (zero-dependency protobuf reader + external `.data` files, incl. opset-21 `UINT4`/`INT4` & opset-23 `FLOAT4E2M1`) & **PyTorch ZIP `.pt`/`.pth`/`.bin`** (single, direct shard-1, & sharded `pytorch_model.bin.index.json`, `params.json`, PyTorch 2.x `Float8_e4m3fn`/`Float8_e5m2` & `_rebuild_tensor_v3`, safe weights-only Pickle VM).
- **Tokenizers & Stop Tokens**: GGUF embedded, RAD embedded, HF `tokenizer.json`, `vocab.json`+`merges.txt`, SentencePiece `tokenizer.model`, Tiktoken `tokenizer.model`/`*.tiktoken`, and Mistral `tekken.json` (with rank-based BPE merging), plus multi-EOS arrays from `config.json`, `generation_config.json`, and GGUF `eot_token_id`.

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
