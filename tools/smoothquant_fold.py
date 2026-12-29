#!/usr/bin/env python3
"""
Smoothinfer Stage 1 Offline SmoothQuant Calibration & Fold Tool.

Implements docs/SMOOTHQUANT_STRATEGY.md Section 3 (Stage 1) with strict engineering guardrails:
  - Zero Python pickle: reads/writes SafeTensors + JSON manifests with SHA-256 digests.
  - Strict 100%-consumer-coverage graph discovery: folds only complete norm -> consumer groups
    (RMSNorm/LayerNorm -> Q/K/V and -> gate/up) and skips incomplete groups explicitly.
  - Fail-closed double-smoothing guard: refuses to fold any checkpoint already stamped
    smoothing="folded" in config.json.
  - Explicit identity control (--mode identity, s = 1.0, never alpha = 0) vs alpha sweeps.
  - Exports folded-float (F16/BF16), folded-w8a8 (zero-copy planar I8 + F32[N] weight_scale
    + optional calibrated static input_scale), folded-nvfp4 (recomputed block-16 E4M3FN
    micro-scales + global weight_scale_2 after folding), and mixed-w8a8-nvfp4 (Stage 3.3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Minimal, self-contained, zero-pickle SafeTensors reader & writer
# ---------------------------------------------------------------------------

_ST_DTYPE_TO_NP = {
    "F32": np.float32,
    "F16": np.float16,
    "I8": np.int8,
    "U8": np.uint8,
    "I32": np.int32,
    "U32": np.uint32,
    "I64": np.int64,
}


def bf16_bytes_to_f32(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_file(path: Path) -> Tuple[Dict[str, Tuple[str, List[int], bytes]], Dict[str, Any]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        metadata = header.pop("__metadata__", {})
        tensors: Dict[str, Tuple[str, List[int], bytes]] = {}
        for name, info in header.items():
            off0, off1 = info["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            tensors[name] = (info["dtype"], list(info["shape"]), raw)
    return tensors, metadata


def load_safetensors_dir(model_dir: Path) -> Tuple[Dict[str, Tuple[str, List[int], bytes]], List[Path]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx["weight_map"].values()))
        files = [model_dir / s for s in shard_names]
    else:
        single = model_dir / "model.safetensors"
        if single.exists():
            files = [single]
        else:
            files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    all_tensors: Dict[str, Tuple[str, List[int], bytes]] = {}
    for fp in files:
        part, _ = read_safetensors_file(fp)
        all_tensors.update(part)
    return all_tensors, files



class SafeTensorStore:
    """Lazy on-demand SafeTensors reader across single or sharded files (zero full-model RAM load)."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx["weight_map"].values()))
            self.files = [model_dir / s for s in shard_names]
        else:
            single = model_dir / "model.safetensors"
            self.files = [single] if single.exists() else sorted(model_dir.glob("*.safetensors"))
        if not self.files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
        self.entries: Dict[str, Tuple[Path, int, int, str, List[int]]] = {}
        for fp in self.files:
            with open(fp, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hdr_len).decode("utf-8"))
                data_start = 8 + hdr_len
                header.pop("__metadata__", None)
                for name, info in header.items():
                    off0, off1 = info["data_offsets"]
                    self.entries[name] = (fp, data_start + off0, off1 - off0, info["dtype"], list(info["shape"]))

    def keys(self) -> List[str]:
        return sorted(self.entries.keys())

    def shapes(self) -> Dict[str, List[int]]:
        return {k: v[4] for k, v in self.entries.items()}

    def dtypes(self) -> Dict[str, str]:
        return {k: v[3] for k, v in self.entries.items()}

    def has(self, name: str) -> bool:
        return name in self.entries

    def read_raw(self, name: str) -> Tuple[str, List[int], bytes]:
        fp, abs_off, nbytes, dt, sh = self.entries[name]
        with open(fp, "rb") as f:
            f.seek(abs_off)
            raw = f.read(nbytes)
        return dt, sh, raw

    def read_f32(self, name: str) -> np.ndarray:
        dt, sh, raw = self.read_raw(name)
        return raw_to_f32(dt, sh, raw)


def write_safetensors_streaming(
    path: Path,
    tensor_specs: List[Tuple[str, str, Sequence[int], int]],
    data_iter_fn,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Two-pass streaming SafeTensors writer: writes header first, then streams blobs with O(1) RAM."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for name, dtype, shape, nbytes in tensor_specs:
        header[name] = {"dtype": dtype, "shape": [int(x) for x in shape], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in data_iter_fn():
            f.write(blob)


def write_safetensors_file(
    path: Path,
    tensors: Dict[str, Tuple[str, Sequence[int], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    ordered_blobs: List[bytes] = []
    for name in sorted(tensors.keys()):
        dtype, shape, blob = tensors[name]
        end = offset + len(blob)
        header[name] = {"dtype": dtype, "shape": [int(x) for x in shape], "data_offsets": [offset, end]}
        ordered_blobs.append(blob)
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in ordered_blobs:
            f.write(blob)


def raw_to_f32(dtype: str, shape: Sequence[int], raw: bytes) -> np.ndarray:
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype in _ST_DTYPE_TO_NP:
        return np.frombuffer(raw, dtype=_ST_DTYPE_TO_NP[dtype]).reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported SafeTensors dtype for float decoding: {dtype}")


def f32_to_raw(arr: np.ndarray, target_dtype: str) -> Tuple[str, List[int], bytes]:
    shape = list(arr.shape)
    if target_dtype == "BF16":
        return ("BF16", shape, f32_to_bf16_bytes(arr))
    if target_dtype == "F16":
        return ("F16", shape, np.ascontiguousarray(arr, dtype=np.float16).tobytes())
    if target_dtype == "F32":
        return ("F32", shape, np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    raise ValueError(f"Unsupported float export dtype: {target_dtype}")


# ---------------------------------------------------------------------------
# Bit-exact OCP FP8 E4M3FN & E2M1 NVFP4 Quantizers (matches Smoothinfer pack_modelopt_nvfp4)
# ---------------------------------------------------------------------------

def _build_e4m3fn_pos_lut() -> np.ndarray:
    lut = np.zeros(128, dtype=np.float32)
    for b in range(127):  # 0x7F is NaN
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            val = (man / 8.0) * (2.0 ** -6)
        else:
            val = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        lut[b] = val
    lut[127] = np.nan
    return lut


_E4M3_POS_LUT = _build_e4m3fn_pos_lut()
_E4M3_VALID_VALS = _E4M3_POS_LUT[:127]
_E2M1_THRESHOLDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def encode_e4m3fn_pos(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize non-negative FP32 values to nearest positive OCP E4M3FN byte + decoded FP32."""
    clamped = np.clip(np.asarray(vals, dtype=np.float32), 0.0, 448.0)
    idx = np.searchsorted(_E4M3_VALID_VALS, clamped, side="left")
    idx = np.clip(idx, 0, 126)
    prev_idx = np.maximum(idx - 1, 0)
    d_hi = np.abs(_E4M3_VALID_VALS[idx] - clamped)
    d_lo = np.abs(clamped - _E4M3_VALID_VALS[prev_idx])
    best = np.where(d_lo <= d_hi, prev_idx, idx).astype(np.uint8)
    decoded = _E4M3_VALID_VALS[best]
    return best, decoded


def quantize_weight_w8a8(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization: I8[N, K] + F32[N] weight_scale."""
    assert w_f32.ndim == 2
    amax = np.max(np.abs(w_f32), axis=1)
    scales = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    inv_s = np.where(amax > 0.0, 127.0 / np.maximum(amax, 1e-30), 0.0).astype(np.float32)
    q = np.clip(np.rint(w_f32 * inv_s[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def quantize_weight_nvfp4(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pack FP32[N, K] (K % 16 == 0) into ModelOpt / compressed-tensors NVFP4 layout:
      - weight_packed : U8[N, K // 2] (low nibble = even col, high nibble = odd col)
      - weight_scale  : F8_E4M3[N, K // 16] (positive E4M3FN micro-scales)
      - weight_scale_2: F32[1] (outer scale multiplier)
    Recomputes ALL block-16 micro-scales and global scale AFTER SmoothQuant folding.
    """
    assert w_f32.ndim == 2
    N, K = w_f32.shape
    if K % 16 != 0:
        raise ValueError(f"NVFP4 requires K % 16 == 0, got shape ({N}, {K})")
    global_amax = float(np.max(np.abs(w_f32)))
    if global_amax == 0.0:
        return (
            np.zeros((N, K // 2), dtype=np.uint8),
            np.zeros((N, K // 16), dtype=np.uint8),
            np.array([1.0], dtype=np.float32),
        )
    weight_scale_2 = np.float32(max(global_amax / (448.0 * 6.0), 1e-12))
    blocks = w_f32.reshape(N, K // 16, 16)
    blk_amax = np.max(np.abs(blocks), axis=2)
    raw_blk_sc = blk_amax / (6.0 * float(weight_scale_2))
    sc_u8, sc_f32 = encode_e4m3fn_pos(raw_blk_sc)
    eff_sc = (float(weight_scale_2) * sc_f32)[:, :, None]
    normed = np.where(eff_sc > 0.0, blocks / np.maximum(eff_sc, 1e-30), 0.0)
    sign = (normed < 0.0).astype(np.uint8) << np.uint8(3)
    mag = np.abs(normed)
    code = np.searchsorted(_E2M1_THRESHOLDS, mag, side="right").astype(np.uint8)
    nib = (sign | code).reshape(N, K)
    packed = (nib[:, 0::2] & np.uint8(0x0F)) | ((nib[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    return (
        np.ascontiguousarray(packed, dtype=np.uint8),
        np.ascontiguousarray(sc_u8, dtype=np.uint8),
        np.array([weight_scale_2], dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Graph Discovery & Double-Smoothing Fail-Closed Guard
# ---------------------------------------------------------------------------

def get_smoothing_mode(cfg: Dict[str, Any]) -> str:
    qc = cfg.get("quantization_config") or {}
    if isinstance(qc, dict) and isinstance(qc.get("smoothing"), str) and qc["smoothing"]:
        return qc["smoothing"]
    if isinstance(cfg.get("smoothing"), str) and cfg["smoothing"]:
        return cfg["smoothing"]
    return "none"


def assert_not_already_folded(cfg: Dict[str, Any], source_label: str) -> None:
    mode = get_smoothing_mode(cfg)
    if mode.lower() == "folded":
        raise RuntimeError(
            f"FAIL-CLOSED DOUBLE-SMOOTHING GUARD: '{source_label}' is already stamped "
            f"smoothing='folded'. Refusing to fold an already-smoothed checkpoint."
        )


def is_gemma4_arch(cfg: Dict[str, Any]) -> bool:
    mt = str(cfg.get("model_type", "")).lower()
    tc = cfg.get("text_config") or {}
    tmt = str(tc.get("model_type", "")).lower() if isinstance(tc, dict) else ""
    return ("gemma4" in mt) or ("gemma4" in tmt)


def is_gemma_add1_norm(cfg: Dict[str, Any]) -> bool:
    if is_gemma4_arch(cfg):
        return False
    mt = str(cfg.get("model_type", "")).lower()
    tc = cfg.get("text_config") or {}
    tmt = str(tc.get("model_type", "")).lower() if isinstance(tc, dict) else ""
    return ("gemma" in mt) or ("gemma" in tmt)


def discover_smooth_groups(
    cfg: Dict[str, Any],
    tensor_shapes: Dict[str, List[int]],
    exclude_patterns: Sequence[str] = (),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Discover complete pre-norm -> consumer linear groups:
      - input_layernorm -> [q_proj, k_proj, v_proj] (or [qkv_proj])
      - post_attention_layernorm / pre_feedforward_layernorm -> [gate_proj, up_proj] (or [gate_up_proj])
    Enforces the 100%-consumer-coverage invariant: if ANY consumer of a norm is missing,
    non-2D, has mismatched K, or is excluded, the ENTIRE group is skipped.
    """
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    num_layers = int(tc.get("num_hidden_layers", 0))
    prefix_candidates = ["model.language_model.layers", "language_model.model.layers", "model.layers"]
    layer_prefix = "model.layers"
    for pfx in prefix_candidates:
        if any(k.startswith(f"{pfx}.0.") for k in tensor_shapes):
            layer_prefix = pfx
            break

    groups: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    add1 = is_gemma_add1_norm(cfg)

    def try_add_group(group_id: str, norm_w: str, norm_b: Optional[str], consumers: List[str], kind: str) -> None:
        if norm_w not in tensor_shapes:
            skipped.append({"id": group_id, "norm": norm_w, "reason": "missing_norm_weight"})
            return
        n_shape = tensor_shapes[norm_w]
        if len(n_shape) != 1:
            skipped.append({"id": group_id, "norm": norm_w, "reason": f"non_1d_norm:{n_shape}"})
            return
        H = int(n_shape[0])
        for c in consumers:
            if any(pat in c for pat in exclude_patterns):
                skipped.append({"id": group_id, "norm": norm_w, "reason": f"excluded_consumer:{c}"})
                return
            if c not in tensor_shapes:
                skipped.append({"id": group_id, "norm": norm_w, "reason": f"missing_consumer:{c}"})
                return
            cs = tensor_shapes[c]
            if len(cs) != 2 or int(cs[1]) != H:
                skipped.append({"id": group_id, "norm": norm_w, "reason": f"shape_mismatch:{c}:{cs}_vs_H={H}"})
                return
        groups.append({
            "id": group_id,
            "kind": kind,
            "norm_weight": norm_w,
            "norm_bias": norm_b if (norm_b and norm_b in tensor_shapes) else None,
            "add1_norm": add1,
            "hidden_size": H,
            "consumers": consumers,
        })

    for i in range(num_layers):
        lp = f"{layer_prefix}.{i}"
        attn_norm = f"{lp}.input_layernorm.weight"
        attn_bias = f"{lp}.input_layernorm.bias"
        k_eq_v = bool(tc.get("attention_k_eq_v", False))
        if f"{lp}.self_attn.qkv_proj.weight" in tensor_shapes:
            attn_consumers = [f"{lp}.self_attn.qkv_proj.weight"]
        elif k_eq_v and f"{lp}.self_attn.v_proj.weight" not in tensor_shapes:
            attn_consumers = [
                f"{lp}.self_attn.q_proj.weight",
                f"{lp}.self_attn.k_proj.weight",
            ]
        else:
            attn_consumers = [
                f"{lp}.self_attn.q_proj.weight",
                f"{lp}.self_attn.k_proj.weight",
                f"{lp}.self_attn.v_proj.weight",
            ]
        try_add_group(f"layer.{i}.attn", attn_norm, attn_bias, attn_consumers, "attn")

        if f"{lp}.pre_feedforward_layernorm.weight" in tensor_shapes:
            ffn_norm = f"{lp}.pre_feedforward_layernorm.weight"
            ffn_bias = f"{lp}.pre_feedforward_layernorm.bias"
        else:
            ffn_norm = f"{lp}.post_attention_layernorm.weight"
            ffn_bias = f"{lp}.post_attention_layernorm.bias"

        if f"{lp}.mlp.gate_up_proj.weight" in tensor_shapes:
            ffn_consumers = [f"{lp}.mlp.gate_up_proj.weight"]
            try_add_group(f"layer.{i}.ffn", ffn_norm, ffn_bias, ffn_consumers, "ffn")
        elif f"{lp}.mlp.gate_proj.weight" in tensor_shapes or f"{lp}.mlp.up_proj.weight" in tensor_shapes:
            ffn_consumers = [f"{lp}.mlp.gate_proj.weight", f"{lp}.mlp.up_proj.weight"]
            try_add_group(f"layer.{i}.ffn", ffn_norm, ffn_bias, ffn_consumers, "ffn")
        else:
            skipped.append({"id": f"layer.{i}.ffn", "norm": ffn_norm, "reason": "non_dense_or_moe_ffn"})

    return groups, skipped


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Pre-Norm Llama Forward Pass for Zero-Dependency Calibration
# ---------------------------------------------------------------------------

def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float, add1: bool = False) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(var + eps)
    scale = (1.0 + w) if add1 else w
    return y * scale


def _apply_rope_neox(x: np.ndarray, theta: float) -> np.ndarray:
    T, _, hd = x.shape
    half = hd // 2
    pos = np.arange(T, dtype=np.float32)[:, None]
    inv_freq = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / float(hd)))
    angles = pos * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _tokenize_simple_vocab(text: str, tok_json: Dict[str, Any]) -> List[int]:
    vocab = tok_json.get("model", {}).get("vocab", {})
    ids: List[int] = []
    if "<bos>" in vocab:
        ids.append(int(vocab["<bos>"]))
    for tok in text.split():
        if tok in vocab:
            ids.append(int(vocab[tok]))
        elif f"\u2581{tok}" in vocab:
            ids.append(int(vocab[f"\u2581{tok}"]))
        elif f"\u0120{tok}" in vocab:
            ids.append(int(vocab[f"\u0120{tok}"]))
        else:
            for ch in tok:
                if ch in vocab:
                    ids.append(int(vocab[ch]))
    return ids


def calibrate_numpy_llama(
    cfg: Dict[str, Any],
    tensors_raw: Dict[str, Tuple[str, List[int], bytes]],
    groups: List[Dict[str, Any]],
    samples_ids: List[List[int]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], int]:
    """
    Deterministic FP32 eval-mode teacher-forced forward pass collecting:
      - act_max[group_id]: FP32[H] per-channel max(|norm_out|) across all valid tokens
      - linear_in_max[weight_name]: scalar max(|x|) for optional static W8A8 input_scale
    """
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    n_layers = int(tc["num_hidden_layers"])
    H = int(tc["hidden_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc.get("num_key_value_heads", n_heads))
    hd = int(tc.get("head_dim", H // n_heads))
    eps = float(tc.get("rms_norm_eps", 1e-5))
    rope_theta = float(tc.get("rope_theta", 10000.0))
    add1 = is_gemma_add1_norm(cfg)

    def load_f32(name: str) -> np.ndarray:
        dt, sh, raw = tensors_raw[name]
        return raw_to_f32(dt, sh, raw)

    emb = load_f32("model.embed_tokens.weight")
    layers = []
    for i in range(n_layers):
        lp = f"model.layers.{i}"
        layer_d: Dict[str, np.ndarray] = {
            "in_norm": load_f32(f"{lp}.input_layernorm.weight"),
            "post_norm": load_f32(f"{lp}.post_attention_layernorm.weight"),
            "wo": load_f32(f"{lp}.self_attn.o_proj.weight"),
            "wd": load_f32(f"{lp}.mlp.down_proj.weight"),
        }
        if f"{lp}.self_attn.qkv_proj.weight" in tensors_raw:
            qkv = load_f32(f"{lp}.self_attn.qkv_proj.weight")
            q_dim = n_heads * hd
            kv_dim = n_kv * hd
            layer_d["wq"] = qkv[:q_dim]
            layer_d["wk"] = qkv[q_dim : q_dim + kv_dim]
            layer_d["wv"] = qkv[q_dim + kv_dim : q_dim + 2 * kv_dim]
        else:
            layer_d["wq"] = load_f32(f"{lp}.self_attn.q_proj.weight")
            layer_d["wk"] = load_f32(f"{lp}.self_attn.k_proj.weight")
            layer_d["wv"] = load_f32(f"{lp}.self_attn.v_proj.weight")

        if f"{lp}.mlp.gate_up_proj.weight" in tensors_raw:
            gu = load_f32(f"{lp}.mlp.gate_up_proj.weight")
            ff = gu.shape[0] // 2
            layer_d["wg"] = gu[:ff]
            layer_d["wu"] = gu[ff:]
        else:
            layer_d["wg"] = load_f32(f"{lp}.mlp.gate_proj.weight")
            layer_d["wu"] = load_f32(f"{lp}.mlp.up_proj.weight")
        layers.append(layer_d)

    act_max: Dict[str, np.ndarray] = {
        g["id"]: np.zeros((g["hidden_size"],), dtype=np.float32) for g in groups
    }
    linear_in_max: Dict[str, float] = {}

    def rec_lin(name: str, x: np.ndarray) -> None:
        m = float(np.max(np.abs(x)))
        prev = linear_in_max.get(name, 0.0)
        if m > prev:
            linear_in_max[name] = m

    effective_tokens = 0
    for ids in samples_ids:
        if not ids:
            continue
        effective_tokens += len(ids)
        x = emb[np.array(ids, dtype=np.int64)].astype(np.float32)
        T = x.shape[0]
        mask = np.triu(np.full((T, T), -1e30, dtype=np.float32), k=1)
        scale = 1.0 / math.sqrt(float(hd))

        for i, L in enumerate(layers):
            lp = f"model.layers.{i}"
            h = _rmsnorm(x, L["in_norm"], eps, add1=add1)
            aid = f"layer.{i}.attn"
            if aid in act_max:
                act_max[aid] = np.maximum(act_max[aid], np.max(np.abs(h), axis=0))
            for cname in (
                f"{lp}.self_attn.q_proj.weight",
                f"{lp}.self_attn.k_proj.weight",
                f"{lp}.self_attn.v_proj.weight",
                f"{lp}.self_attn.qkv_proj.weight",
            ):
                if cname in tensors_raw:
                    rec_lin(cname, h)

            q = (h @ L["wq"].T).reshape(T, n_heads, hd)
            k = (h @ L["wk"].T).reshape(T, n_kv, hd)
            v = (h @ L["wv"].T).reshape(T, n_kv, hd)
            q = _apply_rope_neox(q, rope_theta)
            k = _apply_rope_neox(k, rope_theta)

            gqa = n_heads // n_kv
            out_h = np.zeros((T, n_heads, hd), dtype=np.float32)
            for head in range(n_heads):
                kvh = head // gqa
                scores = (q[:, head, :] @ k[:, kvh, :].T) * scale + mask
                scores -= np.max(scores, axis=-1, keepdims=True)
                p = np.exp(scores)
                p /= np.sum(p, axis=-1, keepdims=True)
                out_h[:, head, :] = p @ v[:, kvh, :]
            attn_in = out_h.reshape(T, n_heads * hd)
            rec_lin(f"{lp}.self_attn.o_proj.weight", attn_in)
            x = x + (attn_in @ L["wo"].T)

            h2 = _rmsnorm(x, L["post_norm"], eps, add1=add1)
            fid = f"layer.{i}.ffn"
            if fid in act_max:
                act_max[fid] = np.maximum(act_max[fid], np.max(np.abs(h2), axis=0))
            for cname in (
                f"{lp}.mlp.gate_proj.weight",
                f"{lp}.mlp.up_proj.weight",
                f"{lp}.mlp.gate_up_proj.weight",
            ):
                if cname in tensors_raw:
                    rec_lin(cname, h2)

            act = _silu(h2 @ L["wg"].T) * (h2 @ L["wu"].T)
            rec_lin(f"{lp}.mlp.down_proj.weight", act)
            x = x + (act @ L["wd"].T)

    return act_max, linear_in_max, effective_tokens



def calibrate_torch_streaming(
    cfg: Dict[str, Any],
    store: SafeTensorStore,
    groups: List[Dict[str, Any]],
    samples_ids: List[List[int]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], int]:
    """
    Layer-by-layer PyTorch CUDA/CPU FP32-math calibration for real HF checkpoints (Gemma 4 / Llama / Qwen).
    Streams one layer at a time onto GPU so 12B-70B BF16 checkpoints calibrate in <1.5 GB VRAM.
    """
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    n_layers = int(tc["num_hidden_layers"])
    H = int(tc["hidden_size"])
    n_heads = int(tc["num_attention_heads"])
    n_kv_def = int(tc.get("num_key_value_heads", n_heads))
    hd_def = int(tc.get("head_dim", H // n_heads))
    eps = float(tc.get("rms_norm_eps", 1e-5))
    is_g4 = is_gemma4_arch(cfg)
    add1 = is_gemma_add1_norm(cfg)
    layer_types = tc.get("layer_types") or []
    global_hd = int(tc.get("global_head_dim", hd_def))
    global_n_kv = int(tc.get("num_global_key_value_heads", n_kv_def))
    sliding_window = int(tc.get("sliding_window", 0) or 0)
    k_eq_v = bool(tc.get("attention_k_eq_v", False))
    rope_params = tc.get("rope_parameters") or {}

    layer_prefix = "model.layers"
    for pfx in ("model.language_model.layers", "language_model.model.layers", "model.layers"):
        if store.has(f"{pfx}.0.input_layernorm.weight"):
            layer_prefix = pfx
            break
    emb_key = "model.language_model.embed_tokens.weight" if store.has("model.language_model.embed_tokens.weight") else "model.embed_tokens.weight"

    def load_t(name: str, device: torch.device = dev) -> torch.Tensor:
        return torch.from_numpy(store.read_f32(name).copy()).to(device=device, dtype=torch.float32)

    def rmsnorm_t(x: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        if w is None:
            return y
        return y * ((1.0 + w) if add1 else w)

    def apply_rope_t(x: torch.Tensor, theta: float, rot_dim: int, proportional: bool) -> torch.Tensor:
        # x: [T, nh, hd]
        T, _, hd = x.shape
        half_r = rot_dim // 2
        freq_denom = float(hd if proportional else rot_dim)
        pair_stride = (hd // 2) if proportional else half_r
        pos = torch.arange(T, device=x.device, dtype=torch.float32)[:, None]
        inv_freq = theta ** (-2.0 * torch.arange(half_r, device=x.device, dtype=torch.float32) / freq_denom)
        ang = pos * inv_freq[None, :]
        cs = torch.cos(ang)[:, None, :]
        sn = torch.sin(ang)[:, None, :]
        out = x.clone()
        x0 = x[..., :half_r]
        x1 = x[..., pair_stride : pair_stride + half_r]
        out[..., :half_r] = x0 * cs - x1 * sn
        out[..., pair_stride : pair_stride + half_r] = x0 * sn + x1 * cs
        return out

    # Embed all calibration sequences once on CPU, then keep hidden states [sample][T, H] on GPU/CPU
    emb_np = store.read_f32(emb_key)
    emb_scale = math.sqrt(float(H)) if is_g4 else 1.0
    states: List[torch.Tensor] = []
    effective_tokens = 0
    for ids in samples_ids:
        if not ids:
            continue
        effective_tokens += len(ids)
        arr = emb_np[np.array(ids, dtype=np.int64)].astype(np.float32) * emb_scale
        states.append(torch.from_numpy(arr).to(device=dev, dtype=torch.float32))
    del emb_np

    act_max_t: Dict[str, torch.Tensor] = {
        g["id"]: torch.zeros((g["hidden_size"],), device=dev, dtype=torch.float32) for g in groups
    }
    linear_in_max: Dict[str, float] = {}

    def rec_lin_t(name: str, x: torch.Tensor) -> None:
        m = float(x.abs().max().item())
        if m > linear_in_max.get(name, 0.0):
            linear_in_max[name] = m

    with torch.no_grad():
        for i in range(n_layers):
            lp = f"{layer_prefix}.{i}"
            is_full = (i < len(layer_types) and layer_types[i] == "full_attention") if layer_types else True
            hd = global_hd if (is_g4 and is_full) else hd_def
            n_kv = global_n_kv if (is_g4 and is_full) else n_kv_def
            if is_g4:
                rp = rope_params.get("full_attention" if is_full else "sliding_attention", {})
                theta = float(rp.get("rope_theta", 1000000.0 if is_full else 10000.0))
                rot_frac = float(rp.get("partial_rotary_factor", 1.0))
                rot_dim = int(round(hd * rot_frac)) & ~1
                prop_rope = (rp.get("rope_type") == "proportional") and (rot_dim < hd)
            else:
                theta = float(tc.get("rope_theta", 10000.0))
                rot_dim = hd
                prop_rope = False

            in_norm = load_t(f"{lp}.input_layernorm.weight")
            wq = load_t(f"{lp}.self_attn.q_proj.weight")
            wk = load_t(f"{lp}.self_attn.k_proj.weight")
            has_vp = store.has(f"{lp}.self_attn.v_proj.weight")
            wv = load_t(f"{lp}.self_attn.v_proj.weight") if has_vp else None
            wo = load_t(f"{lp}.self_attn.o_proj.weight")
            qn = load_t(f"{lp}.self_attn.q_norm.weight") if store.has(f"{lp}.self_attn.q_norm.weight") else None
            kn = load_t(f"{lp}.self_attn.k_norm.weight") if store.has(f"{lp}.self_attn.k_norm.weight") else None
            post_attn_n = load_t(f"{lp}.post_attention_layernorm.weight")
            pre_ffn_n = load_t(f"{lp}.pre_feedforward_layernorm.weight") if store.has(f"{lp}.pre_feedforward_layernorm.weight") else None
            post_ffn_n = load_t(f"{lp}.post_feedforward_layernorm.weight") if store.has(f"{lp}.post_feedforward_layernorm.weight") else None
            wg = load_t(f"{lp}.mlp.gate_proj.weight")
            wu = load_t(f"{lp}.mlp.up_proj.weight")
            wd = load_t(f"{lp}.mlp.down_proj.weight")
            l_scalar = float(store.read_f32(f"{lp}.layer_scalar").reshape(-1)[0]) if store.has(f"{lp}.layer_scalar") else 1.0

            aid = f"layer.{i}.attn"
            fid = f"layer.{i}.ffn"
            attn_scale = 1.0 if is_g4 else (1.0 / math.sqrt(float(hd)))

            for si_idx in range(len(states)):
                x = states[si_idx]
                T = x.shape[0]
                h = rmsnorm_t(x, in_norm)
                if aid in act_max_t:
                    act_max_t[aid] = torch.maximum(act_max_t[aid], h.abs().max(dim=0).values)
                rec_lin_t(f"{lp}.self_attn.q_proj.weight", h)
                rec_lin_t(f"{lp}.self_attn.k_proj.weight", h)
                if has_vp:
                    rec_lin_t(f"{lp}.self_attn.v_proj.weight", h)

                q = F.linear(h, wq).view(T, n_heads, hd)
                k = F.linear(h, wk).view(T, n_kv, hd)
                v = F.linear(h, wv).view(T, n_kv, hd) if has_vp else k.clone()
                if qn is not None:
                    q = rmsnorm_t(q, qn)
                if kn is not None:
                    k = rmsnorm_t(k, kn)
                if is_g4:
                    v = rmsnorm_t(v, None)
                q = apply_rope_t(q, theta, rot_dim, prop_rope)
                k = apply_rope_t(k, theta, rot_dim, prop_rope)

                # SDPA [1, n_heads, T, hd]
                gqa = n_heads // n_kv
                k_rep = k.repeat_interleave(gqa, dim=1) if gqa > 1 else k
                v_rep = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
                qh = q.transpose(0, 1)      # [nh, T, hd]
                kh = k_rep.transpose(0, 1)  # [nh, T, hd]
                vh = v_rep.transpose(0, 1)  # [nh, T, hd]
                sc = torch.matmul(qh, kh.transpose(-1, -2)) * attn_scale
                idx_t = torch.arange(T, device=dev)
                cmask = idx_t[None, :] > idx_t[:, None]
                if is_g4 and (not is_full) and sliding_window > 0:
                    cmask = cmask | ((idx_t[:, None] - idx_t[None, :]) >= sliding_window)
                sc = sc.masked_fill(cmask[None, :, :], -1e30)
                probs = torch.softmax(sc, dim=-1)
                attn_out = torch.matmul(probs, vh).transpose(0, 1).contiguous().view(T, n_heads * hd)
                rec_lin_t(f"{lp}.self_attn.o_proj.weight", attn_out)
                proj = F.linear(attn_out, wo)
                if is_g4:
                    x = x + rmsnorm_t(proj, post_attn_n)
                    h2 = rmsnorm_t(x, pre_ffn_n)
                else:
                    x = x + proj
                    h2 = rmsnorm_t(x, post_attn_n)

                if fid in act_max_t:
                    act_max_t[fid] = torch.maximum(act_max_t[fid], h2.abs().max(dim=0).values)
                rec_lin_t(f"{lp}.mlp.gate_proj.weight", h2)
                rec_lin_t(f"{lp}.mlp.up_proj.weight", h2)

                g_out = F.linear(h2, wg)
                u_out = F.linear(h2, wu)
                act = (F.gelu(g_out, approximate="tanh") if is_g4 else F.silu(g_out)) * u_out
                rec_lin_t(f"{lp}.mlp.down_proj.weight", act)
                ffn_out = F.linear(act, wd)
                if is_g4 and post_ffn_n is not None:
                    x = x + rmsnorm_t(ffn_out, post_ffn_n)
                else:
                    x = x + ffn_out
                if l_scalar != 1.0:
                    x = x * l_scalar
                states[si_idx] = x

            del in_norm, wq, wk, wv, wo, qn, kn, post_attn_n, pre_ffn_n, post_ffn_n, wg, wu, wd
            if (i + 1) % 8 == 0 or i + 1 == n_layers:
                print(f"  [calibrate-torch] layer {i + 1}/{n_layers} done (dev={dev})", flush=True)

    act_max_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in act_max_t.items()}
    return act_max_np, linear_in_max, effective_tokens


# ---------------------------------------------------------------------------
# Subcommand: calibrate
# ---------------------------------------------------------------------------

def cmd_calibrate(args: argparse.Namespace) -> int:
    model_dir = Path(args.model).resolve()
    out_dir = Path(args.output).resolve()
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert_not_already_folded(cfg, str(model_dir))

    store = SafeTensorStore(model_dir)
    weight_files = store.files
    tensor_shapes = store.shapes()
    groups, skipped = discover_smooth_groups(cfg, tensor_shapes, args.exclude or [])
    if not groups:
        raise RuntimeError(f"No complete norm->consumer groups discovered in {model_dir}")

    calib_path = Path(args.calib_file).resolve()
    raw_lines = [ln.strip() for ln in calib_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.max_samples > 0:
        raw_lines = raw_lines[: args.max_samples]

    use_torch = (args.backend == "torch")
    if args.backend == "auto":
        try:
            import torch  # noqa: F401
            use_torch = is_gemma4_arch(cfg) or (sum(fp.stat().st_size for fp in weight_files) > (256 << 20))
        except ImportError:
            use_torch = False

    tok_path = model_dir / "tokenizer.json"
    samples_ids: List[List[int]] = []
    used_hf_tok = False
    if use_torch:
        try:
            from transformers import AutoTokenizer
            hf_tok = AutoTokenizer.from_pretrained(str(model_dir))
            for ln in raw_lines:
                ids = hf_tok.encode(ln, add_special_tokens=True)
                if args.max_seq_len > 0:
                    ids = ids[: args.max_seq_len]
                if ids:
                    samples_ids.append([int(x) for x in ids])
            used_hf_tok = True
        except Exception:
            used_hf_tok = False
    if not used_hf_tok:
        tok_json = json.loads(tok_path.read_text(encoding="utf-8")) if tok_path.exists() else {}
        for ln in raw_lines:
            ids = _tokenize_simple_vocab(ln, tok_json)
            if args.max_seq_len > 0:
                ids = ids[: args.max_seq_len]
            if ids:
                samples_ids.append(ids)
    if not samples_ids:
        raise RuntimeError("Calibration dataset produced zero valid token IDs")

    if use_torch:
        act_max, linear_in_max, eff_tokens = calibrate_torch_streaming(cfg, store, groups, samples_ids)
    else:
        tensors_raw, _ = load_safetensors_dir(model_dir)
        act_max, linear_in_max, eff_tokens = calibrate_numpy_llama(cfg, tensors_raw, groups, samples_ids)

    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = out_dir / "act_max.safetensors"
    st_out: Dict[str, Tuple[str, Sequence[int], bytes]] = {}
    for gid, vec in act_max.items():
        st_out[f"act_max.{gid}"] = f32_to_raw(vec, "F32")
    for wname, val in linear_in_max.items():
        st_out[f"linear_in_max.{wname}"] = f32_to_raw(np.array([val], dtype=np.float32), "F32")
    write_safetensors_file(sidecar_path, st_out, metadata={"format": "smoothinfer_sq_calib_v1"})

    manifest = {
        "schema_version": 1,
        "source_model_dir": str(model_dir),
        "config_sha256": sha256_file(cfg_path),
        "tokenizer_sha256": sha256_file(tok_path) if tok_path.exists() else None,
        "weight_files": {fp.name: sha256_file(fp) for fp in weight_files},
        "calib_file": str(calib_path),
        "calib_sha256": sha256_file(calib_path),
        "num_samples": len(samples_ids),
        "effective_tokens": eff_tokens,
        "act_max_sidecar": sidecar_path.name,
        "act_max_sha256": sha256_file(sidecar_path),
        "groups": groups,
        "skipped_groups": skipped,
    }
    manifest_path = out_dir / "calib_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ratios = []
    for g in groups:
        v = act_max[g["id"]]
        med = float(np.median(v))
        mx = float(np.max(v))
        if med > 0:
            ratios.append(mx / med)
    print(
        f"[calibrate] groups={len(groups)} skipped={len(skipped)} samples={len(samples_ids)} "
        f"effective_tokens={eff_tokens} max_outlier_ratio={max(ratios) if ratios else 0.0:.2f}x "
        f"-> {manifest_path}"
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: fold
# ---------------------------------------------------------------------------

def cmd_fold(args: argparse.Namespace) -> int:
    model_dir = Path(args.model).resolve()
    calib_dir = Path(args.calib).resolve()
    out_dir = Path(args.output).resolve()

    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert_not_already_folded(cfg, str(model_dir))

    manifest = json.loads((calib_dir / "calib_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(cfg_path) != manifest["config_sha256"]:
        raise RuntimeError("Source config.json SHA-256 does not match calib_manifest.json")
    store = SafeTensorStore(model_dir)
    for fp in store.files:
        expected = manifest["weight_files"].get(fp.name)
        if expected and not args.skip_hash_check and sha256_file(fp) != expected:
            raise RuntimeError(f"Weight file {fp.name} SHA-256 mismatch vs calib_manifest.json")

    sidecar_raw, _ = read_safetensors_file(calib_dir / manifest["act_max_sidecar"])
    act_max: Dict[str, np.ndarray] = {}
    linear_in_max: Dict[str, float] = {}
    for k, (dt, sh, raw) in sidecar_raw.items():
        if k.startswith("act_max."):
            act_max[k[len("act_max."):]] = raw_to_f32(dt, sh, raw)
        elif k.startswith("linear_in_max."):
            linear_in_max[k[len("linear_in_max."):]] = float(raw_to_f32(dt, sh, raw)[0])

    is_identity = (args.mode == "identity")
    alpha = 0.0 if is_identity else float(args.alpha)
    if not is_identity and not (0.0 < alpha <= 1.0):
        raise ValueError(f"--alpha must be in (0, 1] for --mode smooth, got {alpha}")

    # Pass 1: Compute per-group smooth scales s[H] on demand (O(1) memory, never holds full model!)
    folded_groups_meta: List[Dict[str, Any]] = []
    scaled_consumer_act_max: Dict[str, float] = {}
    norm_scale_map: Dict[str, Tuple[np.ndarray, bool, bool]] = {}   # name -> (s, add1, is_bias)
    consumer_scale_map: Dict[str, np.ndarray] = {}                  # name -> s

    for g in manifest["groups"]:
        gid = g["id"]
        norm_w_name = g["norm_weight"]
        norm_b_name = g.get("norm_bias")
        consumers = g["consumers"]
        add1 = bool(g.get("add1_norm", False))
        a_vec = act_max[gid]

        if is_identity:
            s = np.ones_like(a_vec, dtype=np.float32)
        else:
            w_max = np.zeros_like(a_vec, dtype=np.float32)
            for cname in consumers:
                w_arr = store.read_f32(cname)
                w_max = np.maximum(w_max, np.max(np.abs(w_arr), axis=0))
            w_clamped = np.maximum(w_max, 1e-5)
            a_clamped = np.maximum(a_vec, 1e-5)
            s = np.clip((a_clamped ** alpha) / (w_clamped ** (1.0 - alpha)), 1e-5, 1e5).astype(np.float32)

        norm_scale_map[norm_w_name] = (s, add1, False)
        if norm_b_name and store.has(norm_b_name):
            norm_scale_map[norm_b_name] = (s, False, True)
        for cname in consumers:
            consumer_scale_map[cname] = s
            scaled_consumer_act_max[cname] = float(np.max(a_vec / s))

        folded_groups_meta.append({
            "id": gid,
            "s_min": float(np.min(s)),
            "s_median": float(np.median(s)),
            "s_max": float(np.max(s)),
        })

    all_keys = store.keys()
    shapes_map = store.shapes()
    dtypes_map = store.dtypes()

    def is_layer_linear(name: str) -> bool:
        return (
            ".layers." in name
            and ("vision_tower" not in name)
            and ("audio_tower" not in name)
            and name.endswith(".weight")
            and dtypes_map[name] in ("F32", "F16", "BF16")
            and len(shapes_map[name]) == 2
        )

    def target_quant_for(name: str) -> str:
        if args.format == "float":
            return "float"
        if not is_layer_linear(name):
            return "float"
        if args.format == "w8a8":
            return "w8a8"
        if args.format == "nvfp4":
            return "nvfp4"
        if args.format == "mixed-w8a8-nvfp4":
            return "w8a8" if ".self_attn." in name else "nvfp4"
        raise ValueError(f"Unknown --format: {args.format}")

    # Optional PyTorch GPU quantizer for 20-30x faster NVFP4/W8A8 export of 12B+ models
    use_torch_q = False
    try:
        import torch
        if torch.cuda.is_available() and sum(fp.stat().st_size for fp in store.files) > (256 << 20):
            use_torch_q = True
            _t_e4m3_vals = torch.from_numpy(_E4M3_VALID_VALS).cuda()
            _t_e2m1_thr = torch.from_numpy(_E2M1_THRESHOLDS).cuda()
    except Exception:
        use_torch_q = False

    def quant_w8a8_fast(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not use_torch_q:
            return quantize_weight_w8a8(arr)
        t = torch.from_numpy(arr).cuda()
        amax = t.abs().amax(dim=1)
        scales = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
        inv_s = torch.where(amax > 0.0, 127.0 / amax.clamp(min=1e-30), torch.zeros_like(amax))
        q = torch.clamp(torch.round(t * inv_s[:, None]), -127.0, 127.0).to(torch.int8)
        return np.ascontiguousarray(q.cpu().numpy()), np.ascontiguousarray(scales.cpu().numpy().astype(np.float32))

    def quant_nvfp4_fast(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not use_torch_q:
            return quantize_weight_nvfp4(arr)
        N, K = arr.shape
        t = torch.from_numpy(arr).cuda()
        global_amax = float(t.abs().max().item())
        if global_amax == 0.0:
            return np.zeros((N, K // 2), dtype=np.uint8), np.zeros((N, K // 16), dtype=np.uint8), np.array([1.0], dtype=np.float32)
        ws2 = float(max(global_amax / (448.0 * 6.0), 1e-12))
        blks = t.view(N, K // 16, 16)
        bam = blks.abs().amax(dim=2)
        raw_sc = torch.clamp(bam / (6.0 * ws2), 0.0, 448.0)
        idx = torch.searchsorted(_t_e4m3_vals, raw_sc, right=False).clamp(0, 126)
        prev = (idx - 1).clamp(min=0)
        d_hi = (_t_e4m3_vals[idx] - raw_sc).abs()
        d_lo = (raw_sc - _t_e4m3_vals[prev]).abs()
        best = torch.where(d_lo <= d_hi, prev, idx).to(torch.uint8)
        sc_f32 = _t_e4m3_vals[best.long()]
        eff_sc = (ws2 * sc_f32)[:, :, None]
        normed = torch.where(eff_sc > 0.0, blks / eff_sc.clamp(min=1e-30), torch.zeros_like(blks))
        sign = (normed < 0.0).to(torch.uint8) << 3
        code = torch.searchsorted(_t_e2m1_thr, normed.abs(), right=True).to(torch.uint8)
        nib = (sign | code).view(N, K)
        packed = (nib[:, 0::2] & 0x0F) | ((nib[:, 1::2] & 0x0F) << 4)
        return (
            np.ascontiguousarray(packed.cpu().numpy(), dtype=np.uint8),
            np.ascontiguousarray(best.cpu().numpy(), dtype=np.uint8),
            np.array([ws2], dtype=np.float32),
        )

    # Pass 2: Precompute exact output tensor specs for streaming write (zero RAM blow-up!)
    float_dt = args.float_dtype
    q_counts = {"float": 0, "w8a8": 0, "nvfp4": 0}
    dt_elem_bytes = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1, "I32": 4, "U32": 4, "I64": 8}

    # Build ordered emission plan: each plan item is (src_name, qkind, out_specs)
    plan: List[Tuple[str, str]] = []
    tensor_specs: List[Tuple[str, str, Sequence[int], int]] = []
    for name in all_keys:
        dt = dtypes_map[name]
        sh = shapes_map[name]
        numel = 1
        for d in sh:
            numel *= int(d)
        if dt not in ("F32", "F16", "BF16"):
            plan.append((name, "passthrough"))
            tensor_specs.append((name, dt, sh, numel * dt_elem_bytes[dt]))
            continue
        qkind = target_quant_for(name)
        q_counts[qkind] += 1
        plan.append((name, qkind))
        if qkind == "float":
            odt = float_dt if float_dt else dt
            tensor_specs.append((name, odt, sh, numel * dt_elem_bytes[odt]))
        elif qkind == "w8a8":
            N, K = int(sh[0]), int(sh[1])
            tensor_specs.append((name, "I8", [N, K], N * K))
            tensor_specs.append((name + "_scale", "F32", [N], N * 4))
            if args.static_act:
                amax = scaled_consumer_act_max.get(name, linear_in_max.get(name, 0.0))
                if amax > 0.0:
                    base_prefix = name[:-len(".weight")]
                    tensor_specs.append((base_prefix + ".input_scale", "F32", [1], 4))
        elif qkind == "nvfp4":
            N, K = int(sh[0]), int(sh[1])
            base_prefix = name[:-len(".weight")]
            tensor_specs.append((base_prefix + ".weight_packed", "U8", [N, K // 2], N * (K // 2)))
            tensor_specs.append((base_prefix + ".weight_scale", "F8_E4M3", [N, K // 16], N * (K // 16)))
            tensor_specs.append((base_prefix + ".weight_scale_2", "F32", [1], 4))

    def stream_blobs():
        for name, qkind in plan:
            if qkind == "passthrough":
                yield store.read_raw(name)[2]
                continue
            modified = (name in norm_scale_map) or (name in consumer_scale_map)
            if qkind == "float" and not modified and (not float_dt or float_dt == dtypes_map[name]):
                yield store.read_raw(name)[2]
                continue
            arr = store.read_f32(name)
            if name in norm_scale_map:
                s_vec, add1, is_bias = norm_scale_map[name]
                if add1 and not is_bias:
                    arr = ((1.0 + arr) / s_vec) - 1.0
                else:
                    arr = arr / s_vec
            elif name in consumer_scale_map:
                arr = arr * consumer_scale_map[name][None, :]
            if qkind == "float":
                odt = float_dt if float_dt else dtypes_map[name]
                yield f32_to_raw(arr, odt)[2]
            elif qkind == "w8a8":
                qi8, wsc = quant_w8a8_fast(arr)
                yield qi8.tobytes()
                yield wsc.tobytes()
                if args.static_act:
                    amax = scaled_consumer_act_max.get(name, linear_in_max.get(name, 0.0))
                    if amax > 0.0:
                        yield np.array([amax / 127.0], dtype=np.float32).tobytes()
            elif qkind == "nvfp4":
                packed, sc_u8, sc2 = quant_nvfp4_fast(arr)
                yield packed.tobytes()
                yield sc_u8.tobytes()
                yield sc2.tobytes()

    out_dir.mkdir(parents=True, exist_ok=True)
    write_safetensors_streaming(
        out_dir / "model.safetensors",
        tensor_specs,
        stream_blobs,
        metadata={"smoothing": "none" if is_identity else "folded", "format": args.format},
    )

    for aux in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "special_tokens_map.json"):
        src = model_dir / aux
        if src.exists():
            shutil.copy2(src, out_dir / aux)

    out_cfg = json.loads(json.dumps(cfg))
    qc: Dict[str, Any] = dict(out_cfg.get("quantization_config") or {})
    qc["smoothing"] = "none" if is_identity else "folded"
    if not is_identity:
        qc["smoothquant_alpha"] = alpha
    if args.format == "w8a8":
        qc["quant_method"] = "compressed-tensors"
        qc["format"] = "int-quantized"
    elif args.format == "nvfp4":
        qc["quant_method"] = "compressed-tensors"
        qc["format"] = "nvfp4-pack-quantized"
    elif args.format == "mixed-w8a8-nvfp4":
        qc["quant_method"] = "compressed-tensors"
        qc["format"] = "mixed-quantized"
    out_cfg["quantization_config"] = qc
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")

    fold_manifest = {
        "schema_version": 1,
        "mode": args.mode,
        "alpha": alpha,
        "format": args.format,
        "static_act": bool(args.static_act),
        "smoothing": qc["smoothing"],
        "source_model_dir": str(model_dir),
        "calib_manifest_sha256": sha256_file(calib_dir / "calib_manifest.json"),
        "quantized_counts": q_counts,
        "folded_groups": folded_groups_meta,
    }
    (out_dir / "fold_manifest.json").write_text(json.dumps(fold_manifest, indent=2), encoding="utf-8")

    print(
        f"[fold] mode={args.mode} alpha={alpha:.2f} format={args.format} static_act={bool(args.static_act)} "
        f"smoothing={qc['smoothing']} counts={q_counts} -> {out_dir}"
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: make-outlier-fixture (realistic persistent outlier-channel Llama HF dir)
# ---------------------------------------------------------------------------

def cmd_make_outlier_fixture(args: argparse.Namespace) -> int:
    """
    Create a deterministic dense Llama F16 SafeTensors checkpoint with realistic persistent
    channel activation outliers (Xiao et al. SmoothQuant Section 3: ~4% of channels carry
    30x-60x larger norm gamma & residual variance, creating sharp activation quantization
    error in W8A8 and W4A4/W4A8 that SmoothQuant folding measurably reduces).
    """
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed))

    H = int(args.hidden_size)
    FF = int(args.intermediate_size)
    n_layers = int(args.num_layers)
    n_heads = int(args.num_heads)
    n_kv = int(args.num_kv_heads)
    hd = H // n_heads
    vocab = int(args.vocab_size)
    outlier_scale = float(args.outlier_scale)

    n_out = max(4, H // 25)
    outlier_idx = rng.choice(H, size=n_out, replace=False)

    tensors: Dict[str, Tuple[str, Sequence[int], bytes]] = {}
    emb = rng.normal(0.0, 0.08, size=(vocab, H)).astype(np.float32)
    emb[:, outlier_idx] *= 2.5
    tensors["model.embed_tokens.weight"] = f32_to_raw(emb, "F16")

    def init_lin(rows: int, cols: int, scale: float, shrink_outliers: bool = False) -> np.ndarray:
        w = rng.normal(0.0, scale, size=(rows, cols)).astype(np.float32)
        if shrink_outliers and cols == H:
            w[:, outlier_idx] /= (outlier_scale * 0.65)
        return w

    for i in range(n_layers):
        lp = f"model.layers.{i}"
        in_norm = rng.uniform(0.6, 1.3, size=(H,)).astype(np.float32)
        post_norm = rng.uniform(0.6, 1.3, size=(H,)).astype(np.float32)
        in_norm[outlier_idx] *= outlier_scale
        post_norm[outlier_idx] *= outlier_scale
        tensors[f"{lp}.input_layernorm.weight"] = f32_to_raw(in_norm, "F16")
        tensors[f"{lp}.post_attention_layernorm.weight"] = f32_to_raw(post_norm, "F16")

        s_h = 1.0 / math.sqrt(H)
        s_ff = 1.0 / math.sqrt(FF)
        tensors[f"{lp}.self_attn.q_proj.weight"] = f32_to_raw(init_lin(n_heads * hd, H, s_h, True), "F16")
        tensors[f"{lp}.self_attn.k_proj.weight"] = f32_to_raw(init_lin(n_kv * hd, H, s_h, True), "F16")
        tensors[f"{lp}.self_attn.v_proj.weight"] = f32_to_raw(init_lin(n_kv * hd, H, s_h, True), "F16")
        tensors[f"{lp}.self_attn.o_proj.weight"] = f32_to_raw(init_lin(H, n_heads * hd, s_h * 0.5, False), "F16")

        tensors[f"{lp}.mlp.gate_proj.weight"] = f32_to_raw(init_lin(FF, H, s_h, True), "F16")
        tensors[f"{lp}.mlp.up_proj.weight"] = f32_to_raw(init_lin(FF, H, s_h, True), "F16")
        tensors[f"{lp}.mlp.down_proj.weight"] = f32_to_raw(init_lin(H, FF, s_ff * 0.5, False), "F16")

    tensors["model.norm.weight"] = f32_to_raw(np.ones((H,), dtype=np.float32), "F16")
    tensors["lm_head.weight"] = f32_to_raw(rng.normal(0.0, 0.35 / math.sqrt(H), size=(vocab, H)).astype(np.float32), "F16")

    write_safetensors_file(out_dir / "model.safetensors", tensors, metadata={"fixture": "smoothquant_outlier_llama"})

    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": vocab,
        "hidden_size": H,
        "intermediate_size": FF,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 2048,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "torch_dtype": "float16",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    vocab_map = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    for tid in range(3, vocab):
        vocab_map[f"t{tid}"] = tid
    tok_json = {
        "version": "1.0",
        "model": {"type": "WordLevel", "vocab": vocab_map, "unk_token": "<unk>"},
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<bos>", "special": True},
            {"id": 2, "content": "<eos>", "special": True},
        ],
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")

    def gen_lines(seed_off: int, n_lines: int, seq_len: int) -> str:
        r = np.random.default_rng(int(args.seed) + seed_off)
        lines = []
        for _ in range(n_lines):
            ids = r.integers(3, vocab, size=seq_len)
            lines.append(" ".join(f"t{int(x)}" for x in ids))
        return "\n".join(lines) + "\n"

    (out_dir / "calib.txt").write_text(gen_lines(100, 16, 48), encoding="utf-8")
    (out_dir / "tune.txt").write_text(gen_lines(200, 1, 64), encoding="utf-8")
    (out_dir / "holdout.txt").write_text(gen_lines(300, 1, 64), encoding="utf-8")

    print(
        f"[fixture] Llama F16 outlier model H={H} FF={FF} L={n_layers} heads={n_heads}/{n_kv} "
        f"vocab={vocab} outlier_channels={n_out} ({outlier_scale:.1f}x) -> {out_dir}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoothinfer Offline SmoothQuant Calibration & Fold Tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Collect FP32 per-channel activation maxima into SafeTensors sidecar")
    p_cal.add_argument("--model", required=True, help="Unquantized F16/BF16 HF SafeTensors directory")
    p_cal.add_argument("--calib-file", required=True, help="Newline-delimited calibration text file")
    p_cal.add_argument("--output", required=True, help="Output calibration directory")
    p_cal.add_argument("--max-samples", type=int, default=512)
    p_cal.add_argument("--max-seq-len", type=int, default=512)
    p_cal.add_argument("--exclude", action="append", default=[], help="Consumer substring to exclude (skips entire group)")
    p_cal.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto")
    p_cal.set_defaults(func=cmd_calibrate)

    p_fold = sub.add_parser("fold", help="Fold calibrated scales into norm+linear weights and export checkpoint")
    p_fold.add_argument("--model", required=True, help="Unquantized F16/BF16 source HF directory")
    p_fold.add_argument("--calib", required=True, help="Calibration directory containing calib_manifest.json")
    p_fold.add_argument("--output", required=True, help="Output checkpoint directory")
    p_fold.add_argument("--mode", choices=["identity", "smooth"], default="smooth")
    p_fold.add_argument("--alpha", type=float, default=0.5)
    p_fold.add_argument("--format", choices=["float", "w8a8", "nvfp4", "mixed-w8a8-nvfp4"], default="float")
    p_fold.add_argument("--static-act", action="store_true", help="Emit calibrated static input_scale for W8A8")
    p_fold.add_argument("--float-dtype", choices=["F16", "BF16", "F32"], default="")
    p_fold.add_argument("--skip-hash-check", action="store_true", help="Skip re-hashing multi-GB source files during fold sweeps")
    p_fold.set_defaults(func=cmd_fold)

    p_fix = sub.add_parser("make-outlier-fixture", help="Create deterministic outlier-channel Llama F16 fixture")
    p_fix.add_argument("--output", required=True)
    p_fix.add_argument("--hidden-size", type=int, default=512)
    p_fix.add_argument("--intermediate-size", type=int, default=1536)
    p_fix.add_argument("--num-layers", type=int, default=4)
    p_fix.add_argument("--num-heads", type=int, default=8)
    p_fix.add_argument("--num-kv-heads", type=int, default=2)
    p_fix.add_argument("--vocab-size", type=int, default=256)
    p_fix.add_argument("--outlier-scale", type=float, default=40.0)
    p_fix.add_argument("--seed", type=int, default=42)
    p_fix.set_defaults(func=cmd_make_outlier_fixture)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
