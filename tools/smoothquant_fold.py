#!/usr/bin/env python3
"""
Smoothinfer Stage 1 Offline SmoothQuant Calibration & Fold Tool.

Implements docs/SMOOTHQUANT_STRATEGY.md Section 3 (Stage 1) and Step 6 calibration upgrades:
  - Zero Python pickle: reads/writes SafeTensors + JSON manifests with SHA-256 digests.
  - Strict 100%-consumer-coverage graph discovery: folds only complete norm -> consumer groups
    (RMSNorm/LayerNorm -> Q/K/V and -> gate/up) and skips incomplete groups explicitly.
  - Fail-closed double-smoothing guard: refuses to fold any checkpoint already stamped
    smoothing="folded" in config.json.
  - Explicit identity control (--mode identity, s = 1.0, never alpha = 0) vs global or
    independent per-layer / per-projection-group alpha optimization (--optimize-alpha,
    --alpha-mode per-group) tailored to W8A8, NVFP4 (balanced W4A4+W4A16 / W4A4 / W4A16),
    and mixed-w8a8-nvfp4 execution.
  - Representative multi-domain corpus builder (build-corpus) with file-level disjoint
    train/validation splitting and zero-overlap verification.
  - Exports folded-float (F16/BF16), folded-w8a8 (zero-copy planar I8 + F32[N] weight_scale
    + optional calibrated static input_scale), folded-nvfp4 (recomputed block-16 E4M3FN
    micro-scales + global weight_scale_2 after folding), and mixed-w8a8-nvfp4 (Stage 3.3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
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

# 0.0 is explicitly reserved for identity (s = 1.0, never a^0 / w^1) in alpha sweeps.
DEFAULT_ALPHA_GRID: Tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92)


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
_E2M1_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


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


def quantize_weight_nvfp4(w_f32: np.ndarray, use_soar: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pack FP32[N, K] (K % 16 == 0) into ModelOpt / compressed-tensors NVFP4 layout:
      - weight_packed : U8[N, K // 2] (low nibble = even col, high nibble = odd col)
      - weight_scale  : F8_E4M3[N, K // 16] (positive E4M3FN micro-scales)
      - weight_scale_2: F32[1] (outer scale multiplier)
    When use_soar=True (default), applies zero-byte SOAR-LS v2 (6-candidate algebraic inner LS
    micro-scale selection + closed-form FP32 outer least-squares weight_scale_2 refinement).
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
    outer = max(global_amax / (448.0 * 6.0), 1e-12)
    blocks = w_f32.reshape(N, K // 16, 16).astype(np.float32, copy=False)
    blk_amax = np.max(np.abs(blocks), axis=2)

    if not use_soar:
        weight_scale_2 = np.float32(outer)
        raw_blk_sc = blk_amax / (6.0 * float(weight_scale_2))
        sc_u8, sc_f32 = encode_e4m3fn_pos(raw_blk_sc)
        eff_sc = (float(weight_scale_2) * sc_f32)[:, :, None]
        normed = np.where(eff_sc > 0.0, blocks / np.maximum(eff_sc, 1e-30), 0.0)
        sign = (normed < 0.0).astype(np.uint8) << np.uint8(3)
        code = np.searchsorted(_E2M1_THRESHOLDS, np.abs(normed), side="right").astype(np.uint8)
        nib = (sign | code).reshape(N, K)
        packed = (nib[:, 0::2] & np.uint8(0x0F)) | ((nib[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
        return (
            np.ascontiguousarray(packed, dtype=np.uint8),
            np.ascontiguousarray(sc_u8, dtype=np.uint8),
            np.array([weight_scale_2], dtype=np.float32),
        )

    # Zero-byte SOAR-LS v2: 6-candidate algebraic inner LS + closed-form FP32 outer LS
    raw6 = np.clip(blk_amax / (6.0 * outer), 0.0, 448.0)
    raw4 = np.clip(blk_amax / (4.0 * outer), 0.0, 448.0)
    i6_nr, _ = encode_e4m3fn_pos(raw6)
    i4_nr, _ = encode_e4m3fn_pos(raw4)
    i6_hi = np.clip(np.searchsorted(_E4M3_POS_LUT, raw6, side="left"), 0, 126).astype(np.uint8)
    i4_hi = np.clip(np.searchsorted(_E4M3_POS_LUT, raw4, side="left"), 0, 126).astype(np.uint8)
    cands = [
        i6_nr, i6_hi, i4_nr, i4_hi,
        np.maximum(i6_nr.astype(np.int32) - 1, 1).astype(np.uint8),
        np.maximum(i4_nr.astype(np.int32) - 1, 1).astype(np.uint8),
    ]
    best_obj = np.full(blk_amax.shape, -1e30, dtype=np.float32)
    best_sc_u8 = np.zeros(blk_amax.shape, dtype=np.uint8)
    best_sc_f32 = np.zeros(blk_amax.shape, dtype=np.float32)
    best_nib = np.zeros(blocks.shape, dtype=np.uint8)
    best_qval = np.zeros(blocks.shape, dtype=np.float32)
    for ci in cands:
        sc_try = _E4M3_POS_LUT[ci]
        eff_try = (outer * sc_try)[:, :, None]
        normed = np.where(eff_try > 0.0, blocks / np.maximum(eff_try, 1e-30), 0.0)
        sign = (normed < 0.0).astype(np.uint8) << np.uint8(3)
        code = np.searchsorted(_E2M1_THRESHOLDS, np.abs(normed), side="right").astype(np.uint8)
        qval = np.copysign(_E2M1_MAGS[code], normed)
        dot_xq = np.sum(blocks * qval, axis=2)
        dot_qq = np.sum(qval * qval, axis=2)
        s_ls = np.where(dot_qq > 0.0, dot_xq / np.maximum(dot_qq * outer, 1e-30), 0.0)
        ls_u8, ls_f32 = encode_e4m3fn_pos(s_ls)
        eff_ls = outer * ls_f32
        obj = 2.0 * eff_ls * dot_xq - (eff_ls * eff_ls) * dot_qq
        better = obj > best_obj
        best_obj = np.where(better, obj, best_obj)
        best_sc_u8 = np.where(better, ls_u8, best_sc_u8)
        best_sc_f32 = np.where(better, ls_f32, best_sc_f32)
        best_nib = np.where(better[:, :, None], sign | code, best_nib)
        best_qval = np.where(better[:, :, None], qval, best_qval)

    dq_unit = best_qval * best_sc_f32[:, :, None]
    num = float(np.sum(blocks * dq_unit, dtype=np.float64))
    den = float(np.sum(dq_unit * dq_unit, dtype=np.float64))
    outer_ls = np.float32(num / den) if den > 0.0 else np.float32(outer)
    nib_2d = best_nib.reshape(N, K)
    packed = (nib_2d[:, 0::2] & np.uint8(0x0F)) | ((nib_2d[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    return (
        np.ascontiguousarray(packed, dtype=np.uint8),
        np.ascontiguousarray(best_sc_u8, dtype=np.uint8),
        np.array([outer_ls], dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Per-Group Alpha Optimization (Simulated Quantized Output MSE: W8A8 / W4A4 / W4A16)
# ---------------------------------------------------------------------------

def compute_smooth_scales_np(a_vec: np.ndarray, w_max: np.ndarray, alpha: float) -> np.ndarray:
    """Compute s = clamp(a^alpha / w^(1-alpha)); alpha == 0.0 explicitly means identity s = 1.0."""
    if alpha <= 0.0:
        return np.ones_like(a_vec, dtype=np.float32)
    a_clamped = np.maximum(a_vec, 1e-5)
    w_clamped = np.maximum(w_max, 1e-5)
    return np.clip((a_clamped ** alpha) / (w_clamped ** (1.0 - alpha)), 1e-5, 1e5).astype(np.float32)


def _fake_quant_i8_per_row_np(x: np.ndarray) -> np.ndarray:
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    sc = np.where(amax > 0.0, amax / 127.0, 1.0)
    inv_sc = np.where(amax > 0.0, 127.0 / np.maximum(amax, 1e-30), 0.0)
    return np.clip(np.rint(x * inv_sc), -127.0, 127.0) * sc


def _fake_quant_nvfp4_np(x: np.ndarray, per_row_outer: bool = False) -> np.ndarray:
    N, K = x.shape
    if K % 16 != 0:
        return x
    if per_row_outer:
        row_amax = np.max(np.abs(x), axis=1, keepdims=True)
        outer = np.maximum(row_amax / (448.0 * 6.0), 1e-12)  # [N, 1]
        blks = x.reshape(N, K // 16, 16)
        bam = np.max(np.abs(blks), axis=2)
        _, sc_f32 = encode_e4m3fn_pos(bam / (6.0 * outer))
        eff = (outer * sc_f32)[:, :, None]
    else:
        g_amax = float(np.max(np.abs(x)))
        if g_amax == 0.0:
            return np.zeros_like(x)
        outer_f = max(g_amax / (448.0 * 6.0), 1e-12)
        blks = x.reshape(N, K // 16, 16)
        bam = np.max(np.abs(blks), axis=2)
        _, sc_f32 = encode_e4m3fn_pos(bam / (6.0 * outer_f))
        eff = (outer_f * sc_f32)[:, :, None]
    normed = np.where(eff > 0.0, blks / np.maximum(eff, 1e-30), 0.0)
    code = np.searchsorted(_E2M1_THRESHOLDS, np.abs(normed), side="right")
    dq = np.copysign(_E2M1_MAGS[code], normed) * eff
    return dq.reshape(N, K).astype(np.float32)


def _fake_quant_nvfp4_soar_np(x: np.ndarray, col_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Zero-byte SOAR-LS v2 NVFP4 weight fake-quantization (activation-weighted 6-candidate per-16 scale MSE search)."""
    N, K = x.shape
    if K % 16 != 0:
        return x
    g_amax = float(np.max(np.abs(x)))
    if g_amax == 0.0:
        return np.zeros_like(x, dtype=np.float32)
    outer_f = max(g_amax / (448.0 * 6.0), 1e-12)
    blks = x.reshape(N, K // 16, 16).astype(np.float32, copy=False)
    cw = col_weights.reshape(1, K // 16, 16).astype(np.float32, copy=False) if col_weights is not None else None
    bam = np.max(np.abs(blks), axis=2)
    base_raw = bam / (6.0 * outer_f)
    best_mse = np.full(bam.shape, np.inf, dtype=np.float32)
    best_dq = np.zeros_like(blks, dtype=np.float32)
    for mult in (0.76, 0.84, 0.92, 1.00, 1.12, 1.25):
        _, sc_f32 = encode_e4m3fn_pos(base_raw * mult)
        eff = (outer_f * sc_f32)[:, :, None]
        normed = np.where(eff > 0.0, blks / np.maximum(eff, 1e-30), 0.0)
        code = np.searchsorted(_E2M1_THRESHOLDS, np.abs(normed), side="right")
        dq = np.copysign(_E2M1_MAGS[code], normed) * eff
        diff2 = (blks - dq) ** 2
        mse = np.sum(diff2 * cw, axis=2) if cw is not None else np.sum(diff2, axis=2)
        better = mse < best_mse
        best_mse = np.where(better, mse, best_mse)
        best_dq = np.where(better[:, :, None], dq, best_dq)
    return best_dq.reshape(N, K).astype(np.float32)


def _fake_quant_nvfp4_multi_np(x: np.ndarray, levels: int = 3) -> np.ndarray:
    """Peak-4.0 Multi-Plane NVFP4 activation fake-quantization matching CUDA W4A8_FP4 (L=2) & W4A12_FP4 (L=3)."""
    N, K = x.shape
    if K % 16 != 0:
        return x
    if levels <= 1:
        return _fake_quant_nvfp4_np(x, per_row_outer=True)
    blks = x.reshape(N, K // 16, 16).astype(np.float32, copy=False)
    bam = np.max(np.abs(blks), axis=2)
    _, sc_f32 = encode_e4m3fn_pos(bam * 0.25)
    eff = sc_f32[:, :, None]
    inv_eff = np.where(eff > 0.0, 1.0 / np.maximum(eff, 1e-30), 0.0)
    rem = blks * inv_eff
    acc = np.zeros_like(blks, dtype=np.float32)
    plane_scale = 1.0
    for lv in range(levels):
        code = np.searchsorted(_E2M1_THRESHOLDS, np.abs(rem), side="right")
        dq = np.copysign(_E2M1_MAGS[code], rem)
        acc += dq * plane_scale
        if lv + 1 < levels:
            rem = (rem - dq) * 8.0
            plane_scale *= 0.125
    return (acc * eff).reshape(N, K).astype(np.float32)


def optimize_group_alpha_np(
    h_sub: np.ndarray,
    a_vec: np.ndarray,
    w_list: List[np.ndarray],
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
) -> Dict[str, Any]:
    """Optimize per-group SmoothQuant alpha for W8A8 and NVFP4 (balanced/W4A4/W4A16) in NumPy."""
    H = a_vec.shape[0]
    w_max = np.zeros((H,), dtype=np.float32)
    for w in w_list:
        w_max = np.maximum(w_max, np.max(np.abs(w), axis=0))

    y_refs = [h_sub @ w.T for w in w_list]
    ref_energy = max(sum(float(np.sum(y * y)) for y in y_refs), 1e-12)
    can_nvfp4 = (H % 16 == 0)

    best_w8a8 = (float("inf"), 0.0)
    best_nv_bal = (float("inf"), 0.0)
    best_nv_a4 = (float("inf"), 0.0)
    best_nv_a16 = (float("inf"), 0.0)
    best_nv_a8s = (float("inf"), 0.0)
    best_nv_a12s = (float("inf"), 0.0)
    id_w8a8 = float("inf")
    id_nv_bal = float("inf")
    id_nv_a4 = float("inf")
    id_nv_a16 = float("inf")
    id_nv_a8s = float("inf")
    id_nv_a12s = float("inf")

    for alpha in alpha_grid:
        s = compute_smooth_scales_np(a_vec, w_max, float(alpha))
        h_s = h_sub / s[None, :]
        h_q8 = _fake_quant_i8_per_row_np(h_s)
        h_q4 = _fake_quant_nvfp4_np(h_s, per_row_outer=True) if can_nvfp4 else None
        h_q8m = _fake_quant_nvfp4_multi_np(h_s, levels=2) if can_nvfp4 else None
        h_q12m = _fake_quant_nvfp4_multi_np(h_s, levels=3) if can_nvfp4 else None

        err_w8 = 0.0
        err_a4 = 0.0
        err_a16 = 0.0
        err_a8s = 0.0
        err_a12s = 0.0
        for w, y_ref in zip(w_list, y_refs):
            w_s = w * s[None, :]
            w_q8 = _fake_quant_i8_per_row_np(w_s)
            d8 = (h_q8 @ w_q8.T) - y_ref
            err_w8 += float(np.sum(d8 * d8))
            if can_nvfp4:
                w_q4 = _fake_quant_nvfp4_np(w_s, per_row_outer=False)
                cw = np.mean(h_s * h_s, axis=0)
                w_soar = _fake_quant_nvfp4_soar_np(w_s, col_weights=cw)
                d16 = (h_s @ w_q4.T) - y_ref
                d4 = (h_q4 @ w_q4.T) - y_ref
                d8s = (h_q8m @ w_soar.T) - y_ref
                d12s = (h_q12m @ w_soar.T) - y_ref
                err_a16 += float(np.sum(d16 * d16))
                err_a4 += float(np.sum(d4 * d4))
                err_a8s += float(np.sum(d8s * d8s))
                err_a12s += float(np.sum(d12s * d12s))

        rel_w8 = err_w8 / ref_energy
        rel_a4 = err_a4 / ref_energy if can_nvfp4 else rel_w8
        rel_a16 = err_a16 / ref_energy if can_nvfp4 else rel_w8
        rel_a8s = err_a8s / ref_energy if can_nvfp4 else rel_w8
        rel_a12s = err_a12s / ref_energy if can_nvfp4 else rel_w8
        rel_bal = 0.65 * rel_a4 + 0.35 * rel_a16

        if alpha == 0.0:
            id_w8a8, id_nv_bal, id_nv_a4, id_nv_a16, id_nv_a8s, id_nv_a12s = (
                rel_w8, rel_bal, rel_a4, rel_a16, rel_a8s, rel_a12s
            )
        if rel_w8 < best_w8a8[0]:
            best_w8a8 = (rel_w8, float(alpha))
        if rel_bal < best_nv_bal[0]:
            best_nv_bal = (rel_bal, float(alpha))
        if rel_a4 < best_nv_a4[0]:
            best_nv_a4 = (rel_a4, float(alpha))
        if rel_a16 < best_nv_a16[0]:
            best_nv_a16 = (rel_a16, float(alpha))
        if rel_a8s < best_nv_a8s[0]:
            best_nv_a8s = (rel_a8s, float(alpha))
        if rel_a12s < best_nv_a12s[0]:
            best_nv_a12s = (rel_a12s, float(alpha))

    return {
        "best_alpha_w8a8": best_w8a8[1],
        "best_alpha_nvfp4": best_nv_bal[1],
        "best_alpha_nvfp4_w4a4": best_nv_a4[1],
        "best_alpha_nvfp4_w4a16": best_nv_a16[1],
        "best_alpha_nvfp4_w4a8_soar": best_nv_a8s[1],
        "best_alpha_nvfp4_w4a12_soar": best_nv_a12s[1],
        "id_rel_mse_w8a8": id_w8a8,
        "best_rel_mse_w8a8": best_w8a8[0],
        "id_rel_mse_nvfp4": id_nv_bal,
        "best_rel_mse_nvfp4": best_nv_bal[0],
        "id_rel_mse_nvfp4_w4a4": id_nv_a4,
        "best_rel_mse_nvfp4_w4a4": best_nv_a4[0],
        "id_rel_mse_nvfp4_w4a16": id_nv_a16,
        "best_rel_mse_nvfp4_w4a16": best_nv_a16[0],
        "id_rel_mse_nvfp4_w4a8_soar": id_nv_a8s,
        "best_rel_mse_nvfp4_w4a8_soar": best_nv_a8s[0],
        "id_rel_mse_nvfp4_w4a12_soar": id_nv_a12s,
        "best_rel_mse_nvfp4_w4a12_soar": best_nv_a12s[0],
        "opt_tokens": int(h_sub.shape[0]),
    }


def optimize_group_alpha_torch(
    h_sub,
    a_vec,
    w_list: List[Any],
    t_e4m3_vals,
    t_e2m1_thr,
    t_e2m1_mags,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    downstream_fn=None,
) -> Dict[str, Any]:
    """GPU-accelerated per-group SmoothQuant alpha optimization for W8A8 and NVFP4."""
    import torch
    import torch.nn.functional as F

    H = int(a_vec.shape[0])
    w_max = torch.zeros((H,), device=a_vec.device, dtype=torch.float32)
    for w in w_list:
        w_max = torch.maximum(w_max, w.abs().amax(dim=0))
    a_clamped = a_vec.clamp(min=1e-5)
    w_clamped = w_max.clamp(min=1e-5)
    can_nvfp4 = (H % 16 == 0)

    def fq_i8_row(x):
        am = x.abs().amax(dim=1, keepdim=True)
        sc = torch.where(am > 0.0, am / 127.0, torch.ones_like(am))
        inv = torch.where(am > 0.0, 127.0 / am.clamp(min=1e-30), torch.zeros_like(am))
        return torch.clamp(torch.round(x * inv), -127.0, 127.0) * sc

    def fq_nvfp4(x, per_row_outer: bool):
        N, K = x.shape
        blks = x.view(N, K // 16, 16)
        bam = blks.abs().amax(dim=2)
        if per_row_outer:
            outer = (x.abs().amax(dim=1, keepdim=True) / (448.0 * 6.0)).clamp(min=1e-12)
            raw_sc = (bam / (6.0 * outer)).clamp(0.0, 448.0)
        else:
            gam = float(x.abs().max().item())
            if gam == 0.0:
                return torch.zeros_like(x)
            outer = max(gam / (448.0 * 6.0), 1e-12)
            raw_sc = (bam / (6.0 * outer)).clamp(0.0, 448.0)
        idx = torch.searchsorted(t_e4m3_vals, raw_sc, right=False).clamp(0, 126)
        prev = (idx - 1).clamp(min=0)
        best = torch.where((raw_sc - t_e4m3_vals[prev]).abs() <= (t_e4m3_vals[idx] - raw_sc).abs(), prev, idx)
        sc_f32 = t_e4m3_vals[best]
        eff = (outer * sc_f32)[:, :, None]
        normed = torch.where(eff > 0.0, blks / eff.clamp(min=1e-30), torch.zeros_like(blks))
        code = torch.searchsorted(t_e2m1_thr, normed.abs(), right=True)
        dq = torch.copysign(t_e2m1_mags[code], normed) * eff
        return dq.view(N, K)

    def fq_nvfp4_soar(x, col_weights=None):
        N, K = x.shape
        gam = float(x.abs().max().item())
        if gam == 0.0:
            return torch.zeros_like(x)
        outer = max(gam / (448.0 * 6.0), 1e-12)
        blks = x.view(N, K // 16, 16)
        cw = col_weights.view(1, K // 16, 16) if col_weights is not None else None
        bam = blks.abs().amax(dim=2)
        base_raw = bam / (6.0 * outer)
        best_mse = torch.full(bam.shape, float("inf"), device=x.device, dtype=torch.float32)
        best_dq = torch.zeros_like(blks)
        for mult in (0.76, 0.84, 0.92, 1.00, 1.12, 1.25):
            raw_sc = (base_raw * mult).clamp(0.0, 448.0)
            idx = torch.searchsorted(t_e4m3_vals, raw_sc, right=False).clamp(0, 126)
            prev = (idx - 1).clamp(min=0)
            best = torch.where((raw_sc - t_e4m3_vals[prev]).abs() <= (t_e4m3_vals[idx] - raw_sc).abs(), prev, idx)
            eff = (outer * t_e4m3_vals[best])[:, :, None]
            normed = torch.where(eff > 0.0, blks / eff.clamp(min=1e-30), torch.zeros_like(blks))
            code = torch.searchsorted(t_e2m1_thr, normed.abs(), right=True)
            dq = torch.copysign(t_e2m1_mags[code], normed) * eff
            diff2 = (blks - dq).pow(2)
            mse = (diff2 * cw).sum(dim=2) if cw is not None else diff2.sum(dim=2)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_dq = torch.where(better[:, :, None], dq, best_dq)
        return best_dq.view(N, K)

    def fq_nvfp4_multi(x, levels: int):
        N, K = x.shape
        blks = x.view(N, K // 16, 16)
        raw_sc = (blks.abs().amax(dim=2) * 0.25).clamp(0.0, 448.0)
        idx = torch.searchsorted(t_e4m3_vals, raw_sc, right=False).clamp(0, 126)
        prev = (idx - 1).clamp(min=0)
        best = torch.where((raw_sc - t_e4m3_vals[prev]).abs() <= (t_e4m3_vals[idx] - raw_sc).abs(), prev, idx)
        eff = t_e4m3_vals[best][:, :, None]
        rem = torch.where(eff > 0.0, blks / eff.clamp(min=1e-30), torch.zeros_like(blks))
        acc = torch.zeros_like(blks)
        ps = 1.0
        for lv in range(levels):
            code = torch.searchsorted(t_e2m1_thr, rem.abs(), right=True)
            dq = torch.copysign(t_e2m1_mags[code], rem)
            acc = acc + dq * ps
            if lv + 1 < levels:
                rem = (rem - dq) * 8.0
                ps *= 0.125
        return (acc * eff).view(N, K)

    # Use FP32/TC matmul; when downstream_fn is provided, evaluate actual downstream nonlinear block output!
    y_refs = [F.linear(h_sub, w) for w in w_list]
    d_ref = downstream_fn(y_refs) if downstream_fn is not None else None
    ref_energy = max(float(d_ref.pow(2).sum().item()) if d_ref is not None else sum(float(y.pow(2).sum().item()) for y in y_refs), 1e-12)

    best_w8a8 = (float("inf"), 0.0)
    best_nv_bal = (float("inf"), 0.0)
    best_nv_a4 = (float("inf"), 0.0)
    best_nv_a16 = (float("inf"), 0.0)
    best_nv_a8s = (float("inf"), 0.0)
    best_nv_a12s = (float("inf"), 0.0)
    id_w8a8 = float("inf")
    id_nv_bal = float("inf")
    id_nv_a4 = float("inf")
    id_nv_a16 = float("inf")
    id_nv_a8s = float("inf")
    id_nv_a12s = float("inf")

    for alpha in alpha_grid:
        a_f = float(alpha)
        if a_f <= 0.0:
            s = torch.ones_like(a_vec)
        else:
            s = ((a_clamped.pow(a_f)) / (w_clamped.pow(1.0 - a_f))).clamp(1e-5, 1e5)

        h_s = h_sub / s[None, :]
        h_q8 = fq_i8_row(h_s)
        h_q4 = fq_nvfp4(h_s, per_row_outer=True) if can_nvfp4 else None
        h_q8m = fq_nvfp4_multi(h_s, 2) if can_nvfp4 else None
        h_q12m = fq_nvfp4_multi(h_s, 3) if can_nvfp4 else None

        if d_ref is not None:
            y_w8 = [F.linear(h_q8, fq_i8_row(w * s[None, :])) for w in w_list]
            err_w8 = float((downstream_fn(y_w8) - d_ref).pow(2).sum().item())
            if can_nvfp4:
                wq4s = [fq_nvfp4(w * s[None, :], per_row_outer=False) for w in w_list]
                cw_t = h_s.pow(2).mean(dim=0)
                wsoar = [fq_nvfp4_soar(w * s[None, :], col_weights=cw_t) for w in w_list]
                y_a16 = [F.linear(h_s, wq) for wq in wq4s]
                y_a4 = [F.linear(h_q4, wq) for wq in wq4s]
                y_a8s = [F.linear(h_q8m, wq) for wq in wsoar]
                y_a12s = [F.linear(h_q12m, wq) for wq in wsoar]
                err_a16 = float((downstream_fn(y_a16) - d_ref).pow(2).sum().item())
                err_a4 = float((downstream_fn(y_a4) - d_ref).pow(2).sum().item())
                err_a8s = float((downstream_fn(y_a8s) - d_ref).pow(2).sum().item())
                err_a12s = float((downstream_fn(y_a12s) - d_ref).pow(2).sum().item())
            else:
                err_a4 = err_a16 = err_a8s = err_a12s = err_w8
        else:
            err_w8 = 0.0
            err_a4 = 0.0
            err_a16 = 0.0
            err_a8s = 0.0
            err_a12s = 0.0
            for w, y_ref in zip(w_list, y_refs):
                w_s = w * s[None, :]
                w_q8 = fq_i8_row(w_s)
                err_w8 += float((F.linear(h_q8, w_q8) - y_ref).pow(2).sum().item())
                if can_nvfp4:
                    w_q4 = fq_nvfp4(w_s, per_row_outer=False)
                    w_soar = fq_nvfp4_soar(w_s, col_weights=h_s.pow(2).mean(dim=0))
                    err_a16 += float((F.linear(h_s, w_q4) - y_ref).pow(2).sum().item())
                    err_a4 += float((F.linear(h_q4, w_q4) - y_ref).pow(2).sum().item())
                    err_a8s += float((F.linear(h_q8m, w_soar) - y_ref).pow(2).sum().item())
                    err_a12s += float((F.linear(h_q12m, w_soar) - y_ref).pow(2).sum().item())

        rel_w8 = err_w8 / ref_energy
        rel_a4 = err_a4 / ref_energy if can_nvfp4 else rel_w8
        rel_a16 = err_a16 / ref_energy if can_nvfp4 else rel_w8
        rel_a8s = err_a8s / ref_energy if can_nvfp4 else rel_w8
        rel_a12s = err_a12s / ref_energy if can_nvfp4 else rel_w8
        rel_bal = 0.65 * rel_a4 + 0.35 * rel_a16

        if a_f == 0.0:
            id_w8a8, id_nv_bal, id_nv_a4, id_nv_a16, id_nv_a8s, id_nv_a12s = (
                rel_w8, rel_bal, rel_a4, rel_a16, rel_a8s, rel_a12s
            )
        if rel_w8 < best_w8a8[0]:
            best_w8a8 = (rel_w8, a_f)
        if rel_bal < best_nv_bal[0]:
            best_nv_bal = (rel_bal, a_f)
        if rel_a4 < best_nv_a4[0]:
            best_nv_a4 = (rel_a4, a_f)
        if rel_a16 < best_nv_a16[0]:
            best_nv_a16 = (rel_a16, a_f)
        if rel_a8s < best_nv_a8s[0]:
            best_nv_a8s = (rel_a8s, a_f)
        if rel_a12s < best_nv_a12s[0]:
            best_nv_a12s = (rel_a12s, a_f)

    return {
        "best_alpha_w8a8": best_w8a8[1],
        "best_alpha_nvfp4": best_nv_bal[1],
        "best_alpha_nvfp4_w4a4": best_nv_a4[1],
        "best_alpha_nvfp4_w4a16": best_nv_a16[1],
        "best_alpha_nvfp4_w4a8_soar": best_nv_a8s[1],
        "best_alpha_nvfp4_w4a12_soar": best_nv_a12s[1],
        "id_rel_mse_w8a8": id_w8a8,
        "best_rel_mse_w8a8": best_w8a8[0],
        "id_rel_mse_nvfp4": id_nv_bal,
        "best_rel_mse_nvfp4": best_nv_bal[0],
        "id_rel_mse_nvfp4_w4a4": id_nv_a4,
        "best_rel_mse_nvfp4_w4a4": best_nv_a4[0],
        "id_rel_mse_nvfp4_w4a16": id_nv_a16,
        "best_rel_mse_nvfp4_w4a16": best_nv_a16[0],
        "id_rel_mse_nvfp4_w4a8_soar": id_nv_a8s,
        "best_rel_mse_nvfp4_w4a8_soar": best_nv_a8s[0],
        "id_rel_mse_nvfp4_w4a12_soar": id_nv_a12s,
        "best_rel_mse_nvfp4_w4a12_soar": best_nv_a12s[0],
        "opt_tokens": int(h_sub.shape[0]),
    }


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
    optimize_alpha: bool = False,
    opt_tokens: int = 1024,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    downstream_alpha: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], int, Dict[str, Dict[str, Any]]]:
    """
    Deterministic FP32 eval-mode teacher-forced forward pass collecting:
      - act_max[group_id]: FP32[H] per-channel max(|norm_out|) across all valid tokens
      - linear_in_max[weight_name]: scalar max(|x|) for optional static W8A8 input_scale
      - per_group_alpha[group_id]: optional per-group optimal alpha summary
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
    act_samples: Dict[str, List[np.ndarray]] = {g["id"]: [] for g in groups}
    linear_in_max: Dict[str, float] = {}
    non_empty_samples = [ids for ids in samples_ids if ids]
    per_sample_quota = max(4, (opt_tokens + max(len(non_empty_samples), 1) - 1) // max(len(non_empty_samples), 1))

    def rec_lin(name: str, x: np.ndarray) -> None:
        m = float(np.max(np.abs(x)))
        prev = linear_in_max.get(name, 0.0)
        if m > prev:
            linear_in_max[name] = m

    def take_strided(h: np.ndarray, quota: int) -> np.ndarray:
        T = h.shape[0]
        if T <= quota:
            return h.copy()
        idx = np.linspace(0, T - 1, num=quota, dtype=np.int64)
        return h[idx].copy()

    effective_tokens = 0
    for ids in non_empty_samples:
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
                if optimize_alpha:
                    act_samples[aid].append(take_strided(h, per_sample_quota))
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
                if optimize_alpha:
                    act_samples[fid].append(take_strided(h2, per_sample_quota))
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

    per_group_alpha: Dict[str, Dict[str, Any]] = {}
    if optimize_alpha:
        for g in groups:
            gid = g["id"]
            if not act_samples[gid]:
                continue
            h_cat = np.concatenate(act_samples[gid], axis=0)
            if h_cat.shape[0] > opt_tokens:
                idx = np.linspace(0, h_cat.shape[0] - 1, num=opt_tokens, dtype=np.int64)
                h_cat = h_cat[idx]
            w_list = [load_f32(cname) for cname in g["consumers"]]
            per_group_alpha[gid] = optimize_group_alpha_np(h_cat, act_max[gid], w_list, alpha_grid)

    return act_max, linear_in_max, effective_tokens, per_group_alpha


def calibrate_torch_streaming(
    cfg: Dict[str, Any],
    store: SafeTensorStore,
    groups: List[Dict[str, Any]],
    samples_ids: List[List[int]],
    optimize_alpha: bool = False,
    opt_tokens: int = 1024,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    batch_size: int = 8,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], int, Dict[str, Dict[str, Any]]]:
    """
    Layer-by-layer PyTorch CUDA/CPU FP32-math calibration for real HF checkpoints (Gemma 4 / Llama / Qwen).
    Streams one layer at a time onto GPU and mini-batches padded sequences with exact valid-token
    masking so 12B-70B BF16 checkpoints calibrate 256+ samples (65K+ tokens) in <2.5 GB VRAM
    and optionally optimize independent per-layer/per-group alpha while weights are resident on GPU.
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
    rope_params = tc.get("rope_parameters") or {}

    layer_prefix = "model.layers"
    for pfx in ("model.language_model.layers", "language_model.model.layers", "model.layers"):
        if store.has(f"{pfx}.0.input_layernorm.weight"):
            layer_prefix = pfx
            break
    emb_key = (
        "model.language_model.embed_tokens.weight"
        if store.has("model.language_model.embed_tokens.weight")
        else "model.embed_tokens.weight"
    )

    def load_t(name: str, device: torch.device = dev) -> torch.Tensor:
        return torch.from_numpy(store.read_f32(name).copy()).to(device=device, dtype=torch.float32)

    def rmsnorm_t(x: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        if w is None:
            return y
        return y * ((1.0 + w) if add1 else w)

    def apply_rope_batched(x: torch.Tensor, theta: float, rot_dim: int, proportional: bool) -> torch.Tensor:
        # x: [B, T, nh, hd]
        T = x.shape[1]
        hd = x.shape[3]
        half_r = rot_dim // 2
        freq_denom = float(hd if proportional else rot_dim)
        pair_stride = (hd // 2) if proportional else half_r
        pos = torch.arange(T, device=x.device, dtype=torch.float32)[:, None]
        inv_freq = theta ** (-2.0 * torch.arange(half_r, device=x.device, dtype=torch.float32) / freq_denom)
        ang = pos * inv_freq[None, :]
        cs = torch.cos(ang)[None, :, None, :]
        sn = torch.sin(ang)[None, :, None, :]
        out = x.clone()
        x0 = x[..., :half_r]
        x1 = x[..., pair_stride : pair_stride + half_r]
        out[..., :half_r] = x0 * cs - x1 * sn
        out[..., pair_stride : pair_stride + half_r] = x0 * sn + x1 * cs
        return out

    # Group non-empty samples sorted by length into padded mini-batches on CPU (FP32) to bound VRAM
    non_empty = [ids for ids in samples_ids if ids]
    non_empty.sort(key=len, reverse=True)
    bs = max(1, int(batch_size))
    emb_np = store.read_f32(emb_key)
    emb_scale = math.sqrt(float(H)) if is_g4 else 1.0

    batches_cpu: List[Tuple[torch.Tensor, torch.Tensor]] = []
    effective_tokens = 0
    for start in range(0, len(non_empty), bs):
        chunk = non_empty[start : start + bs]
        max_t = max(len(ids) for ids in chunk)
        b_arr = np.zeros((len(chunk), max_t, H), dtype=np.float32)
        m_arr = np.zeros((len(chunk), max_t), dtype=np.bool_)
        for bi, ids in enumerate(chunk):
            T = len(ids)
            effective_tokens += T
            b_arr[bi, :T, :] = emb_np[np.array(ids, dtype=np.int64)].astype(np.float32) * emb_scale
            m_arr[bi, :T] = True
        batches_cpu.append((torch.from_numpy(b_arr), torch.from_numpy(m_arr)))
    del emb_np

    act_max_t: Dict[str, torch.Tensor] = {
        g["id"]: torch.zeros((g["hidden_size"],), device=dev, dtype=torch.float32) for g in groups
    }
    linear_in_max: Dict[str, float] = {}
    per_group_alpha: Dict[str, Dict[str, Any]] = {}
    t_e4m3_vals = torch.from_numpy(_E4M3_VALID_VALS).to(dev)
    t_e2m1_thr = torch.from_numpy(_E2M1_THRESHOLDS).to(dev)
    t_e2m1_mags = torch.from_numpy(_E2M1_MAGS).to(dev)

    n_batches = max(len(batches_cpu), 1)
    per_batch_quota = max(8, (opt_tokens + n_batches - 1) // n_batches)

    def rec_lin_valid(name: str, x_valid: torch.Tensor) -> None:
        if x_valid.numel() == 0:
            return
        m = float(x_valid.abs().max().item())
        if m > linear_in_max.get(name, 0.0):
            linear_in_max[name] = m

    def sample_valid_rows(x_valid: torch.Tensor, quota: int) -> torch.Tensor:
        n = x_valid.shape[0]
        if n <= quota:
            return x_valid.detach()
        idx = torch.linspace(0, n - 1, steps=quota, device=x_valid.device).long()
        return x_valid.index_select(0, idx).detach()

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

            attn_h_chunks: List[torch.Tensor] = []
            ffn_h_chunks: List[torch.Tensor] = []

            for bi in range(len(batches_cpu)):
                x_cpu, mask_cpu = batches_cpu[bi]
                x = x_cpu.to(dev, non_blocking=False)
                vmask = mask_cpu.to(dev, non_blocking=False)  # [B, T]
                B, T, _ = x.shape

                h = rmsnorm_t(x, in_norm)
                h_valid = h[vmask]
                if aid in act_max_t and h_valid.numel() > 0:
                    act_max_t[aid] = torch.maximum(act_max_t[aid], h_valid.abs().amax(dim=0))
                    if optimize_alpha:
                        attn_h_chunks.append(sample_valid_rows(h_valid, per_batch_quota))
                rec_lin_valid(f"{lp}.self_attn.q_proj.weight", h_valid)
                rec_lin_valid(f"{lp}.self_attn.k_proj.weight", h_valid)
                if has_vp:
                    rec_lin_valid(f"{lp}.self_attn.v_proj.weight", h_valid)

                q = F.linear(h, wq).view(B, T, n_heads, hd)
                k = F.linear(h, wk).view(B, T, n_kv, hd)
                v = F.linear(h, wv).view(B, T, n_kv, hd) if has_vp else k.clone()
                if qn is not None:
                    q = rmsnorm_t(q, qn)
                if kn is not None:
                    k = rmsnorm_t(k, kn)
                if is_g4:
                    v = rmsnorm_t(v, None)
                q = apply_rope_batched(q, theta, rot_dim, prop_rope)
                k = apply_rope_batched(k, theta, rot_dim, prop_rope)

                gqa = n_heads // n_kv
                k_rep = k.repeat_interleave(gqa, dim=2) if gqa > 1 else k
                v_rep = v.repeat_interleave(gqa, dim=2) if gqa > 1 else v
                qh = q.transpose(1, 2)      # [B, nh, T, hd]
                kh = k_rep.transpose(1, 2)  # [B, nh, T, hd]
                vh = v_rep.transpose(1, 2)  # [B, nh, T, hd]
                sc = torch.matmul(qh, kh.transpose(-1, -2)) * attn_scale
                idx_t = torch.arange(T, device=dev)
                cmask = idx_t[None, :] > idx_t[:, None]
                if is_g4 and (not is_full) and sliding_window > 0:
                    cmask = cmask | ((idx_t[:, None] - idx_t[None, :]) >= sliding_window)
                sc = sc.masked_fill(cmask[None, None, :, :], -1e30)
                probs = torch.softmax(sc, dim=-1)
                attn_out = torch.matmul(probs, vh).transpose(1, 2).contiguous().view(B, T, n_heads * hd)
                rec_lin_valid(f"{lp}.self_attn.o_proj.weight", attn_out[vmask])
                proj = F.linear(attn_out, wo)
                if is_g4:
                    x = x + rmsnorm_t(proj, post_attn_n)
                    h2 = rmsnorm_t(x, pre_ffn_n)
                else:
                    x = x + proj
                    h2 = rmsnorm_t(x, post_attn_n)

                h2_valid = h2[vmask]
                if fid in act_max_t and h2_valid.numel() > 0:
                    act_max_t[fid] = torch.maximum(act_max_t[fid], h2_valid.abs().amax(dim=0))
                    if optimize_alpha:
                        ffn_h_chunks.append(sample_valid_rows(h2_valid, per_batch_quota))
                rec_lin_valid(f"{lp}.mlp.gate_proj.weight", h2_valid)
                rec_lin_valid(f"{lp}.mlp.up_proj.weight", h2_valid)

                g_out = F.linear(h2, wg)
                u_out = F.linear(h2, wu)
                act = (F.gelu(g_out, approximate="tanh") if is_g4 else F.silu(g_out)) * u_out
                rec_lin_valid(f"{lp}.mlp.down_proj.weight", act[vmask])
                ffn_out = F.linear(act, wd)
                if is_g4 and post_ffn_n is not None:
                    x = x + rmsnorm_t(ffn_out, post_ffn_n)
                else:
                    x = x + ffn_out
                if l_scalar != 1.0:
                    x = x * l_scalar
                # Zero padding positions cleanly and store back on CPU
                x = x * vmask.unsqueeze(-1).to(x.dtype)
                batches_cpu[bi] = (x.cpu(), mask_cpu)

            # Optimize independent per-group alpha while layer weights are still on GPU
            if optimize_alpha:
                if aid in act_max_t and attn_h_chunks:
                    h_cat = torch.cat(attn_h_chunks, dim=0)
                    if h_cat.shape[0] > opt_tokens:
                        idx = torch.linspace(0, h_cat.shape[0] - 1, steps=opt_tokens, device=dev).long()
                        h_cat = h_cat.index_select(0, idx)
                    attn_w = [wq, wk] + ([wv] if has_vp else [])
                    attn_down_fn = None
                    if downstream_alpha and qn is not None and kn is not None:
                        def _attn_down(ys):
                            qn_y = rmsnorm_t(ys[0].view(-1, head_dim), qn).view_as(ys[0])
                            kn_y = rmsnorm_t(ys[1].view(-1, head_dim), kn).view_as(ys[1])
                            parts = [qn_y, kn_y]
                            if len(ys) > 2:
                                parts.append(ys[2])
                            return torch.cat(parts, dim=-1)
                        attn_down_fn = _attn_down
                    per_group_alpha[aid] = optimize_group_alpha_torch(
                        h_cat, act_max_t[aid], attn_w, t_e4m3_vals, t_e2m1_thr, t_e2m1_mags, alpha_grid,
                        downstream_fn=attn_down_fn,
                    )
                if fid in act_max_t and ffn_h_chunks:
                    h2_cat = torch.cat(ffn_h_chunks, dim=0)
                    if h2_cat.shape[0] > opt_tokens:
                        idx = torch.linspace(0, h2_cat.shape[0] - 1, steps=opt_tokens, device=dev).long()
                        h2_cat = h2_cat.index_select(0, idx)
                    ffn_down_fn = None
                    if downstream_alpha:
                        def _ffn_down(ys):
                            act_y = (F.gelu(ys[0], approximate="tanh") if is_g4 else F.silu(ys[0])) * ys[1]
                            out_y = F.linear(act_y, wd)
                            return rmsnorm_t(out_y, post_ffn_n) if (is_g4 and post_ffn_n is not None) else out_y
                        ffn_down_fn = _ffn_down
                    per_group_alpha[fid] = optimize_group_alpha_torch(
                        h2_cat, act_max_t[fid], [wg, wu], t_e4m3_vals, t_e2m1_thr, t_e2m1_mags, alpha_grid,
                        downstream_fn=ffn_down_fn,
                    )

            del in_norm, wq, wk, wv, wo, qn, kn, post_attn_n, pre_ffn_n, post_ffn_n, wg, wu, wd
            del attn_h_chunks, ffn_h_chunks
            if (i + 1) % 8 == 0 or i + 1 == n_layers:
                print(f"  [calibrate-torch] layer {i + 1}/{n_layers} done (dev={dev})", flush=True)

    act_max_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in act_max_t.items()}
    return act_max_np, linear_in_max, effective_tokens, per_group_alpha


# ---------------------------------------------------------------------------
# Subcommand: build-corpus (multi-domain representative calibration + disjoint held-out val)
# ---------------------------------------------------------------------------

_SYNTH_DOMAINS_CALIB = [
    ("systems_prose",
     "Modern GPU memory hierarchies separate high-bandwidth DRAM from multi-megabyte L2 caches and per-SM shared memory. "
     "When decoding long-context autoregressive transformers with grouped-query attention, key-value cache traffic dominates execution time once working sets exceed L2 residency. "
     "Reducing per-token cache storage from FP16 to packed mixed-precision Q8 keys and block-scaled NVFP4 values cuts memory movement by 2.46x while preserving attention entropy."),
    ("math_reasoning",
     "Consider a symmetric matrix A in R^(n x n) with eigenvalues lambda_1 >= lambda_2 >= ... >= lambda_n > 0. "
     "By the spectral theorem, A = Q Lambda Q^T where Q is orthogonal. The condition number kappa(A) = lambda_1 / lambda_n bounds the sensitivity of linear systems A x = b. "
     "Applying diagonal preconditioning D^(-1) A D^(-1) balances column and row norms, directly analogous to SmoothQuant channel migration s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)."),
    ("structured_json",
     '{"benchmark": "long_context_kv", "heads": 32, "kv_heads": 8, "head_dim": 128, "dtypes": ["f16", "i8", "nvfp4", "q8-nvfp4"], '
     '"metrics": {"context_lengths": [4096, 16384, 65536, 262144, 1048576], "kld_gate": 0.01, "bytes_per_head_token": 208}, '
     '"hardware": {"gpu": "Blackwell_SM120", "l2_mb": 64, "bandwidth_gbs": 960}}'),
    ("science_history",
     "Thermodynamic heat engines operating between a hot reservoir at temperature T_H and a cold reservoir at temperature T_C cannot exceed the Carnot efficiency eta = 1 - T_C / T_H. "
     "Real Brayton and Rankine cycles experience irreversibilities from fluid friction, finite-temperature heat transfer, and non-isentropic turbine expansion, motivating regenerative staging and intercooling."),
    ("dialogue_instruction",
     "User: Explain why per-channel activation outliers make post-training W8A8 quantization difficult in large transformers. "
     "Assistant: A small fraction of hidden dimensions systematically exhibit 30x to 300x larger magnitudes than the median channel across tokens. "
     "Because per-token activation quantization shares one scale across all hidden channels, those outliers force tiny step sizes on normal channels, losing effective bit precision."),
]

_SYNTH_DOMAINS_VAL = [
    ("val_distributed_systems",
     "Consensus protocols such as Raft decompose replicated state machine safety into leader election, log replication, and log compaction. "
     "Every committed entry must be durable on a strict quorum before acknowledgement, ensuring any subsequent leader elected from a majority contains all previously committed indices. "
     "Read linearizability additionally requires either leader lease validation or a quorum heartbeat round to prevent stale reads across network partitions."),
    ("val_probability_theory",
     "Let P and Q be discrete probability distributions over a finite vocabulary V with Q(v) > 0 whenever P(v) > 0. "
     "The Kullback-Leibler divergence D_KL(P || Q) = sum_v P(v) log(P(v) / Q(v)) is non-negative by Gibbs inequality and equals zero if and only if P = Q almost everywhere. "
     "Evaluating next-token KLD under forced decode at M=1 isolates quantization drift without masking decode-only kernel differences."),
    ("val_structured_api",
     '{"service": "inference-router", "version": "2.4.1", "routes": [{"path": "/v1/chat/completions", "timeout_ms": 30000, "max_batch": 16}, '
     '{"path": "/v1/embeddings", "timeout_ms": 5000, "max_batch": 64}], "telemetry": {"p99_ms": 14.2, "kv_cache_utilization": 0.78, "evictions": 0}}'),
    ("val_molecular_biology",
     "Eukaryotic messenger RNA undergoes co-transcriptional capping at the 5-prime end, intron excision by the spliceosome, and polyadenylation at the 3-prime untranslated region. "
     "Alternative splicing combines distinct exons from a single primary transcript, allowing tissues to express functionally specialized protein isoforms without expanding genomic gene counts."),
    ("val_qa_troubleshooting",
     "User: How should I diagnose a sudden latency cliff when sequence length crosses 64K tokens on a desktop GPU? "
     "Assistant: First compare the KV working set size against the GPU L2 cache capacity. Once total KV bytes exceed L2, every decode step streams from DRAM; "
     "verify warp occupancy, register spills, and Split-K grid parallelism so memory controllers remain saturated."),
]


def _extract_chunks_from_file(fp: Path, chunk_chars: int, max_chunks: int) -> List[str]:
    try:
        text = fp.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    # Normalize whitespace into dense single-line passages so each line is one clean sample
    norm = re.sub(r"\s+", " ", text).strip()
    if len(norm) < 200:
        return []
    chunks: List[str] = []
    stride = max(chunk_chars, 400)
    for off in range(0, len(norm) - 180, stride):
        seg = norm[off : off + chunk_chars].strip()
        if len(seg) >= 200:
            chunks.append(seg)
            if len(chunks) >= max_chunks:
                break
    return chunks


def cmd_build_corpus(args: argparse.Namespace) -> int:
    rng = random.Random(int(args.seed))
    allowed_exts = {".md", ".txt", ".rst", ".cpp", ".cc", ".h", ".hpp", ".cu", ".hip", ".py", ".glsl", ".comp", ".json", ".cmake"}
    skip_dirs = {".git", "__pycache__", "build", "node_modules", ".cache", "venv", ".venv"}

    all_files: List[Path] = []
    for src in args.sources:
        root = Path(src).resolve()
        if not root.exists():
            continue
        if root.is_file():
            all_files.append(root)
            continue
        for fp in sorted(root.rglob("*")):
            if not fp.is_file():
                continue
            if any(part in skip_dirs for part in fp.parts):
                continue
            if fp.suffix.lower() not in allowed_exts:
                continue
            try:
                sz = fp.stat().st_size
                if 400 <= sz <= 2_000_000:
                    all_files.append(fp)
            except OSError:
                continue

    # Deduplicate by path and bucket by domain so train and val both cover all domains
    def domain_of(fp: Path) -> str:
        ext = fp.suffix.lower()
        if ext in (".md", ".txt", ".rst"):
            return "prose_docs"
        if ext in (".cpp", ".cc", ".h", ".hpp", ".cu", ".hip"):
            return "cpp_gpu"
        if ext == ".py":
            return "python"
        if ext in (".glsl", ".comp"):
            return "shaders"
        return "config_json"

    by_domain: Dict[str, List[Path]] = {}
    for fp in sorted(set(all_files)):
        by_domain.setdefault(domain_of(fp), []).append(fp)

    calib_files: List[Path] = []
    val_files: List[Path] = []
    for dom, flist in sorted(by_domain.items()):
        flist = list(flist)
        rng.shuffle(flist)
        n_val = max(1, int(round(len(flist) * float(args.val_file_fraction)))) if len(flist) >= 3 else 0
        val_files.extend(flist[:n_val])
        calib_files.extend(flist[n_val:])

    # Assert strict file-level disjointness
    overlap_files = set(calib_files) & set(val_files)
    assert not overlap_files, f"File overlap detected: {overlap_files}"

    chunk_chars = int(args.chunk_chars)
    calib_lines: List[str] = []
    val_lines: List[str] = []

    for dom_name, txt in _SYNTH_DOMAINS_CALIB:
        calib_lines.append(txt)
    for dom_name, txt in _SYNTH_DOMAINS_VAL:
        val_lines.append(txt)

    def harvest(flist: List[Path], target: int, max_per_file: int) -> List[str]:
        pool: List[str] = []
        shuffled = list(flist)
        rng.shuffle(shuffled)
        for fp in shuffled:
            chunks = _extract_chunks_from_file(fp, chunk_chars, max_per_file)
            for c in chunks:
                pool.append(c)
        rng.shuffle(pool)
        return pool[:target]

    calib_need = max(0, int(args.calib_samples) - len(calib_lines))
    val_need = max(0, int(args.val_samples) - len(val_lines))
    calib_lines.extend(harvest(calib_files, calib_need, max_per_file=6))
    val_lines.extend(harvest(val_files, val_need, max_per_file=3))

    # Enforce strict line-level disjointness (zero identical lines between calib and val)
    calib_set = set(calib_lines)
    val_lines = [ln for ln in val_lines if ln not in calib_set]
    rng.shuffle(calib_lines)

    calib_out = Path(args.calib_out).resolve()
    val_out = Path(args.val_out).resolve()
    calib_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.parent.mkdir(parents=True, exist_ok=True)
    calib_out.write_text("\n".join(calib_lines) + "\n", encoding="utf-8")
    val_out.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    manifest = {
        "seed": int(args.seed),
        "chunk_chars": chunk_chars,
        "calib_file": str(calib_out),
        "val_file": str(val_out),
        "calib_samples": len(calib_lines),
        "val_samples": len(val_lines),
        "calib_source_files": len(calib_files),
        "val_source_files": len(val_files),
        "file_overlap": 0,
        "line_overlap": len(set(calib_lines) & set(val_lines)),
        "calib_sha256": sha256_file(calib_out),
        "val_sha256": sha256_file(val_out),
        "domains_discovered": {k: len(v) for k, v in sorted(by_domain.items())},
    }
    man_path = calib_out.parent / "corpus_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[build-corpus] calib={len(calib_lines)} lines ({len(calib_files)} files) "
        f"val={len(val_lines)} lines ({len(val_files)} files) overlap=0 "
        f"domains={manifest['domains_discovered']} -> {man_path}"
    )
    return 0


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

    alpha_grid = (
        tuple(float(x.strip()) for x in args.alpha_grid.split(",") if x.strip())
        if args.alpha_grid
        else DEFAULT_ALPHA_GRID
    )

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
        act_max, linear_in_max, eff_tokens, per_group_alpha = calibrate_torch_streaming(
            cfg,
            store,
            groups,
            samples_ids,
            optimize_alpha=bool(args.optimize_alpha),
            opt_tokens=int(args.opt_tokens),
            alpha_grid=alpha_grid,
            downstream_alpha=bool(getattr(args, "downstream_alpha", False)),
            batch_size=int(args.batch_size),
        )
    else:
        tensors_raw, _ = load_safetensors_dir(model_dir)
        act_max, linear_in_max, eff_tokens, per_group_alpha = calibrate_numpy_llama(
            cfg,
            tensors_raw,
            groups,
            samples_ids,
            optimize_alpha=bool(args.optimize_alpha),
            opt_tokens=int(args.opt_tokens),
            alpha_grid=alpha_grid,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = out_dir / "act_max.safetensors"
    st_out: Dict[str, Tuple[str, Sequence[int], bytes]] = {}
    for gid, vec in act_max.items():
        st_out[f"act_max.{gid}"] = f32_to_raw(vec, "F32")
    for wname, val in linear_in_max.items():
        st_out[f"linear_in_max.{wname}"] = f32_to_raw(np.array([val], dtype=np.float32), "F32")
    write_safetensors_file(sidecar_path, st_out, metadata={"format": "smoothinfer_sq_calib_v1"})

    manifest: Dict[str, Any] = {
        "schema_version": 2 if per_group_alpha else 1,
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
    if per_group_alpha:
        manifest["alpha_grid"] = list(alpha_grid)
        manifest["per_group_alpha"] = per_group_alpha
        w8_alphas = [v["best_alpha_w8a8"] for v in per_group_alpha.values()]
        nv_alphas = [v["best_alpha_nvfp4"] for v in per_group_alpha.values()]
        w8_gains = [v["id_rel_mse_w8a8"] / max(v["best_rel_mse_w8a8"], 1e-12) for v in per_group_alpha.values()]
        nv_gains = [v["id_rel_mse_nvfp4"] / max(v["best_rel_mse_nvfp4"], 1e-12) for v in per_group_alpha.values()]
        manifest["alpha_summary"] = {
            "w8a8_alpha_mean": float(np.mean(w8_alphas)),
            "w8a8_alpha_min": float(np.min(w8_alphas)),
            "w8a8_alpha_max": float(np.max(w8_alphas)),
            "w8a8_mse_reduction_geomean": float(np.exp(np.mean(np.log(np.maximum(w8_gains, 1e-6))))),
            "nvfp4_alpha_mean": float(np.mean(nv_alphas)),
            "nvfp4_alpha_min": float(np.min(nv_alphas)),
            "nvfp4_alpha_max": float(np.max(nv_alphas)),
            "nvfp4_mse_reduction_geomean": float(np.exp(np.mean(np.log(np.maximum(nv_gains, 1e-6))))),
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
    extra = ""
    if "alpha_summary" in manifest:
        s = manifest["alpha_summary"]
        extra = (
            f" opt_alpha_w8a8=[{s['w8a8_alpha_min']:.2f}..{s['w8a8_alpha_max']:.2f}, mean={s['w8a8_alpha_mean']:.2f}, "
            f"mse_gain={s['w8a8_mse_reduction_geomean']:.2f}x]"
            f" opt_alpha_nvfp4=[{s['nvfp4_alpha_min']:.2f}..{s['nvfp4_alpha_max']:.2f}, mean={s['nvfp4_alpha_mean']:.2f}, "
            f"mse_gain={s['nvfp4_mse_reduction_geomean']:.2f}x]"
        )
    print(
        f"[calibrate] groups={len(groups)} skipped={len(skipped)} samples={len(samples_ids)} "
        f"effective_tokens={eff_tokens} max_outlier_ratio={max(ratios) if ratios else 0.0:.2f}x{extra} "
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
    alpha_mode = "identity" if is_identity else str(args.alpha_mode)
    per_group_alpha_map: Dict[str, Dict[str, Any]] = manifest.get("per_group_alpha") or {}
    if alpha_mode == "per-group" and not per_group_alpha_map:
        raise RuntimeError(
            "--alpha-mode per-group requires calib_manifest.json generated with `calibrate --optimize-alpha`"
        )

    global_alpha = 0.0 if is_identity else float(args.alpha)
    if alpha_mode == "global" and not (0.0 < global_alpha <= 1.0):
        raise ValueError(f"--alpha must be in (0, 1] for --mode smooth --alpha-mode global, got {global_alpha}")

    def resolve_group_alpha(g: Dict[str, Any]) -> float:
        if is_identity:
            return 0.0
        if alpha_mode == "global":
            return global_alpha
        rec = per_group_alpha_map.get(g["id"])
        if not rec:
            return global_alpha
        nv_key = {
            "balanced": "best_alpha_nvfp4",
            "w4a4": "best_alpha_nvfp4_w4a4",
            "w4a16": "best_alpha_nvfp4_w4a16",
            "w4a8-soar": "best_alpha_nvfp4_w4a8_soar",
            "w4a12-soar": "best_alpha_nvfp4_w4a12_soar",
        }[args.nvfp4_alpha_objective]
        if nv_key not in rec:
            nv_key = "best_alpha_nvfp4_w4a16" if args.nvfp4_alpha_objective.endswith("-soar") else "best_alpha_nvfp4"
        if args.format == "w8a8":
            return float(rec["best_alpha_w8a8"])
        if args.format == "nvfp4":
            return float(rec[nv_key])
        if args.format == "mixed-w8a8-nvfp4":
            return float(rec["best_alpha_w8a8"] if g.get("kind") == "attn" else rec[nv_key])
        return float(rec["best_alpha_w8a8"])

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
        g_alpha = resolve_group_alpha(g)

        if g_alpha <= 0.0:
            s = np.ones_like(a_vec, dtype=np.float32)
        else:
            w_max = np.zeros_like(a_vec, dtype=np.float32)
            for cname in consumers:
                w_arr = store.read_f32(cname)
                w_max = np.maximum(w_max, np.max(np.abs(w_arr), axis=0))
            s = compute_smooth_scales_np(a_vec, w_max, g_alpha)

        norm_scale_map[norm_w_name] = (s, add1, False)
        if norm_b_name and store.has(norm_b_name):
            norm_scale_map[norm_b_name] = (s, False, True)
        for cname in consumers:
            consumer_scale_map[cname] = s
            scaled_consumer_act_max[cname] = float(np.max(a_vec / s))

        folded_groups_meta.append({
            "id": gid,
            "kind": g.get("kind", "unknown"),
            "alpha": g_alpha,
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

    use_nvfp4_soar = not bool(getattr(args, "no_nvfp4_soar", False))

    def quant_nvfp4_fast(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not use_torch_q:
            return quantize_weight_nvfp4(arr, use_soar=use_nvfp4_soar)
        N, K = arr.shape
        t = torch.from_numpy(arr).cuda()
        global_amax = float(t.abs().max().item())
        if global_amax == 0.0:
            return (
                np.zeros((N, K // 2), dtype=np.uint8),
                np.zeros((N, K // 16), dtype=np.uint8),
                np.array([1.0], dtype=np.float32),
            )
        ws2 = float(max(global_amax / (448.0 * 6.0), 1e-12))
        blks = t.view(N, K // 16, 16)
        bam = blks.abs().amax(dim=2)
        if not use_nvfp4_soar:
            raw_sc = torch.clamp(bam / (6.0 * ws2), 0.0, 448.0)
            idx = torch.searchsorted(_t_e4m3_vals, raw_sc, right=False).clamp(0, 126)
            prev = (idx - 1).clamp(min=0)
            best = torch.where((raw_sc - _t_e4m3_vals[prev]).abs() <= (_t_e4m3_vals[idx] - raw_sc).abs(), prev, idx).to(torch.uint8)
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

        # GPU zero-byte SOAR-LS v2 (6-candidate algebraic inner LS + closed-form FP32 outer LS)
        raw6 = torch.clamp(bam / (6.0 * ws2), 0.0, 448.0)
        raw4 = torch.clamp(bam / (4.0 * ws2), 0.0, 448.0)
        i6_hi = torch.searchsorted(_t_e4m3_vals, raw6, right=False).clamp(0, 126)
        i6_lo = (i6_hi - 1).clamp(min=0)
        i6_nr = torch.where((raw6 - _t_e4m3_vals[i6_lo]).abs() <= (_t_e4m3_vals[i6_hi] - raw6).abs(), i6_lo, i6_hi)
        i4_hi = torch.searchsorted(_t_e4m3_vals, raw4, right=False).clamp(0, 126)
        i4_lo = (i4_hi - 1).clamp(min=0)
        i4_nr = torch.where((raw4 - _t_e4m3_vals[i4_lo]).abs() <= (_t_e4m3_vals[i4_hi] - raw4).abs(), i4_lo, i4_hi)
        cands = [i6_nr, i6_hi, i4_nr, i4_hi, (i6_nr - 1).clamp(min=1), (i4_nr - 1).clamp(min=1)]
        _t_e2m1_mags = torch.tensor(_E2M1_MAGS, device=t.device, dtype=torch.float32)
        best_obj = torch.full_like(bam, -1e30)
        best_sc = torch.zeros_like(bam, dtype=torch.uint8)
        best_sc_f = torch.zeros_like(bam)
        best_nib = torch.zeros(blks.shape, device=t.device, dtype=torch.uint8)
        best_qval = torch.zeros_like(blks)
        for ci in cands:
            eff_try = (ws2 * _t_e4m3_vals[ci])[:, :, None]
            normed = torch.where(eff_try > 0.0, blks / eff_try.clamp(min=1e-30), torch.zeros_like(blks))
            sign = (normed < 0.0).to(torch.uint8) << 3
            code = torch.searchsorted(_t_e2m1_thr, normed.abs(), right=True)
            qval = torch.copysign(_t_e2m1_mags[code], normed)
            dot_xq = (blks * qval).sum(dim=2)
            dot_qq = (qval * qval).sum(dim=2)
            s_ls = torch.where(dot_qq > 0.0, dot_xq / (dot_qq * ws2).clamp(min=1e-30), torch.zeros_like(dot_qq)).clamp(0.0, 448.0)
            li_hi = torch.searchsorted(_t_e4m3_vals, s_ls, right=False).clamp(0, 126)
            li_lo = (li_hi - 1).clamp(min=0)
            ls_u8 = torch.where((s_ls - _t_e4m3_vals[li_lo]).abs() <= (_t_e4m3_vals[li_hi] - s_ls).abs(), li_lo, li_hi)
            ls_f = _t_e4m3_vals[ls_u8]
            eff_ls = ws2 * ls_f
            obj = 2.0 * eff_ls * dot_xq - (eff_ls * eff_ls) * dot_qq
            better = obj > best_obj
            best_obj = torch.where(better, obj, best_obj)
            best_sc = torch.where(better, ls_u8.to(torch.uint8), best_sc)
            best_sc_f = torch.where(better, ls_f, best_sc_f)
            best_nib = torch.where(better[:, :, None], (sign | code.to(torch.uint8)), best_nib)
            best_qval = torch.where(better[:, :, None], qval, best_qval)
        dq_unit = best_qval * best_sc_f[:, :, None]
        num = float((blks * dq_unit).sum(dtype=torch.float64).item())
        den = float((dq_unit * dq_unit).sum(dtype=torch.float64).item())
        ws2_ls = float(num / den) if den > 0.0 else ws2
        nib = best_nib.view(N, K)
        packed = (nib[:, 0::2] & 0x0F) | ((nib[:, 1::2] & 0x0F) << 4)
        return (
            np.ascontiguousarray(packed.cpu().numpy(), dtype=np.uint8),
            np.ascontiguousarray(best_sc.cpu().numpy(), dtype=np.uint8),
            np.array([ws2_ls], dtype=np.float32),
        )

    # Pass 2: Precompute exact output tensor specs for streaming write (zero RAM blow-up!)
    float_dt = args.float_dtype
    q_counts = {"float": 0, "w8a8": 0, "nvfp4": 0}
    dt_elem_bytes = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1, "I32": 4, "U32": 4, "I64": 8}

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

    used_alphas = [g["alpha"] for g in folded_groups_meta]
    out_cfg = json.loads(json.dumps(cfg))
    qc: Dict[str, Any] = dict(out_cfg.get("quantization_config") or {})
    qc["smoothing"] = "none" if is_identity else "folded"
    if not is_identity:
        qc["smoothquant_alpha_mode"] = alpha_mode
        qc["smoothquant_alpha"] = float(np.mean(used_alphas)) if used_alphas else global_alpha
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
        "schema_version": 2,
        "mode": args.mode,
        "alpha_mode": alpha_mode,
        "nvfp4_alpha_objective": args.nvfp4_alpha_objective,
        "alpha_mean": float(np.mean(used_alphas)) if used_alphas else 0.0,
        "alpha_min": float(np.min(used_alphas)) if used_alphas else 0.0,
        "alpha_max": float(np.max(used_alphas)) if used_alphas else 0.0,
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
        f"[fold] mode={args.mode} alpha_mode={alpha_mode} "
        f"alpha=[{fold_manifest['alpha_min']:.2f}..{fold_manifest['alpha_max']:.2f}, mean={fold_manifest['alpha_mean']:.2f}] "
        f"format={args.format} static_act={bool(args.static_act)} "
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
        # Vary outlier severity across layers/groups so per-group alpha optimization has real signal
        attn_out_sc = outlier_scale * (1.2 if (i % 2 == 0) else 0.15)
        ffn_out_sc = outlier_scale * (0.25 if (i % 2 == 0) else 1.4)
        in_norm[outlier_idx] *= max(attn_out_sc, 1.0)
        post_norm[outlier_idx] *= max(ffn_out_sc, 1.0)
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

    p_bc = sub.add_parser("build-corpus", help="Build representative multi-domain calibration and disjoint held-out validation corpora")
    p_bc.add_argument("--sources", nargs="+", required=True, help="Source directories or files to harvest")
    p_bc.add_argument("--calib-out", required=True, help="Output path for calibration corpus (.txt)")
    p_bc.add_argument("--val-out", required=True, help="Output path for disjoint held-out validation corpus (.txt)")
    p_bc.add_argument("--calib-samples", type=int, default=256)
    p_bc.add_argument("--val-samples", type=int, default=32)
    p_bc.add_argument("--val-file-fraction", type=float, default=0.20)
    p_bc.add_argument("--chunk-chars", type=int, default=1400)
    p_bc.add_argument("--seed", type=int, default=42)
    p_bc.set_defaults(func=cmd_build_corpus)

    p_cal = sub.add_parser("calibrate", help="Collect FP32 per-channel activation maxima and optional per-group alpha into SafeTensors/JSON")
    p_cal.add_argument("--model", required=True, help="Unquantized F16/BF16 HF SafeTensors directory")
    p_cal.add_argument("--calib-file", required=True, help="Newline-delimited calibration text file")
    p_cal.add_argument("--output", required=True, help="Output calibration directory")
    p_cal.add_argument("--max-samples", type=int, default=512)
    p_cal.add_argument("--max-seq-len", type=int, default=512)
    p_cal.add_argument("--exclude", action="append", default=[], help="Consumer substring to exclude (skips entire group)")
    p_cal.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto")
    p_cal.add_argument("--optimize-alpha", action="store_true", help="Optimize independent per-layer/per-group alpha for W8A8, NVFP4, and mixed")
    p_cal.add_argument("--downstream-alpha", action="store_true", help="Optimize per-group alpha against downstream nonlinear block output (FFN GeGLU/SwiGLU->down_proj) instead of local linear MSE alone")
    p_cal.add_argument("--opt-tokens", type=int, default=1024, help="Max strided activation tokens per group used for alpha MSE optimization")
    p_cal.add_argument("--alpha-grid", type=str, default="", help="Comma-separated candidate alpha list (0.0 = identity s=1.0)")
    p_cal.add_argument("--batch-size", type=int, default=8, help="Mini-batch size for PyTorch streaming calibration")
    p_cal.set_defaults(func=cmd_calibrate)

    p_fold = sub.add_parser("fold", help="Fold calibrated scales into norm+linear weights and export checkpoint")
    p_fold.add_argument("--model", required=True, help="Unquantized F16/BF16 source HF directory")
    p_fold.add_argument("--calib", required=True, help="Calibration directory containing calib_manifest.json")
    p_fold.add_argument("--output", required=True, help="Output checkpoint directory")
    p_fold.add_argument("--mode", choices=["identity", "smooth"], default="smooth")
    p_fold.add_argument("--alpha-mode", choices=["global", "per-group"], default="global")
    p_fold.add_argument("--nvfp4-alpha-objective", choices=["balanced", "w4a4", "w4a16", "w4a8-soar", "w4a12-soar"], default="balanced")
    p_fold.add_argument("--no-nvfp4-soar", action="store_true", help="Disable zero-byte SOAR-LS v2 NVFP4 weight packing (fallback to standard max/6 control)")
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
