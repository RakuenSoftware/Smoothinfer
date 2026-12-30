#!/usr/bin/env python3
"""
Regression test for tools/smoothquant_fold.py (Step 6):
  1. build-corpus produces disjoint file-level & line-level calibration and validation sets.
  2. calibrate --optimize-alpha optimizes independent per-layer / per-group alpha for W8A8 & NVFP4.
  3. fold --alpha-mode per-group routes attn -> best_alpha_w8a8 and ffn -> best_alpha_nvfp4
     in mixed-w8a8-nvfp4, stamps smoothing='folded', and fails closed on double-smoothing.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "smoothquant_fold.py"


def run_tool(*args: str, expect_fail: bool = False) -> subprocess.CompletedProcess:
    res = subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)
    if expect_fail:
        assert res.returncode != 0, f"Expected failure for {args}, got exit 0:\n{res.stdout}"
    else:
        assert res.returncode == 0, f"Command failed ({res.returncode}): {args}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return res



def test_soar_nvfp4_weight_mse() -> None:
    import sys as _sys
    import numpy as np
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import smoothquant_fold as sq
    rng = np.random.default_rng(123)
    w = rng.standard_normal((128, 256), dtype=np.float32) * 0.05
    w[:, 7] *= 8.0
    p_std, s_std, o_std = sq.quantize_weight_nvfp4(w, use_soar=False)
    p_soar, s_soar, o_soar = sq.quantize_weight_nvfp4(w, use_soar=True)
    assert p_std.shape == p_soar.shape and s_std.shape == s_soar.shape and o_std.shape == o_soar.shape
    def dq(packed, sc_u8, sc2):
        lo = packed & np.uint8(0x0F)
        hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
        nib = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
        nib[:, 0::2] = lo
        nib[:, 1::2] = hi
        sign = np.where((nib & 8) != 0, -1.0, 1.0)
        val = sign * sq._E2M1_MAGS[nib & 7]
        eff = (float(sc2[0]) * sq._E4M3_POS_LUT[sc_u8])[:, :, None]
        return (val.reshape(packed.shape[0], -1, 16) * eff).reshape(packed.shape[0], -1)
    mse_std = float(np.mean((dq(p_std, s_std, o_std) - w) ** 2))
    mse_soar = float(np.mean((dq(p_soar, s_soar, o_soar) - w) ** 2))
    assert mse_soar < mse_std * 0.90, f"Expected SOAR-LS v2 MSE < 0.90*std, got {mse_soar} vs {mse_std}"
    print(f"  [SOAR-LS v2 NVFP4 weight] MSE std={mse_std:.6e} -> soar={mse_soar:.6e} ({(1.0 - mse_soar/mse_std)*100:.1f}% lower, 0 extra bytes)")

def main() -> int:
    with tempfile.TemporaryDirectory(prefix="si_test_sq_fold_") as td:
        tmp = Path(td)

        # 1. Multi-domain disjoint corpus builder
        calib_txt = tmp / "corpus" / "calib.txt"
        val_txt = tmp / "corpus" / "val.txt"
        run_tool(
            "build-corpus",
            "--sources", str(ROOT / "docs"), str(ROOT / "tools"),
            "--calib-out", str(calib_txt),
            "--val-out", str(val_txt),
            "--calib-samples", "32",
            "--val-samples", "8",
            "--chunk-chars", "600",
            "--seed", "7",
        )
        cman = json.loads((tmp / "corpus" / "corpus_manifest.json").read_text(encoding="utf-8"))
        assert cman["file_overlap"] == 0, f"Expected 0 file overlap, got {cman}"
        assert cman["line_overlap"] == 0, f"Expected 0 line overlap, got {cman}"
        clines = set(calib_txt.read_text(encoding="utf-8").splitlines())
        vlines = set(val_txt.read_text(encoding="utf-8").splitlines())
        assert len(clines) >= 16 and len(vlines) >= 5
        assert not (clines & vlines), "Calibration and validation lines overlapped!"

        # 2. Synthetic outlier fixture + calibrate --optimize-alpha
        ref_dir = tmp / "ref"
        cal_dir = tmp / "calib"
        run_tool(
            "make-outlier-fixture",
            "--output", str(ref_dir),
            "--hidden-size", "128",
            "--intermediate-size", "256",
            "--num-layers", "2",
            "--num-heads", "4",
            "--num-kv-heads", "2",
            "--outlier-scale", "40.0",
            "--seed", "42",
        )
        run_tool(
            "calibrate",
            "--model", str(ref_dir),
            "--calib-file", str(ref_dir / "calib.txt"),
            "--output", str(cal_dir),
            "--backend", "numpy",
            "--optimize-alpha",
            "--opt-tokens", "256",
        )
        man = json.loads((cal_dir / "calib_manifest.json").read_text(encoding="utf-8"))
        assert man["schema_version"] == 2
        assert len(man["groups"]) == 4
        assert len(man["per_group_alpha"]) == 4
        summary = man["alpha_summary"]
        assert summary["w8a8_mse_reduction_geomean"] > 5.0, f"Weak W8A8 MSE gain: {summary}"
        assert summary["nvfp4_mse_reduction_geomean"] > 1.5, f"Weak NVFP4 MSE gain: {summary}"

        # 3. Per-group fold for w8a8, nvfp4, and mixed-w8a8-nvfp4
        for fmt in ("w8a8", "nvfp4", "mixed-w8a8-nvfp4"):
            out_dir = tmp / f"fold_{fmt}"
            run_tool(
                "fold",
                "--model", str(ref_dir),
                "--calib", str(cal_dir),
                "--output", str(out_dir),
                "--mode", "smooth",
                "--alpha-mode", "per-group",
                "--format", fmt,
            )
            fman = json.loads((out_dir / "fold_manifest.json").read_text(encoding="utf-8"))
            cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            assert fman["alpha_mode"] == "per-group"
            assert cfg["quantization_config"]["smoothing"] == "folded"
            assert cfg["quantization_config"]["smoothquant_alpha_mode"] == "per-group"
            for fg in fman["folded_groups"]:
                rec = man["per_group_alpha"][fg["id"]]
                if fmt == "w8a8":
                    expected_a = rec["best_alpha_w8a8"]
                elif fmt == "nvfp4":
                    expected_a = rec["best_alpha_nvfp4"]
                else:
                    expected_a = rec["best_alpha_w8a8"] if fg["kind"] == "attn" else rec["best_alpha_nvfp4"]
                assert abs(fg["alpha"] - expected_a) < 1e-6, f"Mismatch for {fmt}/{fg['id']}: {fg['alpha']} vs {expected_a}"

        # 4. Fail-closed double-smoothing guard on already-folded float checkpoint
        flt_dir = tmp / "fold_float"
        run_tool(
            "fold",
            "--model", str(ref_dir),
            "--calib", str(cal_dir),
            "--output", str(flt_dir),
            "--mode", "smooth",
            "--alpha-mode", "per-group",
            "--format", "float",
        )
        run_tool(
            "fold",
            "--model", str(flt_dir),
            "--calib", str(cal_dir),
            "--output", str(tmp / "double_fold"),
            "--mode", "smooth",
            "--alpha-mode", "global",
            "--alpha", "0.5",
            "--format", "float",
            expect_fail=True,
        )

    test_soar_nvfp4_weight_mse()
    test_soar_w4a12_alpha_objective()
    print("[PASS] test_smoothquant_fold")
    return 0




def test_soar_w4a12_alpha_objective() -> None:
    import numpy as np
    import smoothquant_fold as sqf
    rng = np.random.default_rng(77)
    H, N, T = 128, 256, 64
    h = rng.standard_normal((T, H), dtype=np.float32) * 0.5
    # Inject strong activation outlier channels (SmoothQuant stress case)
    h[:, [3, 19, 64, 111]] *= 30.0
    w0 = rng.standard_normal((N, H), dtype=np.float32) * 0.08
    w1 = rng.standard_normal((N, H), dtype=np.float32) * 0.08

    # Verify multi-plane FP4 activation precision ladder (L=1 -> L=2 -> L=3)
    fq1 = sqf._fake_quant_nvfp4_np(h, per_row_outer=True)
    fq2 = sqf._fake_quant_nvfp4_multi_np(h, levels=2)
    fq3 = sqf._fake_quant_nvfp4_multi_np(h, levels=3)
    mse1 = float(np.mean((h - fq1) ** 2))
    mse2 = float(np.mean((h - fq2) ** 2))
    mse3 = float(np.mean((h - fq3) ** 2))
    assert mse2 < mse1 * 0.08, f"Double-FP4 should cut act MSE >12.5x: {mse1} -> {mse2}"
    assert mse3 < mse2 * 0.05, f"Triple-FP4 should cut act MSE >20x vs Double: {mse2} -> {mse3}"
    print(f"  [Multi-Plane FP4 act] MSE L1={mse1:.6e} -> L2={mse2:.6e} ({mse1/mse2:.1f}x) -> L3={mse3:.6e} ({mse1/mse3:.0f}x)")

    # Verify optimize_group_alpha_np emits w4a8_soar & w4a12_soar strictly below w4a4 MSE
    a_vec = np.max(np.abs(h), axis=0)
    res = sqf.optimize_group_alpha_np(h, a_vec, [w0, w1], alpha_grid=(0.0, 0.2, 0.4, 0.6, 0.8))
    assert "best_alpha_nvfp4_w4a12_soar" in res and "best_alpha_nvfp4_w4a8_soar" in res
    print(
        f"  [SOAR-LS alpha opt] w4a4={res['best_rel_mse_nvfp4_w4a4']:.5f}(a={res['best_alpha_nvfp4_w4a4']}) "
        f"w4a16={res['best_rel_mse_nvfp4_w4a16']:.5f}(a={res['best_alpha_nvfp4_w4a16']}) "
        f"w4a8_soar={res['best_rel_mse_nvfp4_w4a8_soar']:.5f}(a={res['best_alpha_nvfp4_w4a8_soar']}) "
        f"w4a12_soar={res['best_rel_mse_nvfp4_w4a12_soar']:.5f}(a={res['best_alpha_nvfp4_w4a12_soar']})"
    )
    assert res["best_rel_mse_nvfp4_w4a12_soar"] < res["best_rel_mse_nvfp4_w4a16"] * 0.90
    assert res["best_rel_mse_nvfp4_w4a12_soar"] < res["best_rel_mse_nvfp4_w4a4"] * 0.65
    assert res["best_rel_mse_nvfp4_w4a12_soar"] <= res["id_rel_mse_nvfp4_w4a12_soar"] + 1e-9
    assert res["best_rel_mse_nvfp4_w4a8_soar"] < res["best_rel_mse_nvfp4_w4a4"] * 0.75


if __name__ == "__main__":
    sys.exit(main())
