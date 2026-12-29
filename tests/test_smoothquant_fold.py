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

    print("[PASS] test_smoothquant_fold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
