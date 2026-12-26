#!/usr/bin/env python3
"""Build precompiled 16-core (4x4) AMD Phoenix XDNA1 (AIE2 / npu1) BF16->FP32 GEMM kernels.

Requires the userspace MLIR-AIE + llvm-aie (Peano) Python wheels (no XRT or root required):
  uv venv --python 3.12 venv
  uv pip install mlir_aie-*.whl llvm_aie-*.whl numpy

Outputs `<tag>.pdi` and `<tag>.insts.bin` into `backends/xdna/kernels/prebuilt/npu1/`.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from aie.helpers.taplib import TensorAccessPattern
from aie.iron import ObjectFifo, Program, Runtime, TaskGroup, Worker, device, kernels
from aie.iron.controlflow import range_
from aie.utils.compile import compile_external_kernels

# (tag, M, K, N, tile_m, tile_k, tile_n, c_depth)
# Larger M>=256 kernels use 64x64x64 per-core tiles (c_depth=1, 48 KB/64 KB SRAM) +
# single 4D continuous Shim DMA BDs across all N_tiles x K_iters -> ~1.49 TFLOPS on Phoenix AIE2.
KERNELS = [
    ("bf16_f32_128x512x512",    128,  512,  512, 32, 64, 64, 2),
    ("bf16_f32_128x1024x512",   128, 1024,  512, 32, 64, 64, 2),
    ("bf16_f32_256x1024x1024",  256, 1024, 1024, 64, 64, 64, 1),
    ("bf16_f32_512x512x512",    512,  512,  512, 64, 64, 64, 1),
    ("bf16_f32_512x1024x1024",  512, 1024, 1024, 64, 64, 64, 1),
    ("bf16_f32_256x2048x512",   256, 2048,  512, 64, 64, 64, 1),
    ("bf16_f32_256x2048x768",   256, 2048,  768, 64, 64, 64, 1),
    ("bf16_f32_512x2048x512",   512, 2048,  512, 64, 64, 64, 1),
    ("bf16_f32_512x2048x768",   512, 2048,  768, 64, 64, 64, 1),
]


def build_kernel(tag: str, M: int, K: int, N: int, m: int, k: int, n: int, c_depth: int,
                 out_dir: Path, aiecc_bin: str, peano_dir: str) -> None:
    n_rows, n_cols = 4, 4
    M_arr, N_arr = m * n_rows, n * n_cols
    assert M % M_arr == 0 and N % N_arr == 0 and K % k == 0
    K_iters = K // k
    M_tiles = M // M_arr
    N_tiles = N // N_arr

    work_dir = Path(tempfile.mkdtemp(prefix=f"si_aie2_{tag}_"))
    try:
        dev = device.from_name("npu1", n_cols=4)
        A_ty = np.ndarray[(M, K), np.dtype[bfloat16]]
        B_ty = np.ndarray[(N, K), np.dtype[bfloat16]]  # trans_b=True row-major [N, K]
        C_ty = np.ndarray[(M, N), np.dtype[np.float32]]

        a_tile_ty = np.ndarray[(m, k), np.dtype[bfloat16]]
        b_tile_ty = np.ndarray[(n, k), np.dtype[bfloat16]]
        c_tile_ty = np.ndarray[(m, n), np.dtype[np.float32]]
        c_col_ty = np.ndarray[(M_arr, n), np.dtype[np.float32]]

        mm = kernels.mm(
            dim_m=m, dim_k=k, dim_n=n,
            input_dtype=bfloat16, output_dtype=np.float32,
            b_col_maj=True,
        )
        zero_k = mm.zero
        compile_external_kernels([mm, zero_k], str(work_dir), "aie2")

        inA_l3l2 = [ObjectFifo(a_tile_ty, name=f"inA_l3l2_{r}", depth=2) for r in range(n_rows)]
        inA_l2l1 = [
            inA_l3l2[r].cons().forward(
                tile=device.Tile(r, 1), name=f"inA_l2l1_{r}", depth=2,
                to_stream=mm.stream_dims.A,
            )
            for r in range(n_rows)
        ]

        inB_l3l2 = [ObjectFifo(b_tile_ty, name=f"inB_l3l2_{c}", depth=2) for c in range(n_cols)]
        inB_l2l1 = [
            inB_l3l2[c].cons().forward(
                tile=device.Tile(c, 1), name=f"inB_l2l1_{c}", depth=2,
                to_stream=mm.stream_dims.B,
            )
            for c in range(n_cols)
        ]

        outC_l2l3 = [
            ObjectFifo(c_col_ty, name=f"outC_l2l3_{c}", depth=2, to_stream=mm.stream_dims.C)
            for c in range(n_cols)
        ]
        outC_l1l2 = [
            outC_l2l3[c].prod().join(
                offsets=[r * m * n for r in range(n_rows)],
                names=[f"outC_l1l2_{c}_{r}" for r in range(n_rows)],
                depths=[c_depth] * n_rows,
                obj_types=[c_tile_ty] * n_rows,
                tile=device.Tile(c, 1),
            )
            for c in range(n_cols)
        ]

        def core_fn(of_a, of_b, of_c, zero_k, mm):
            for _ in range_(M_tiles * N_tiles):
                elem_out = of_c.acquire(1)
                zero_k(elem_out)
                for _ in range_(K_iters):
                    elem_a = of_a.acquire(1)
                    elem_b = of_b.acquire(1)
                    mm(elem_a, elem_b, elem_out)
                    of_a.release(1)
                    of_b.release(1)
                of_c.release(1)

        workers = [
            Worker(
                core_fn,
                fn_args=[inA_l2l1[r].cons(), inB_l2l1[c].cons(), outC_l1l2[c][r].prod(), zero_k, mm],
                tile=device.Tile(c, 2 + r),
            )
            for c in range(n_cols)
            for r in range(n_rows)
        ]

        # Single continuous 4D Shim DMA BD per M_tile across all N_tiles x K_iters (zero inter-nt stalls!).
        def seq_fn(a_in, b_in, c_out, *handles):
            hA = handles[0:n_rows]
            hB = handles[n_rows : n_rows + n_cols]
            hC = handles[n_rows + n_cols :]
            for mt in range(M_tiles):
                tg = TaskGroup()
                for r in range(n_rows):
                    tap_a = TensorAccessPattern(
                        (M, K),
                        offset=(mt * M_arr + r * m) * K,
                        sizes=[N_tiles, K_iters, m, k],
                        strides=[0, k, K, 1],
                    )
                    hA[r].fill(a_in, tap=tap_a, group=tg)
                for c in range(n_cols):
                    tap_b = TensorAccessPattern(
                        (N, K),
                        offset=(c * n) * K,
                        sizes=[N_tiles, K_iters, n, k],
                        strides=[N_arr * K, k, K, 1],
                    )
                    hB[c].fill(b_in, tap=tap_b, group=tg)
                for c in range(n_cols):
                    tap_c = TensorAccessPattern(
                        (M, N),
                        offset=(mt * M_arr) * N + (c * n),
                        sizes=[N_tiles, M_arr, n],
                        strides=[N_arr, N, 1],
                    )
                    hC[c].drain(c_out, tap=tap_c, wait=True, group=tg)
                tg.finish()

        rt = Runtime(
            seq_fn,
            [A_ty, B_ty, C_ty]
            + [x.prod() for x in inA_l3l2]
            + [x.prod() for x in inB_l3l2]
            + [x.cons() for x in outC_l2l3],
        )
        prog = Program(dev, rt, workers=workers)
        mlir_path = work_dir / "design.mlir"
        mlir_path.write_text(str(prog.resolve_program()))

        build_out = work_dir / "out"
        subprocess.run(
            [
                aiecc_bin,
                f"--peano={peano_dir}",
                "--get-pdi",
                "--get-npu-insts",
                f"--output-dir={build_out}",
                str(mlir_path),
            ],
            cwd=str(work_dir),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        pdi_dst = out_dir / f"{tag}.pdi"
        insts_dst = out_dir / f"{tag}.insts.bin"
        shutil.copy2(build_out / "main.pdi", pdi_dst)
        shutil.copy2(build_out / "insts_main_sequence.bin", insts_dst)
        print(
            f"[OK] {tag}: pdi={pdi_dst.stat().st_size}B, insts={insts_dst.stat().st_size}B",
            flush=True,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "prebuilt" / "npu1",
    )
    ap.add_argument("--aiecc", default=shutil.which("aiecc") or "")
    ap.add_argument("--peano", default=os.environ.get("PEANO_INSTALL_DIR", ""))
    args = ap.parse_args()

    if not args.aiecc:
        args.aiecc = str(Path(sys.executable).parent / "aiecc")
    if not args.peano:
        site_pkgs = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "llvm-aie"
        args.peano = str(site_pkgs)

    for tag, M, K, N, m, k, n, c_depth in KERNELS:
        build_kernel(tag, M, K, N, m, k, n, c_depth, args.out_dir, args.aiecc, args.peano)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
