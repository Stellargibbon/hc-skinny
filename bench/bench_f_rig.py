"""F-rig bench -- plumbing ONLY. Kernels live in HC_kernel.py (his, untouched).

Rig definition (sealed 10/31): F = 1 - (t_B_down + t_B_up) / (t_A_down + t_A_up)
at M=8, isolated on one idle GPU. A = torch.mm baseline (bf16/cuBLASLt),
B = his hand-written Triton kernels.

Timing method mirrors the sealed reference bench: warmup then N iters timed
between two cuda events (amortizes Python launch overhead instead of timing it).

Run on idle spark:  python3 bench_f_rig.py [results.json]
"""
import json
import sys

import torch
import triton

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from kernels.HC_kernel import hc_down_kernel, hc_up_kernel

HH = 10240   # hidden
DOWN_N = 32  # lora 16 + 4 + pad 12
UP_K = 16    # lora rank
DEV = "cuda"


def bench(fn, warmup=50, iters=300):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000.0  # us per call


def main():
    assert torch.cuda.is_available(), "needs the spark GPU"
    torch.manual_seed(0)
    results = {}
    for M in (1, 8, 32):
        X = torch.randn(M, HH, device=DEV, dtype=torch.bfloat16)
        Wd = torch.randn(HH, DOWN_N, device=DEV, dtype=torch.bfloat16)
        L = torch.randn(M, UP_K, device=DEV, dtype=torch.bfloat16)
        Wu = torch.randn(UP_K, HH, device=DEV, dtype=torch.bfloat16)

        # --- correctness gate first: never trust timings from a wrong kernel
        out_d = torch.zeros((M, DOWN_N), device=DEV, dtype=torch.float32)  # v2: atomics accumulate
        out_u = torch.full((M, HH), float("nan"), device=DEV, dtype=torch.float32)
        hc_down_kernel[(triton.cdiv(M, 16), HH // 512)](
            X, Wd, out_d, M, HH, N=DOWN_N, BM=16, BK=64)
        hc_up_kernel[(triton.cdiv(M, 16), triton.cdiv(HH, 64))](
            L, Wu, out_u, M, K=UP_K, N=HH, BM=16, BN=64)
        ref_d = X.float() @ Wd.float()
        ref_u = L.float() @ Wu.float()
        err_d = ((out_d - ref_d).abs() / (ref_d.abs() + 1)).max().item()
        err_u = ((out_u - ref_u).abs() / (ref_u.abs() + 1)).max().item()
        print(f"M={M}: correctness rel-err down={err_d:.4f} up={err_u:.4f}")
        assert err_d < 0.05 and err_u < 0.05, "GPU correctness gate FAILED"

        # --- A: as-shipped torch path
        tA_down = bench(lambda: torch.mm(X, Wd))
        tA_up = bench(lambda: torch.mm(L, Wu))

        # --- B: his kernels, same tile configs the spot-check harness used
        # (BM=16 because real-GPU tl.dot needs >=16 tile dims; interpreter
        # tolerated BM=8, GPU does not). v2 down: 2D split-K grid + zero-init
        # (atomics accumulate across timed iters — fixed work/call, fp32 headroom OK)
        buf_d = torch.zeros(M, DOWN_N, device=DEV, dtype=torch.float32)
        buf_u = torch.empty(M, HH, device=DEV, dtype=torch.float32)
        tB_down = bench(lambda: hc_down_kernel[(triton.cdiv(M, 16), HH // 512)](
            X, Wd, buf_d, M, HH, N=DOWN_N, BM=16, BK=64))
        tB_up = bench(lambda: hc_up_kernel[(triton.cdiv(M, 16), triton.cdiv(HH, 64))](
            L, Wu, buf_u, M, K=UP_K, N=HH, BM=16, BN=64))

        tA = tA_down + tA_up
        tB = tB_down + tB_up
        f = 1.0 - tB / tA
        results[M] = dict(A_down=tA_down, A_up=tA_up,
                          B_down=tB_down, B_up=tB_up,
                          F=f, err_d=err_d, err_u=err_u)
        print(f"M={M:3d}  A_down={tA_down:7.2f}us  A_up={tA_up:7.2f}us  "
              f"B_down={tB_down:7.2f}us  B_up={tB_up:7.2f}us  F={f:+.3f}")

    f8 = results[8]["F"]
    print(f"\nF @ M=8 = {f8:+.3f}   (sealed locks: Zibin 0.375 / LEDGER 0.60)")
    out = sys.argv[1] if len(sys.argv) > 1 else "hc_f_rig_results.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()