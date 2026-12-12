"""probe_launch_floor.py — rig instrument calibration ONLY (no lesson kernels).

Question: what per-iteration time MUST stay no matter how good up_kernel gets,
in THIS measurement mode (event-timed back-to-back launches), on THIS box, in
the current window?

Arms isolate the irreducible terms:
  null_1     : pure submission floor, 1 program, does nothing
  null_160   : submission floor + grid of 160 programs (launch bookkeeping vs grid size)
  store_only : null + write of up's real OUT volume (160KB bf16), no W read
  read_only  : null + read of up's real W volume (320KB bf16), no OUT write
  torch.mm   : the A_up baseline in the same window (reference floor cuBLAS gets)

Timing mirrors bench_f_rig.py: warmup 50, 300 iters between two cuda events.
"""
import torch
import triton
import triton.language as tl

M, K, N, BM, BN = 8, 16, 10240, 16, 64
DEV = "cuda"


@triton.jit
def null_kernel(p):
    pass


@triton.jit
def store_only(OUT_ptr, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    v = tl.full((BM, BN), 1.0, dtype=tl.bfloat16)
    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], v, mask=offs_m[:, None] < M)


@triton.jit
def read_only(W_ptr, S_ptr, N: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_j = tl.arange(0, 16)
    w = tl.load(W_ptr + offs_j[:, None] * N + offs_n[None, :])
    tl.atomic_add(S_ptr + offs_n, tl.sum(w.to(tl.float32), axis=0))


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
    return s.elapsed_time(e) / iters * 1000.0  # us


L = torch.randn(M, K, dtype=torch.bfloat16, device=DEV)
W = torch.randn(K, N, dtype=torch.bfloat16, device=DEV)
OUT = torch.zeros(M, N, dtype=torch.bfloat16, device=DEV)
S = torch.zeros(N, dtype=torch.float32, device=DEV)
P = torch.zeros(1, dtype=torch.float32, device=DEV)
O_MM = torch.zeros(M, N, dtype=torch.bfloat16, device=DEV)

arms = {
    "null_1 (grid=1)": lambda: null_kernel[(1,)](P),
    "null_160 (grid=160)": lambda: null_kernel[(160,)](P),
    "store_only (160KB W-out)": lambda: store_only[(1, 160)](OUT, M, N=N, BM=BM, BN=BN),
    "read_only (320KB W-in)": lambda: read_only[(160,)](W, S, N=N, BN=BN),
    "torch.mm (A_up reference)": lambda: torch.mm(L, W, out=O_MM),
}

print(f"{'arm':32s} {'us/iter':>8s}   (median of 3 passes)")
for name, fn in arms.items():
    runs = sorted(bench(fn) for _ in range(3))
    print(f"{name:32s} {runs[1]:8.2f}")
