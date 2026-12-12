"""probe_cublas_up.py — ground truth on the A_up arm (torch.mm -> cuBLASLt).

Run 1 (plain): bench-style event timing of the up GEMM per M, the number F-rig uses.
Run 2 (under ncu, from the wrapper): kernel identity + traffic, one launch per M.

Shapes mirror bench_f_rig.py exactly: bf16, L[M,16] @ Wu[16,10240].
"""
import torch, sys

MODE = sys.argv[1] if len(sys.argv) > 1 else "time"
HH, UP_K = 10240, 16
torch.manual_seed(0)

def mk(M):
    L = torch.randn(M, UP_K, device="cuda", dtype=torch.bfloat16)
    Wu = torch.randn(UP_K, HH, device="cuda", dtype=torch.bfloat16)
    return L, Wu

if MODE == "time":
    for M in (1, 8, 32):
        L, Wu = mk(M)
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        for _ in range(50): torch.mm(L, Wu)          # warmup, bench parity
        torch.cuda.synchronize(); s.record()
        for _ in range(1000): torch.mm(L, Wu)
        e.record(); torch.cuda.synchronize()
        print(f"M={M:3d} A_up {s.elapsed_time(e)/1000*1000.:.2f} us/call")  # ms->... careful, printed per call us
elif MODE == "profile":
    for M in (1, 8, 32):
        L, Wu = mk(M)
        torch.mm(L, Wu)                               # warm
        torch.cuda.synchronize()
    for M in (1, 8, 32):
        L, Wu = mk(M)
        torch.mm(L, Wu)                               # one profiled launch per M
        torch.cuda.synchronize()
