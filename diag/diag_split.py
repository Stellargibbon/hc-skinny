"""diag_split.py — attribute the fused block's 13.4us into parts. Timing only.

Arms (M = 1, 8, 32), same kernel, different launch configs:
  full   : grid N_DOWN+N_UP, per-iter L.zero_+C.zero_   (the real thing)
  nosync : C preset >= N_DOWN once, only L.zero_ per iter (spin exits instantly,
           C never re-zeroed -> removes spin-wait + counter-zero cost)
  uponly : N_DOWN=0 (every pid takes else), L prefilled, no rezero
           -> pure up group incl. its floor share
  downonly: grid N_DOWN only (pids < N_DOWN take A), L zeroed once (values grow,
           timing still real), C bumped per iter -> pure down group
Caveat: values are garbage in arms 2-4 BY DESIGN; only durations are read.
Sum check: downonly + uponly + barrier-tax should ~= full.
"""
import torch
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import kernels.HC_kernel_V3_Fusion as K

HH, DN, UPK = 10240, 32, 16
NL, BM, BK, BN = 16, 16, 64, 128
S = HH // 512

def bench(fn, warm=50, iters=300):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1000.0

torch.manual_seed(0)
print(f"{'M':>3} {'full':>8} {'nosync':>8} {'uponly':>8} {'downonly':>9}")
for M in (1, 8, 32):
    X  = torch.randn(M, HH, device="cuda", dtype=torch.bfloat16)
    Wd = torch.randn(HH, DN, device="cuda", dtype=torch.bfloat16)
    Wu = torch.randn(UPK, HH, device="cuda", dtype=torch.bfloat16)
    L  = torch.zeros(M, NL, device="cuda", dtype=torch.float32)
    C  = torch.zeros(1, device="cuda", dtype=torch.int32)
    OUT = torch.empty(M, HH, device="cuda", dtype=torch.bfloat16)
    N_DOWN = ((M + BM - 1) // BM) * S
    N_UP = (HH + BN - 1) // BN

    def full():
        L.zero_(); C.zero_()
        K.hc_fusion_kernel[(N_DOWN + N_UP,)](X, Wd, Wu, L, C, OUT, M, HH, S,
                                             N_DOWN, DN, NL, BM, BK, BN)

    C.fill_(N_DOWN * 10_000)   # nosync: spin permanently satisfied
    def nosync():
        L.zero_()
        K.hc_fusion_kernel[(N_DOWN + N_UP,)](X, Wd, Wu, L, C, OUT, M, HH, S,
                                             N_DOWN, DN, NL, BM, BK, BN)

    def uponly():
        K.hc_fusion_kernel[(N_UP,)](X, Wd, Wu, L, C, OUT, M, HH, S,
                                    0, DN, NL, BM, BK, BN)

    def downonly():
        K.hc_fusion_kernel[(N_DOWN,)](X, Wd, Wu, L, C, OUT, M, HH, S,
                                      N_DOWN, DN, NL, BM, BK, BN)

    t_full = bench(full)
    t_no   = bench(nosync)
    t_up   = bench(uponly)
    t_dn   = bench(downonly)
    print(f"{M:>3} {t_full:8.2f} {t_no:8.2f} {t_up:8.2f} {t_dn:9.2f}   "
          f"sync tax={t_full-t_no:5.2f}  dn+up={t_dn+t_up:6.2f}")
