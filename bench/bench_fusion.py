"""bench_fusion.py — G5 arm: fused block vs cuBLAS pair. HIS press.

Arms (M = 1, 8, 32; bf16, GPU):
  A   = torch.mm down + torch.mm up          (the F denominator, two launches)
  fus = HC_kernel_V3_Fusion one-launch       (sealed: Zibin 10.0us@M8 F.254 /
       LEDGER 8.5 F.36)

Discipline (canon):
  - correctness gate BEFORE timing, per-launch re-zeroed state
  - timing loop re-zeros L and C every iteration: in real serving the host
    MUST rezero between launches (banked 11/10), so that cost is PART of the
    fused arm's true per-launch price. A pays no such tax; asymmetry real,
    reported, accepted.
  - event timing, warmup 50 / 300 timed, per-call us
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
    return s.elapsed_time(e) / iters * 1000.0  # us

def main():
    assert torch.cuda.is_available()
    torch.manual_seed(0)
    print(f"{'M':>3} {'A_down':>8} {'A_up':>7} {'Apair':>8} {'fused':>8} {'F':>7}  gate")
    for M in (1, 8, 32):
        X  = torch.randn(M, HH, device="cuda", dtype=torch.bfloat16)
        Wd = torch.randn(HH, DN, device="cuda", dtype=torch.bfloat16)
        Wu = torch.randn(UPK, HH, device="cuda", dtype=torch.bfloat16)
        L  = torch.zeros(M, NL, device="cuda", dtype=torch.float32)
        C  = torch.zeros(1, device="cuda", dtype=torch.int32)
        OUT = torch.empty(M, HH, device="cuda", dtype=torch.bfloat16)
        N_DOWN = ((M + BM - 1) // BM) * S
        N_UP = (HH + BN - 1) // BN
        grid = (N_DOWN + N_UP,)

        def fused():
            L.zero_(); C.zero_()
            K.hc_fusion_kernel[grid](X, Wd, Wu, L, C, OUT, M, HH, S, N_DOWN,
                                     DN, NL, BM, BK, BN)

        # --- correctness gate first (one re-zeroed launch, fp32 references)
        fused(); torch.cuda.synchronize()
        Lref = X.float() @ Wd[:, :NL].float()
        Oref = (Lref * torch.sigmoid(Lref)) @ Wu.float()
        eL = (L - Lref).abs().max().item()
        # bf16-honest gate: silu crushes negatives to ~0, so near-zero ref cells
        # make pure-rel metrics lie (diag_bisect receipts). atol covers bf16
        # spacing at |Oref|~120 (0.5) + accumulation; rtol covers the rest.
        okO = torch.allclose(OUT.float(), Oref, atol=3.0, rtol=5e-2)
        eO = (OUT.float() - Oref).abs().max().item()
        ok = eL < 5e-2 and okO and int(C.item()) == N_DOWN

        Lb = Lref.bfloat16()   # cast ONCE: the real path's L is bf16 already
        tAd = bench(lambda: torch.mm(X, Wd))
        tAu = bench(lambda: torch.mm(Lb, Wu))
        tFu = bench(fused)
        F = 1 - tFu / (tAd + tAu)
        star = "" if ok else "  GATE FAIL"
        print(f"{M:>3} {tAd:8.2f} {tAu:7.2f} {tAd+tAu:8.2f} {tFu:8.2f} {F:7.3f}  "
              f"eL={eL:.1e} eO={eO:.1e} abs C={int(C.item())}{star}")

if __name__ == "__main__":
    main()
