"""diag_up_only.py — split the world: is group B's math right when there is NO barrier?

Launch ONLY up-programs (grid = N_UP, every pid >= N_DOWN since no down pids exist),
C pre-filled to N_DOWN so the spin exits immediately, L pre-filled with the exact
down answer. If OUT matches -> up math clean, garbage must be the barrier/visibility.
If OUT is garbage -> dtype/address bug in B, race exonerated.
"""
import torch
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import kernels.HC_kernel_V3_Fusion as K

HH, DN, UPK = 10240, 32, 16
NL, BM, BK, BN = 16, 16, 64, 128
S = HH // 512

torch.manual_seed(0)
for M in (1, 8, 32):
    X  = torch.randn(M, HH, device="cuda", dtype=torch.bfloat16)
    Wd = torch.randn(HH, DN, device="cuda", dtype=torch.bfloat16)
    Wu = torch.randn(UPK, HH, device="cuda", dtype=torch.bfloat16)
    Lref = X.float() @ Wd[:, :NL].float()
    L  = Lref.clone()                          # hand B the finished product
    C  = torch.zeros(1, device="cuda", dtype=torch.int32)
    OUT = torch.full((M, HH), float("nan"), device="cuda", dtype=torch.bfloat16)
    N_DOWN = 0                                 # fence at 0: EVERY pid takes else
    N_UP = (HH + BN - 1) // BN
    K.hc_fusion_kernel[(N_UP,)](X, Wd, Wu, L, C, OUT, M, HH, S, N_DOWN,
                                DN, NL, BM, BK, BN)
    torch.cuda.synchronize()
    Oref = (Lref * torch.sigmoid(Lref)) @ Wu.float()
    eO = ((OUT.float() - Oref).abs() / Oref.abs().clamp(min=1e-6)).max().item()
    holes = torch.isnan(OUT.float()).sum().item()
    print(f"M={M:3d} up-only eO={eO:.2e} holes={holes}")
