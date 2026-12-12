"""diag_bisect.py — stage-by-stage autopsy of group B, no barrier, no guessing.

Kernel copy of the else-path that stores EVERY stage:
  dbg0 = L_tile as loaded        (vs Lref          -> load/addressing)
  dbg1 = silu cast to bf16       (vs silu(Lref)    -> activation+cast)
  dbg2 = raw dot, fp32, no store-cast (vs Oref     -> the dot itself)
  OUT  = the real store path     (vs Oref          -> store/addressing)
Whichever stage first diverges owns the bug.
"""
import torch, triton
import triton.language as tl

HH, DN, UPK = 10240, 32, 16
NL, BM, BK, BN = 16, 16, 64, 128

@triton.jit
def b_bisect(Wup_ptr, L_ptr, OUT_ptr, dbg0, dbg1, dbg2, M, K,
             NL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    offs_j = tl.arange(0, NL)
    offs_o = pid * BN + tl.arange(0, BN)
    Wup_tile = tl.load(Wup_ptr + offs_j[:, None] * K + offs_o[None, :])
    for mt in range(0, M, BM):
        rows = mt + tl.arange(0, BM)
        L_tile = tl.load(L_ptr + rows[:, None] * NL + offs_j[None, :],
                         mask=rows[:, None] < M, other=0.0)
        tl.store(dbg0 + rows[:, None] * NL + offs_j[None, :], L_tile,
                 mask=rows[:, None] < M)
        silu_L = (L_tile * tl.sigmoid(L_tile)).to(tl.bfloat16)
        tl.store(dbg1 + rows[:, None] * NL + offs_j[None, :], silu_L.to(tl.float32),
                 mask=rows[:, None] < M)
        dot = tl.dot(silu_L, Wup_tile)
        tl.store(dbg2 + rows[:, None] * K + offs_o[None, :], dot,
                 mask=rows[:, None] < M)
        tl.store(OUT_ptr + rows[:, None] * K + offs_o[None, :],
                 dot.to(tl.bfloat16), mask=rows[:, None] < M)

torch.manual_seed(0)
for M in (1, 8):
    Wu = torch.randn(UPK, HH, device="cuda", dtype=torch.bfloat16)
    Lref = (torch.randn(M, NL, device="cuda") * 30).float()   # magnitude like real L
    OUT = torch.full((M, HH), float("nan"), device="cuda", dtype=torch.bfloat16)
    dbg0 = torch.zeros(M, NL, device="cuda")
    dbg1 = torch.zeros(M, NL, device="cuda")
    dbg2 = torch.zeros(M, HH, device="cuda")
    b_bisect[((HH + BN - 1) // BN,)](Wu, Lref, OUT, dbg0, dbg1, dbg2, M, HH,
                                     NL=NL, BM=BM, BN=BN)
    torch.cuda.synchronize()
    silu = lambda t: t * torch.sigmoid(t)
    r0 = (dbg0 - Lref).abs().max().item()
    r1 = (dbg1 - silu(Lref)).abs().max().item()
    Oref = silu(Lref) @ Wu.float()
    r2 = (dbg2 - Oref).abs().max().item()
    r3 = ((OUT.float() - Oref).abs() / Oref.abs().clamp(min=1e-6)).max().item()
    print(f"M={M}: load {r0:.2e} | silu+cast {r1:.2e} | raw dot {r2:.2e} | store-path rel {r3:.2e}")
