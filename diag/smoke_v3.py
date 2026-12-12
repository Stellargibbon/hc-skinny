"""smoke_v3.py — interpreter smoke test, FULL fusion kernel (A + B).

Group A contract:
  1. L == X @ W[:, :16]          (fp32 partials, atomics)
  2. C == N_DOWN                 (every producer announced once)
Group B contract:
  3. OUT == silu(L')@Wup         vs fp32 reference, bf16 tolerance
     OUT nan-init: any uncovered (row,col) stays nan and fails loudly
     (plain stores, exactly-one-owner per col -- holes = owner math bug)
Ragged M on purpose: M=5, BM=16 -> mask mutes tokens 5..15.
"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import kernels.HC_kernel_V3_Fusion as G

torch.manual_seed(0)
M, K, N = 5, 10240, 32
NL, BM, BK, BN = 16, 16, 64, 128
S = K // 512                          # 20
N_DOWN = ((M + BM - 1) // BM) * S     # 20
N_UP = (K + BN - 1) // BN             # 80  (BN=128)

X   = torch.randn(M, K, dtype=torch.float32)
W   = torch.randn(K, N, dtype=torch.float32)   # down, cols 16-31 dead
Wup = torch.randn(NL, K, dtype=torch.float32)  # [16,10240]
L   = torch.zeros(M, NL, dtype=torch.float32)  # pre-silu partial acc
C   = torch.zeros(1, dtype=torch.int32)
OUT = torch.full((M, K), float("nan"), dtype=torch.float32)  # fp32 container, bf16 values

G.hc_fusion_kernel[(N_DOWN + N_UP,)](
    X, W, Wup, L, C, OUT, M, K, S, N_DOWN, N, NL, BM, BK, BN)

ref_L = X @ W[:, :NL]
silu = lambda t: t * torch.sigmoid(t)
ref_OUT = silu(ref_L) @ Wup

ok_L = torch.allclose(L, ref_L, rtol=1e-4, atol=1e-3)
ok_C = int(C.item()) == N_DOWN
holes = torch.isnan(OUT).sum().item()
err = ((OUT - ref_OUT).abs() / ref_OUT.abs().clamp(min=1e-6)).max().item()
ok_O = holes == 0 and err < 2e-2   # bf16 mid-stage: rel spacing 2^-8, accumulation headroom

print(f"L close: {ok_L}  err {(L-ref_L).abs().max():.2e}")
print(f"C == N_DOWN ({N_DOWN}): {ok_C}")
print(f"OUT holes: {holes}  max err vs fp32 ref {err:.2e}")
print("SMOKE PASS" if (ok_L and ok_C and ok_O) else "SMOKE FAIL")
