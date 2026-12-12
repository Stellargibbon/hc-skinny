import triton
import triton.language as tl
@triton.jit
def hc_fusion_kernel(
    X_ptr, W_ptr, Wup_ptr, L_ptr, C_ptr, OUT_ptr,      # ptrs
    M, K, S, N_DOWN,                                    # runtime ints
    N: tl.constexpr, NL: tl.constexpr, BM: tl.constexpr,
    BK: tl.constexpr, BN: tl.constexpr,                 # geometry
):
    pid = tl.program_id(0)
    if pid < N_DOWN:
        pid_m = pid // S    # floor divide
        pid_k = pid % S     # remainder
        offs_m = pid_m*BM + tl.arange(0, BM)
        offs_n = tl.arange(0,NL)
        offs_k = tl.arange(0,BK)
        acc = tl.zeros((BM, NL), dtype=tl.float32)
        #atomic add: S=20 10240/512=20
        CHUNK = 512
        k_start = pid_k * CHUNK
        for k0 in range(k_start, k_start + CHUNK, BK):
            X_tile = tl.load(X_ptr + offs_m[:,None]*K + (k0+offs_k)[None,:], mask = offs_m[:,None] < M, other=0.0)
            W_tile = tl.load(W_ptr + (k0+offs_k)[:,None]*N + offs_n[None,:])
            acc += tl.dot(X_tile,W_tile)
        tl.atomic_add(L_ptr + offs_m[:,None]*NL + offs_n[None,:], acc, mask=offs_m[:,None] < M)
        tl.atomic_add(C_ptr, 1)
    else:
        pid_up = pid - N_DOWN
        offs_j = tl.arange(0,NL)
        offs_o = pid_up * BN + tl.arange(0, BN)
        Wup_tile = tl.load(Wup_ptr + offs_j[:,None]*K + offs_o[None,:])
        while tl.atomic_add(C_ptr, 0) < N_DOWN:
            pass
        for mt in range(0, M, BM): #loading in chunks of [BM,NL]
            rows = mt + tl.arange(0, BM)
            L_tile = tl.load(L_ptr + rows[:,None]*NL + offs_j[None,:], mask=rows[:,None] < M, other=0.0)
            silu_L = (L_tile * tl.sigmoid(L_tile)).to(tl.bfloat16)
            dot = tl.dot(silu_L, Wup_tile)
            tl.store(OUT_ptr + rows[:,None]*K + offs_o[None,:],
            dot.to(tl.bfloat16),
            mask=rows[:,None] < M)