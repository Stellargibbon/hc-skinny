
#cuBLAS
#down: 8.09µs, up: 5.19µs

#Mine
#down: 26.64µs, up: 8.02µs

import triton
import triton.language as tl

@triton.jit
def hc_down_kernel(X_ptr, W_ptr, OUT_ptr, M, K, N:tl.constexpr, BM:tl.constexpr, BK:tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m*BM + tl.arange(0, BM)
    offs_n = tl.arange(0,N)
    offs_k = tl.arange(0,BK)
    acc = tl.zeros((BM, N), dtype=tl.float32)
    #atomic add: S=20 10240/512=20
    CHUNK = 512
    k_start = pid_k * CHUNK
    for k0 in range(k_start, k_start + CHUNK, BK):
        X_tile = tl.load(X_ptr + offs_m[:,None]*K + (k0+offs_k)[None,:], mask = offs_m[:,None] < M, other=0.0)
        W_tile = tl.load(W_ptr + (k0+offs_k)[:,None]*N + offs_n[None,:])
        acc += tl.dot(X_tile,W_tile)
    tl.atomic_add(OUT_ptr + offs_m[:,None]*N + offs_n[None,:], acc, mask=offs_m[:,None] < M)

#cuBLAS's up_kernel already lives near floor, not worth competing 