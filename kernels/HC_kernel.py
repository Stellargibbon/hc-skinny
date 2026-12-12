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
    CHUNK = 512
    k_start = pid_k * CHUNK
    for k0 in range(k_start, k_start + CHUNK, BK):
        X_tile = tl.load(X_ptr + offs_m[:,None]*K + (k0+offs_k)[None,:], mask = offs_m[:,None] < M, other=0.0)
        W_tile = tl.load(W_ptr + (k0+offs_k)[:,None]*N + offs_n[None,:])
        acc += tl.dot(X_tile,W_tile)
    tl.atomic_add(OUT_ptr + offs_m[:,None]*N + offs_n[None,:], acc, mask=offs_m[:,None] < M)


# ---- spot-check harness (plumbing; kernel above is the lesson) ----
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)
    K, N, BM, BK = 10240, 32, 8, 64
    S = K // 512  # 20 split-K programs (his v2 design call)
    for M in (8, 1):
        # fp32 inputs: TRITON_INTERPRET's bf16 tl.dot is broken (probed 11/5);
        # real GPU path keeps bf16 loads — this only checks the logic.
        X = torch.randn(M, K, dtype=torch.float32)
        W = torch.randn(K, N, dtype=torch.float32)
        OUT = torch.zeros(M, N, dtype=torch.float32)  # zero-init: atomics accumulate
        grid = (triton.cdiv(M, BM), S)
        hc_down_kernel[grid](X, W, OUT, M, K, N=N, BM=BM, BK=BK)
        ref = X.float() @ W.float()
        err = (OUT - ref).abs().max().item()
        print(f"M={M}: max abs err = {err:.4f}", "PASS" if err < 2.0 else "FAIL")

@triton.jit
def hc_up_kernel(L_ptr, W_ptr, OUT_ptr, M, K:tl.constexpr, N:tl.constexpr, BM:tl.constexpr, BN:tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m*BM + tl.arange(0,BM)
    offs_n = pid_n*BN + tl.arange(0,BN)
    offs_j = tl.arange(0,K)
    L_tile = tl.load(L_ptr + offs_m[:,None]*K + offs_j[None,:], mask=offs_m[:,None] < M, other=0.0)
    W_tile = tl.load(W_ptr + offs_j[:,None]*N + offs_n[None,:])
    tl.store(OUT_ptr + offs_m[:,None]*N + offs_n[None,:], tl.dot(L_tile, W_tile), mask=offs_m[:,None] < M)

# ---- up spot-check harness (plumbing; kernel above is the lesson) ----
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)
    K, N, BM, BN = 16, 10240, 16, 64
    for M in (8, 1):
        # fp32 inputs: TRITON_INTERPRET's bf16 tl.dot is broken (probed 11/5);
        # real GPU path keeps bf16 loads — this only checks the logic.
        L = torch.randn(M, K, dtype=torch.float32)
        W = torch.randn(K, N, dtype=torch.float32)
        OUT = torch.full((M, N), -999.0, dtype=torch.float32)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        hc_up_kernel[grid](L, W, OUT, M, K=K, N=N, BM=BM, BN=BN)
        ref = torch.mm(L.float(), W.float())
        err = (OUT - ref).abs().max().item()
        print(f"up M={M}: max abs err = {err:.4f}", "PASS" if err < 2.0 else "FAIL")