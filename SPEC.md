# kernels

three triton kernels for skinny matmul: standalone down, standalone up,
and a fused version. they replace two cuBLAS calls in the inference path
(~74us/call today for the pair; the job itself is ~2us of work).
a bench harness grades each kernel against cuBLAS.

the down kernel's 32 output cols: 0-15 = low-rank summary of the token's
state, 16-19 = per-stream injection scales, 20-31 = padding.

## down_kernel

    OUT[m, n] = sum over k of X[m, k] * W[k, n]

    X: [M, 10240] bf16, normalized stream values, one row per token
    W: [10240, 32] bf16
    out: [M, 32] fp32 (partials accumulate via atomics)

cols 0-15 are the lora summary, 16-19 injection, 20-31 pad. the pad
only exists because cuBLAS wants it; it can be computed or skipped.

each row reads its full 10240-wide input plus the whole weight and
squeezes it down to 32 numbers. k=10240 is the loop, n=32 fits in one
tile, m is tiny (1..32). reduction axis is k: every output element
touches 10240 multiplies.

## up_kernel

    OUT[m, n] = sum over j of L[m, j] * W[j, n]

    L: [M, 16] bf16, silu'd output of down_kernel
    W: [16, 10240] bf16
    out: [M, 10240] bf16

this is an outer product: a weighted sum of 16 weight rows, weights
come from L[m]. no real k-loop (k=16). the cost is writing 10240
numbers per token and reading all of W.

## fusion_kernel

down gemm -> slice cols 0-15 -> silu -> up outer product, all in one
launch. replaces three launches (down, silu, up). the intermediate
never round-trips through DRAM; that plus two fewer launches is the
whole point.

the design problem: every k-partial of a row has to arrive before that
row's silu/up can start. down_kernel gets its speed from 20 split-K
programs doing atomic adds into the output row; who waits for who,
and where, is the entire design.

## invariants

    down:   [M, 32]; W read once per program covering K;
            matches torch.mm(xn, w_down) in fp32
    up:     [M, 10240]; each element of W used exactly once per token row;
            matches torch.mm(lora, w_up)
    fusion: [M, 10240]; matches torch.mm(silu(xn @ w_down[:, :16]), w_up) in fp32

m values that matter: 1 (batch decode), 8 (an 8-row decode step), 32.
