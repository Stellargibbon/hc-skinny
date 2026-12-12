# hc-skinny

hand-written Triton kernels for skinny matmul: tiny M (1-16 token rows)
against a huge weight matrix, the projection shape that dominates decode
in LLM inference. at this shape the GEMM is memory-bound on streaming the
weight, so tensor-core tiling buys nothing; the work went into how the
weight read gets parallelized.

the versions tell the story: v1 streams the whole weight through one
program (3.3x slower than cuBLAS), v2 split-Ks it across 20 programs with
atomic adds (1.1x faster than cuBLAS), v3 fuses down+silu+up into one
launch and lands at parity because the sync tax eats the savings.

kernels written by hand; bench harnesses and diagnostic scripts written
with an LLM coding assistant.

## versions

- `kernels/HC_kernel_V1.py` - single program, single stream: one program
  walks the whole weight matrix for its row of X. correct but
  weight-stream-bound. 3.3x slower than cuBLAS at M=8 (26.64 vs 8.09 us).
- `kernels/HC_kernel_V2.py` - split-K: K cut into 20 slices, one program
  per slice, partials atomic-added into a shared fp32 output row.
  1.1x faster than cuBLAS at M=8 (7.36 vs 8.21 us), flat across batch
  sizes while cuBLAS climbs.
- `kernels/HC_kernel_V3_Fusion.py` - down gemm + silu + up outer product
  in one launch; the intermediate never hits DRAM. landed at parity
  (13.4 vs 11.9 us for the unfused pair): the sync tax ate the savings,
  shelved.
- `kernels/HC_kernel.py` - the combined down+up pair as benchmarked;
  the down kernel is the v2 design.

## files

- `SPEC.md` - interface spec for the down/up pair
- `bench/` - bench harnesses (`bench_f_rig.py`, `bench_fusion.py`) and
  results (`f_rig_v2_results.json`)
- `diag/` - diagnostics, probes, and the v3 correctness smoke test

## hardware

2x DGX Spark (GB10). benches run on one idle Spark; cuBLAS is the baseline.
