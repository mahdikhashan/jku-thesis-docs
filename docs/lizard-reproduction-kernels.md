# 24. Latency of the Lizard GLA kernel on an A10

**Status:** Measured on 2026-10-25 on one NVIDIA A10 (24 GB). The measurement covers the forward pass of the gated branch only. The Lizard kernel is the fastest of three kernels at all four shapes:
- It is 3.03–3.10× faster than `chunk_gla` of flash-linear-attention, the baseline of the paper (+203% to +210%). The paper gives +32% to +36% on an A100.
- It is 1.40–1.47× faster than `chunk_simple_gla`, which has the same gate shape as Lizard.

`chunk_gla` ran out of memory at B = 32, L = 8192. Training with the kernels has not run yet.

The code is in [`mahdikhashan/lizard-reproduction`](https://github.com/mahdikhashan/lizard-reproduction). It is the kernel `src/kernels/gla.py` and the script `src/benchmark.py` of [PR #19](https://github.com/mahdikhashan/lizard-reproduction/pull/19) (commit `80d3c44`). All numbers in this document are **measured**, except where a line says **estimated**. The author ran `make benchmark` on the university machine and gave the output on 2026-10-25.

## The kernel

Section 4 of the paper moves the cumulative log gate log C into the exponents of the query and key features ([math formulas](math-formula.md), section 5). Then the gated branch is one GEMM in bf16. But over a whole sequence, exp(−log C_t) overflows. With a gate of 0.5, −log C_t is approximately 1400 after 2048 tokens, and bf16 and float32 overflow above 88. Thus the kernel uses chunks of 64 tokens and measures log C from the boundary of each chunk. G is the cumulative sum of log γ.

| Part | Calculation | Arithmetic |
|---|---|---|
| Between chunks | Q~_i = φ(q_i) exp(G_i − G_start) and K~_t = φ(k_t) exp(G_end − G_t). One state K~ᵀV for each chunk, then Q~ × state. | bf16 GEMMs on the Tensor Cores. Each absorbed factor is at most 1. |
| Inside a chunk | (φ(Q) φ(K)ᵀ) ⊙ exp(G_i − G_t) ⊙ M, then × V | bf16 GEMMs. The decay multiplies the 64 × 64 scores after the GEMM, because an absorbed factor can overflow inside a chunk. |
| Row sum | The sum of the weights of each row, which normalizes the output | float32 accumulation |

The work and the memory grow linearly with the length. The kernel also has a backward pass. The model uses it with `backend: triton` (`make train-kernel`).

Tests compare the kernel with the PyTorch code of the reference pipeline. In the Triton interpreter on CPU, the forward error is 0.3–0.4% and the gradient error is at most 0.85% (from PR #19). For the tests on the A10, see [Correctness on the A10](#correctness-on-the-a10).

## Method

| Setting | Value |
|---|---|
| GPU | One NVIDIA A10, 24 GB, with PyTorch 2.14.0+cu130 |
| GLA | `chunk_gla` of flash-linear-attention (package `fla-core`). It has a gate for each key dimension. It is the baseline of the paper. |
| Simple GLA | `chunk_simple_gla` of flash-linear-attention. It has one gate for each head. |
| Lizard | `kernels.gla`, with one gate for each head |
| Shapes | As in Table 3 of the paper: 32 heads and head dimension 128 for q, k and v. B × L is 16 × 2048, 16 × 4096, 16 × 8192 or 32 × 8192. |
| Inputs | Random bf16 features in [0, 1) and random log gates in float32. Each kernel gets its inputs in its own layout: [B, H, L, D] for Lizard and [B, L, H, D] for flash-linear-attention. |
| Pass | Forward only, without gradients |
| Time | The median of `triton.testing.do_bench` (25 ms warmup, 100 ms of repetitions). The kernels tune themselves at the first call, before the measurement. |
| Work | All three kernels calculate the same numerator. Lizard also calculates the row sum, so it does a little more work. |

## Results

| Configuration | GLA | Simple GLA | Lizard | GLA / Lizard | Simple GLA / Lizard | Paper (A100): GLA, Lizard, speedup |
|---|---|---|---|---|---|---|
| B = 16, L = 2048 | 16.93 ms | 7.88 ms | 5.58 ms | 3.03 (+203%) | 1.41 (+41%) | 4.29 ms, 3.25 ms, +32% |
| B = 16, L = 4096 | 34.35 ms | 16.32 ms | 11.08 ms | 3.10 (+210%) | 1.47 (+47%) | 8.77 ms, 6.50 ms, +35% |
| B = 16, L = 8192 | 73.20 ms | 33.45 ms | 23.88 ms | 3.07 (+207%) | 1.40 (+40%) | 18.90 ms, 13.80 ms, +36% |
| B = 32, L = 8192 | Out of memory | 64.35 ms | 45.58 ms | – | 1.41 (+41%) | 36.74 ms, 27.22 ms, +36% |

The speedup is the time of the other kernel divided by the time of Lizard, minus 1, as in the paper. The paper values come from Table 3 of the paper.

![Median forward time of the three GLA kernels on one A10 at the four shapes of Table 3](figures/kernel-latency-a10.png)

### Scaling

| Change | GLA | Simple GLA | Lizard |
|---|---|---|---|
| L from 2048 to 4096 (B = 16) | ×2.03 | ×2.07 | ×1.99 |
| L from 4096 to 8192 (B = 16) | ×2.13 | ×2.05 | ×2.16 |
| B from 16 to 32 (L = 8192) | – | ×1.92 | ×1.91 |

Lizard needs 169–182 µs for each 1,000 tokens (all 32 heads) at all four shapes. Thus its time grows linearly with the number of tokens, as the chunked form predicts.

### Memory

At B = 32, L = 8192, `chunk_gla` stopped with an out-of-memory error. It tried to allocate 2.00 GiB, with 1.54 GiB free of 22.06 GiB. Its gate tensor alone is 4 GiB in float32, because it has one value for each token, head and key dimension (**estimated** from the shape). This is the size of q and k together in bf16. Lizard needs approximately 12 GiB at this shape (**estimated** from the tensor sizes). q, k and v need 6 GiB, the chunk states 4 GiB and the output 2 GiB.

## Interpretation

1. **The claim of the paper holds in its direction.** The log-space form with chunks runs in bf16 on the Tensor Cores. It is faster than the GLA baseline at every shape.
2. **Against the baseline of the paper, the gain on the A10 is much larger than in the paper:** 3.03–3.10× here and 1.32–1.36× in the paper. The two measurements differ in the GPU and in the version of flash-linear-attention, and the inputs of the paper are not known. On the A10, `chunk_gla` is 3.9× slower than the GLA times of the paper on the A100. The Lizard kernel is only 1.7× slower than the Lizard times of the paper. These are hypotheses for the difference, because no profiler ran:
   - `chunk_gla` has a gate for each key dimension. It reads a float32 gate tensor as large as q and k together, and it calculates parts of each chunk in float32. The A10 has approximately 3.4× less memory bandwidth than the A100 80GB: 600 GB/s against 2,039 GB/s. It also has 2.5× less bf16 compute: 125 against 312 TFLOPS. Both are vendor specifications. A kernel that moves more bytes loses more on the A10.
   - The paper used the flash-linear-attention of 2024 (Yang and Zhang, 2024). This run used the current `fla-core`. The exact version is not recorded.
3. **Simple GLA gives the fair comparison.** `chunk_simple_gla` has one gate for each head, as Lizard has, and it calculates the same numerator. Lizard is 1.40–1.47× faster. This gain comes from the implementation, not from the gate shape. The cause in the implementation is not measured. The gate shape explains another part of the 3× against `chunk_gla`: `chunk_simple_gla` is already 2.1–2.2× faster than `chunk_gla`.
4. **The memory bandwidth of the A10 limits the Lizard kernel (estimated).**
   - Traffic: at B = 16, L = 2048, the two forward kernels read and write approximately 3.2 GB (**estimated** from the tensor sizes). This includes the inputs, the chunk states and the output. In 5.58 ms, this is approximately 580 GB/s, near the 600 GB/s of the A10.
   - Compute: the math is approximately 103 GFLOP. This is approximately 18 TFLOPS, or 15% of the bf16 peak (**estimated**).
   - Thus the Tensor Cores are not the limit. A faster kernel must move fewer bytes, for example with one kernel for the states and the output.
   - Hits in the L2 cache can make the real traffic smaller. The estimate does not include them.
5. **The time grows linearly with the length,** for all three kernels (section Scaling).

## Correctness on the A10

`make test-kernels` ran on the same A10 before the benchmark, and 10 of 11 tests passed. The 10 tests are all the tests of the GLA kernel and the window kernel, forward and backward, against the PyTorch code. The test of the whole Lizard layer failed on one value. The gradient of `alpha_blend` was 96.28 with the Triton kernels and 85.92 with PyTorch.

An analysis in the Triton interpreter on CPU found these causes. They are measurements in the interpreter, not on the A10.
- The gradient of α is one sum of 10,240 products, and the products cancel.
- The test weights have a normal distribution with a standard deviation of 0.3. They give attention logits with a standard deviation of approximately 12, so the window softmax is almost one-hot (**estimated**). Thus small bf16 roundings of the window output change the sum by several percent.
- With 16 seeds, the error of the α gradient was up to 6%. The error of the sink gradients was up to 29×. The test passed in the interpreter only by chance.
- With weights of standard deviation 0.1, and with the layer output as the upstream gradient, all gradients were within 0.51% for 24 seeds.
- There is a second effect. The window backward pass calculates delta = dy·y from the bf16 output y. With an almost one-hot softmax, this gave approximately 2% error in the q and k gradients. A float32 copy of y lowered this error to 0.45%.

The fix of the test and of the window backward pass is not in the code yet.

## Open points

- The benchmark ran once, so there is no variance between runs.
- The versions of `fla-core` and Triton are not recorded.
- No profiler ran, so the causes in the interpretation are hypotheses.
- The backward pass and the window kernel are not measured. The command for the backward pass is `python src/benchmark.py --backward`.
- The shape of the training is not measured. The model has 32 heads, values of size 64 and features of size 256, at B = 1 and L = 2048. The script uses one size for the values and the features.
- Training with the kernels (`make train-kernel`) has not run. Thus the speed of training with the kernels is not known.
- The layer test fails on the A10 until the fix above is in the code.
