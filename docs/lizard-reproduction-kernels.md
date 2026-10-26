# 24. The Lizard Triton kernels on an A10: latency and training

**Status:** Measured on 2026-10-25 on one NVIDIA A10 (24 GB). The measurement covers the forward pass of the gated branch only. The Lizard kernel is the fastest of three kernels at all four shapes:
- It is 3.03–3.10× faster than `chunk_gla` of flash-linear-attention, the baseline of the paper (+203% to +210%). The paper gives +32% to +36% on an A100.
- It is 1.40–1.47× faster than `chunk_simple_gla`, which has the same gate shape as Lizard.

`chunk_gla` ran out of memory at B = 32, L = 8192.

Both stages also trained with the kernels, with the recipe of [document 23](lizard-reproduction.md). Stage 1 took 2.27 s for each step, against 10.25 s with the PyTorch code (4.5× faster). Stage 2 took 1 h 24 min, against 5 h 35 min (4.0× faster, W&B run times). On the MMLU subset (285 questions), the stage 2 model gets **33.3**. The PyTorch model of document 23 gets 31.9 and the teacher 33.7. In the full evaluation of Table 9, the Triton model gets a mean of **60.4** over the five short tasks and **29.8** on MMLU. The PyTorch model gets 60.1 and 29.7, and Lizard in the paper 60.1 and 29.8.

The code is in [`mahdikhashan/lizard-reproduction`](https://github.com/mahdikhashan/lizard-reproduction). It is the kernel `src/kernels/gla.py` and the script `src/benchmark.py` of [PR #19](https://github.com/mahdikhashan/lizard-reproduction/pull/19) (commit `80d3c44`). All numbers in this document are **measured**, except where a line says **estimated**. The author ran `make benchmark` on the university machine and gave the output on 2026-10-25. [Document 25](lizard-reproduction-kernels-implementation.md) gives the math, the numerical decisions and the checks of the kernels.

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

## Training with the kernels

### Runs

The runs used `configs/lizard-1b-mse1000-triton.yaml`. It is the config of the run of [document 23](lizard-reproduction.md) with `backend: triton`. Thus the data, the seed (42) and the recipe are the same.

| Run | Name | Steps | Time | Time for each step | Last values on the progress bar |
|---|---|---|---|---|---|
| Stage 1 | `lizard-1b-mse1000-triton-20261025-201733` | 1,012 | 38 min 21 s | 2.27 s | loss 1.311, gradient norm 1.34, α 1.0000, sinks 0.317 |
| Stage 2, first try | `lizard-1b-mse1000-triton-20261025-201733` | 1,012 | 1 h 19 min 36 s | 4.72 s | loss 1.374, gradient norm 0.321, α 1.0000, sinks 0.317 |
| Stage 2, second try | `lizard-1b-mse1000-triton-20261025-223935` | 1,012 | 1 h 23 min 30 s (W&B run time, 5,010 s) | 4.95 s (run time / steps) | loss 1.383, gradient norm 0.337, α 1, sinks 0.3165 (W&B summary) |

- **Stage 1 speed:** the PyTorch stage 1 of document 23 took 10.25 s for each step. That is approximately 2 h 53 min (**estimated** from the progress bar). The kernels make stage 1 4.5× faster.
- **Stage 2 speed:** the PyTorch stage 2 of document 23 is the run `lizard-1b-mse1000-20261025-023701`. Its W&B run time is 20,114 s, or 5 h 35 min 14 s. That is 19.9 s for each step. The Triton stage 2 took 5,010 s, or 4.95 s for each step. Thus the kernels make stage 2 4.0× faster. The W&B run time includes the load of the model, the save and the upload of the checkpoint. The Triton run time also includes the first steps with the duplicate copy (see below). Thus 4.0× is a lower limit for the training steps alone. An earlier note said "1:15" for the PyTorch stage 2. The W&B run time replaces it.
- **First try of stage 2:** the training finished, but the checkpoint was lost. The home share of 20 GB was full. `torch.save` stopped at its last write (`basic_ios::clear: iostream error`), so the file had no zip directory and did not load. The process stopped before the upload. [PR #20](https://github.com/mahdikhashan/lizard-reproduction/pull/20) of the code uploads a checkpoint from memory when the disk write fails.
- **Second try of stage 2:** it started again from the stage 1 checkpoint. By mistake, a second copy of the same command ran on the same GPU for its first steps. Both copies ran at 10.29 s for each step. The author stopped the second copy.

### End of stage 2: Triton against PyTorch

The W&B summaries at the last step (step 1011) of both stage 2 runs:

| Value | PyTorch (`lizard-1b-mse1000-20261025-023701`) | Triton (`lizard-1b-mse1000-triton-20261025-223935`) |
|---|---|---|
| Loss | 1.3838 | 1.3828 |
| Gradient norm | 0.3384 | 0.3371 |
| Learning rate | 5.0e-5 | 5.0e-5 |
| α (`alpha_blend`) | 1 | 1 |
| Sinks (`meta_tokens`, mean) | 0.3153 | 0.3165 |
| W&B run time | 20,114 s (5 h 35 min) | 5,010 s (1 h 24 min) |

The last losses differ by 0.001, and the gradient norms by 0.0013. The two runs end in the same state.

### MMLU subset

5-shot, 5 questions for each subject (285 questions), lm-eval 0.4, as in [document 23](lizard-reproduction.md). The attention ran with the Triton kernels in the evaluation too.

| Checkpoint | PyTorch code (document 23) | Triton kernels |
|---|---|---|
| After stage 1 | 24.2 | 24.6 |
| After stage 2 | 31.9 | **33.3** |
| Teacher | 33.7 | 33.7 |

- The SE of one result is approximately 2.6–2.8 points (**estimated**, binomial, 285 questions). One question is 0.35 points.
- After stage 1, both models are at chance (25.0). They differ by approximately one question.
- After stage 2, the Triton model is 1.4 points above the PyTorch model, approximately 4 questions. This is within one SE, so the two models are not different on this subset. The evaluation saved no answers for each question, so no paired test is possible.
- The teacher is 8.7 points above chance on this subset. The Triton model keeps (33.3 − 25) / (33.7 − 25) = 95% of these points. The PyTorch model keeps 79%.
- Thus the kernels give no loss of quality on this subset.

### Table 9 of the paper (after stage 2)

`make evaluate` with the Triton config, on the stage 2 checkpoint `lizard-1b-mse1000-triton-20261025-223935-stage2.pt`. The harness and the metrics are the same as in [document 23](lizard-reproduction.md). The harness is lm-eval 0.4. The metrics are `acc` for PIQA, ARC-Easy and WinoGrande, and `acc_norm` for ARC-Challenge and HellaSwag. MMLU is 5-shot, as the unweighted mean of the 57 subjects. Avg. is the mean of the five short tasks.

| Model | PIQA | ARC-e | ARC-c | HellaSwag | WinoGrande | Avg. | MMLU |
|---|---|---|---|---|---|---|---|
| **Triton model** | **74.9** | **65.3** | **37.5** | **64.2** | **60.1** | **60.4** | **29.8** |
| PyTorch model (document 23) | 74.6 | 64.1 | 36.9 | 64.0 | 61.0 | 60.1 | 29.7 |
| Teacher, lm-eval 0.4 | 74.6 | 65.4 | 36.3 | 63.7 | 59.8 | 60.0 | 31.9 |
| Lizard, paper | 74.8 | 65.6 | 36.5 | 64.1 | 59.7 | 60.1 | 29.8 |
| Teacher, paper | 74.1 | 65.4 | 36.4 | 63.8 | 60.0 | 59.9 | 31.0 |

The SE values are the binomial SEs of document 23 (**estimated**). The z values use unpaired SEs, so z = difference / (√2 × SE). The evaluation saved no answers for each question, so no paired test is possible.

| Task | Triton − PyTorch | Triton − teacher | SE | z against the teacher |
|---|---|---|---|---|
| PIQA | +0.3 | +0.3 | 1.0 | ≈ 0.2 |
| ARC-Easy | +1.2 | −0.1 | 1.0 | ≈ −0.1 |
| ARC-Challenge | +0.6 | +1.2 | 1.4 | ≈ 0.6 |
| HellaSwag | +0.2 | +0.5 | 0.5 | ≈ 0.7 |
| WinoGrande | −0.9 | +0.3 | 1.4 | ≈ 0.2 |
| MMLU | +0.1 | **−2.1** | 0.4 | ≈ −3.7 |

- **The Triton model reaches the values of the paper.** Avg. 60.4 (paper 60.1) and MMLU 29.8 (paper 29.8). Each short task is within 1.0 point of the paper.
- **The Triton model and the PyTorch model are the same within the SE.** Each of the seven differences is at most 1.2 points. That is within approximately one SE of a single result. Thus the training with the kernels gives the quality of the training with the PyTorch code.
- **The short tasks match the teacher.** Each difference is within approximately one SE.
- **MMLU keeps a gap of 2.1 points to the teacher.** The teacher is 6.9 points above chance (25.0). The Triton model keeps (29.8 − 25) / (31.9 − 25) = 70% of these points, and the PyTorch model 68%. The paper has a gap of 1.2 points to its teacher.
- **The MMLU subset does not predict the full MMLU.** On the subset, the Triton model was 1.4 points above the PyTorch model. It was near the teacher (33.3 against 33.7). On all of MMLU, it is 0.1 points above the PyTorch model and 2.1 points below the teacher.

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
- The PyTorch time of each step in stage 2 is not on a progress bar in these notes. The ratio of 4.0× uses the W&B run times.
- Each model trained with one seed.
- The layer test fails on the A10 until the fix above is in the code.
