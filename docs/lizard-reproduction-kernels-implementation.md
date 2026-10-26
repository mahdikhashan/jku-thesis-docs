# 25. The Lizard Triton kernels: implementation and verification

**Status:** Source material for the method chapter of the thesis. This document gives the math, the numerical decisions and the checks of the Triton kernels of the reference pipeline. [Document 24](lizard-reproduction-kernels.md) gives their latency, the training with them and the evaluation. The code is in [`mahdikhashan/lizard-reproduction`](https://github.com/mahdikhashan/lizard-reproduction), in PRs [#18](https://github.com/mahdikhashan/lizard-reproduction/pull/18) (first kernels), [#19](https://github.com/mahdikhashan/lizard-reproduction/pull/19) (chunked GLA kernel and benchmark) and [#20](https://github.com/mahdikhashan/lizard-reproduction/pull/20) (checkpoint upload from memory). All numbers are **measured**, except where a line says **estimated**.

## Files and commands

| Part | What it does |
|---|---|
| `src/kernels/gla.py` | The gated branch: four Triton kernels (two forward, two backward) and an autograd function. API: `kernels.gla(fq, fk, v, log_gamma, chunk=64)`. |
| `src/kernels/swa.py` | The window branch with sinks: three Triton kernels (one forward, two backward). API: `kernels.swa(q, k, v, meta, window)`. |
| `src/kernels/dot.py` | `dot(a, b, F32)`: casts both operands to bf16, and under the Triton interpreter also to float32. `block_size(n)`: the next power of 2, at least 16. |
| `src/lizard_attention.py` | `LizardAttention(backend="triton")` calls `kernels.gla(fq, fk, v, logsigmoid(z))` and `kernels.swa(qr, kr, v, meta, window)`. The default `backend="torch"` calls the dense PyTorch code. |
| `configs/*-triton.yaml` | The configs with `lizard.backend: triton`. A test checks that nothing else differs. |
| `src/check.py` | `check_kernels`: Triton imports and a CUDA GPU is present, only for `backend: triton`. |
| `tests/test_kernels.py` | The kernels against the PyTorch code. `tests/conftest.py` sets `TRITON_INTERPRET=1` when there is no GPU. |
| Make | `make test-kernels`, `make train-kernel` (default config `lizard-1b-mse1000-triton.yaml`), `make benchmark` |

## Gated branch (GLA)

### Notation

- φq and φk are the Hedgehog features of the queries and keys (feature size F), and v the values (size D).
- z is the gate logit of each token. log γ = logsigmoid(z), and G is the cumulative sum of log γ along the sequence. The heads share one gate for each token (`[B, L]`). The kernel also takes one gate for each head (`[B, H, L]`).
- The weight of key t for query i (t ≤ i) is A_it = (φq_i · φk_t) exp(G_i − G_t).
- The kernel normalizes the output: y_i = Σ_t A_it v_t / D_i with D_i = Σ_t A_it.

### Why chunks

Section 4 of the paper writes Q~ = φ(Q) exp(log C) and K~ = φ(K) exp(−log C), so that the gated branch is one GEMM. Over a whole sequence, exp(−log C_t) overflows. With a gate of 0.5, −log C_t is approximately 1400 after 2048 tokens, and bf16 and float32 overflow above 88. The kernel splits the sequence into chunks of BT = 64 tokens. For chunk n:

- start = G at the last token before the chunk (0 for the first chunk).
- end = G at the last token of the chunk.

Then the absorbed factors are at most 1:

- Q~_i = φq_i exp(G_i − start), because G_i ≤ start.
- K~_t = φk_t exp(end − G_t), because G_t ≥ end.

Take a query in chunk n and a key in an earlier chunk m. Then exp(G_i − G_t) = exp(G_i − start_n) · exp(start_n − end_m) · exp(end_m − G_t). All three factors are at most 1. The middle factor is the decay between the chunks, and the recurrence of the state applies it. Inside one chunk, no reference point makes both factors at most 1. Thus the kernel multiplies the 64 × 64 scores by exp(G_i − G_t) after the GEMM, with the causal mask M.

### Forward pass

1. `_gla_fwd_h` (grid: F blocks × D blocks × B·H, blocks of 64). It runs over the chunks in order and stores the state at the start of each chunk:
   - S_n = Σ over earlier tokens of K~ᵀ v, in bf16.
   - z_n = Σ over earlier tokens of K~, in float32.
   - Recurrence: S_{n+1} = S_n exp(end_n − start_n) + K~_nᵀ V_n, and the same for z.
2. `_gla_fwd_o` (grid: chunks × B·H). For each chunk:
   - between chunks: Q~ S_n for the numerator and Q~ z_n for the row sum.
   - inside the chunk: A = (φq φkᵀ) ⊙ exp(G_i − G_t) ⊙ M, rounded once to bf16. The same rounded A goes into the numerator (A V) and into the row sum. Thus y is an exact weighted mean of the values, and a single token gives y = v.
   - y = numerator / max(row sum, smallest float32), stored in bf16.
   - When an input needs a gradient, the kernel also stores y in float32 and the row sum D.

The work and the memory grow linearly with the length. The states need B · H · (L / 64) · F · D values in bf16.

### Backward pass

With δ_i = dy_i · y_i (float32 y), the gradient of the weights is dA_it = (dy_i · v_t − δ_i) / D_i.

1. `_gla_bwd_dh` runs the reverse recurrence over the chunks. With q̂_i = φq_i exp(G_i − start) / D_i:
   - dS_{n−1} = dS_n exp(end_n − start_n) + q̂_nᵀ dY_n.
   - dz_{n−1} = dz_n exp(end_n − start_n) + q̂_nᵀ δ_n.
2. `_gla_bwd_dqkv` (grid: chunks × B·H) gives for each chunk:
   - dφq = (dA ⊙ decay) φk + exp(G_i − start) / D_i · (dy S_nᵀ − δ z_n).
   - dφk = (dA ⊙ decay)ᵀ φq + exp(end − G_t) · (v dS_nᵀ − dz_n).
   - dv = (A / D)ᵀ dy + K~ dS_n.
3. PyTorch calculates the gate gradient: dG_j = Σ_f (φq_jf dφq_jf − φk_jf dφk_jf). It follows from ∂A_it/∂G_i = A_it and ∂A_it/∂G_t = −A_it. Autograd adds the cumulative sum, the logsigmoid and the sum over the heads of a shared gate.

### Numerical decisions

| Decision | Reason | Effect |
|---|---|---|
| bf16 operands, float32 accumulation in every GEMM | Tensor Cores, as in the paper | – |
| States in bf16, sums z in float32 | Half the memory of the states | Small mismatch between numerator and row sum between chunks |
| One bf16 rounding of A for numerator and row sum | A single token must give y = v and zero gradients for φq, φk and the gate | Before this fix, a single token gave gradients of 0.38 and 0.57 (norm) instead of 0 |
| δ from a float32 copy of y | Under strong decay, y_i ≈ v_i, so dy · v_i − δ_i is mostly rounding with a bf16 y | Gradient error under strong decay from 8–11% to 0.4–0.6% |
| The float32 copy only when an input needs a gradient | A forward pass without gradients stays fast | – |
| Decay inside a chunk after the GEMM | An absorbed factor inside a chunk can overflow | – |

## Window branch (SWA)

- Forward (`_swa_fwd`, blocks 64 × 64): an online softmax over the window, as in flash attention. The running maximum and sum start with the four sink logits, so the sinks take part in the normalization but add no value. The kernel stores the log-sum-exp (lse).
- Backward: `_swa_bwd_q` gives dq, and `_swa_bwd_kv` gives dk and dv, with P = exp(s − lse) and dS = P (dP − δ).
- PyTorch calculates the sink gradient: −Σ_i exp(b_j − lse_i) δ_i.
- The scale is 1/√d. RoPE is on q and k before the kernel.

## Triton details

- **Interpreter.** Without a GPU, the tests run the kernels in the Triton interpreter (`TRITON_INTERPRET=1`). Its bf16 `tl.dot` gives wrong results (relative error approximately 4e9), because numpy has no bf16. Thus `dot` casts to float32 under the interpreter. The interpreter also truncates float32 to bf16 casts, but a GPU rounds to the nearest value. Thus the interpreter errors are equal to or larger than the GPU errors.
- **Autotuning.** Each GLA kernel tunes `num_warps` (4, 8) and `num_stages` (1, 2, 3) at its first call on a GPU. The autotuner skips configs that do not fit in shared memory. The interpreter uses one config.
- **Offline compilation.** All kernels compiled with Triton 3.8 and its `ptxas` for sm_86 (A10) and sm_80 (A100), without a GPU. Shapes: the model (F = 256, D = 64) and the benchmark (F = 128, D = 128).
  - Shared memory is at most 96 KB, in `_gla_bwd_dqkv` at D = 128. The A10 limit is 99 KB.
  - With the 16-byte alignment of real kernel calls, the forward kernels do not spill registers at 8 warps.
  - `_gla_bwd_dqkv` spills 24–56 bytes at 8 warps for D = 64.

## Verification

### Tests

The tests compare the kernels with the dense PyTorch functions `lizard_attention.gla` and `awa`, in float32 on the same bf16 inputs. Tolerances: 1e-2 relative for the outputs, and 3e-2 relative plus 1e-3 · √numel absolute for the gradients.

| Test | What it checks |
|---|---|
| GLA at lengths 1, 77 and 150 | Chunks of 16 and 64, a partial last chunk, a single token |
| GLA with a gate for each head | The `[B, H, L]` gates |
| GLA with strong decay | A total log gate below −1000, far past the range of exp |
| GLA without gradients | The fast forward path gives the same output |
| SWA at lengths 1, 77 and 150 | Windows 8, 32 and 128, small and default blocks |
| SWA without sinks | Only the window |
| Whole layer | `backend="triton"` against `backend="torch"`: the output and the gradient of every parameter |

### Results in the interpreter

- GLA: forward error 0.3–0.4%, gradient error at most 0.85%, also at a total log gate of −1227.
- SWA: forward and gradient error approximately 0.5%.
- Full suite: 55 tests passed (with PR #19).

### Mutation check

Each change below removed one term of the GLA kernel. Each change made 3–5 of the GLA tests fail. The seven terms were:
- the decay of the state.
- the absorption of the query.
- δ · z in dφq.
- dz in dφk.
- dv between chunks.
- the decay of dS.
- the sign of the gate gradient.

Two changes of the first kernels (PR #18) made 7 of 8 kernel tests fail. They removed δ in the backward pass, or the scale in dq.

### On the A10

`make test-kernels` passed 10 of 11 tests. The layer test failed on the gradient of `alpha_blend` (96.28 against 85.92). [Document 24](lizard-reproduction-kernels.md) gives the analysis. In short, the test is ill-conditioned, not the kernels:
- The gradient of α is one sum of 10,240 products that cancel.
- The test weights (standard deviation 0.3) make the window softmax almost one-hot.

### Fixes that are not in the code yet

These changes exist only as a local draft. They are not pushed.
- The window backward pass takes δ from a float32 copy of y, as the GLA kernel does. In the interpreter, this lowered the q and k gradient error at an almost one-hot softmax from approximately 2% to 0.45%.
- The layer test uses weights with a standard deviation of 0.1, the layer output as the upstream gradient, and inputs drawn on the CPU. Then all gradients were within 0.51% for 24 seeds.
- A draft used the layer output as the upstream gradient in every kernel test. Then the strong-decay GLA test reached 1.04 × its tolerance for one of 10 seeds. Thus the GLA tests must keep a random upstream gradient.

## History of the kernels

| Version | GLA algorithm | Note |
|---|---|---|
| PR #18 | Tiles like flash attention, decay exp(G_i − G_t) for each pair | O(L²) work, O(L) memory |
| PR #19 | Chunks of 64, log-space absorption as in Section 4 of the paper | O(L) work and memory. 3.03–3.10× faster than `chunk_gla` on the A10 ([document 24](lizard-reproduction-kernels.md)) |

## Problems during the runs

| Problem | Cause | Result |
|---|---|---|
| The first stage 2 checkpoint did not load (`failed finding central directory`) | The 20 GB home share was full. `torch.save` stopped at its last write. | 80 minutes of training lost. PR #20 uploads the checkpoint from memory when the disk write fails. |
| Stage 2 at 10.29 s for each step instead of approximately 4.7 s | The same command ran twice on the same GPU | The author stopped the second copy. |

## Open points

- The window kernel is not benchmarked.
- The backward pass is not benchmarked.
- The local fixes above are not in the code.
