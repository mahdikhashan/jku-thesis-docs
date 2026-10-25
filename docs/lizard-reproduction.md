# 23. The reference pipeline: lizard-reproduction

**Status:** Stage 1 and stage 2 finished on 2026-10-25. After stage 2, the mean of the five short tasks of Table 9 is **60.1**, the same as Lizard in the paper. MMLU is **29.7** (paper: 29.8). The teacher in the same harness gets 60.0 and 31.9. RoPE is in the window, and the recipe is the recipe of the paper. The window weight α stays at 1.0 in bf16.

The code is in [`mahdikhashan/lizard-reproduction`](https://github.com/mahdikhashan/lizard-reproduction). It is the reference implementation of jku-thesis with a small training pipeline. The LoLCATs code of the other runs is in [`mahdikhashan/lizard-in-lolcats`](https://github.com/mahdikhashan/lizard-in-lolcats). All numbers in this document are **measured**, except where a line says **estimated**. The author ran the commands on the university machine and gave the outputs on 2026-10-24 and 2026-10-25.

## Why a second pipeline

[RoPE in the window branch](experiments/window-rope.md) closed most of the gap on PIQA and ARC-Easy in the LoLCATs pipeline. But it used the LoLCATs recipe, and HellaSwag and MMLU stayed below the teacher. The recipe of the paper and `window_rope` never ran together in that pipeline. The reference pipeline runs this combination. It also removes the configs and defaults of the LoLCATs code from the result.

## Code

| Part | What it does |
|---|---|
| `src/lizard_attention.py` | Dense Lizard attention in PyTorch. RoPE of the teacher on the queries and keys of the window only. The gated branch gets no RoPE. The window softmax with sinks subtracts the row maximum. The gated branch divides by a row sum with a small lower limit. These are the fixes of [document 5](05-nan-crash.md). The weights stay in bf16, and the Lizard math runs in float32. |
| `src/train.py` | Stage 1: one student layer for each teacher layer. Hooks record the input, the RoPE angles and the output of each teacher attention layer. The loss is `mse_factor` × the MSE of each layer after `o_proj`, averaged over the layers. Stage 2: Lizard in a fresh teacher, LoRA on q, k and v, the Lizard parameters also trained, next-token loss, LoRA merged at the end. |
| `src/evaluate.py` | LM Evaluation Harness 0.4. The metrics of Table 9, MMLU as the unweighted mean of the 57 subjects, no BOS token, batch size 1. `make mmlu-fast` runs 5 MMLU questions for each subject (285 questions). |
| `src/check.py` | Checks the Hugging Face and W&B access before `make train`. |
| `tests/` | 40 tests on CPU with tiny models. In the limit of a pure softmax window, one Lizard layer gives the Llama attention with RoPE (relative error below 1e-6). |

After this run, the pipeline got Triton kernels for both branches (`src/kernels/`, `backend: triton`). The run of this document used the PyTorch code. [Document 24](lizard-reproduction-kernels.md) gives the latency of the GLA kernel.

## Config and recipe

The run used `configs/lizard-1b-mse1000.yaml`.

| Setting | Value | LoLCATs recipe of `window_rope` |
|---|---|---|
| Teacher | `meta-llama/Llama-3.2-1B`, bf16 | The same |
| Data | `yahma/alpaca-cleaned`, 50,000 examples after a shuffle with seed 42, packed to 2048 tokens | 51,560 examples |
| Sequences in each epoch | 4,049 | 4,714 |
| Batch | micro batch 1, 8 accumulation steps | The same |
| Steps | 506 for each epoch, 2 epochs, 1,012 for each stage | 1,178 for each stage |
| Stage 1 learning rate | 1e-3 | 1e-2 |
| Stage 2 learning rate | 5e-4 | 1e-4 |
| Schedule | Cosine, 10% warmup, minimum 0.1 × peak | Reduce on plateau |
| Gradient clipping | 1.0 | None |
| AdamW β | (0.9, 0.99), ε 1e-8, no weight decay | (0.9, 0.999) |
| `mse_factor` | 1000 | 1000 |
| LoRA | r 8, α 16, on q, k and v | r 8, α 16, on q, k, v and o |
| Lizard parameters in stage 2 | Trained | Frozen |
| Lizard attention | window 128, 4 sinks, feature dimension 128, RoPE in the window | The same |
| Checkpoint | Last step, no validation split | Best validation loss |
| Seed | 42 | 0 |

Stage 2 trains 1,179,648 LoRA weights and 294,992 Lizard parameters (**estimated** from the shapes).

## Runs

| Run | Name | Hardware | Notes |
|---|---|---|---|
| Stage 1 | `lizard-1b-mse1000-20261024-232317` | One NVIDIA A10 (24 GB) | 10.25 s for each step, so approximately 2 h 53 min for 1,012 steps (**estimated** from the progress bar). The loss was 18.9 at step 18. |
| Stage 2 | `lizard-1b-mse1000-20261025-023701` | The same A10 | Started from the stage 1 checkpoint with `STAGE=stage2 STAGE1_CKPT=...`. |

The checkpoints and the config of each run are in the Hugging Face repository `nanoman1/lizard-llama-3.2-1b`. The stage 1 checkpoint has only the Lizard parameters. The stage 2 checkpoint is the full merged model (2.6 GB).

## Results

### MMLU subset (285 questions, 5-shot)

lm-eval 0.4 takes the first 5 test questions of each subject. These are not the questions of the subset of the LoLCATs harness.

| Model | MMLU subset |
|---|---|
| Teacher | 33.7 |
| After stage 1 | 24.2 |
| After stage 2 | 31.9 |

The first evaluation of stage 1 ran out of GPU memory with batch size 8. The gated branch tried to allocate 8.35 GiB for 8 long prompts. All later evaluations use batch size 1.

### Table 9 of the paper (after stage 2)

| Model | PIQA | ARC-e | ARC-c | HellaSwag | WinoGrande | Avg. | MMLU |
|---|---|---|---|---|---|---|---|
| Teacher, lm-eval 0.4 | 74.6 | 65.4 | 36.3 | 63.7 | 59.8 | 60.0 | 31.9 |
| **Reference model** | **74.6** | **64.1** | **36.9** | **64.0** | **61.0** | **60.1** | **29.7** |
| Lizard, paper | 74.8 | 65.6 | 36.5 | 64.1 | 59.7 | 60.1 | 29.8 |
| Teacher, paper | 74.1 | 65.4 | 36.4 | 63.8 | 60.0 | 59.9 | 31.0 |
| `window_rope`, LoLCATs harness | 73.1 | 63.8 | 36.1 | 60.7 | 59.6 | 58.7 | 27.2 |
| Teacher, LoLCATs harness | 74.4 | 65.3 | 36.3 | 63.7 | 60.1 | 60.0 | 31.7 |

The metrics are the metrics of the paper: `acc` for PIQA, ARC-Easy and WinoGrande, `acc_norm` for ARC-Challenge and HellaSwag, and MMLU 5-shot. Avg. is the mean of the five short tasks. For the LoLCATs rows, I calculated the mean from the rounded values.

### Against the teacher in the same harness

The SE is the binomial SE of the accuracy (**estimated** from the accuracy and the number of questions). The z values use unpaired SEs. The evaluation saved no answers for each question, so no paired test is possible.

| Task | Reference − teacher | Share of the teacher | SE | z |
|---|---|---|---|---|
| PIQA | 0.0 | 100.0% | 1.0 | 0.0 |
| ARC-Easy | −1.3 | 98.0% | 1.0 | ≈ −0.9 |
| ARC-Challenge | +0.6 | 101.7% | 1.4 | ≈ 0.3 |
| HellaSwag | +0.3 | 100.5% | 0.5 | ≈ 0.4 |
| WinoGrande | +1.2 | 102.0% | 1.4 | ≈ 0.6 |
| MMLU | **−2.2** | 93.1% | 0.4 | ≈ −4 |

On MMLU, the reference model keeps (29.7 − 25) / (31.9 − 25) = 68% of the part of the teacher score above chance. `window_rope` keeps 33%.

### Lizard parameters after stage 2

| Parameter | Value |
|---|---|
| `phi_q` tensors | 16, one for each layer |
| `alpha_blend` | 1.0 in all 16 layers |
| `meta_tokens`, mean for each layer | 0.354, 0.342, 0.367, 0.301, 0.285, 0.281, 0.312, 0.385, 0.287, 0.316, 0.338, 0.322, 0.336, 0.250, 0.252, 0.316 |

α does not move in bf16, as in the [paper LR experiment](experiments/paper-lr.md). An AdamW step at these learning rates is smaller than half the bf16 step near 1.0. The sinks start at 0, where bf16 is much finer, so they move.

## Findings

1. **The reference pipeline reaches the values of the paper.** Avg. 60.1 (paper 60.1) and MMLU 29.7 (paper 29.8). Each short task is within 1.5 points of the paper.
2. **The short tasks match the teacher.** The five differences to the teacher are all within approximately one SE.
3. **HellaSwag and MMLU recover.** Against `window_rope`, HellaSwag rises by 3.3 points and MMLU by 2.5 points. These are the two tasks that `window_rope` did not recover.
4. **MMLU keeps a gap of 2.2 points to the teacher.** The paper has a gap of 1.2 points to its teacher.
5. **bf16 keeps α at 1.** The result does not need a trained α.
6. **The cause of the gain is not assigned.** The reference run changes several settings against `window_rope`. These are the recipe of both stages, the LoRA targets and the trained Lizard parameters in stage 2. They are also the data, the seed, the point of the stage 1 loss and the harness version. The MMLU subset rose from 24.2 to 31.9 in stage 2. Thus the higher stage 2 learning rate and the trained Lizard parameters are probable causes. This is a hypothesis.

## Open points

- One seed. Differences of approximately one point can change with another seed.
- No validation loss and no PIQA or ARC-Easy after stage 1.
- No answers for each question, so no paired tests and no MMLU analysis for each subject or letter.
- The exact version of lm-eval in the conda environment is not recorded. The code uses the API of version 0.4.
- Next: runs that change one setting at a time between `window_rope` and this run. A run of this pipeline without RoPE in the window. The Lizard parameters in float32, so that α trains.
