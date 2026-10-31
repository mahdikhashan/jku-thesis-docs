# 26. XAI of the reference pipeline: PyTorch and Triton runs

**Status:** Done. The author ran the commands on the A10 (`student06`) and gave the outputs on 2026-10-30 and 2026-10-31. The code is [PR #21](https://github.com/mahdikhashan/lizard-reproduction/pull/21) of `lizard-reproduction`. All numbers in this document are **measured**, except where a line says **estimated**.

- **PyTorch and Triton give the same model.** After stage 1, the relative MSE is 0.4867 and 0.4866, and the TV distance 0.3068 and 0.3067. In each layer, the two runs differ by at most 0.0017 in the relative MSE.
- **After stage 1, both models are weak on Table 9.** The mean of the five short tasks is 41.0 (PyTorch) and 41.3 (Triton), and MMLU is 25.4 and 25.7. On MMLU, both models prefer "B" (52.1% and 49.2% of the answers).
- **The Triton kernels make the evaluation 2.3–2.6× faster.** All MMLU questions take 15 min 14 s with Triton, against 34 min 28 s with the PyTorch code. The teacher takes 9 min 6 s.
- **The mix of the two branches gives most of the error at short positions,** as in `window_rope`. At positions 0–127, the trained output misses 38.7% of the teacher output, but the best mix of its own two branches only 2.0%.

The goal: one set of figures for the thesis, in which every figure shows the two runs of the reference pipeline side by side. The two runs have the same recipe and the same results on Table 9 ([document 23](lizard-reproduction.md), [document 24](lizard-reproduction-kernels.md)):

| Run | Attention | Stage 1 checkpoint | Stage 2 checkpoint | Table 9 Avg. | MMLU |
|---|---|---|---|---|---|
| PyTorch | Dense PyTorch code | `lizard-1b-mse1000-20261024-232317-stage1.pt` | `lizard-1b-mse1000-20261025-023701-stage2.pt` | 60.1 | 29.7 |
| Triton | Triton kernels | `lizard-1b-mse1000-triton-20261025-201733-stage1.pt` | `lizard-1b-mse1000-triton-20261025-223935-stage2.pt` | 60.4 | 29.8 |

## Method

The methods follow the XAI experiments of the LoLCATs pipeline: [layer-wise MSE](experiments/xai-layer-wise-mse.md), [MSE by token position](experiments/xai-position-mse.md) and [sample attention weights](experiments/xai-sample-attention-weight.md). The definitions are the same, so the results compare with those experiments. No method trains the model.

### Data

- Held-out Alpaca sequences. The training uses the first 50,000 examples after a shuffle with seed 42. The remaining examples of `yahma/alpaca-cleaned` are not in the training.
- The script packs them to 2048 tokens, as in the training. The default is 16 sequences (`XAI_SEQUENCES`), or 32,768 tokens. This is the size of the validation data of the LoLCATs pipeline.
- The attention weights (`make xai-weights`) use one sample of 1,024 tokens: the first 200 Alpaca examples in the prompt format of LoLCATs, packed. These are the tokens of the sample of the LoLCATs scripts. Thus the weights of all eight checkpoints of the thesis use the same tokens.

### Inputs

- The teacher runs first. Hooks keep the input, the RoPE angles and the output of each attention layer.
- Each Lizard layer gets the input of the same teacher layer. Thus the error of one layer does not reach the next layer, as in stage 1.
- The config decides the attention code of the Lizard layer. Thus the Triton checkpoints run their kernels for the layer output.

### Metrics for each layer

| Metric | Definition |
|---|---|
| Relative MSE | Mean of (Lizard output − teacher output)² over the hidden dimension, divided by the mean square of the teacher output. The outputs are after `o_proj`, as in the stage 1 loss of this pipeline. For the query positions 0–127, 128–511, 512–1023, 1024–2047 and all. |
| TV distance | 0.5 × Σ_t \|P_it − A_it\| for each query i and head. P is the teacher softmax with RoPE and the causal mask. A is the Lizard weight matrix A_gla + α · A_window, with each row divided by its sum. Mean over the queries of each position range. |
| Mass outside the window | The weight on keys t ≤ i − 128, for the teacher and for Lizard |
| Window share | α · (row sum of A_window) / (row sum of A) |
| Gate | The mean of γ = sigmoid(z), and the median of 1 / (1 − γ) in tokens (the gate memory) |
| Parameters | α and the mean sink logit of each layer |
| Attention maps | The first 256 × 256 weights of the first sequence, for the teacher and for Lizard. Default heads: layer 2 head 0, layer 8 head 5, layer 15 head 14. |

- **How the script builds A:** with the dense PyTorch functions, for both runs, because the Triton kernels do not give the weights. A check compares A @ v with the output of the PyTorch functions (`weights_check`). This error must be near 1e-6.
- **Training curves:** `make xai-curves` reads the stage 1 and stage 2 losses of the four runs from W&B.

### The formats of the LoLCATs pipeline

`compute` also writes the three XAI formats of the LoLCATs pipeline to `xai/thesis/`. These use the definitions of the LoLCATs scripts, so that the thesis can plot all models in one figure:

| Format | Definition |
|---|---|
| `xai-layer-wise-mse` | MSE of the output of the heads before `o_proj`, against the teacher softmax with RoPE. `loss` is 1000 × the mean MSE of the layers. This is the stage 1 loss of the LoLCATs pipeline, not the loss of this pipeline (after `o_proj`). |
| `xai-position-mse` | The same MSE for the query positions 0–127, 128–511 and 512–2047 |
| `xai-branch-fit` | Least-squares fit of the teacher output with the gated branch G, the window branch W, and a window with RoPE and without sinks WR, for each head and position range. `trained` is the error of the trained output G + αW. |

## Commands

On the A10, from the root of `lizard-reproduction`, in the conda environment:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 make xai-curves
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 nohup make xai > xai.log 2>&1 &
```

- `make xai` runs `compute` four times (PyTorch and Triton, stage 1 and stage 2). Then it runs `plot`.
- The checkpoints download by name from `nanoman1/lizard-llama-3.2-1b` if they are not in `checkpoints/`. The two stage 2 checkpoints need approximately 5.2 GB of disk space.
- `plot` reads the Table 9 JSON files of `make evaluate` for the teacher and the two stage 2 models from `checkpoints/`.
- More sequences: `make xai XAI_SEQUENCES=8 XAI_DIR=xai-8`.

## Figures

All files are in `xai/`. Each figure has one panel for stage 1 and one for stage 2, with the same color for each run in all figures. The colors are the colors of the thesis: PyTorch is JKU blue (`#046E98`), Triton is a light blue (`#3A9DD6`), the teacher is dark gray and the paper is gray.

| File | Question for the thesis |
|---|---|
| `layer_mse.png` | In which layers does Lizard differ most from the teacher output? |
| `position_mse.png` | Is the error inside the window (positions 0–127) or at long range? |
| `attention_tv.png` | How far are the Lizard weights from the teacher weights in each layer? |
| `position_tv.png` | The same, by query position |
| `window_share.png` | How much weight does the window branch take in each layer? |
| `gate_memory.png` | How many tokens does the gate remember in each layer? |
| `attention_maps.png` | What do the weights look like, for the teacher and the two stage 2 models? |
| `evaluation.png` | Table 9 for the teacher, the two runs and the paper |
| `training_loss.png` | Do the two runs train the same? |
| `xai.md` | All numbers, for the tables of the thesis |

## Results

### What ran

| Step | Command | Output |
|---|---|---|
| 1 | `make xai-curves` | `xai/curves.json`: 1,012 steps for each of the four runs |
| 2 | `make xai-weights` | `xai/weights/`: the attention weights of the four reference checkpoints on the sample of 1,024 tokens |
| 3 | `scripts/attention_weights.py` of `lizard-in-lolcats` | The same weights for the first Lizard model and `window_rope`, after stage 1 and stage 2 (`results/attention_weights/m1_*.json`, `m2_*.json`) |
| 4 | `make xai` | `xai/*.json`, `xai/thesis/`, the figures and `xai.md`. 16 sequences. |
| 5 | `make mmlu MODEL=llama` | All MMLU questions for the teacher, with the answer letters |
| 6, 7 | `make mmlu` on the two stage 2 checkpoints | All MMLU questions for PyTorch and Triton, with the answer letters |
| 9, 10 | `make evaluate` on the two stage 1 checkpoints | Table 9 after stage 1 for PyTorch and Triton |

Step 8, all MMLU questions for the first Lizard model with the answer letters, did not run. The old harness of the LoLCATs pipeline needs one request at a time. At 1.91 s for each request at the start, the run would take many hours. The thesis uses the letters of the MMLU subset for this model ([stage difference](experiments/stage-difference.md)).

### Summary

16 held-out sequences of 2048 tokens (32,768 tokens). All values are means over the 16 layers.

| Run | Stage | Relative MSE | TV distance | Window share | Weights check |
|---|---|---|---|---|---|
| PyTorch | 1 | 0.4867 | 0.3068 | 0.4372 | 3.9e-07 |
| Triton | 1 | 0.4866 | 0.3067 | 0.4372 | 3.9e-07 |
| PyTorch | 2 | 0.6822 | 0.2738 | 0.4034 | 3.8e-07 |
| Triton | 2 | 0.6876 | 0.2743 | 0.4038 | 3.8e-07 |

The weights check is near 1e-6, so the rebuilt weights give the output of the layer.

### Relative MSE by position (after `o_proj`)

Means over the 16 layers:

| Run | 0–127 | 128–511 | 512–1023 | 1024–2047 | All |
|---|---|---|---|---|---|
| PyTorch, stage 1 | 0.235 | 0.325 | 0.472 | 0.609 | 0.487 |
| Triton, stage 1 | 0.235 | 0.325 | 0.472 | 0.609 | 0.487 |
| PyTorch, stage 2 | 0.290 | 0.406 | 0.626 | 0.885 | 0.682 |
| Triton, stage 2 | 0.290 | 0.408 | 0.630 | 0.893 | 0.688 |

- The error grows with the position. The window gives the teacher attention at short positions. At long positions, the gated branch must give the part of the teacher output outside the window.
- Stage 2 increases the error against the teacher layer. LoRA changes q, k and v, so the model no longer copies the teacher layer. Stage 2 trains for the next token, not for the teacher output.
- Layer 2 has the largest error in both stages: 1.585 after stage 1 and 1.686 after stage 2 (PyTorch). Layer 0 has the smallest: 0.109 and 0.120.

### Attention weights against the teacher

- **TV distance:** the mean over the layers is 0.307 after stage 1 and 0.274 after stage 2. Layer 0 has the largest TV distance: 0.543 after stage 1 and 0.556 after stage 2.
- **Window share:** 0.38–0.50 in each layer after stage 1, and 0.27–0.50 after stage 2. In layer 0, it is 0.499 in both stages. This is the upper limit α / (1 + α) = 0.5 for α = 1.
- **Weight outside the window:** the teacher puts 46–74% of the weight of each layer on keys outside the window, and Lizard 33–60%.

### Gate and parameters

| Value | After stage 1 | After stage 2 |
|---|---|---|
| Mean gate γ | 0.9981–0.9995 | 0.9983–0.9996 |
| Gate memory, median of 1 / (1 − γ), layer 0 | 919 tokens | 957 tokens |
| Gate memory, layers 1–15 | 3,823–15,450 tokens | 5,782–48,011 tokens |
| α | 1.0 in all layers | 1.0 in all layers |
| Mean sink logit | 0.25–0.38 | 0.25–0.38 |

(PyTorch run. The Triton run gives the same values within 1%, except the gate memory of some layers.)

The gate memory of layers 1–15 is longer than the sequences (2048 tokens). With a memory of 3,823 tokens, a token keeps approximately exp(−2048 / 3,823) ≈ 59% of its weight after 2048 tokens (**estimated** from the median gate). Thus the gated branch forgets little in these layers. This agrees with `window_rope` in the LoLCATs pipeline, where 99.9–100.0% of the tokens of layers 1–15 have γ > 0.999.

### PyTorch against Triton

The largest difference between the two runs in one layer:

| Value | Stage 1 | Stage 2 |
|---|---|---|
| Relative MSE | 0.0017 | 0.0485 |
| TV distance | 0.0007 | 0.0024 |
| Window share | 0.0003 | 0.0034 |

After stage 1, the two runs give the same values within rounding. After stage 2, the differences are larger, but still small. Stage 2 trains for 1,012 more steps, so small differences of the GPU arithmetic add up.

### The formats of the LoLCATs pipeline

| Run | Loss (1000 × mean MSE) | Relative MSE of the layers | Position 0–127 | 128–511 | 512–2047 |
|---|---|---|---|---|---|
| PyTorch, stage 1 | 4.514 | 0.342–2.703 | 0.387 | 0.478 | 0.855 |
| Triton, stage 1 | 4.510 | 0.342–2.700 | 0.387 | 0.478 | 0.854 |
| PyTorch, stage 2 | 6.308 | 0.496–2.722 | 0.332 | 0.528 | 1.162 |
| Triton, stage 2 | 6.333 | 0.498–2.803 | 0.332 | 0.532 | 1.173 |

The position columns are means over the 16 layers. The largest value is in layer 2 for all four checkpoints. For comparison: Run 1 of the LoLCATs pipeline has a loss of 3.2549, and `window_rope` 1.2290, on the validation data of that pipeline.

**Branch decomposition at positions 0–127** (means over the layers, after stage 1):

| Fit | Run 1 | `window_rope` | PyTorch | Triton |
|---|---|---|---|---|
| W alone | 0.403 | 0.048 | 0.037 | 0.037 |
| G + W, best weights | 0.314 | 0.025 | 0.020 | 0.020 |
| Trained output | 0.463 | 0.321 | 0.387 | 0.387 |

The best weights of the fit G + W (median over the heads, PyTorch, after stage 1):

| Positions | G | W |
|---|---|---|
| 0–127 | 0.04 | 1.11 |
| 128–511 | 0.52 | 0.67 |
| 512–2047 | 0.58 | 0.54 |

The trained model uses the weight 1 for G and α = 1 for W at all positions. At short positions, the best weight of G is almost 0. Thus the reference models have the mix problem of `window_rope` ([branch decomposition](experiments/xai-branch-fit.md), run 2). The window alone is almost exact, but the gated branch adds weight that the window already counts.

### Attention weights of all eight checkpoints on the same sample

One sample of 1,024 tokens. Means over the 32 heads of each layer and over the queries from position 128.

| Checkpoint | Mean TV | TV in layer 0 | Window share | Lizard weight outside the window | α |
|---|---|---|---|---|---|
| First Lizard model, stage 1 | 0.322 | 0.592 | 0.04–0.33 | 0.763 | 0.042–0.648 |
| First Lizard model, stage 2 | 0.328 | 0.595 | 0.04–0.35 | 0.762 | 0.042–0.648 |
| `window_rope`, stage 1 | 0.238 | 0.270 | 0.17–0.36 | 0.799 | 0.293–0.719 |
| `window_rope`, stage 2 | 0.223 | 0.271 | 0.19–0.36 | 0.802 | 0.293–0.719 |
| PyTorch, stage 1 | 0.275 | 0.502 | 0.36–0.50 | 0.790 | 1.0 |
| PyTorch, stage 2 | 0.230 | 0.519 | 0.24–0.50 | 0.798 | 1.0 |
| Triton, stage 1 | 0.275 | 0.502 | 0.36–0.50 | 0.790 | 1.0 |
| Triton, stage 2 | 0.230 | 0.522 | 0.24–0.50 | 0.798 | 1.0 |

The teacher puts 58.3% of its weight outside the window on this sample (mean over the layers).

- RoPE in the window lowers the mean TV distance in both pipelines: from 0.32–0.33 (first model) to 0.22–0.24 (`window_rope`) and 0.23–0.28 (reference).
- Layer 0 is the worst layer of the reference models (TV 0.50–0.52). `window_rope` has 0.27 there. In layer 0, the window share of the reference models is at its limit of 0.5.
- All Lizard models put more weight outside the window than the teacher (76–80% against 58%).

### Evaluation (lm-eval 0.4)

**Table 9 after stage 1.** The stage 1 checkpoints have only the Lizard parameters and no LoRA. `make evaluate` loads them on top of the teacher.

| Model | PIQA | ARC-e | ARC-c | HellaSwag | WinoGrande | Avg. | MMLU |
|---|---|---|---|---|---|---|---|
| PyTorch, stage 1 | 59.2 | 31.7 | 25.1 | 40.1 | 48.9 | 41.0 | 25.4 |
| Triton, stage 1 | 59.8 | 32.0 | 24.6 | 40.2 | 49.6 | 41.3 | 25.7 |
| PyTorch, stage 2 | 74.6 | 64.1 | 36.9 | 64.0 | 61.0 | 60.1 | 29.7 |
| Triton, stage 2 | 74.9 | 65.3 | 37.5 | 64.2 | 60.1 | 60.4 | 29.8 |
| Teacher | 74.6 | 65.4 | 36.3 | 63.7 | 59.8 | 60.0 | 31.9 |

- After stage 1, ARC-Challenge (25.1, 24.6), WinoGrande (48.9, 49.6) and MMLU are at chance (25, 50 and 25). PIQA, ARC-Easy and HellaSwag keep a part of the teacher.
- Stage 2 adds 19.1 points to the mean of the five short tasks (PyTorch). ARC-Easy rises by 32.4 points.
- On ARC-Easy after stage 1, the reference models (31.7, 32.0) are below Run 1 (39.0) and `window_rope` (43.3) of the LoLCATs pipeline. After stage 2, they are above both. Thus the score after stage 1 does not predict the score after stage 2 across the two pipelines. The harness versions differ, but their teachers agree within 0.2 points on ARC-Easy.

**MMLU letters (all 14,042 questions).** Share of each predicted letter, in %:

| Model | A | B | C | D |
|---|---|---|---|---|
| Right answers | 22.9 | 24.7 | 25.5 | 26.9 |
| Teacher, lm-eval 0.4 | 49.5 | 26.1 | 21.8 | 2.6 |
| PyTorch, stage 1 | 34.5 | 52.1 | 10.8 | 2.5 |
| Triton, stage 1 | 36.9 | 49.2 | 11.4 | 2.6 |
| PyTorch, stage 2 | 42.5 | 17.8 | 17.6 | 22.0 |
| Triton, stage 2 | 42.5 | 16.9 | 18.7 | 21.9 |

- The teacher of lm-eval 0.4 gives the same shares as the teacher of the LoLCATs harness (49.6, 26.1, 21.8, 2.6) within 0.1 points.
- After stage 1, the reference models prefer "B". The first Lizard model of the LoLCATs pipeline preferred "A" after stage 1.
- After stage 2, the reference models give "D" for 22% of the questions. The teacher and `window_rope` (1.4%) almost never give "D".

**MMLU by subject group** (lm-eval group scores, means over the questions of each group):

| Model | STEM | Humanities | Social sciences | Other |
|---|---|---|---|---|
| Teacher | 28.7 | 29.1 | 32.7 | 35.8 |
| PyTorch, stage 2 | 26.8 | 27.8 | 31.8 | 33.9 |
| Triton, stage 2 | 27.3 | 27.6 | 31.2 | 33.6 |

The gap to the teacher is 0.9–2.2 points in each group. `window_rope` in the LoLCATs pipeline has gaps of 2.7–7.2 points ([RoPE in the window](experiments/window-rope.md), finding 18). Its largest gaps are in the groups where the teacher is best. The reference models do not show this pattern clearly.

**MMLU by subject.** The difference teacher − model in each of the 57 subjects, each model against the teacher in its own harness. The values of the LoLCATs pipeline come from `src/data/mmlu_per_subject.csv` of the thesis repository, and the values of the reference pipeline from the evaluation JSON files.

| Model | Mean difference | Mean absolute difference | Subjects below the teacher |
|---|---|---|---|
| First Lizard model | 8.5 | 8.9 | 55 of 57 |
| `window_rope` | 4.5 | 5.7 | 42 of 57 |
| PyTorch, stage 2 | 2.2 | 3.9 | 40 of 57 |
| Triton, stage 2 | 2.1 | 3.8 | 37 of 57 |

The subjects of the reference models lie closest to the teacher.

**Time of the evaluations.** One A10, batch size 1, 56,168 log-likelihood requests for all MMLU questions. The time of the requests, from the progress bar:

| Model | Attention | Time | Requests per second |
|---|---|---|---|
| Teacher | Softmax of Llama | 9 min 6 s | 102.7 |
| Stage 2 | PyTorch code | 34 min 28 s | 27.2 |
| Stage 2 | Triton kernels | 15 min 14 s | 61.4 |
| Stage 1 (in `make evaluate`) | PyTorch code | 36 min 30 s | 25.6 |
| Stage 1 (in `make evaluate`) | Triton kernels | 14 min 14 s | 65.7 |

The tokenization takes another 2 min 25 s to 2 min 36 s for each run. The Triton kernels make the evaluation 2.3× (stage 2) and 2.6× (stage 1) faster. The teacher is still 1.7× faster than the Triton model at these lengths (at most 2048 tokens).

### Training curves

| Stage | Run | Steps | Last loss | W&B run time |
|---|---|---|---|---|
| 1 | PyTorch | 1,012 | 1.3118 | 10,427 s (2 h 54 min) |
| 1 | Triton | 1,012 | 1.3106 | 7,131 s |
| 2 | PyTorch | 1,012 | 1.3838 | 20,114 s (5 h 35 min) |
| 2 | Triton | 1,012 | 1.3828 | 5,010 s (1 h 24 min) |

- The two curves of each stage lie on top of each other. The first losses are 20.606 and 20.606 (stage 1), and 2.157 and 2.164 (stage 2).
- The W&B run of the Triton stage 1 also contains the first try of stage 2, which lost its checkpoint ([document 24](lizard-reproduction-kernels.md)). Thus its run time (7,131 s) is not the time of stage 1. The progress bar gives 38 min 21 s for stage 1.

### Findings

1. **The kernels do not change the model.** After stage 1, the XAI values of PyTorch and Triton agree within 0.002 in every layer. After stage 2, they agree within 0.05. Table 9 agrees within approximately one SE.
2. **Stage 1 alone gives a weak model, as in the LoLCATs pipeline.** The mean of the five short tasks is 41.0–41.3, and MMLU is at chance with a preference for "B".
3. **The mix of the branches is the main error at short positions.** The window with RoPE alone is almost exact there (0.037), and the best mix is better (0.020). The trained output (0.387) is far from both. It uses the weights 1 and α = 1, while the best weights are 0.04 and 1.11.
4. **The gated branch forgets little.** The gate memory of layers 1–15 is 3,800–48,000 tokens, longer than the sequences.
5. **Layer 0 is the weakest layer in the attention weights.** Its window share is at the limit 0.5 of α = 1, and its TV distance is 0.50–0.56.
6. **The Triton kernels make the evaluation 2.3–2.6× faster,** but the teacher is still faster at these lengths.

## Open points

- The two runs differ in the attention code, but also in the random order of the GPU arithmetic. A difference between them that is smaller than the difference between two seeds of one code is not a result. The seed variance is not measured.
- 16 sequences of 2048 tokens is the size of the LoLCATs validation data. More sequences would give smaller differences between samples.
- The two pipelines use different data for the XAI (held-out Alpaca sequences here, the validation split there) and different harness versions. Only the attention weights use the same tokens for all eight checkpoints.
- The answers for each question are not saved, only the counts of the letters. Thus no paired test against the teacher is possible.
