# 26. XAI of the reference pipeline: PyTorch and Triton runs

**Status:** The method and the code are ready ([PR #21](https://github.com/mahdikhashan/lizard-reproduction/pull/21) of `lizard-reproduction`). The figures of the real checkpoints are not made yet, because they need the A10. This document gives the method, the commands and the figures. The results section stays empty until the author runs `make xai`.

The goal: one set of figures for the thesis, in which every figure shows the two runs of the reference pipeline side by side. The two runs have the same recipe and the same results on Table 9 ([document 23](lizard-reproduction.md), [document 24](lizard-reproduction-kernels.md)):

| Run | Attention | Stage 1 checkpoint | Stage 2 checkpoint | Table 9 Avg. | MMLU |
|---|---|---|---|---|---|
| PyTorch | Dense PyTorch code | `lizard-1b-mse1000-20261024-232317-stage1.pt` | `lizard-1b-mse1000-20261025-023701-stage2.pt` | 60.1 | 29.7 |
| Triton | Triton kernels | `lizard-1b-mse1000-triton-20261025-201733-stage1.pt` | `lizard-1b-mse1000-triton-20261025-223935-stage2.pt` | 60.4 | 29.8 |

## Method

The methods follow the XAI experiments of the LoLCATs pipeline: [layer-wise MSE](experiments/xai-layer-wise-mse.md), [MSE by token position](experiments/xai-position-mse.md) and [sample attention weights](experiments/xai-sample-attention-weight.md). The definitions are the same, so the results compare with those experiments. No method trains the model.

### Data

- Held-out Alpaca sequences. The training uses the first 50,000 examples after a shuffle with seed 42. The remaining examples of `yahma/alpaca-cleaned` are not in the training.
- The script packs them to 2048 tokens, as in the training. The default is 4 sequences (`XAI_SEQUENCES`).

### Inputs

- The teacher runs first. Hooks keep the input, the RoPE angles and the output of each attention layer.
- Each Lizard layer gets the input of the same teacher layer. Thus the error of one layer does not reach the next layer, as in stage 1.
- The config decides the attention code of the Lizard layer. Thus the Triton checkpoints run their kernels for the layer output.

### Metrics for each layer

| Metric | Definition |
|---|---|
| Relative MSE | Mean of (Lizard output − teacher output)² over the hidden dimension, divided by the mean square of the teacher output. The outputs are after `o_proj`, as in the stage 1 loss. For the query positions 0–127, 128–511, 512–1023, 1024–2047 and all. |
| TV distance | 0.5 × Σ_t \|P_it − A_it\| for each query i and head. P is the teacher softmax with RoPE and the causal mask. A is the Lizard weight matrix A_gla + α · A_window, with each row divided by its sum. Mean over the queries of each position range. |
| Mass outside the window | The weight on keys t ≤ i − 128, for the teacher and for Lizard |
| Window share | α · (row sum of A_window) / (row sum of A) |
| Gate | The mean of γ = sigmoid(z), and the median of 1 / (1 − γ) in tokens (the gate memory) |
| Parameters | α and the mean sink logit of each layer |
| Attention maps | The first 256 × 256 weights of the first sequence, for the teacher and for Lizard. Default heads: layer 2 head 0, layer 8 head 5, layer 15 head 14. |

- **How the script builds A:** with the dense PyTorch functions, for both runs, because the Triton kernels do not give the weights. A check compares A @ v with the output of the PyTorch functions (`weights_check`). This error must be near 1e-6.
- **Training curves:** `make xai-curves` reads the stage 1 and stage 2 losses of the four runs from W&B.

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

All files are in `xai/`. Each figure has one panel for stage 1 and one for stage 2, with the same color for each run in all figures. PyTorch is blue, Triton is orange, the teacher is green and the paper is yellow.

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

Not run yet. After `make xai`, copy the PNG files to `docs/figures/` and the tables of `xai.md` to this section.

## Open points

- The two runs differ in the attention code, but also in the random order of the GPU arithmetic. A difference between them that is smaller than the difference between two seeds of one code is not a result. The seed variance is not measured.
- Four sequences of 2048 tokens is a small sample. Use more sequences for the final figures if time allows.
