# Figures

Figures for the thesis. Each figure has a caption and a check against these notes. The figures came into the notes on 2026-10-06, and figure 3 on 2026-10-25. The source of figures 1 and 2 (the two training stages) is a [tldraw board](https://www.tldraw.com/f/T5KBfJOv5daAR5rH1rYv3?d=v-219.-590.2124.1849.page).

| # | File | Contents |
|---|---|---|
| 1 | [lizard-stage1.webp](lizard-stage1.webp) | Stage 1 of the Lizard paper: approximate the softmax attention |
| 2 | [lizard-stage2.webp](lizard-stage2.webp) | Stage 2 of the Lizard paper: align with language modeling |
| 3 | [kernel-latency-a10.png](kernel-latency-a10.png) | Forward time of three GLA kernels on one A10, at the shapes of Table 3 of the paper |

## Figure 1: stage 1

![Stage 1 of the Lizard paper: a pretrained teacher and 50K Alpaca examples train the Lizard attention with an MSE loss](lizard-stage1.webp)

**Caption:** Stage 1 of the Lizard paper. The teacher is Llama-3-8B or Mistral-7B. The data is 50K cleaned Alpaca examples of at most 2048 tokens. The Lizard attention has three parts. These are GLA with the learnable gate W_γ, the Hedgehog feature maps φ_q and φ_k, and the window branch (w = 128, m = 4). The loss is the MSE between the outputs of the softmax attention and of the Lizard attention.

| Point | Figure | These notes |
|---|---|---|
| Trainable parts | φ_q, φ_k and W_γ | The paper also calls the sink logits t_j and α learnable ([math formulas](../math-formula.md)). |
| Teacher | Llama-3-8B or Mistral-7B | This project uses Llama-3.2-1B. |
| Window | w = 128, m = 4 | The same in this project. The window branch has no RoPE ([document 15](../15-attention-math-side-by-side.md)). |

## Figure 2: stage 2

![Stage 2 of the Lizard paper: LoRA finetuning of the model with Lizard attention on the same 50K Alpaca examples](lizard-stage2.webp)

**Caption:** Stage 2 of the Lizard paper. The model with Lizard in place of the softmax attention trains with the causal language modeling loss. The data is the same 50K Alpaca examples (20M tokens, 2 epochs). LoRA trains W_Q, W_K and W_V (r = 8, α = 16), with AdamW and a cosine learning rate with 10% warmup. The top box gives the hardware-aware GLA of the paper. The bottom line gives the settings of both stages.

| Point | Figure | These notes |
|---|---|---|
| LoRA | W_Q, W_K, W_V, r = 8, α = 16 | The same as the paper ([document 9](../09-paper-comparison.md)). Runs 1 and 2 of this project also trained o. |
| Optimizer and schedule | AdamW, cosine, 10% warmup | The same as the paper ([document 9](../09-paper-comparison.md)) |
| Data, batch and length | 2 epochs, 20M tokens for each stage, global batch 8, 2048 tokens | The same as the paper and this project ([document 9](../09-paper-comparison.md)) |
| Hardware-aware GLA | Log space, GEMM on Tensor Cores | The LoLCATs pipeline does not use it ([math formulas](../math-formula.md), section 5). The reference pipeline has a Triton kernel of this form, in chunks of 64 tokens ([document 24](../lizard-reproduction-kernels.md)). No training run has used it yet. |
| Speed | ~32–36% faster than standard GLA | Table 3 of the paper gives +32% to +36% on an A100. On one A10, the kernel of this project is 3.03–3.10× faster than `chunk_gla` ([document 24](../lizard-reproduction-kernels.md)). |
| Hardware | FSDP-2 on 8 × A100 80GB | [Document 11](../11-gap-analysis.md) gives FSDP-2. The 8 × A100 are not in these notes. This project used one H200 ([document 2](../02-compute-and-cost.md)). |

## Figure 3: latency of the GLA kernels on an A10

![Median forward time of the GLA kernels of flash-linear-attention and of the Lizard kernel on one A10](kernel-latency-a10.png)

**Caption:** Median forward time of three GLA kernels on one NVIDIA A10, in bf16, with 32 heads and head dimension 128. GLA is `chunk_gla` and Simple GLA is `chunk_simple_gla` of flash-linear-attention. Lizard is the Triton kernel of the reference pipeline. `chunk_gla` runs out of memory at B = 32, L = 8192. The data is the table of [document 24](../lizard-reproduction-kernels.md). The figure is a matplotlib bar chart of that table.

| Point | Figure | These notes |
|---|---|---|
| Values | 12 times and one out-of-memory result | The same as the table of [document 24](../lizard-reproduction-kernels.md) |
| Shapes | The four shapes of Table 3 of the paper | Table 3 of the paper used an A100 80GB, not an A10. Thus only the ratios compare with the paper. |
