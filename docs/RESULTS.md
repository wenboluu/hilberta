# FLUX.1-dev results

We compared five methods on 2,048 COCO validation prompts with matched initial latents, seed 2707, 28 steps, guidance 7.5 and up to 512 text tokens.

All timings use one H100 80 GB at batch 1 after warm-up and compilation. Denoising uses cached text and excludes VAE decoding and file writing. Speedup is relative to Full FLUX at the same resolution.

## 1024 × 1024

HilbertA uses Flex64 for image quality and paired Triton with merged BF16 LoRA for denoising time.

| Method | FID ↓ | KID ×10³ ↓ (mean ± std) | CLIP ↑ | LPIPS ↓ | PSNR ↑ (dB) | SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Full FLUX | 49.93 | 10.78 ± 0.82 | 0.2612 | — | — | — |
| HilbertA 4-tile K1 | 50.29 | 11.26 ± 0.88 | 0.2611 | 0.3755 | 15.63 | 0.6652 |
| HilbertA 16-tile K3 | 49.79 | 10.66 ± 0.89 | 0.2610 | 0.4136 | 15.09 | 0.6452 |
| CLEAR local16 | 49.99 | 10.10 ± 0.88 | 0.2608 | 0.4765 | 13.83 | 0.6037 |
| SpargeAttn top-k 0.25 | 53.68 | 9.26 ± 0.48 | 0.2466 | 0.6019 | 12.35 | 0.5402 |

### 28-step denoising

| Method | Seconds / image ↓ | Speedup ↑ |
|---|---:|---:|
| Full FLUX | 5.82 | 1.00× |
| HilbertA 4-tile K1 | 5.10 | 1.14× |
| HilbertA 16-tile K3 | 4.96 | 1.17× |
| CLEAR local16 | 5.52 | 1.05× |
| SpargeAttn top-k 0.25 | 5.40 | 1.08× |

## 2048 × 2048

We generated HilbertA images with paired Triton and adapters fine-tuned at 2048². The denoising benchmark predates this fine-tuning.

| Method | FID ↓ | KID ×10³ ↓ (mean ± std) | CLIP ↑ | LPIPS ↓ | PSNR ↑ (dB) | SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Full FLUX | 52.40 | 11.88 ± 0.78 | 0.2579 | — | — | — |
| HilbertA 4-tile K1 | 53.17 | 12.45 ± 0.80 | 0.2592 | 0.3759 | 15.11 | 0.7419 |
| HilbertA 16-tile K3 | 52.54 | 12.08 ± 0.84 | 0.2601 | 0.4221 | 14.39 | 0.7238 |
| CLEAR local16 | 57.23 | 9.24 ± 0.49 | 0.2491 | 0.6291 | 11.14 | 0.5953 |
| SpargeAttn top-k 0.25 | 54.14 | 10.55 ± 0.50 | 0.2577 | 0.5418 | 12.33 | 0.6401 |

### 28-step denoising

| Method | Seconds / image ↓ | Speedup ↑ |
|---|---:|---:|
| Full FLUX | 31.90 | 1.00× |
| HilbertA 4-tile K1 | 19.83 | 1.61× |
| HilbertA 16-tile K3 | 17.65 | 1.81× |
| CLEAR local16 | 21.60 | 1.48× |
| SpargeAttn top-k 0.25 | 20.11 | 1.59× |

## Four-tile ablation

At 1024², we trained one rank-32 adapter per mask on the same 114,688 records for 1,792 updates. The four runs share the same COCO prompts and initial latents at evaluation.

| Bridge rule | Extra scores | Misses | Train MSE ↓ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | FID ↓ | KID ×10³ ↓ | CLIP ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No bridge | 0% | 1,344 | 0.04861 | 0.4050 | 15.20 | 0.6493 | 49.11 | 10.18 ± 0.83 | 0.2606 |
| Rewired | 4.053% | 1,344 | 0.04420 | 0.3946 | 15.34 | 0.6537 | 49.14 | 10.15 ± 0.87 | 0.2603 |
| Directed K1 | 3.418% | 224 | 0.03335 | 0.3796 | 15.58 | 0.6630 | 50.03 | 10.97 ± 0.90 | 0.2608 |
| Reciprocal K1 | 4.053% | 16 | 0.03044 | 0.3755 | 15.63 | 0.6652 | 50.29 | 11.26 ± 0.88 | 0.2611 |

Extra scores are relative to image-only tile attention. Misses count directed horizontal and vertical neighbor links outside the mask, summed over four phases. Training MSE averages the final 100 updates.

Rewiring preserves each block’s connection count into each tile and changes its partners. At the same budget, reciprocal K1 reduces LPIPS by 0.0191 versus rewiring (95% paired bootstrap interval 0.0165–0.0217 over 2,048 prompts).

[Inspect the masks](https://wenboluu.github.io/hilberta/#ablation) · [Reproduce the ablation](REPRODUCE.md#four-tile-ablation)

## Resolution scaling

Tile counts stay fixed across resolutions. The 4096² measurements cover speed only.

### Attention kernel (ms / layer)

Q/K/V and metadata reside on the GPU. We exclude packing and weight the four phase times by their layer counts (15, 14, 14, 14).

| Method | 1024 | 2048 | 4096 |
|---|---:|---:|---:|
| Full FLUX | 0.814 | 10.192 | 153.467 |
| HilbertA 4-tile K1 | 0.318 | 2.463 | 30.380 |
| HilbertA 16-tile K3 | 0.258 | 1.169 | 9.557 |

### Denoiser forward (ms)

One forward pass includes all transformer operations. CLEAR ran out of memory building its 4096² mask.

| Method | 1024 | 2048 | 4096 |
|---|---:|---:|---:|
| Full FLUX | 208.473 | 1150.413 | 11128.352 |
| HilbertA 4-tile K1 | 179.918 | 712.444 | 3937.594 |
| HilbertA 16-tile K3 | 177.075 | 639.542 | 2757.367 |
| CLEAR local16 | 197.583 | 772.875 | OOM |
| SpargeAttn top-k 0.25 | 193.498 | 713.819 | 3591.791 |

## Evaluation protocol

| Metric | Reference and calculation |
|---|---|
| KID and FID | Real COCO images. KID is the primary distribution metric, reported as mean ± SD over 100 subsets of 1,000 images. |
| CLIP | Image–caption cosine similarity with ViT-L/14 |
| LPIPS | Matched Full FLUX output, AlexNet at 512² |
| PSNR and SSIM | Matched Full FLUX output at native resolution |

**Training.** We trained rank-32 LoRA adapters on frozen FLUX.1-dev for 4 tiles / K1 and 16 tiles / K3. Each uses four sliding phases, reciprocal bridges and global text attention. At 2048² we initialized each run from the matching 1024² adapter. See the [training recipe](REPRODUCE.md#lora-training).

**Data.** Training and evaluation shared no COCO image IDs or identical captions. Of 2,048 evaluation captions, 20 matched text in an earlier diagnostic collection and one matched a separately recorded diagnostic caption ID.

**Baselines.** We screened three configurations per method on 32 development prompts at 1024². The lowest median generation time including VAE decoding determined the settings for both resolutions. CLEAR uses its official 1024² local16 checkpoint. SpargeAttn is training-free with top-k 0.25, INT8 Q/K and FP8 V.

[Project page](https://wenboluu.github.io/hilberta/) · [Reproduction guide](REPRODUCE.md) · [Aggregate results](../results/image_results.json)
