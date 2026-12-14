# FLUX.1-dev results

We compared five methods on 2,048 COCO validation prompts with matched initial latents, seed 2707, 28 steps, guidance 7.5 and up to 512 text tokens.

All timings use one H100 80 GB at batch 1 after warm-up and compilation. Denoising uses cached text and excludes VAE decoding and file writing. Speedup is relative to Full FLUX at the same resolution.

## 1024 × 1024

HilbertA uses Flex64 for image quality and paired Triton with merged BF16 LoRA for denoising time.

| Method | FID ↓ | KID ×10³ ↓ (mean ± std) | CLIP ↑ | LPIPS ↓ | PSNR ↑ (dB) | SSIM ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Full FLUX | 49.93 | 10.78 ± 0.82 | 0.2612 | — | — | — |
| HilbertA 4-tile K1 | 50.28 | 11.26 ± 0.88 | 0.2611 | 0.376 | 15.63 | 0.665 |
| HilbertA 16-tile K3 | 49.79 | 10.66 ± 0.89 | 0.2610 | 0.414 | 15.09 | 0.645 |
| CLEAR local16 | 49.99 | 10.10 ± 0.88 | 0.2608 | 0.476 | 13.83 | 0.604 |
| SpargeAttn top-k 0.25 | 53.68 | 9.26 ± 0.48 | 0.2466 | 0.602 | 12.35 | 0.540 |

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
| HilbertA 4-tile K1 | 53.17 | 12.45 ± 0.80 | 0.2592 | 0.376 | 15.11 | 0.742 |
| HilbertA 16-tile K3 | 52.54 | 12.08 ± 0.84 | 0.2601 | 0.422 | 14.39 | 0.724 |
| CLEAR local16 | 57.23 | 9.24 ± 0.49 | 0.2491 | 0.629 | 11.14 | 0.595 |
| SpargeAttn top-k 0.25 | 54.14 | 10.55 ± 0.51 | 0.2577 | 0.542 | 12.33 | 0.640 |

### 28-step denoising

| Method | Seconds / image ↓ | Speedup ↑ |
|---|---:|---:|
| Full FLUX | 31.90 | 1.00× |
| HilbertA 4-tile K1 | 19.83 | 1.61× |
| HilbertA 16-tile K3 | 17.65 | 1.81× |
| CLEAR local16 | 21.60 | 1.48× |
| SpargeAttn top-k 0.25 | 20.11 | 1.59× |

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
