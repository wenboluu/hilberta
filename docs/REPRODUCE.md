# Reproducing the FLUX experiments

Install the [pinned environment](../README.md#quick-start), accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev) and run `hf auth login`.

## Prompt manifests

Download the [COCO 2017](https://cocodataset.org/#download) train/val annotations and validation images. Rebuild the original train and evaluation splits from the [ordered ID pairs](../hilberta/data/). Each split has 2,048 distinct images and one caption per image.

```bash
python -m hilberta.coco --annotations /path/to/annotations --val-images /path/to/val2017 \
  --output outputs/coco
```

This writes `train.jsonl`, `eval.jsonl` and RGB PNGs in `real/`. Omit `--val-images` for training only. For custom prompts, use a unique filename-safe ID per row as in the [examples](../configs/prompts.example.jsonl).

```json
{"id":"000001","prompt":"A small boat on a calm blue sea under a clear sky."}
```

## Teacher cache

Cache Full FLUX latent inputs and velocity targets for every denoising step. Each caption shares its text embeddings across seeds. At each resolution, both tile configurations use the same cache.

```bash
python -m hilberta.cache --prompts outputs/coco/train.jsonl --output cache/1024 \
  --resolution 1024 --seeds 2707 2708 --steps 28
```

For N workers, add `--shard i --shards N --device cuda:i` with a distinct zero-based index per worker. Share the manifest and output root. The trainer restores manifest order across shards before shuffling all 2,048 × 2 × 28 = 114,688 records.

Match the model revision, resolution, guidance (7.5) and step count between caching and training. The default revision is pinned in [runtime.py](../hilberta/runtime.py).

## LoRA training

Freeze BF16 FLUX.1-dev and train FP32 LoRA weights (rank and alpha 32, dropout 0) with Flex64 and gradient checkpointing. Minimize the mean squared error between the sparse model’s velocity and the cached teacher prediction.

Use AdamW with betas (0.9, 0.999), epsilon 1e-8, weight decay 1e-4 and gradient clipping at 1.0. Warm up linearly for 100 updates, then keep the learning rate constant.

| Resolution | Initialization | LR | Microbatch × GPUs × accumulation |
|---|---|---:|---:|
| 1024² | Base FLUX.1-dev | 5e-5 | 8 × 8 × 1 |
| 2048² | Matching 1024² adapter | 2e-5 | 4 × 8 × 2 |

One epoch at global batch 64 gives 1,792 updates. On eight GPUs, `--microbatch 1 --accum 8` reduces memory use at the same global batch.

```bash
torchrun --standalone --nproc_per_node=8 -m hilberta.train \
  --cache cache/1024 --config configs/flux_1024_t4k1.json \
  --microbatch 8 --accum 1 --output outputs/train-t4k1
```

For 2048², repeat the cache command with `--resolution 2048 --output cache/2048`. Start a fresh optimizer with the matching adapter.

```bash
torchrun --standalone --nproc_per_node=8 -m hilberta.train \
  --cache cache/2048 --config configs/flux_2048_t4k1.json \
  --init-adapter outputs/train-t4k1/adapter_step001792.pt \
  --microbatch 4 --accum 2 --output outputs/train-2048-t4k1
```

For 16 tiles, replace `t4k1` with `t16k3` in the [configurations](../configs/), adapter paths and output directories. Use a new output directory for each run.

- `metrics.jsonl` records loss, gradient norm and learning rate.
- `adapter_step*.pt` contains inference weights. The default save interval is 500 updates plus the final update.
- Add `--resume outputs/train-t4k1/last.pt` to the original 1024² command to restore the latest saved update, optimizer, adapter and RNG state. Keep the same world size, microbatch, accumulation, seed, model revision, configuration and cache. For a 2048² restart, replace `--init-adapter` with `--resume` and the corresponding `last.pt`.

## Evaluation

Generate Full FLUX once per resolution. Use the same prompts, seed, resolution and sampling settings for each adapter. The [1024² quality comparisons](RESULTS.md) use Flex64 with unmerged LoRA. The default paired Triton path merges LoRA and keeps the reordered layout throughout sampling.

```bash
python -m hilberta.generate --prompts outputs/coco/eval.jsonl --method full \
  --seed 2707 --output outputs/full-1024
python -m hilberta.generate --prompts outputs/coco/eval.jsonl --seed 2707 --backend flex \
  --adapter outputs/train-t4k1/adapter_step001792.pt --output outputs/hilberta
python -m hilberta.evaluate --images outputs/hilberta --teacher outputs/full-1024 \
  --real outputs/coco/real --prompts outputs/coco/eval.jsonl --output outputs/metrics.json
```

For 16 tiles, use `--tiles 16 --k 3` with the matching adapter. For 2048², set `--resolution 2048` for both methods and omit `--backend flex`. Use new output directories. KID uses 100 subsets of 1,000 images in manifest order with seed 2707. The JSON stores raw KID and the tables display KID × 1,000.

For the [gallery](https://wenboluu.github.io/hilberta/#gallery) transfer comparison, use `--resolution 2048 --transfer-1024` with the corresponding 1024² adapter and the default paired backend.

## Four-tile ablation

Reuse the 1024² teacher cache and Full FLUX images above. Each run trains a separate adapter from base FLUX. The [four masks](../hilberta/ablations.py) share the same order and sliding phases.

| `--ablation` | Cross-tile connections |
|---|---|
| `t4_base` | None |
| `t4_dir1` | Each boundary block selects one neighbor |
| `t4_rewire` | Reciprocal links shifted to non-neighbors with the same per-tile degrees |
| `t4_rec1` | Each selected neighbor also attends back (default K1) |

Set `variant` to each control in turn. The standard 1024² K1 run above already supplies `t4_rec1`. Generation with `--ablation` selects Flex64 and checks the adapter's mask hash.

```bash
variant=t4_rewire
torchrun --standalone --nproc_per_node=8 -m hilberta.train \
  --cache cache/1024 --config configs/flux_1024_t4k1.json --ablation "$variant" \
  --microbatch 8 --accum 1 --output "outputs/train-$variant"
python -m hilberta.generate --prompts outputs/coco/eval.jsonl --ablation "$variant" \
  --adapter "outputs/train-$variant/adapter_step001792.pt" --output "outputs/$variant"
python -m hilberta.evaluate --images "outputs/$variant" --teacher outputs/full-1024 \
  --real outputs/coco/real --prompts outputs/coco/eval.jsonl --output "outputs/$variant.json"
```

Run `python -m hilberta.compare outputs/t4_rewire.json outputs/metrics.json` for the equal-budget comparison. Positive gains favor the second run. The 95% intervals use 10,000 paired bootstrap samples over prompt IDs with seed 2707.

## Resident kernel benchmark

```bash
python -m hilberta.benchmark --resolution 1024 --tiles 4 --k 1 --output outputs/kernel-1024-t4.json
python -m hilberta.benchmark --resolution 2048 --tiles 16 --k 3 --output outputs/kernel-2048-t16.json
python -m hilberta.benchmark --resolution 4096 --tiles 16 --k 3 --output outputs/kernel-4096-t16.json
```

For each phase, the benchmark checks six query rows against masked SDPA using the same block plan. It times paired Triton and full Flash SDPA with resident synthetic BF16 Q/K/V, batch 1, 24 heads and head dimension 128. Setup and packing are excluded.

The output includes median, p10 and p90 after warm-up. The phase-weighted layer time uses the four phase frequencies across 57 transformer layers (15, 14, 14, 14).

## CPU tests

On a CPU-only machine, install the matching CPU wheels. The tests cover masks, token positions, layouts and scheduler outputs with small Diffusers models.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 python -m pytest tests -q
```
