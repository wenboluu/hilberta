# Reproducing the FLUX experiments

Install the [pinned environment](../README.md#quick-start), accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev) and run `hf auth login`.

**Release status.** The commands below run new experiments. The original prompt manifests and trained adapters are not bundled. Full-run parity with the [reported experiments](RESULTS.md) remains unverified.

## Prompt manifests

Prepare `data/train.jsonl` and `data/eval.jsonl` before generating images. Use one caption per COCO image, disjoint train and validation image IDs, and a unique filename-safe `id` per row.

```json
{"id":"000001","prompt":"A small boat on a calm blue sea under a clear sky."}
```

The reported runs used 2,048 COCO train captions and 2,048 validation captions. Use [example prompts](../configs/prompts.example.jsonl) for a smoke test.

## Teacher cache

Cache Full FLUX latent inputs and velocity targets for every denoising step. Each caption shares its text embeddings across seeds. At each resolution, both tile configurations use the same cache.

```bash
python -m hilberta.cache --prompts data/train.jsonl --output cache/1024 \
  --resolution 1024 --seeds 2707 2708 --steps 28
```

For N workers, add `--shard i --shards N --device cuda:i` with a distinct zero-based index per worker. Share the manifest, output root and other options. Use a fresh shard directory for each retry. Verify that every shard contains `index.json` and `protocol.json` and that the total is 2,048 × 2 × 28 = 114,688 records.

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

Generate both sets with the same prompts, seed, resolution and sampling settings. Prepare matching real COCO images as RGB PNGs in `data/coco-val-png`. All three directories must contain the same `<id>.png` filenames.

```bash
python -m hilberta.generate --prompts data/eval.jsonl --method full \
  --seed 2707 --output outputs/full
python -m hilberta.generate --prompts data/eval.jsonl --seed 2707 \
  --adapter outputs/train-t4k1/adapter_step001792.pt --output outputs/hilberta
python -m hilberta.evaluate --images outputs/hilberta --teacher outputs/full \
  --real data/coco-val-png --prompts data/eval.jsonl --output outputs/metrics.json
```

The generation CLI uses paired Triton for sparse inference. The [results](RESULTS.md) specify the backend used for each published comparison. KID uses 100 subsets of 1,000 images and seed 2707. The JSON stores raw KID and the tables display KID × 1,000.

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
