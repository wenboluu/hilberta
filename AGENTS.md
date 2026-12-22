# Guide for reader agents

Follow the [README](README.md) for installation and the [reproduction guide](docs/REPRODUCE.md) for data, training and evaluation. Use `requirements-cu126.txt` as constraints. Each CLI supports `--help`.

## Implementation

| Task | Files |
|---|---|
| Composite Hilbert order, sliding and bridges | `hilberta/geometry.py`, `plan.py`, `bridge_k.py`, `ablations.py` |
| Four-tile controls, COCO manifests and paired comparisons | `ablations.py`, `coco.py`, `compare.py` |
| Paired Triton inference | `paired_kernel.py`, `paired_metadata.py`, `sparse_kernel.py` |
| FLUX integration and persistent layout | `flux_adapter.py`, `sampling_layout.py` |
| COCO splits, teacher caching and training | `coco.py`, `cache.py`, `flex_sparse.py`, `train.py`, `runtime.py` |
| Generation, evaluation and kernel timing | `generate.py`, `evaluate.py`, `benchmark.py` |

The default is FLUX.1-dev at 1024² with 4 tiles and reciprocal K1 bridges. Match the adapter to its [configuration](configs/). Use `--method full` for the baseline and `--allow-untrained` for a sparse smoke test.

- Preserve token identity and RoPE coordinates across permutations. Keep the four sliding phases and global text attention.
- K limits external blocks selected before reciprocal closure. Tile and bridge keys share one softmax per query.
- Training and [1024² ablations](docs/REPRODUCE.md#four-tile-ablation) use Flex64 with unmerged LoRA. Default inference merges LoRA and keeps the image layout across sampling.

## Running experiments

Use authorized devices and check available memory before GPU jobs. Authenticate with Hugging Face locally. Keep credentials, outputs, caches and checkpoints outside version control.

Use separate training and evaluation IDs. For comparisons, reuse the same evaluation prompts, initial latents and sampling settings. Follow the [metric definitions and timing boundaries](docs/RESULTS.md) and record hardware, dtype, batch size, resolution and warm-up.

## Checks

```bash
python -m pip install -c requirements-cu126.txt -e '.[dev]'
python -m pip check
ruff check hilberta tests
ruff format --check hilberta tests
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 python -m pytest tests -q
```

Check links and assets for documentation edits. For kernel edits, check numerical agreement on the target GPU before timing. For layout or sampling edits, also compare model outputs and sampling trajectories.
