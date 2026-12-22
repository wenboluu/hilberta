<h1 align="center">HilbertA</h1>

<p align="center">
  <strong>Hilbert-Curve–Aligned Sparse Attention for 2D Structured Data</strong><br>
  Shaoyi Zheng<sup>*</sup> · Wenbo Lu<sup>*</sup> · Yuxuan Xia · Shenji Wan<br>
  <a href="https://www.nyu.edu/"><img src="website/assets/nyu.png" alt="" width="16" height="16" align="absmiddle"> New York University</a> · <sup>*</sup>Co-first authors · <em>ICML 2026</em>
</p>

<p align="center">
  <a href="https://wenboluu.github.io/hilberta/"><img alt="Project page and results" src="https://img.shields.io/badge/Project-Page-426488?style=flat-square&amp;logo=githubpages"></a>
  <a href="https://proceedings.mlr.press/v306/zheng26m.html"><img alt="ICML 2026 paper (PMLR)" src="https://img.shields.io/badge/Paper-ICML%202026-335C67?style=flat-square"></a>
  <a href="https://arxiv.org/abs/2509.26538"><img alt="arXiv: earlier diffusion preprint" src="https://img.shields.io/badge/arXiv-Earlier%20Preprint-B31B1B?style=flat-square&amp;logo=arxiv"></a>
  <a href="https://huggingface.co/black-forest-labs/FLUX.1-dev"><img alt="Hugging Face: FLUX.1-dev base model" src="https://img.shields.io/badge/Hugging%20Face-Base%20Model-5B7083?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD21E"></a>
  <a href="#citation"><img alt="Copy the BibTeX citation" src="https://img.shields.io/badge/Cite-BibTeX-59636E?style=flat-square"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="docs/REPRODUCE.md">Training &amp; evaluation</a> · <a href="docs/RESULTS.md">Results</a> · <a href="AGENTS.md">Agent guide</a>
</p>

[![HilbertA pipeline: reorder image tokens, partition into tiles, and slide the tile boundaries.](docs/assets/hilberta-pipeline.png)](docs/assets/hilberta-pipeline.pdf)

HilbertA groups image patches into contiguous attention tiles along a Hilbert curve. Sliding the tiles changes which patches can interact. **Reciprocal bridges** give neighboring blocks on opposite sides of a tile boundary direct, two-way attention.

The FLUX.1-dev implementation uses FlexAttention for training and a paired Triton kernel for inference. It keeps tokens in Hilbert order across all sampling steps.

| FLUX.1-dev at 2048² | 28-step denoising ↓ | Speedup ↑ | LPIPS vs. Full ↓ |
|---|---:|---:|---:|
| Full attention | 31.90 s | 1.00× | — |
| **HilbertA · 4 tiles / K1 (default)** | 19.83 s | 1.61× | **0.3759** |
| HilbertA · 16 tiles / K3 | **17.65 s** | **1.81×** | 0.4221 |

LPIPS uses 2,048 matched COCO prompts and 2048² adapters. Timings predate 2048² fine-tuning and use one H100, batch 1, cached text and no VAE decoding. [All results](docs/RESULTS.md) · [Bridge comparison](https://wenboluu.github.io/hilberta/#ablation)

## Quick start

Linux · Python 3.10 · NVIDIA GPU with BF16 support · CUDA 12.6-compatible driver.

```bash
git clone https://github.com/wenboluu/hilberta.git
cd hilberta
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -c requirements-cu126.txt -e '.[test,eval]'

# Check the default attention kernel without downloading model weights.
python -m hilberta.benchmark --output outputs/kernel.json
```

## Generate

Accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev) and run `hf auth login`. Trained LoRA weights are pending release.

```bash
# Untrained smoke test
python -m hilberta.generate --allow-untrained \
  --prompts configs/prompts.example.jsonl --output outputs/smoke

# Full attention baseline, same prompts and seed
python -m hilberta.generate --method full \
  --prompts configs/prompts.example.jsonl --output outputs/full
```

For trained inference, replace `--allow-untrained` with `--adapter path/to/adapter.pt` and use a new output directory. The default is **1024², 4 tiles, K1**. Match `--tiles 16 --k 3` or `--resolution 2048` to your adapter.

[Reproduce training and evaluation](docs/REPRODUCE.md) · [Run the four-tile ablation](docs/REPRODUCE.md#four-tile-ablation)

## Citation

```bibtex
@inproceedings{pmlr-v306-zheng26m,
  title     = {{HilbertA}: {Hilbert-Curve–Aligned} Sparse Attention for {2D} Structured Data},
  author    = {Zheng, Shaoyi and Lu, Wenbo and Xia, Yuxuan and Wan, Shenji},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {163439--163462},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/zheng26m.html}
}
```

## License

The code uses the [MIT license](LICENSE). See [third-party notices](docs/THIRD_PARTY.md) for models, datasets, dependencies and figures.
