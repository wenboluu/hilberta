# Third-party notices

The repository's MIT license applies to its own code. It does not replace the license or terms of third-party software, models, datasets, or checkpoints.

- PyTorch, Triton, Hugging Face Diffusers/Transformers/PEFT/Accelerate, torch-fidelity and LPIPS retain their respective upstream licenses. Dependencies are installed separately; their distributions contain their notices.
- FLUX.1-dev weights are distributed by Black Forest Labs under their model terms. Users must obtain access and comply with those terms. No base weights are included.
- The [COCO splits](../hilberta/data/) contain numeric image and caption IDs only. Obtain the captions and images from [COCO](https://cocodataset.org/#download) under their respective terms.
- The [comparison gallery](../website/assets/gallery/) shows generated outputs for ten COCO captions. All image metrics use the original outputs before WebP compression.
- CLEAR and SpargeAttn are comparison methods, not bundled implementations. Their code and checkpoints remain subject to their upstream licenses.
- LoRA adapters will ship with their own terms. The FLUX.1-dev terms govern access to the base model.

Preserve original copyright and license notices when copying or modifying upstream source code.

- `docs/assets/hilberta-pipeline.pdf` reproduces the authors’ pipeline figure; the PNG is a direct rendering. The repository code license does not change rights to the paper figure or its embedded image.
- The website bundles the Inter Latin variable font under the [SIL Open Font License 1.1](../website/assets/inter-LICENSE.txt). The macaw illustration was generated for the method diagram.
- The [HilbertA paper](https://proceedings.mlr.press/v306/zheng26m.html) by Shaoyi Zheng, Wenbo Lu, Yuxuan Xia and Shenji Wan (ICML 2026) is the source of the unmodified Figure 11 panels in `website/assets/sliding/`. The paper’s terms apply to those images.
- The interactive GPU illustration uses a subset of [Anatomy](https://github.com/wheresryan22/anatomy) by Ryan. Its MIT notice is included in [iso-kit.js](../website/assets/iso-kit.js).
- The [torch icon](https://engineering.nyu.edu/themes/custom/tandon/images/favicon/favicon-32x32.png) identifies the authors’ affiliation. The mark belongs to New York University.
