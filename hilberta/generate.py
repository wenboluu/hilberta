"""Generate matched-seed images using full or HilbertA attention."""

import argparse, contextlib, json
from pathlib import Path
import torch
from diffusers import FluxPipeline
from diffusers.models.attention_dispatch import attention_backend
from .runtime import MODEL, REVISION, load_adapter, prompts
from .ablations import ABLATIONS, check_adapter, experiment_plan
from .flex_sparse import flex_plan_attention
from .sampling_layout import sample_flux_persistent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--prompts", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter")
    p.add_argument("--transfer-1024", action="store_true", help="Use a 1024² adapter at 2048²")
    p.add_argument("--method", choices=["full", "hilberta"], default="hilberta")
    p.add_argument("--ablation", choices=ABLATIONS, help="1024² four-tile control, implies Flex64")
    p.add_argument("--backend", choices=["paired", "flex"], help="Sparse backend (default paired)")
    p.add_argument("--resolution", type=int, choices=[1024, 2048, 4096], default=1024)
    p.add_argument("--tiles", type=int, choices=[4, 16], default=4)
    p.add_argument("--k", type=int, choices=[1, 3], default=1)
    p.add_argument("--seed", type=int, default=2707)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--allow-untrained", action="store_true")
    a = p.parse_args()
    if a.method == "hilberta" and not a.adapter and not a.allow_untrained:
        p.error("Provide --adapter for trained inference or --allow-untrained for a smoke test.")
    if a.method == "full" and (a.adapter or a.ablation or a.backend):
        p.error("Full reference requires no adapter, ablation or sparse backend")
    if a.ablation and a.backend == "paired":
        p.error("Bridge controls use --backend flex")
    if a.transfer_1024 and (
        not a.adapter or a.resolution != 2048 or a.backend == "flex" or a.ablation
    ):
        p.error("--transfer-1024 requires an adapter and paired inference at --resolution 2048")
    if a.method == "hilberta":
        plan, topology = experiment_plan(a.tiles, a.k, a.resolution, a.ablation)
        a.backend = a.backend or ("flex" if a.ablation else "paired")
    rows = prompts(a.prompts)
    torch.cuda.set_device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    a.output.mkdir(parents=True, exist_ok=False)
    pipe = FluxPipeline.from_pretrained(
        a.model, revision=a.revision, torch_dtype=torch.bfloat16
    ).to(a.device)
    pipe.transformer.requires_grad_(False)
    pipe.vae.enable_tiling()
    if a.adapter:
        ck = load_adapter(pipe.transformer, a.adapter)
        expected = topology
        if a.transfer_1024:
            _, expected = experiment_plan(a.tiles, a.k, 1024)
        check_adapter(ck.get("config", {}), expected)
        del ck
        if a.backend == "paired":
            pipe.transformer.fuse_lora()
            pipe.transformer.unload_lora()
            pipe.transformer.to(dtype=torch.bfloat16)
    if a.method == "full":
        context = attention_backend("_native_flash")
    elif a.backend == "flex":
        context = flex_plan_attention(pipe.transformer, plan, 64)
    else:
        context = contextlib.nullcontext()
    with torch.inference_mode(), context:
        for row in rows:
            kwargs = dict(
                prompt=row["prompt"],
                height=a.resolution,
                width=a.resolution,
                num_inference_steps=a.steps,
                guidance_scale=7.5,
                max_sequence_length=512,
                generator=torch.Generator(device=a.device).manual_seed(a.seed),
            )
            if a.backend == "paired":
                result, _ = sample_flux_persistent(
                    pipe,
                    plan,
                    backend="paired",
                    kernel_options=dict(global_strategy="triton", num_warps=8, num_stages=2),
                    **kwargs,
                )
            else:
                result = pipe(**kwargs)
            result.images[0].save(a.output / (str(row["id"]) + ".png"))
    protocol = dict(vars(a), vae_tiling=True, topology=topology if a.method == "hilberta" else None)
    (a.output / "protocol.json").write_text(json.dumps(protocol, default=str, indent=2))


if __name__ == "__main__":
    main()
