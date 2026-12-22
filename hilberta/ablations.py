"""Four controlled bridge topologies for FLUX at 1024²."""

from dataclasses import replace
from hashlib import sha256

import torch

from .bridge_k import bridge_k_plan
from .plan import build_plan

ABLATIONS = ("t4_base", "t4_dir1", "t4_rewire", "t4_rec1")


def _rewire(plan):
    """Shift reciprocal partners within each tile pair, preserving every per-tile degree."""
    # In this layout each consecutive block is one 8 x 8 image patch.
    g = plan.text_tokens // plan.block_size
    ids = torch.arange(64)
    r = plan.image_order.view(64, 64)[:, 0]
    xy = torch.stack((r // 512, (r % 64) // 8), dim=1)
    neighbors = (xy[:, None] - xy[None, :]).abs().sum(-1) == 1
    phases = []
    for i, phase in enumerate(plan.phases):
        tile = ((ids - phase.offset // 64) % 64) // 16
        base = tile[:, None] == tile
        orig = plan.block_adjacency(i)[g:, g:] & ~base
        ext = torch.zeros_like(orig)
        for a in range(4):
            for b in range(a + 1, 4):
                u, v = (orig & (tile[:, None] == a) & (tile[None, :] == b)).nonzero(as_tuple=True)
                if not len(u):
                    continue
                # First cyclic shift with unique edges and no shared spatial sides.
                for shift in range(1, len(u)):
                    w = v.roll(-shift)
                    if len((u * 64 + w).unique()) == len(u) and not neighbors[u, w].any():
                        ext[u, w] = ext[w, u] = True
                        break
                else:
                    raise ValueError("No valid shift for this tile pair")
        rows = [torch.cat((torch.arange(g), row.nonzero().flatten() + g)) for row in base | ext]
        partners = [row.nonzero().flatten() for row in ext]
        phases.append(
            replace(
                phase,
                kv_indices=torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).int(),
                bridge_original_blocks=torch.nn.utils.rnn.pad_sequence(
                    partners, batch_first=True, padding_value=-1
                ),
            )
        )
    return replace(plan, phases=tuple(phases))


def experiment_plan(tiles, k, resolution, ablation=None):
    """Return the attention plan and the topology fields saved with its adapter."""
    if ablation is not None and (
        ablation not in ABLATIONS or (tiles, k, resolution) != (4, 1, 1024)
    ):
        raise ValueError("Ablations require the 1024² four-tile K1 configuration")
    if ablation in ("t4_base", "t4_dir1"):
        plan = build_plan(4, shared=False, bridge=ablation == "t4_dir1")
    else:
        plan = bridge_k_plan(tiles, k, False, grid_size=resolution // 16)
        if ablation == "t4_rewire":
            plan = _rewire(plan)
    cfg = dict(tiles=tiles, bridge_k=0 if ablation == "t4_base" else k, resolution=resolution)
    if ablation:
        cfg["ablation"] = ablation
    if (tiles, k, resolution) == (4, 1, 1024):
        # SHA-256 over four boolean masks in raster order, excluding the text prefix.
        block = (plan.text_tokens + plan.inverse_image_order) // plan.block_size
        digest = sha256()
        for i in range(4):
            mask = plan.block_adjacency(i).index_select(0, block).index_select(1, block)
            digest.update(mask.numpy())
        cfg["image_mask_sha256"] = digest.hexdigest()
    return plan, cfg


def check_adapter(cfg, expected):
    """The original four-tile reciprocal adapter predates the t4_rec1 label."""
    if cfg.get("shared") or (cfg.get("ablation") or "t4_rec1") != (
        expected.get("ablation") or "t4_rec1"
    ):
        raise ValueError("Adapter topology mismatch")
    for key in ("tiles", "bridge_k", "resolution", "image_mask_sha256"):
        if key in expected and key in cfg and cfg[key] != expected[key]:
            raise ValueError(f"Adapter {key} mismatch")
    if expected.get("ablation") and "image_mask_sha256" not in cfg:
        raise ValueError("Ablation adapters require a recorded mask hash")
