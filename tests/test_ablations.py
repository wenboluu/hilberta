"""Published masks, bridge controls and compatibility with the reciprocal checkpoint."""

import hashlib

import pytest
import torch

from hilberta.ablations import check_adapter, experiment_plan

# SHA-256 of the four 4096 x 4096 boolean image masks in raster order.
EXPECTED = {
    "t4_base": ("0db9eb5b6b68692f945f672e2a62824bea1e68e367bf379da1134b4da9cc4b00", [0, 0, 0, 0]),
    "t4_dir1": (
        "ec0d67c0dcf8bd424f1c34428b430d51ef7d615ac36b18554c22eac07ad059eb",
        [28, 38, 36, 38],
    ),
    "t4_rewire": (
        "73372a888aa00dac09cead04a4b71cad5ff0f93a1e18ff439a5fe2e6aca2054b",
        [30, 48, 40, 48],
    ),
    "t4_rec1": (
        "04864d8e08df1c8fc11e19de7349f2fb6bff1a82f257bbdda81ca32e8614ec9c",
        [30, 48, 40, 48],
    ),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_masks(name):
    plan, cfg = experiment_plan(4, 1, 1024, name)
    digest, counts = hashlib.sha256(), []
    assert [phase.offset for phase in plan.phases] == [0, 256, 512, 768]
    for i in range(4):
        mask = plan.dense_mask(i)
        assert mask[:512].all() and mask[:, :512].all()
        inv = plan.inverse_image_order
        img = mask[512:, 512:].index_select(0, inv).index_select(1, inv)
        digest.update(img.numpy())
        adj = plan.block_adjacency(i)[8:, 8:]
        assert torch.equal(adj, adj.T) == (name != "t4_dir1")
        counts.append(int(adj.sum()) - 64 * 16)
    assert (digest.hexdigest(), counts) == EXPECTED[name]
    assert digest.hexdigest() == cfg["image_mask_sha256"]


def test_rewire_preserves_per_tile_degrees():
    rec, _ = experiment_plan(4, 1, 1024, "t4_rec1")
    rew, _ = experiment_plan(4, 1, 1024, "t4_rewire")
    base, _ = experiment_plan(4, 1, 1024, "t4_base")
    for i, p in enumerate(rec.phases):
        tile = ((torch.arange(64) - p.offset // 64) % 64) // 16
        a, b, c = [plan.block_adjacency(i)[8:, 8:] for plan in (rec, rew, base)]
        assert torch.equal(a & b, c)
        for t in range(4):
            assert torch.equal(a[:, tile == t].sum(1), b[:, tile == t].sum(1))
        # No external 4-neighbor image edges survive the shift.
        block = (rew.inverse_image_order // 64).view(64, 64)
        for grid in (block, block.T):
            assert not (b & ~c)[grid[:-1], grid[1:]].any()


def test_adapter_compatibility():
    _, standard = experiment_plan(4, 1, 1024)
    _, rec = experiment_plan(4, 1, 1024, "t4_rec1")
    check_adapter(standard, rec)
    check_adapter(rec, standard)
    for cfg in (
        dict(rec, ablation="t4_rewire"),
        dict(rec, image_mask_sha256="bad"),
        dict(rec, tiles=16),
    ):
        with pytest.raises(ValueError):
            check_adapter(cfg, standard)
    with pytest.raises(ValueError):
        experiment_plan(16, 3, 1024, "t4_rewire")


def test_paired_prompt_order_and_directions():
    from hilberta.compare import paired

    a = [dict(id=i, lpips=i, psnr=i, ssim=i, clip=i) for i in [1, 2]]
    b = [dict(r, lpips=r["lpips"] - 1, psnr=r["psnr"] + 1) for r in reversed(a)]
    result = paired(a, b)
    for key in ["lpips", "psnr"]:
        assert result[key] == dict(gain=1.0, ci95=[1.0, 1.0], wins=2, n=2)
    assert result["clip"]["wins"] == 0
    for invalid in [b[:1], b + b, [dict(r, psnr=None) for r in b]]:
        with pytest.raises(ValueError):
            paired(a, invalid)
