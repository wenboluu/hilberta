import json
import torch
from hilberta.runtime import prompts, atomic_save
from hilberta.train import Records, epoch_order
from hilberta.evaluate import ssim


def test_records_and_epoch_coverage(tmp_path):
    shard = tmp_path / "shard-000"
    shard.mkdir()
    protocol = {
        "resolution": 1024,
        "model": "test",
        "revision": "fixed",
        "steps": 28,
        "guidance": 7.5,
    }
    (shard / "protocol.json").write_text(json.dumps(protocol))
    atomic_save({"prompt_embeds": torch.zeros(1, 2, 3)}, shard / "text.pt")
    records = [
        {"step": i, "x_t": torch.full((1, 2, 3), float(i)), "v": torch.zeros(1, 2, 3)}
        for i in range(4)
    ]
    atomic_save({"text_file": "text.pt", "records": records}, shard / "trajectory.pt")
    (shard / "index.json").write_text(
        json.dumps([{"file": "trajectory.pt", "step": i} for i in range(4)])
    )
    data = Records(tmp_path)
    assert len(data) == 4
    assert data.get(3)[0]["step"] == 3
    assert data.get(0)[0]["x_t"].sum() == 0
    order = epoch_order(32, 2707, 0)
    assert sorted(order) == list(range(32))
    assert order == epoch_order(32, 2707, 0)
    assert order != epoch_order(32, 2707, 1)


def test_manifest_rejects_duplicate_and_unsafe_ids(tmp_path):
    import pytest

    path = tmp_path / "manifest.jsonl"
    for ids in [["a", "a"], ["../x"]]:
        path.write_text("\n".join(json.dumps({"id": i, "prompt": "A scene"}) for i in ids))
        with pytest.raises(ValueError):
            prompts(path)


def test_ssim_identical():
    torch.manual_seed(1)
    x = torch.rand(1, 3, 24, 24)
    assert torch.allclose(ssim(x, x), torch.tensor(1.0))


def test_shard_order_and_coverage(tmp_path):
    import pytest

    protocol = dict(shards=2, prompt_count=3, seeds=[2707, 2708], steps=2)
    for i in range(2):
        shard = tmp_path / f"shard-{i:03d}"
        shard.mkdir()
        (shard / "protocol.json").write_text(json.dumps(protocol))
        rows = [
            dict(file=f"trajectory-{j // 2}.pt", step=j % 2, index=j)
            for j in range(12)
            if (j // 4) % 2 == i
        ]
        (shard / "index.json").write_text(json.dumps(rows))
        if i == 0:
            with pytest.raises(ValueError, match="Incomplete"):
                Records(tmp_path)
    data = Records(tmp_path)
    assert [(p.name, step) for p, step in data.entries] == [
        (f"trajectory-{j // 2}.pt", j % 2) for j in range(12)
    ]
    rows[-1] = rows[0]
    (shard / "index.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="duplicated"):
        Records(tmp_path)


def test_coco_manifest_order(tmp_path):
    import pytest
    from PIL import Image
    from hilberta.coco import select
    from hilberta.evaluate import ManifestImages

    ids = tmp_path / "ids.csv"
    ids.write_text("image_id,caption_id\n32,7\n1,2\n")
    annotations = tmp_path / "captions.json"
    annotations.write_text(
        json.dumps(
            dict(
                annotations=[
                    dict(id=2, image_id=1, caption="A coat"),
                    dict(id=7, image_id=32, caption="A cat "),
                ]
            )
        )
    )
    rows = select(annotations, ids, "evaluation")
    assert [r["prompt"] for r in rows] == ["A cat ", "A coat"]
    for r in rows:
        Image.new("RGB", (r["image_id"], 7)).save(tmp_path / f"{r['id']}.png")
    ds = ManifestImages(tmp_path, rows)
    assert len(ds) == 2 and ds[0].shape == (3, 7, 32) and ds[1].shape == (3, 7, 1)
    ids.write_text("image_id,caption_id\n1,7\n")
    with pytest.raises(ValueError, match="Missing COCO pair"):
        select(annotations, ids, "evaluation")


def test_flex64_backward_uses_valid_tiles(monkeypatch):
    from torch._inductor.choices import InductorChoices
    from torch._inductor.template_heuristics.triton import FlexConfig
    from hilberta.train import flex64_backward

    hopper = FlexConfig(64, 128, 3, 8)
    monkeypatch.setattr(InductorChoices, "get_flex_attention_bwd_configs", lambda self: [hopper])
    choices = InductorChoices()
    with flex64_backward():
        assert choices.get_flex_attention_bwd_configs() == [FlexConfig(64, 64, 2, 4)]
    assert choices.get_flex_attention_bwd_configs() == [hopper]
