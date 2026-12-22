"""Rebuild the two FLUX prompt manifests from COCO 2017 captions."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image


def select(annotations, ids, split):
    """Match both IDs in the original sampling order. Preserve the caption verbatim."""
    with ids.open() as f:
        pairs = [(int(r["image_id"]), int(r["caption_id"])) for r in csv.DictReader(f)]
    if len({i for i, _ in pairs}) != len(pairs):
        raise ValueError(f"Duplicate image in {ids}")
    wanted = {c for _, c in pairs}
    captions = {
        r["id"]: r for r in json.loads(annotations.read_text())["annotations"] if r["id"] in wanted
    }
    rows = []
    for image_id, caption_id in pairs:
        caption = captions.get(caption_id)
        if caption is None or caption["image_id"] != image_id:
            raise ValueError(f"Missing COCO pair ({image_id}, {caption_id}) in {annotations}")
        rows.append(
            dict(
                id=f"coco_{split}_{caption_id}",
                image_id=image_id,
                caption_id=caption_id,
                prompt=caption["caption"],
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--val-images", type=Path, help="Convert the selected val2017 JPEGs to RGB PNGs")
    a = p.parse_args()
    data = Path(__file__).resolve().parent / "data"
    train = select(a.annotations / "captions_train2017.json", data / "coco_train.csv", "train")
    val = select(a.annotations / "captions_val2017.json", data / "coco_eval.csv", "evaluation")
    if len(train) != 2048 or len(val) != 2048 or len({r["image_id"] for r in train + val}) != 4096:
        raise ValueError("Expected two disjoint sets of 2,048 images")
    a.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("train", train), ("eval", val)):
        (a.output / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if a.val_images:
        real = a.output / "real"
        real.mkdir()
        for r in val:
            with Image.open(a.val_images / f"{r['image_id']:012d}.jpg") as image:
                image.convert("RGB").save(real / f"{r['id']}.png")


if __name__ == "__main__":
    main()
