"""Compare two hilberta.evaluate outputs on matched prompts. Positive gain favors the candidate."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired(control, candidate):
    def aligned(rows):
        ids = [str(row["id"]) for row in rows]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Expected nonempty, unique prompt IDs")
        return dict(zip(ids, rows))

    a, b = aligned(control), aligned(candidate)
    if a.keys() != b.keys():
        raise ValueError("The evaluation prompt IDs differ")
    keys = ("lpips", "psnr", "ssim", "clip")
    ids = sorted(a)
    delta = np.array([[(a[i][k], b[i][k]) for k in keys] for i in ids], dtype=np.float64)
    if not np.isfinite(delta).all():
        raise ValueError("Paired intervals require finite metrics for every prompt")
    gains = (delta[:, :, 1] - delta[:, :, 0]) * [-1, 1, 1, 1]
    rng = np.random.default_rng(2707)
    draws = []
    for _ in range(100):
        idx = rng.integers(0, len(ids), size=(100, len(ids)))
        draws.append(gains[idx].mean(axis=1))
    bounds = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return {
        key: dict(
            gain=float(gains[:, i].mean()),
            ci95=bounds[:, i].tolist(),
            wins=int((gains[:, i] > 0).sum()),
            n=len(ids),
        )
        for i, key in enumerate(keys)
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    inputs = [json.loads(path.read_text())["per_image"] for path in [args.control, args.candidate]]
    print(json.dumps(paired(*inputs), indent=2))


if __name__ == "__main__":
    main()
