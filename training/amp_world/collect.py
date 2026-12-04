"""Create deterministic datasets on the native replay staircase. Run before experiment.py."""

import argparse
import json
from pathlib import Path
import numpy as np
from stair_rollout import rollout


def save(path, episode):
    arrays = {k: v for k, v in episode.items() if k not in ("metrics", "names")}
    np.savez_compressed(
        path, **arrays, metrics=json.dumps(episode["metrics"]), names=episode["names"]
    )


def read(path):
    with np.load(path) as d:
        return {
            k: (
                json.loads(str(d[k]))
                if k == "metrics"
                else d[k].tolist()
                if k == "names"
                else d[k]
            )
            for k in d
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    # Split by episode. Model selection does not use any of the final step heights.
    setups = [
        (0.13, 0.46, 0.08),
        (0.15, 0.55, 0.14),
        (0.16, 0.50, 0.12),
        (0.13, 0.54, 0.16),
        (0.15, 0.46, 0.10),
        (0.16, 0.56, 0.09),
        (0.15, 0.50, 0.00),
        (0.13, 0.50, 0.00),
        (0.16, 0.50, 0.00),
        (0.14, 0.48, 0.12),
        (0.155, 0.53, 0.08),
    ]
    for i, (rise, speed, noise) in enumerate(setups):
        split = "train" if i < 9 else "validation"
        ep = rollout(rise, speed, 10, seed=800 + i, noise=noise)
        save(args.directory / f"{split}-{i:02}.npz", ep)
        print(
            split,
            i,
            len(ep["x"]),
            ep["metrics"]["fallen"],
            ep["metrics"]["forward_m"],
            flush=True,
        )
