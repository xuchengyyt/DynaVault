"""Sample complete episodes; split by layout seed so adjacent frames never leak."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from courses import KINDS, make_course


def sample(job):
    from simulator import run

    out, kind, seed, split = job
    path = out / f"{split}-{kind}-{seed}.npz"
    if path.exists():
        return path.name
    mode = "baseline" if split == "train" and seed % 4 == 0 else "teacher"
    metrics, data = run(
        make_course(kind, seed),
        mode,
        collect=True,
        noise=0.035 if split == "train" else 0.0,
        seed=seed,
        height_margin=0.,
    )
    np.savez_compressed(path, **data, metrics=json.dumps(metrics))
    return (path.name, len(data["a"]), metrics["success"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    jobs = [
        (args.output, k, 1000 + 23 * i + j, "train")
        for i, k in enumerate(KINDS)
        for j in range(5)
    ]
    jobs += [(args.output, k, 2000 + i, "valid") for i, k in enumerate(KINDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        for item in pool.map(sample, jobs):
            print(item, flush=True)
