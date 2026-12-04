"""Collect disjoint training and validation trajectories from isolated and chained bars."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache
import numpy as np
from courses import make_bars


@lru_cache(maxsize=1)
def parent():
    import torch
    from model import load_policy
    from simulator import HERE

    torch.set_num_threads(1)
    return load_policy(HERE / "results/policy.pt")


def sample(job):
    from simulator import run

    out, seed, group, split, chain = job
    rng = np.random.default_rng(seed)
    h = float(rng.uniform(max(0.6, 10 * group + 0.05), 10 * (group + 1) - 0.05))
    heights = (
        [h]
        if not chain
        else [h, float(rng.uniform(1, 29.9)), float(rng.uniform(1, 29.9))]
    )
    course = make_bars(seed, heights)
    cm, e = run(
        course,
        "learned",
        parent(),
        collect=True,
        noise=0.035 if split == "train" else 0.0,
        seed=seed,
    )
    file = out / f"{split}-{seed}.npz"
    np.savez_compressed(file, **e)
    return seed, len(e["x"]), cm["passed_bars"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (a.out, 12000 + 100 * g + i, g, "train", i >= 7)
        for g in range(3)
        for i in range(10)
    ]
    jobs += [
        (a.out, 13000 + 100 * g + i, g, "valid", i == 1)
        for g in range(3)
        for i in range(2)
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(sample, jobs):
            print(r, flush=True)
