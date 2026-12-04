"""Paired replay of middle-height first placements and passage on identical layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from functools import lru_cache

from courses import make_bars
from footfall import FootfallProbe, first_placement
from simulator import run


@lru_cache(2)
def policy(path):
    import torch
    from model import load_policy

    torch.set_num_threads(1)
    return load_policy(path)


def assess(job):
    path, seed, heights = job
    c = make_bars(seed, heights)
    net = policy(path)
    probe = FootfallProbe(c, "learned", net)
    metrics, _ = run(c, "learned", net, controller=probe)
    return dict(
        seed=seed,
        heights=heights,
        passed=metrics["passed_bars"],
        clean=metrics["clean_bars"],
        fallen=metrics["fallen"],
        finished=metrics["success"],
        middle=[
            dict(
                bar=b.name,
                passed=m["passed"],
                clean=m["clean"],
                passed_at_s=m["passed_at_s"],
                **first_placement(probe.trace, b),
            )
            for b, m in zip(c.boxes, metrics["bars"])
            if 0.10 <= b.top < 0.20
        ],
    )


def summarize(rows):
    mids = [m for row in rows for m in row["middle"]]
    return dict(
        placed=sum(m["placed"] for m in mids),
        tried=sum(m["attempted"] for m in mids),
        scheduled=len(mids),
        mid_pass=sum(m["passed"] for m in mids),
        passed=sum(r["passed"] for r in rows),
        clean=sum(r["clean"] for r in rows),
        finished=sum(r["finished"] for r in rows),
        falls=sum(r["fallen"] for r in rows),
    )


def layouts(split):
    if split == "demo":
        return [(23, [5, 21, 14])]
    seeds = range(32510, 32518) if split == "dev" else range(42770, 42786)
    return [
        (s, [[12], [14], [16], [18], [5, 21, 14], [22, 13], [4, 17], [21, 15]][i % 8])
        for i, s in enumerate(seeds)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("policies", nargs="+", type=Path)
    p.add_argument("--split", choices=["demo", "dev", "holdout"], required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    cases = layouts(a.split)
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [(path, s, h) for path in a.policies for s, h in cases]
        records = list(pool.map(assess, jobs))
    data = {}
    for i, path in enumerate(a.policies):
        rows = records[i * len(cases) : (i + 1) * len(cases)]
        key = str(path)
        data[key] = dict(summary=summarize(rows), episodes=rows)
        print(key, data[key]["summary"], flush=True)
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
