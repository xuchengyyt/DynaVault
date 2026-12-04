"""Imitate an anticipatory router on the world-trained controller's own observations."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from courses import KINDS, make_course
from model import load_policy, save_policy
from warmstart import data


@lru_cache(maxsize=1)
def cached(path):
    torch.set_num_threads(1)
    return load_policy(path)


def collect(job):
    from simulator import run

    root, path, kind, seed = job
    dest = root / f"train-{kind}-{seed}.npz"
    if dest.exists():
        return
    course = replace(make_course(kind, seed), speed=0.5)
    _, roll = run(course, "learned", cached(path), collect=True, height_margin=0.0)
    np.savez_compressed(dest, **{k: roll[k] for k in ("label", "gate")})


def sequences(episodes, lead):
    xs, ys = [], []
    for ep in episodes:
        labels = ep["label"].long()
        future = labels[torch.arange(len(labels)).add(lead).clamp_max(len(labels) - 1)]
        # Move only the approach boundary. Keep the traversal and exit labels intact.
        target = torch.where((labels == 0) & (future >= 3), future, labels)
        xs.append(ep["gate"][::5])
        ys.append(target[::5])
    return pad_sequence(xs, batch_first=True), pad_sequence(
        ys, batch_first=True, padding_value=-100
    )


def refine(data_dir, cache, original, output, workers):
    from benchmark import episode, compact, DEV_SEEDS

    cache = cache / hashlib.sha256(original.read_bytes()).hexdigest()[:16]
    jobs = [
        (cache, original, k, 6100 + 29 * i + j)
        for i, k in enumerate(KINDS)
        for j in range(5)
    ]
    cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(collect, jobs))
    original_eps = data(data_dir, "train")
    online = []
    for path in sorted(cache.glob("train-*.npz")):
        with np.load(path) as d:
            online.append({k: torch.from_numpy(d[k]) for k in ("label", "gate")})
    episodes = original_eps + online
    candidates = [original]
    for lead in (0, 10, 20, 30):
        torch.manual_seed(238)
        model = load_policy(original).train()
        x, y = sequences(episodes, lead)
        w = torch.bincount(y[y >= 0], minlength=16).clamp_min(1).float().rsqrt()
        opt = torch.optim.Adam(
            [*model.gate.parameters(), *model.classifier.parameters()], lr=0.0007
        )
        for epoch in range(40):
            for ids in torch.randperm(len(x)).split(12):
                logits, _ = model.logits(x[ids])
                loss = F.cross_entropy(logits.transpose(1, 2), y[ids], weight=w)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.gate.parameters(), 1.0)
                opt.step()
        dest = output / f"gate-lead-{lead:02}.pt"
        save_policy(model, dest)
        candidates.append(dest)
    scores = {}
    with ProcessPoolExecutor(workers) as pool:
        for path in candidates:
            rows = list(
                pool.map(
                    episode, [(path, "learned", k, s) for k in KINDS for s in DEV_SEEDS]
                )
            )
            scores[path.name] = compact(rows)
            print("router development", path.name, scores[path.name], flush=True)

    def rank(path):
        r = scores[path.name]
        return (
            r["passes"],
            -r["falls"],
            -r["trials_with_obstacle_contact"],
            -r["max_lateral_m"],
        )

    from shutil import copyfile

    best = max(candidates, key=rank)
    copyfile(best, output / "policy.pt")
    stats = dict(
        expert_source=original.name,
        new_episodes=len(online),
        new_frames=sum(len(e["label"]) for e in online),
        scores=scores,
        winner=best.name,
    )
    (output / "router_selection.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(2)
    first = json.loads((args.results / "selection.json").read_text())["winner"]
    refine(args.samples, args.cache, args.results / first, args.results, args.workers)
