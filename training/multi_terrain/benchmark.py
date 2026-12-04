"""Select a world-updated policy on development layouts and test unseen layouts in MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from shutil import copyfile

from courses import KINDS, make_course

DEV_SEEDS = (331, 677)
TEST_SEEDS = (97, 211, 439, 827, 1201)
FRESH_SEEDS = (7229, 7589, 7933, 8467, 8867)
RESULTS = Path(__file__).resolve().parent / "results"


@lru_cache(maxsize=3)
def policy(path):
    import torch
    from model import load_policy

    torch.set_num_threads(1)
    return load_policy(path)


def episode(job):
    from simulator import run

    checkpoint, mode, kind, seed = job
    net = policy(checkpoint) if mode != "baseline" else None
    out, _ = run(
        replace(make_course(kind, seed), speed=0.5), mode, net, height_margin=0.0
    )
    out["success"] = out.get("strict_success", out["success"])
    return dict(checkpoint=checkpoint.name, seed=seed, **out)


def compact(rows):
    total = len(rows)
    return dict(
        trials=total,
        passes=sum(r["success"] for r in rows),
        falls=sum(r["fallen"] for r in rows),
        trials_with_obstacle_contact=sum(bool(r["contacts"]) for r in rows),
        max_lateral_m=max(r["max_abs_y_m"] for r in rows),
        mean_route_accuracy=sum(r["route_accuracy"] for r in rows) / total,
    )


def select(pool, directory):
    paths = sorted(directory.glob("round-*.pt"))
    if not paths:
        raise FileNotFoundError(
            "Train world-updated candidate checkpoints before selection."
        )
    scores = {}
    for path in paths:
        rows = list(
            pool.map(
                episode, [(path, "learned", k, s) for k in KINDS for s in DEV_SEEDS]
            )
        )
        scores[path.name] = compact(rows)
        print("development", path.name, scores[path.name], flush=True)

    def score(name):
        row = scores[name]
        return (
            row["passes"],
            -row["falls"],
            -row["trials_with_obstacle_contact"],
            -row["max_lateral_m"],
        )

    winner = max(scores, key=score)
    copyfile(directory / winner, directory / "policy.pt")
    summary = dict(
        seeds=DEV_SEEDS,
        candidates=scores,
        winner=winner,
        criterion=[
            "most passes",
            "fewest falls",
            "fewest runs with obstacle contact",
            "smallest maximum lateral deviation",
        ],
    )
    (directory / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")


def benchmark(pool, directory, fresh=False):
    seeds = FRESH_SEEDS if fresh else TEST_SEEDS
    paths_modes = (
        (directory / "policy.pt", "baseline"),
        (directory / "warmstart.pt", "learned"),
        (directory / "policy.pt", "learned"),
        (directory / "policy.pt", "oracle"),
    )
    groups = {}
    runs = []
    for path, mode in paths_modes:
        key = "warmstart" if path.name == "warmstart.pt" else mode
        rows = list(
            pool.map(episode, [(path, mode, k, s) for k in KINDS for s in seeds])
        )
        groups[key] = {
            k: compact([r for r in rows if r["terrain"] == k]) for k in KINDS
        }
        groups[key]["overall"] = compact(rows)
        for row in rows:
            row["comparison"] = key
        runs.extend(rows)
        print("test", key, groups[key]["overall"], flush=True)
    data = dict(command_m_s=0.5, test_seeds=seeds, summary=groups, episodes=runs)
    (
        directory / ("evaluation.json" if fresh else "initial_evaluation.json")
    ).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Use the new blind layouts after visual-router refinement",
    )
    args = parser.parse_args()
    if args.fresh and not args.evaluate_only:
        parser.error("Use --fresh with --evaluate-only after refine_gate.py")
    with ProcessPoolExecutor(args.workers) as pool:
        if not args.evaluate_only:
            select(pool, args.results)
        benchmark(pool, args.results, args.fresh)
