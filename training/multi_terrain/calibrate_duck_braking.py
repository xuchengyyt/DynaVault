"""Fit the short-bar entry brake schedule from paired MuJoCo outcomes."""

import argparse
import json
from pathlib import Path
import numpy as np

PROFILES = ("legacy", "moderate", "strong")
FEATURES = (
    "observed_edge_height",
    "left_knee",
    "right_knee",
    "left_knee_rate",
    "right_knee_rate",
    "left_hip_pitch",
    "right_hip_pitch",
    "gravity_x",
    "gravity_y",
)


def cost(row):
    low_speed = row["low"]["mean_vx"] if row["low"] else 1.0
    exit_speed = row["recovery"]["peak_vx"] if row["recovery"] else 1.5
    angular = row["transit"]["rms_tilt_rate"] if row["transit"] else 1.0
    return (
        32 * row["fallen"]
        + 11 * row["contact"]
        + 8 * (not row["passed"])
        + 3 * max(low_speed - 0.4, 0.0)
        + 2 * exit_speed
        + 1.5 * angular
    )


def fit(features, costs, depth=2, min_leaf=10):
    total = costs.sum(0)
    best = total.min()
    split = None
    if depth:
        for column, values in enumerate(features.T):
            order = np.argsort(values)
            left_costs = costs[order].cumsum(0)
            for n in range(min_leaf, len(order) - min_leaf + 1):
                lower, upper = values[order[n - 1 : n + 1]]
                if lower == upper:
                    continue
                left = left_costs[n - 1]
                score = left.min() + (total - left).min()
                if score + 2 < best:
                    best = score
                    split = (column, (lower + upper) * 0.5)
    if split is None:
        return PROFILES[int(total.argmin())]
    column, threshold = split
    left = features[:, column] < threshold
    return dict(
        feature=FEATURES[column],
        threshold=float(threshold),
        below=fit(features[left], costs[left], depth - 1, min_leaf),
        otherwise=fit(features[~left], costs[~left], depth - 1, min_leaf),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "rollouts",
        type=Path,
        help="JSONL from duck_stability_eval.py with --profiles legacy moderate strong",
    )
    a = p.parse_args()
    grouped = {}
    for line in a.rollouts.read_text().splitlines():
        row = json.loads(line)
        grouped.setdefault(row["seed"], {})[row["profile"]] = row
    if any(any(p not in group for p in PROFILES) for group in grouped.values()):
        p.error("Each layout needs all three brake profiles")
    usable = [
        group for group in grouped.values() if group["legacy"]["entry"] is not None
    ]
    if not usable:
        p.error("No confirmed short-bar entry")
    x = np.asarray([group["legacy"]["entry"] for group in usable])
    y = np.asarray([[cost(group[p]) for p in PROFILES] for group in usable])
    print(json.dumps(fit(x, y), indent=2))
