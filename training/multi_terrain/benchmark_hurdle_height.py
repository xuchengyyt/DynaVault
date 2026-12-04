"""Paired MuJoCo comparison of perception-only hurdle margins using existing weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from courses import make_course

CHECKPOINT = Path(__file__).resolve().parent / "results/policy.pt"
DEV = (331, 677, 439, 3109, 3389, 3691)
PREVIOUS = (7229, 7589, 7933, 8467, 8867)
UNSEEN = (9301, 9349, 9413, 9461, 9511, 9563, 9601, 9661, 9719, 9781, 9829, 9887)
MARGINS = (0.0, 0.03, 0.06, 0.10, 0.15)


@lru_cache(maxsize=1)
def load():
    import torch
    from model import load_policy

    torch.set_num_threads(1)
    return load_policy(CHECKPOINT)


def trial(job):
    from simulator import run

    seed, margin, mode, kind = job
    course = replace(make_course(kind, seed), speed=0.5)
    r, _ = run(course, mode, load(), height_margin=margin)
    return dict(
        seed=seed,
        margin=margin,
        mode=mode,
        course=kind,
        box_height=next((b.top for b in course.boxes if b.name == "hurdle"), None),
        passed=r.get("strict_success", r["success"]),
        completed=r["completed"],
        fallen=r["fallen"],
        contacts=r["contacts"],
        bodies=r["contact_bodies"],
        feet=r.get("hurdle_foot_clearance"),
        changed_frames=r.get("inflated_depth_frames", 0),
        max_pixels=int(r.get("max_changed_depth_pixels", 0)),
        max_abs_y_m=r["max_abs_y_m"],
        forward_m=r["forward_m"],
    )


def summarize(rows):
    peaks = [
        r["feet"][s]["peak_sole_height_near_bar_m"]
        for r in rows
        for s in ("left", "right")
        if r["feet"]
    ]
    gaps = [
        r["feet"][s]["min_over_bar_center_m"]
        for r in rows
        for s in ("left", "right")
        if r["feet"]
    ]

    def mean_present(values):
        valid = [v for v in values if v is not None]
        return float(np.mean(valid)) if valid else None

    return dict(
        trials=len(rows),
        passes=sum(r["passed"] for r in rows),
        falls=sum(r["fallen"] for r in rows),
        complete_crossings=sum("hurdle" in r["completed"] for r in rows),
        contact_trials=sum(bool(r["contacts"]) for r in rows),
        mean_near_bar_peak_m=mean_present(peaks),
        observed_feet_for_peak=sum(v is not None for v in peaks),
        mean_over_center_minimum_m=mean_present(gaps),
        observed_feet_over_center=sum(v is not None for v in gaps),
        mean_contact_points=float(np.mean([sum(r["contacts"].values()) for r in rows])),
    )


def evaluate(pool, seeds, margins, kind="step", modes=("learned", "oracle")):
    rows = list(
        pool.map(
            trial, [(s, m, k, kind) for m in margins for k in modes for s in seeds]
        )
    )
    summaries = {
        k: {
            str(m): summarize([r for r in rows if r["mode"] == k and r["margin"] == m])
            for m in margins
        }
        for k in modes
    }
    return dict(summary=summaries, episodes=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        dev = evaluate(pool, DEV, MARGINS)

        def rank(m):
            s = dev["summary"]["learned"][str(m)]
            return (
                s["passes"],
                -s["falls"],
                s["complete_crossings"],
                -s["mean_contact_points"],
                -m,
            )

        selected = max(MARGINS[1:], key=rank)
        report = dict(
            speed_m_s=0.5,
            development=dev,
            selected_positive_margin=selected,
            selection_order=[
                "passes",
                "fewer falls",
                "both feet across",
                "fewer contact points",
                "smaller positive margin",
            ],
        )
        print(
            "development", dev["summary"]["learned"], "selected", selected, flush=True
        )
        for split, seeds in [("previous", PREVIOUS), ("unseen", UNSEEN)]:
            report[split] = evaluate(pool, seeds, (0.0, selected))
            print(split, report[split]["summary"], flush=True)
        report["controls"] = {
            kind: evaluate(pool, (439, 331), (0.0, selected), kind, ("learned",))
            for kind in ("flat", "duck", "stairs")
        }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
