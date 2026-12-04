"""Select on development layouts. Compare the same trajectories for parent, pooled and split 04."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from shutil import copyfile
from courses import make_bars

HERE = Path(__file__).resolve().parent
DISPLAY = (4, 8, 13, 18, 22, 27)
TEST = (19141, 19249, 19373, 19483, 19597, 19717, 19813, 19937)
DEV = (15101, 15217, 15331)
BANDS = ("low", "mid", "high")


@lru_cache(maxsize=3)
def net(path):
    import torch
    from model import load_policy

    torch.set_num_threads(1)
    return load_policy(path)


def episodes(job):
    from simulator import run

    path, seed, heights, mode = job
    out, _ = run(make_bars(seed, heights), mode, net(path))
    return dict(
        seed=seed,
        heights=heights,
        success=out["success"],
        fallen=out["fallen"],
        score=out["bar_score"],
        passed=out["passed_bars"],
        clean=out["clean_bars"],
        bars=out["bars"],
        switches=out["child_switches"],
    )


def summary(rows):
    bars = [b for r in rows for b in r["bars"]]
    byband = {}
    for i, name in enumerate(BANDS):
        bs = [b for b in bars if 10 * i <= b["height_cm"] < 10 * (i + 1)]
        votes = [b["child_frames"] for b in bs if b["child_frames"]]
        byband[name] = dict(
            scheduled=len(bs),
            approached=sum(b["approached"] for b in bs),
            passed=sum(b["passed"] for b in bs),
            clean=sum(b["clean"] for b in bs),
            had_subexpert=len(votes),
            majority_correct=sum(max(v, key=v.get) == name for v in votes),
        )
    descending = 0
    for b in bars:
        first = [f["first_contact"] for f in b["feet"].values() if f["first_contact"]]
        if first:
            c = min(first, key=lambda t: t["time_s"])
            descending += int(
                c["foot_point_vertical_velocity_m_s"] < 0
                and c["abs_vertical_normal"] > 0.9
                and abs(c["height_m"] - b["height_cm"] / 100) < 0.003
            )
    return dict(
        routes=len(rows),
        routes_completed=sum(r["success"] for r in rows),
        bars=len(bars),
        passed=sum(r["passed"] for r in rows),
        clean=sum(r["clean"] for r in rows),
        score=sum(r["score"] for r in rows),
        falls=sum(r["fallen"] for r in rows),
        first_foot_contact_descending_on_top=descending,
        by_height=byband,
    )


def batch(pool, path, seeds, mode, heights=None):
    return list(pool.map(episodes, [(path, s, heights, mode) for s in seeds]))


def choose_demo(pool, policy):
    seeds = (439, 211, 827, 47, 1159, 53, 977, 23, *range(2301, 2325))
    rows = batch(pool, policy, seeds, "learned", DISPLAY)
    rows += batch(pool, policy, seeds[:16], "learned", (4, 8, 12, 16, 20.5, 22))
    rows += batch(pool, policy, seeds[:12], "learned", (5, 14, 21))

    for heights in ((21, 5, 14), (5, 21, 14), (14, 21, 5), (21, 14, 5)):
        rows += batch(pool, policy, seeds[:12], "learned", heights)

    def rank(r):
        seen = set()
        correct = 0
        for b in r["bars"]:
            v = b["child_frames"]
            group = BANDS[int(b["height_cm"] >= 10) + int(b["height_cm"] >= 20)]
            if v and max(v, key=v.get) == group:
                seen.add(group)
                correct += 1
        return (
            r["success"] and not r["fallen"] and len(seen) == 3,
            r["success"] and not r["fallen"],
            r["passed"],
            not r["fallen"],
            correct,
            r["clean"],
        )

    return max(rows, key=rank)


def evaluate(trained, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    parents = HERE / "results/policy.pt"
    with ProcessPoolExecutor(workers) as pool:
        data = {}
        selected = {}
        for kind in ("split", "pooled"):
            dev = {}
            for path in sorted(trained.glob(kind + "-*.pt")):
                rows = batch(pool, path, DEV, "learned")
                dev[path.name] = summary(rows)

            def rank(name):
                s = dev[name]
                return (s["passed"], s["score"], s["routes_completed"], -s["falls"])

            choice = max(dev, key=rank)
            selected[kind] = trained / choice
            data[kind] = dict(candidates=dev, selected=choice)
            print("selected", kind, choice, dev[choice], flush=True)
        copyfile(selected["split"], out / "policy.pt")
        copyfile(selected["pooled"], out / "pooled.pt")
        test = {}
        for name, path, mode in [
            ("parent", parents, "learned"),
            ("pooled", selected["pooled"], "learned"),
            ("split", selected["split"], "learned"),
            ("split_oracle", selected["split"], "oracle"),
        ]:
            rows = batch(pool, path, TEST, mode)
            test[name] = dict(summary=summary(rows), episodes=rows)
            print("test", name, test[name]["summary"], flush=True)
        winner = choose_demo(pool, selected["split"])
        # Separate single-bar tests ensure that heights late in a chain are tested even after early falls.
        isolated = {}
        for name, path in [
            ("pooled", selected["pooled"]),
            ("split", selected["split"]),
        ]:
            rows = list(
                pool.map(
                    episodes,
                    [
                        (path, 20200 + j, [h], "learned")
                        for h in (5, 15, 25, 29.5)
                        for j in range(4)
                    ],
                )
            )
            isolated[name] = dict(summary=summary(rows), episodes=rows)
    (out / "evaluation.json").write_text(
        json.dumps(
            dict(development=data, test=test, isolated=isolated, demo=winner),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("demo", winner["seed"], winner["passed"], winner["clean"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trained", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    evaluate(a.trained, a.out, a.workers)
