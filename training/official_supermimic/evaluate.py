"""Select a checkpoint on separate stairs, then compare weights and heading feedback in MuJoCo."""

import argparse
import json
from pathlib import Path
import shutil
import torch
from observations import ROOT
from stair_rollout import rollout
from experiment import AMP, evaluate


def measure(amp, path, h, v, course, feedback, seconds):
    ep = rollout(h, v, seconds, actor_path=path, course=course, straight=feedback)
    return evaluate(ep, amp)


def main(out):
    torch.set_num_threads(2)
    amp = AMP()
    amp.discriminator.load_state_dict(
        torch.load(
            ROOT / "training/amp_world/results/training_state.pt",
            weights_only=True,
            map_location="cpu",
        )["amp"]
    )
    amp.discriminator.eval().requires_grad_(False)
    selection = []
    for file in sorted(out.glob("actor-*.onnx")):
        trials = [
            measure(amp, file, h, v, "up-down", True, 14)
            for h, v in ((0.135, 0.49), (0.155, 0.52))
        ]
        passes = all(
            not e["fallen"]
            and e["both_feet_landed_s"] is not None
            and e["max_abs_y_m"] < 0.2
            and e["max_abs_yaw_deg"] < 12
            for e in trials
        )
        selection.append(
            dict(
                file=file.name,
                passes=passes,
                trials=trials,
                return_sum=sum(e["task_sum"] + e["weighted_style_sum"] for e in trials),
            )
        )
    viable = [s for s in selection if s["passes"]]
    if not viable:
        raise RuntimeError(
            "No learned checkpoint validated on the straight stair course"
        )
    winner = max(viable, key=lambda s: s["return_sum"])
    path = out / "hiking_actor.onnx"
    shutil.copyfile(out / winner["file"], path)
    shutil.copyfile(
        out / winner["file"].replace("actor-", "learner-").replace(".onnx", ".pt"),
        out / "training_selected.pt",
    )
    bundle = torch.load(
        out / "training_selected.pt", map_location="cpu", weights_only=True
    )
    torch.save(
        {"dynamics": bundle["dynamics"], "sim_context": {}},
        out / "world_model_selected.pt",
    )
    print("selected", winner["file"], flush=True)
    old = ROOT / "training/amp_world/results/world_amp.onnx"
    cases = [
        (0.15, 0.5, "up", 14),
        (0.12, 0.5, "up-down", 14),
        (0.15, 0.5, "up-down", 14),
        (0.17, 0.5, "up-down", 14),
        (0.15, 0.5, "up-down", 30),
    ]
    tests = []
    for h, v, course, sec in cases:
        group = {}
        for name, actor, f in [
            ("legacy_open", old, False),
            ("legacy_guided", old, True),
            ("published_guided", None, True),
            ("official_open", path, False),
            ("official_guided", path, True),
        ]:
            group[name] = measure(amp, actor, h, v, course, f, sec)
        print(
            course,
            h,
            sec,
            [
                (k, round(t["max_abs_y_m"], 3), t["both_feet_landed_s"], t["fallen"])
                for k, t in group.items()
            ],
            flush=True,
        )
        tests.append(group)
    (out / "evaluation.json").write_text(
        json.dumps(
            dict(selected=winner["file"], selection=selection, tests=tests),
            indent=2,
            allow_nan=False,
        )
    )
    return tests


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    main(p.parse_args().run)
