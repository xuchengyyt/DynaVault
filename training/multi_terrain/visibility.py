"""Measure when an obstacle first changes the full depth image along a learned rollout."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch
from courses import make_course
from model import load_policy
from simulator import Rollout, run, sim, HERE


class VisibilityRollout(Rollout):
    def start(self, model, state, policy):
        super().start(model, state, policy)
        self.camera = sim.DepthCamera(policy.camera_cfg, policy.obs["depth_image"])
        self.torso_id = model.body("torso_link").id
        self.first = {}
        self.max_pixels_before_target = 0

    def action(self, model, state, policy, obs, frames, full):
        # Repeat only the ray query at exactly the same pose with the obstacle excluded.
        groups = model.geom_group.copy()
        try:
            for geom in self.obs_ids:
                model.geom_group[geom] = 5
            excluded, _ = self.camera.read(model, state, self.torso_id)
        finally:
            model.geom_group[:] = groups
        act = super().action(model, state, policy, obs, frames, full)
        pixels = int(np.count_nonzero(np.abs(full - excluded) > 0.002))
        distance = float(self.course.boxes[0].start - state.qpos[0])
        label = self.course.label(state.qpos[0])
        if distance > 0.49:
            self.max_pixels_before_target = max(self.max_pixels_before_target, pixels)
        for kind, seen in (
            ("visible", pixels > 0),
            ("target", label != 0),
            ("routed", self.last_skill != 0),
        ):
            if seen and kind not in self.first:
                self.first[kind] = dict(
                    t_s=float(state.time),
                    distance_m=distance,
                    pixels_changed=pixels,
                    expert_id=self.last_skill + 1,
                )
        return act


def measure(policy, kind, seed):
    course = replace(make_course(kind, seed), speed=0.5)
    controller = VisibilityRollout(course, "learned", policy)
    out, _ = run(course, "learned", policy, controller=controller, height_margin=0.0)
    return dict(
        course=kind,
        seed=seed,
        first=controller.first,
        max_pixels_before_target=controller.max_pixels_before_target,
        contact_bodies=out["contact_bodies"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=HERE / "results/policy.pt")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", default=[439, 7229, 7589, 7933, 8467, 8867]
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    net = load_policy(args.checkpoint)
    rows = [measure(net, k, s) for s in args.seeds for k in ("duck", "crouch", "step")]
    report = json.dumps(rows, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report)
