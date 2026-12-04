"""Align depth returns from the short overhead bar with the expert actually executed."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import json
import argparse
from concurrent.futures import ProcessPoolExecutor

from courses import make_course, SKILLS
from simulator import Rollout, HERE, run, sim

CHECKPOINT = HERE / "results/footfall/policy.pt"


class OverheadProbe(Rollout):
    def start(self, m, d, walk):
        super().start(m, d, walk)
        self.camera = sim.DepthCamera(walk.camera_cfg, walk.obs["depth_image"])
        self.torso = m.body("torso_link").id
        self.box = next(b for b in self.course.boxes if b.bottom > 0)
        self.roof = m.geom(self.box.name).id
        self.frames = []

    def action(self, m, d, policy, obs, frames, full):
        a = super().action(m, d, policy, obs, frames, full)
        # Diagnostic ray IDs are never fed to the router. Use the same pinhole,
        # range limit and crop as the actual sensor.
        depth, _ = self.camera.read(m, d, self.torso)
        mask = (self.camera.ids.reshape(depth.shape) == self.roof) & (
            depth < self.camera.max_depth
        )
        top, bottom, left, right = self.camera.crop
        crop = mask[top : self.camera.h - bottom, left : self.camera.w - right]
        self.frames.append(
            (
                round(float(d.time), 3),
                round(float(self.box.start - d.qpos[0]), 4),
                int(mask.sum()),
                int(crop.sum()),
                SKILLS[self.last_skill],
                round(float(self.box.end - d.geom_xpos[self.head, 0]), 4),
                self.overhead_memory.front is not None
                if self.overhead_memory
                else False,
                SKILLS[self.proposed_skill],
            )
        )
        return a


@lru_cache(1)
def policy():
    import torch
    from model import load_policy

    torch.set_num_threads(1)
    return load_policy(CHECKPOINT)


def case(job):
    kind, seed, dims, mode = job
    course = make_course(kind, seed)
    if dims == "old" or dims == "span":
        # The new interval is a parallel shift of the old draw with identical RNG state.
        box = next(b for b in course.boxes if b.bottom > 0)
        length = box.end - box.start - 0.22
    else:
        length = None
    course = replace(
        make_course(
            kind,
            seed,
            duck_length=length,
            duck_span=2.4 if dims in ("old", "length") else None,
        ),
        speed=0.5,
    )
    net = policy()
    mode_name = "learned" if mode == "memory" else mode
    probe = OverheadProbe(course, mode_name, net)
    out, _ = run(
        course, mode_name, net, controller=probe, overhead_memory=mode == "memory"
    )
    return dict(
        kind=kind,
        seed=seed,
        dims=dims,
        mode=mode,
        box=vars(probe.box),
        frames=probe.frames,
        success=out["success"],
        fallen=out["fallen"],
        contacts=out["contacts"],
        clearance=out["head_clearance_m"],
    )


FRAME_COLUMNS = (
    "seconds",
    "root_to_front_m",
    "full_bar_pixels",
    "cropped_bar_pixels",
    "executed_skill",
    "head_center_to_exit_m",
    "overhead_cue",
    "native_skill",
)


def visibility_summary(row):
    f = row["frames"]

    def first(matches):
        return dict(zip(FRAME_COLUMNS, matches[0])) if matches else None

    seen = [v for v in f if v[2] > 0]
    last = first(seen[-1:])
    return dict(
        seed=row["seed"],
        geometry=row["box"],
        mode=row["mode"],
        dims=row["dims"],
        success=row["success"],
        fallen=row["fallen"],
        contacts=row["contacts"],
        first_visible=first(seen),
        last_visible=last,
        first_duck=first([v for v in f if v[4] == "duck"]),
        max_crop_pixels=max((v[3] for v in f), default=0),
        blind_duck_frames_before_head_exit=sum(
            v[2] == 0 and v[4] == "duck" and v[5] > 0 for v in f
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[439, 7229])
    p.add_argument(
        "--dims",
        nargs="+",
        choices=["old", "span", "length", "new"],
        default=["old", "span", "length", "new"],
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["learned", "memory", "oracle"],
        default=["learned", "memory"],
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--trace", action="store_true", help="Include every 50 Hz frame")
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(
            pool.map(
                case,
                [("duck", s, n, m) for n in a.dims for s in a.seeds for m in a.modes],
            )
        )
    result = dict(episodes=[visibility_summary(row) for row in rows])
    if a.trace:
        result.update(
            frame_columns=FRAME_COLUMNS, traces=[row["frames"] for row in rows]
        )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
