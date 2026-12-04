"""MuJoCo rollouts. Ground-truth routing labels are visible only to the training teacher."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "training/official_supermimic"))
from observations import Recorder, sim
from stair_rollout import Sensors, amp_windows
from courses import make_course, make_bars, SKILLS
from hurdle_height import DepthHeightMargin, FootClearance

V1 = ROOT / "training/official_supermimic/results/hiking_actor.onnx"


def gate_features(x, full):
    # Current camera image supplements the frozen 8-frame Hiking embedding.
    image = full.reshape(6, 6, 8, 8).mean(axis=(1, 3)).clip(0, 2.5) / 2.5
    return np.r_[x[-128:], image.ravel(), x[45:48]].astype(np.float32)


def teacher_residual(skill, policy, obs):
    offset = np.zeros(29, np.float32)
    # Joint-space collection priors chosen on three development layouts.
    poses = {
        3: (-0.450, 0.651, -0.269, 0.0),
        6: (-0.28, 0.67, -0.30, 0.18),
        7: (-0.483, 0.750, -0.298, 0.031),
    }
    if skill in poses:
        hp, knee, ankle, waist = poses[skill]
        offset[sim.G1.sim_joint_names.index("waist_pitch_joint")] = (
            waist / policy.scale[sim.G1.sim_joint_names.index("waist_pitch_joint")]
        )
        for side in ("left", "right"):
            j = sim.G1.sim_joint_names.index(side + "_knee_joint")
            lift = (
                np.clip(
                    0.12 * obs["joint_vel"][j] + 3 * obs["joint_pos"][j] + 0.15, 0, 1
                )
                if skill == 3
                else 1.0
            )
            for joint, angle in (
                ("hip_pitch", hp),
                ("knee", knee),
                ("ankle_pitch", ankle),
            ):
                i = sim.G1.sim_joint_names.index(side + "_" + joint + "_joint")
                offset[i] = lift * angle / policy.scale[i]
    return offset


class Rollout:
    def __init__(self, course, mode, network=None, noise=0.0, seed=0, collect=False):
        self.course, self.mode, self.network = course, mode, network
        self.noise, self.rng, self.collect = noise, np.random.default_rng(seed), collect
        self.rec = Recorder() if collect else None
        self.rows = defaultdict(list)
        self.contacts = Counter()
        self.contact_bodies = Counter()
        self.hidden = None
        self.last_skill = 0
        self.route_changes = []
        self.clearances = {}
        self.finished = set()
        self.child = None
        self.child_switches = []
        self.bar_votes = defaultdict(Counter)
        self.camera_filter = None

    @property
    def display_name(self):
        child = "" if self.child is None else "/" + ("LOW", "MID", "HIGH")[self.child]
        passed = (
            f" | bars {sum(v.passed_at is not None for v in self.monitors.values())}/{len(self.monitors)}"
            if self.monitors
            else ""
        )
        return (
            self.mode.upper() + " | " + SKILLS[self.last_skill].upper() + child + passed
        )

    def draw_bars(self, draw, left, top, width, robot_x):
        span = self.course.boxes[-1].end + 1.0
        base = top + 29
        draw.line((left, base, left + width, base), fill="#98a4aa")
        for gid, mon in self.monitors.items():
            box = self.obs_ids[gid]
            x = left + width * box.start / span
            color = (
                "#37b7aa"
                if box.top < 0.1
                else "#efa140"
                if box.top < 0.2
                else "#de5973"
            )
            draw.rectangle(
                (x - 3, base - max(2, box.top * 72), x + 3, base), fill=color
            )
            marker = "+" if mon.passed_at is not None else ""
            draw.text(
                (x, base + 1),
                f"{100 * box.top:.1f}".removesuffix(".0") + marker,
                anchor="mt",
                fill="white",
            )
        x = left + np.clip(robot_x / span, 0, 1) * width
        draw.polygon(((x - 4, top), (x + 4, top), (x, top + 7)), fill="white")

    def start(self, m, d, walk):
        import onnxruntime as ort

        self.actor = ort.InferenceSession(
            str(V1), walk.options, providers=["CPUExecutionProvider"]
        )
        self.obs_ids = {m.geom(b.name).id: b for b in self.course.boxes}
        self.monitors = {
            gid: FootClearance(m, box)
            for gid, box in self.obs_ids.items()
            if not box.bottom
        }
        self.head = m.geom("head_collision").id
        self.feet = [m.site(side + "_foot").id for side in ("left", "right")]
        self.offset = np.zeros(29, np.float32)
        if self.collect:
            self.sensors = Sensors(m, walk, self.course.rise, "up-down")
            ground = self.sensors.ground

            def ground_with_boxes(xy):
                height = ground(xy)
                for box in self.course.boxes:
                    if not box.bottom:
                        inside = (
                            (xy[..., 0] >= box.start)
                            & (xy[..., 0] <= box.end)
                            & (np.abs(xy[..., 1]) < box.half_width)
                        )
                        height = np.where(inside, np.maximum(height, box.top), height)
                return height

            self.sensors.ground = ground_with_boxes
            for box in self.course.boxes:
                if not box.bottom:
                    edges = [
                        [[x, -box.half_width, z], [x, box.half_width, z]]
                        for x in (box.start, box.end)
                        for z in (0.0, box.top)
                    ]
                    self.sensors.edges = np.concatenate([self.sensors.edges, edges])
        self.last_vel = d.qvel.copy()

    def action(self, m, d, policy, obs, frames, full):
        x = policy.actor_input(obs, frames)[0]
        base = self.actor.run(None, {self.actor.get_inputs()[0].name: x[None]})[0][0]
        feat = gate_features(x, full)
        label = self.course.label(d.qpos[0])
        if self.mode in ("learned", "oracle"):
            skill, residual, self.hidden = self.network.infer(
                x, feat, self.hidden, label if self.mode == "oracle" else None
            )
            if hasattr(self.network, "select_child"):
                observation = (
                    self.camera_filter.observation
                    if self.camera_filter is not None
                    else None
                )
                actual = (
                    self.course.local_bar(d.qpos[0]) if self.mode == "oracle" else None
                )
                residual, child = self.network.select_child(
                    x,
                    skill,
                    residual,
                    observation,
                    actual.top if actual else None,
                    obs["velocity_commands"][0],
                    actual.start - d.qpos[0] if actual else None,
                )
                if child != self.child:
                    self.child_switches.append([round(float(d.time), 2), child])
                self.child = child
                if child is not None and label == 3:
                    self.bar_votes[self.course.local_bar(d.qpos[0]).name][child] += 1
        elif self.mode == "teacher":
            skill, residual = label, teacher_residual(label, policy, obs)
        else:
            skill, residual = 0, np.zeros(29, np.float32)
        if skill != self.last_skill:
            self.route_changes.append([round(float(d.time), 2), SKILLS[skill]])
        self.last_skill = skill
        self.offset = 0.80 * self.offset + 0.20 * residual
        act = (base + self.offset + self.rng.normal(0, self.noise, 29)).astype(
            np.float32
        )
        if self.collect:
            self.rec.before(m, d, policy, frames)
            for k, v in dict(
                x=x,
                a=act,
                base=base,
                target=teacher_residual(label, policy, obs),
                gate=feat,
                label=label,
            ).items():
                self.rows[k].append(v)
            self.rows["ctx"].append(self.course.context(d.qpos[0]))
            self.record_args = (act, obs["actions"], obs["velocity_commands"])
        self.rows["pred"].append(skill)
        self.rows["truth"].append(label)
        return act

    def substep(self, m, d):
        if self.collect:
            s = self.sensors
            s.acc = (d.qvel[s.qv] - self.last_vel[s.qv]) * s.sign / m.opt.timestep
            self.last_vel = d.qvel.copy()
            s.contact_step(d)
        for monitor in self.monitors.values():
            monitor.update(d)
        for contact in d.contact:
            if contact.efc_address < 0:
                continue
            for a, b in (
                (contact.geom1, contact.geom2),
                (contact.geom2, contact.geom1),
            ):
                if a in self.obs_ids and m.geom_bodyid[b] != 0:
                    self.contacts[self.obs_ids[a].name] += 1
                    if a in self.monitors:
                        self.monitors[a].contact(m, d, b, contact)
                    self.contact_bodies[m.body(m.geom_bodyid[b]).name] += 1
        for b in self.course.boxes:
            if b.bottom:
                pos = d.geom_xpos[self.head]
                if b.start - 0.04 <= pos[0] <= b.end + 0.04:
                    gap = float(b.bottom - pos[2] - m.geom_size[self.head, 0])
                    self.clearances[b.name] = min(
                        self.clearances.get(b.name, np.inf), gap
                    )
            if (
                all(d.site_xpos[f, 0] > b.end + 0.12 for f in self.feet)
                and d.qpos[0] > b.end + 0.22
            ):
                self.finished.add(b.name)

    def after(self, m, d):
        if self.collect:
            record, amp = self.sensors.record(d, *self.record_args)
            self.rec.after(m, d, self.sensors, record)
            self.rows["amp"].append(amp)
            self.rows["terminated"].append(record["terminated"])

    def arrays(self):
        e = {k: np.asarray(v, np.float32) for k, v in self.rows.items()}
        e.update(
            state=np.asarray(self.rec.states, np.float32),
            depth=np.asarray(self.rec.frames, np.float32),
            sensor=np.asarray(self.rec.targets, np.float32),
            amp=amp_windows(e["amp"]),
        )
        return e


def run(
    course,
    mode="baseline",
    network=None,
    collect=False,
    noise=0.0,
    seed=0,
    live=False,
    video=False,
    output=None,
    controller=None,
    height_margin=0.03,
    overview=False,
):
    runner = (
        controller
        if controller is not None
        else Rollout(course, mode, network, noise, seed, collect)
    )
    inflation = (
        DepthHeightMargin(height_margin)
        if height_margin or hasattr(network, "select_child")
        else None
    )
    runner.camera_filter = inflation
    if network is not None and hasattr(network, "reset_child"):
        network.reset_child()
    with TemporaryDirectory() as tmp:
        dest = Path(output or tmp)
        with redirect_stdout(io.StringIO()):
            sim.run(
                SimpleNamespace(
                    course="up-down",
                    rise=course.rise,
                    straight=True,
                    speed=course.speed,
                    seconds=course.seconds,
                    overview=overview,
                    live=live,
                    video=video,
                    output=dest,
                ),
                obstacles=course.boxes,
                controller=runner,
                depth_transform=inflation,
            )
        out = json.loads((dest / "metrics.json").read_text())
    success = (
        not out["fallen"]
        and out["max_abs_y_m"] < 0.30
        and len(runner.finished) == len(course.boxes)
        and not runner.contacts
        and (not course.rise or out["both_feet_landed_s"] is not None)
        and out["forward_m"] > (max((b.end for b in course.boxes), default=1.0) + 0.35)
    )
    strict_success = bool(success)
    bars = []
    for gid, monitor in runner.monitors.items():
        box = runner.obs_ids[gid]
        passed = monitor.passed_at is not None
        clean = passed and not runner.contacts[box.name]
        votes = runner.bar_votes[box.name]
        bars.append(
            dict(
                name=box.name,
                height_cm=round(100 * box.top, 3),
                start_m=box.start,
                end_m=box.end,
                approached=monitor.approached,
                passed=passed,
                passed_at_s=monitor.passed_at,
                clean=clean,
                score=float(passed) + 0.25 * clean,
                contact_samples=runner.contacts[box.name],
                child_frames={("low", "mid", "high")[k]: n for k, n in votes.items()},
                feet=monitor.report(),
            )
        )
    if bars:
        roofs = [b for b in course.boxes if b.bottom]
        success = all(b["passed"] for b in bars) and all(
            b.name in runner.finished and runner.contacts[b.name] == 0 for b in roofs
        )
        out.update(
            bars=bars,
            bar_score=sum(b["score"] for b in bars),
            clean_bars=sum(b["clean"] for b in bars),
            passed_bars=sum(b["passed"] for b in bars),
            strict_success=strict_success,
            child_switches=runner.child_switches,
        )
    out.update(
        terrain=course.name,
        mode=mode,
        success=bool(success),
        contacts=dict(runner.contacts),
        contact_bodies=dict(runner.contact_bodies),
        completed=sorted(
            {b.name for b in course.boxes if b.bottom and b.name in runner.finished}
            | {b["name"] for b in bars if b["passed"]}
        ),
        head_clearance_m=runner.clearances,
        switches=runner.route_changes,
        route_accuracy=float(
            np.mean(np.equal(runner.rows["truth"], runner.rows["pred"]))
        ),
        geometry=[vars(b) for b in course.boxes],
    )
    if len(bars) == 1:
        out["hurdle_foot_clearance"] = bars[0]["feet"]
    if inflation is not None:
        out["visual_height_margin_m"] = height_margin
        out["inflated_depth_frames"] = inflation.observed_frames
        out["max_changed_depth_pixels"] = inflation.max_changed_pixels
    if output:
        (Path(output) / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    return out, runner.arrays() if collect else None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--course", default="step-duck")
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--demo-bars",
        action="store_true",
        help="Replay the recorded multi-height layout",
    )
    p.add_argument(
        "--speed", type=float, help="Override the course forward command in m/s"
    )
    p.add_argument(
        "--mode",
        choices=["baseline", "teacher", "learned", "oracle"],
        default="learned",
    )
    p.add_argument(
        "--hurdle-height-margin",
        type=float,
        default=0.03,
        metavar="METERS",
        help="Add a visual height margin to observed low obstacles (0 to 0.25 m)",
    )
    p.add_argument(
        "--bar-heights-cm",
        nargs="+",
        type=float,
        help="Ordered physical heights for the bars course",
    )
    p.add_argument(
        "--checkpoint", type=Path, default=HERE / "results/bar_experts/policy.pt"
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--overview", action="store_true", help="Keep all bars in view")
    p.add_argument("--live", action="store_true")
    p.add_argument("--video", action="store_true")
    a = p.parse_args()
    if a.demo_bars:
        demo = json.loads((HERE / "results/bar_experts/evaluation.json").read_text())[
            "demo"
        ]
        a.course = "bars"
        if a.seed is None:
            a.seed = demo["seed"]
        if a.bar_heights_cm is None:
            a.bar_heights_cm = demo["heights"]
    if a.seed is None:
        a.seed = 97
    if not 0 <= a.hurdle_height_margin <= 0.25:
        p.error("--hurdle-height-margin must be in [0,0.25] m")
    net = None
    if a.mode in ("learned", "oracle"):
        import torch
        from model import load_policy

        torch.set_num_threads(1)
        net = load_policy(a.checkpoint)
    if a.video and not a.output:
        p.error("--video requires --output")
    if a.bar_heights_cm and a.course != "bars":
        p.error("--bar-heights-cm requires --course bars")
    try:
        course = (
            make_bars(a.seed, a.bar_heights_cm)
            if a.course == "bars"
            else make_course(a.course, a.seed)
        )
    except ValueError as exc:
        p.error(str(exc))
    if a.speed is not None:
        if not 0 < a.speed <= 1:
            p.error("--speed must be in (0,1] m/s")
        course = replace(course, speed=a.speed)
    out, _ = run(
        course,
        a.mode,
        net,
        live=a.live,
        video=a.video,
        output=a.output,
        height_margin=a.hurdle_height_margin,
        overview=a.overview,
    )
    print(json.dumps(out, indent=2))
