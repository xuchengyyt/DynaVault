"""Paired measurements of whole-body motion in fixed spatial windows around a short bar."""

from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
import mujoco
from simulator import Rollout, run, sim
from duck_gait import DuckGaitConfig
from courses import make_course
from duck_visibility import policy


class StabilityProbe(Rollout):
    def start(self, m, d, walk):
        super().start(m, d, walk)
        self.pelvis = m.body("pelvis").id
        self.torso = m.body("torso_link").id
        self.floor = m.geom("floor").id
        if getattr(self, "friction_scale", 1.0) != 1.0:
            floor_and_feet = [self.floor] + [
                m.geom(f"{side}_foot{i}_collision").id
                for side in ("left", "right")
                for i in range(1, 8)
            ]
            m.geom_friction[floor_and_feet, 0] *= self.friction_scale
        self.foot_body = [
            m.geom_bodyid[m.geom(s + "_foot1_collision").id] for s in ("left", "right")
        ]
        self.trace = []
        self.entry = None
        self.entry_braking = None
        self.prev_com = d.subtree_com[self.pelvis].copy()
        self.knees = [m.joint(s + "_knee_joint").qposadr[0] for s in ("left", "right")]

    def action(self, m, d, walk, obs, history, depth):
        action = super().action(m, d, walk, obs, history, depth)
        memory = self.overhead_memory
        if (
            self.entry is None
            and self.last_skill == 6
            and memory is not None
            and memory.remaining is not None
        ):
            names = sim.G1.sim_joint_names
            knees = [names.index(side + "_knee_joint") for side in ("left", "right")]
            hips = [
                names.index(side + "_hip_pitch_joint") for side in ("left", "right")
            ]
            angles = obs["joint_pos"] + walk.default
            self.entry = [
                float(memory.edge_height if memory.edge_height is not None else 0.35),
                *angles[knees],
                *obs["joint_vel"][knees],
                *angles[hips],
                *obs["projected_gravity"][:2],
            ]
            self.entry_braking = (
                self.duck_gait.profile if self.duck_gait is not None else "legacy"
            )
        return action

    def after(self, m, d):
        super().after(m, d)
        com = d.subtree_com[self.pelvis].copy()
        vel = (com - self.prev_com) / sim.DT
        self.prev_com = com
        rot = d.xmat[self.torso].reshape(3, 3)
        twist = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.torso, twist, 1)
        loads = [0.0, 0.0]
        force = np.empty(6)
        for j, ct in enumerate(d.contact):
            a, b = ct.geom
            if b == self.floor:
                a, b = b, a
            if a != self.floor or ct.efc_address < 0:
                continue
            body = m.geom_bodyid[b]
            if body in self.foot_body:
                mujoco.mj_contactForce(m, d, j, force)
                loads[self.foot_body.index(body)] += max(0.0, force[0]) * abs(
                    ct.frame[2]
                )
        self.trace.append(
            [
                d.time,
                d.qpos[0],
                *com,
                *vel,
                np.degrees(np.arctan2(rot[2, 1], rot[2, 2])),
                np.degrees(np.arcsin(np.clip(-rot[2, 0], -1, 1))),
                *twist[:2],
                *loads,
                d.qpos[self.knees].mean(),
                self.last_skill,
            ]
        )


# Numeric trace columns: time, pelvis x, CoM xyz, CoM velocity xyz,
# roll, pitch, body roll/pitch rates, left/right floor load, knee mean, skill.
def window(rows, x0, x1):
    a = rows[(rows[:, 1] >= x0) & (rows[:, 1] <= x1)]
    if not len(a):
        return None
    vx, vy, vz = a[:, 5:8].T
    roll, pitch = a[:, 8:10].T
    rates = a[:, 10:12]
    loads = a[:, 12:14]
    return dict(
        samples=len(a),
        seconds=round(len(a) * sim.DT, 3),
        mean_vx=float(vx.mean()),
        peak_vx=float(vx.max()),
        rms_vy=float(np.sqrt((vy**2).mean())),
        peak_roll_deg=float(abs(roll).max()),
        peak_pitch_deg=float(abs(pitch).max()),
        rms_tilt_rate=float(np.sqrt((rates**2).sum(1).mean())),
        min_com_z=float(a[:, 4].min()),
        rms_vz=float(np.sqrt(np.mean(vz**2))),
        peak_foot_load_n=float(np.max(loads)),
        both_feet_unloaded_s=float(sim.DT * np.sum((loads < 30).all(1))),
    )


def episode(job):
    seed, profile, speed, friction = job
    c = replace(make_course("duck", seed), speed=speed)
    net = policy()
    probe = StabilityProbe(c, "learned", net)
    probe.friction_scale = friction
    config = (
        None
        if profile == "legacy"
        else DuckGaitConfig(profile="phase" if profile == "stable" else profile)
    )
    out, _ = run(
        c, "learned", net, controller=probe, overhead_memory=True, duck_gait=config
    )
    a = np.asarray(probe.trace)
    b = c.boxes[0]
    return dict(
        seed=seed,
        profile=profile,
        command_m_s=speed,
        friction_scale=friction,
        entry=probe.entry,
        braking=probe.entry_braking,
        passed=out["success"],
        fallen=out["fallen"],
        contact=bool(out["contacts"]),
        transit=window(a, b.start - 0.23, b.end + 0.4),
        under=window(a, b.start, b.end),
        recovery=window(a, b.end + 0.4, b.end + 1.05),
        low=window(a[a[:, 4] < 0.55], b.start - 0.23, b.end + 1.05),
        max_y=out["max_abs_y_m"],
        max_tilt=out["max_torso_tilt_deg"],
        switches=out["switches"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[439, 7229, 347, 519, 677, 841, 1013, 1289],
    )
    p.add_argument(
        "--profiles",
        nargs="+",
        choices=["stable", "legacy", "moderate", "strong"],
        default=["legacy", "stable"],
    )
    p.add_argument("--speed", type=float, default=0.5)
    p.add_argument(
        "--friction-scale",
        type=float,
        default=1.0,
        help="Scale floor and sole sliding friction for simulation stress tests",
    )
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w") as f:
        for row in pool.map(
            episode,
            [
                (s, profile, args.speed, args.friction_scale)
                for profile in args.profiles
                for s in args.seeds
            ],
        ):
            print(json.dumps(row), file=f, flush=True)
