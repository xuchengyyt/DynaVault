"""Collect the unmodified replay's actor inputs and physical signals at their native clocks."""

from __future__ import annotations

from collections import deque
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import mujoco
import numpy as np
import yaml

ROOT = Path(os.getenv("HIKING_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ROOT))
import replay as sim  # noqa: E402
from hiking_scores import configure, score  # noqa: E402

AMP_WIDTHS = (3, 29, 29, 3, 3)
WIDTHS = (3, 3, 3, 29, 29, 29)
EXPORT = ROOT / "data&model/checkpoints/parkour_onboard_preview_stair/exported"


def amp_windows(frames):
    frames = np.asarray(frames, np.float32)
    indices = np.maximum(0, np.arange(len(frames))[:, None] - np.arange(9, -1, -1))
    return np.concatenate(
        [
            x[indices].reshape(len(frames), -1)
            for x in np.split(frames, np.cumsum(AMP_WIDTHS)[:-1], axis=-1)
        ],
        axis=1,
    )


def stair_edges(rise, course="up"):
    if not rise:
        return np.empty((0, 2, 3))
    blocks = sim.stair_blocks(course)
    edges = []

    def transition(x, lo, hi):
        for h in (lo, hi):
            edges.append(([x, -1.8, h], [x, 1.8, h]))
        for y in (-1.8, 1.8):
            edges.append(([x, y, lo], [x, y, hi]))

    prev = 0
    for _, x, end, level in blocks:
        z = level * rise
        transition(x, min(prev, z), max(prev, z))
        for y in (-1.8, 1.8):
            edges.append(([x, y, z], [end, y, z]))
        prev = z
    transition(end, 0, prev)
    for y in (-1.8, 1.8):
        edges.append(([blocks[0][1], y, 0], [end, y, 0]))
    return np.asarray(edges).reshape(-1, 2, 3)


class Sensors:
    def __init__(self, m, walk, rise, course="up"):
        self.blocks = sim.stair_blocks(course)
        self.m, self.rise, self.walk = m, rise, walk
        self.names = list(sim.G1.sim_joint_names)
        self.sign = sim.G1.joint_signs
        joints = [m.joint(n).id for n in self.names]
        self.qp, self.qv = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.bodies = [m.body(i).name for i in range(1, m.nbody)]
        self.feet = np.array(
            [m.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        )
        self.torso = m.body("torso_link").id
        self.terms = configure(self.names, self.bodies)
        ranges = np.sort(m.jnt_range[joints] * self.sign[:, None], axis=1)
        cfg = yaml.load(
            (EXPORT.parent / "params/env.yaml").read_text(), Loader=yaml.BaseLoader
        )["scene"]["robot"]
        fraction = float(cfg["soft_joint_pos_limit_factor"])
        self.limits = (
            ranges.mean(1)[:, None] + (ranges - ranges.mean(1)[:, None]) * fraction
        )
        self.vlim = [
            sim.matching(
                next(
                    v
                    for v in cfg["actuators"].values()
                    if any(re.fullmatch(p, n) for p in v["joint_names_expr"])
                )["velocity_limit_sim"],
                n,
            )
            for n in self.names
        ]
        self.forces = deque(maxlen=3)
        self.air = np.zeros(m.nbody)
        self.contact = np.zeros(m.nbody)
        self.pattern = np.stack(
            np.meshgrid(
                np.linspace(-0.025, 0.12, 10),
                np.linspace(-0.03, 0.03, 5),
                np.linspace(-0.063, -0.023, 2),
                indexing="ij",
            ),
            -1,
        ).reshape(-1, 3)
        self.edges = stair_edges(rise, course)

    def contact_step(self, d):
        forces = np.zeros((self.m.nbody, 3))
        wrench = np.empty(6)
        for j, ct in enumerate(d.contact):
            if ct.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.m, d, j, wrench)
            force = ct.frame[:3] * wrench[0]
            a, b = self.m.geom_bodyid[[ct.geom1, ct.geom2]]
            forces[a] -= force
            forces[b] += force
        touching = np.linalg.norm(forces, axis=-1) > 1
        dt = self.m.opt.timestep
        self.air = np.where(touching, 0, self.air + dt)
        self.contact = np.where(touching, self.contact + dt, 0)
        self.forces.append(forces[1:])

    def ground(self, xy):
        return sim.floor_height(xy[..., 0], xy[..., 1], self.rise, self.blocks)

    def record(self, d, action, previous, command):
        rot = d.xmat.reshape(-1, 3, 3)
        velocity = np.zeros((self.m.nbody, 6))
        for i in [self.torso, *self.feet]:
            mujoco.mj_objectVelocity(
                self.m, d, mujoco.mjtObj.mjOBJ_BODY, i, velocity[i], 0
            )
        torso = rot[self.torso]
        omega, linear = np.split(velocity[self.torso].reshape(2, 3) @ torso, 2)
        omega, linear = omega[0], linear[0]
        feet = self.feet
        delta = self.pattern @ rot[feet].transpose(0, 2, 1)
        points = delta + d.xpos[feet, None]
        point_vel = velocity[feet, None, 3:] + np.cross(velocity[feet, None, :3], delta)
        offset = np.zeros_like(points)
        best = np.zeros(points.shape[:-1])
        # Reject distant edges first. All remaining finite cylinders use the
        # radius and projection rule of InstinctLab's Warp edge sensor.
        lo, hi = points.min((0, 1)) - 0.05, points.max((0, 1)) + 0.05
        nearby = (
            self.edges[
                (self.edges.max(1) >= lo).all(1) & (self.edges.min(1) <= hi).all(1)
            ]
            if len(self.edges)
            else []
        )
        for a, b in nearby:
            v = b - a
            t = ((points - a) @ v) / (v @ v)
            radial = a + t[..., None] * v - points
            dist = np.linalg.norm(radial, axis=-1)
            depth = 0.05 - dist
            use = (t >= 0) & (t <= 1) & (depth > best)
            best[use] = depth[use]
            offset[use] = (
                radial[use] * (depth[use] / np.maximum(dist[use], 1.0e-10))[:, None]
            )
        yaw = np.arctan2(rot[feet, 1, 0], rot[feet, 0, 0])
        rayxy = (
            d.xpos[feet, None, :2]
            + np.stack((np.cos(yaw), np.sin(yaw)), -1)[:, None]
            * np.array([-0.02, 0.10])[None, :, None]
        )
        rays = np.concatenate((rayxy, self.ground(rayxy)[..., None]), -1)
        fall = (
            np.max(np.linalg.norm(np.asarray(self.forces)[:, self.torso - 1], axis=-1))
            > 1
            or torso[2, 2] < np.cos(1.0)
            or d.xpos[self.torso, 2] < 0.5
        )
        jpos = d.qpos[self.qp] * self.sign
        jvel = d.qvel[self.qv] * self.sign
        amp = np.concatenate(
            (-torso[2], jpos - self.walk.default, 0.05 * jvel, linear, omega)
        )
        r = dict(
            joint_pos=jpos,
            joint_vel=jvel,
            joint_acc=self.acc,
            applied_torque=d.qfrc_applied[self.qv] * self.sign,
            body_quat_w=d.xquat[1:],
            body_pos_w=d.xpos[1:],
            body_lin_vel_w=velocity[1:, 3:],
            body_ang_vel_w=velocity[1:, :3],
            root_lin_vel_b=linear,
            root_ang_vel_b=omega,
            projected_gravity_b=-torso[2],
            heading_w=np.arctan2(torso[1, 0], torso[0, 0]),
            net_forces_w_history=np.stack(self.forces),
            current_air_time=self.air[1:],
            current_contact_time=self.contact[1:],
            points_vel_w=point_vel,
            penetration_offset=offset,
            rays=rays,
            command=command,
            terminated=fall,
            action=action,
            previous=previous,
        )
        return {k: np.array(v, dtype=np.float32, copy=True) for k, v in r.items()}, amp


def rollout(
    rise,
    speed,
    seconds,
    seed=0,
    noise=0.0,
    actor_path=None,
    course="up",
    recorder=None,
    straight=False,
):
    import onnxruntime as ort

    rng = np.random.default_rng(seed)
    samples, amp, inputs, actions, rewards, terminations, position, stance = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    policy_action = sim.Policy.action
    physics_step, forward = mujoco.mj_step, mujoco.mj_forward
    state = NS(walk=None, sensors=None, walking=False, action=None)

    def act(policy, obs, frames):
        state.current = policy
        state.walking = float(obs["velocity_commands"][0]) > 0
        if not state.walking:
            return policy_action(policy, obs, frames)
        if recorder is not None:
            recorder.before(state.model, state.data, policy, frames)
        if state.walk is None:
            state.walk = policy
            original = (
                policy.actor
                if actor_path is None
                else ort.InferenceSession(
                    str(actor_path), policy.options, providers=["CPUExecutionProvider"]
                )
            )

            class Capture:
                def get_inputs(self):
                    return original.get_inputs()

                def run(self, outputs, feed):
                    inputs.append(next(iter(feed.values()))[0].copy())
                    return original.run(outputs, feed)

            policy.actor = Capture()
        action = policy_action(policy, obs, frames)
        if noise:
            action = action + rng.normal(0, noise, action.shape).astype(np.float32)
        actions.append(action.copy())
        state.action = action
        state.prev = obs["actions"].copy()
        state.cmd = obs["velocity_commands"].copy()
        return action

    def step(m, d):
        state.model, state.data = m, d
        old = d.qvel.copy()
        physics_step(m, d)
        if state.sensors is None:
            state.sensors = Sensors(m, state.current, rise, course)
        ss = state.sensors
        ss.walk = state.current
        ss.acc = (d.qvel[ss.qv] - old[ss.qv]) * ss.sign / m.opt.timestep
        ss.contact_step(d)

    def finish(m, d):
        forward(m, d)
        if state.walking:
            ss = state.sensors
            record, feature = ss.record(d, state.action, state.prev, state.cmd)
            if recorder is not None:
                recorder.after(m, d, ss, record)
            position.append(float(d.qpos[0]))
            stance.append((ss.contact[ss.feet] > 0).copy())
            samples.append(record)
            amp.append(feature)
            terminations.append(bool(record["terminated"]))
            if len(samples) >= 64:
                rewards.append(score(ss.terms, samples, ss.limits, ss.walk, ss.vlim))
                samples.clear()

    with (
        TemporaryDirectory() as out,
        patch.object(sim.Policy, "action", act),
        patch.object(mujoco, "mj_step", step),
        patch.object(mujoco, "mj_forward", finish),
        redirect_stdout(StringIO()),
    ):
        sim.run(
            NS(
                straight=straight,
                course=course,
                rise=rise,
                speed=speed,
                seconds=seconds,
                output=Path(out),
                video=False,
                live=False,
            )
        )
        metrics = json.loads((Path(out) / "metrics.json").read_text())
    ss = state.sensors
    if samples:
        rewards.append(score(ss.terms, samples, ss.limits, ss.walk, ss.vlim))
    assert len(inputs) == len(amp) == len(actions)
    return dict(
        x=np.asarray(inputs),
        a=np.asarray(actions),
        amp=amp_windows(amp),
        terms=np.concatenate([r.numpy() for r in rewards]),
        names=list(ss.terms),
        terminated=np.array(terminations),
        position=np.array(position),
        stance=np.array(stance),
        metrics=metrics,
    )
