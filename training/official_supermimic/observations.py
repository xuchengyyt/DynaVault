"""Measure the Hiking sensors used in imagined stair rollouts."""

from pathlib import Path
import os
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(os.getenv("HIKING_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT / "training/amp_world"))
from stair_rollout import sim, rollout  # noqa: E402


class Recorder:
    def __init__(self):
        self.states = []
        self.frames = []
        self.targets = []

    def before(self, m, d, policy, frames):
        if not self.states:
            joint = [m.joint(n).id for n in sim.G1.sim_joint_names]
            self.qp, self.qv = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
            self.torso = m.body("torso_link").id
        t = self.torso
        vel = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, t, vel, 0)
        self.states.append(
            np.r_[
                d.xpos[t],
                d.xquat[t],
                d.qpos[self.qp] * sim.G1.joint_signs,
                vel[3:],
                vel[:3],
                d.qvel[self.qv] * sim.G1.joint_signs,
            ]
        )
        self.frames.append(frames[-1].astype(np.float32, copy=True))

    def after(self, m, d, sensors, r):
        t = self.torso
        torso = d.xmat[t].reshape(3, 3)
        feet = sensors.feet
        bodies = [m.body("pelvis").id, *feet]
        pos = (d.xpos[feet] - d.xpos[t]) @ torso
        mats = torso.T @ d.xmat[bodies].reshape(-1, 3, 3)
        rot = Rotation.from_matrix(mats).as_rotvec()
        lin = r["body_lin_vel_w"][feet - 1] @ torso
        ang = r["body_ang_vel_w"][feet - 1] @ torso
        force = np.linalg.norm(r["net_forces_w_history"], axis=-1).max(0)
        self.targets.append(
            np.concatenate(
                [
                    pos.ravel(),
                    rot.ravel(),
                    lin.ravel(),
                    ang.ravel(),
                    np.log1p(force),
                    r["current_air_time"][feet - 1],
                    r["current_contact_time"][feet - 1],
                    r["applied_torque"],
                    r["joint_acc"],
                ]
            )
        )


def episode(
    rise, speed, seconds, noise, seed, actor=None, course="up-down", straight=True
):
    recorder = Recorder()
    ep = rollout(
        rise,
        speed,
        seconds,
        noise=noise,
        seed=seed,
        actor_path=actor,
        course=course,
        recorder=recorder,
        straight=straight,
    )
    ep["state"] = np.asarray(recorder.states, np.float32)
    ep["depth"] = np.asarray(recorder.frames, np.float32)
    ep["sensor"] = np.asarray(recorder.targets, np.float32)
    ep["ctx"] = np.tile(
        [rise, float(course == "up-down"), float(straight)], (len(ep["x"]), 1)
    ).astype(np.float32)
    return ep


if __name__ == "__main__":
    from collect import save

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    setups = [
        (0.13, 0.50, 0.08),
        (0.15, 0.50, 0.12),
        (0.16, 0.54, 0.10),
        (0.12, 0.47, 0.12),
        (0.14, 0.53, 0.08),
        (0.15, 0.47, 0.08),
        (0.13, 0.52, 0.03),
        (0.16, 0.49, 0.045),
        (0.145, 0.51, 0.075),
    ]
    for i, (h, v, n) in enumerate(setups):
        course = "up" if i in (2, 5) else "up-down"
        ep = episode(h, v, 14, n, 3313 + i, course=course)
        save(out / f"{'valid' if i == 8 else 'train'}-{i:02}.npz", ep)
        print(
            i,
            h,
            len(ep["x"]),
            ep["metrics"]["max_abs_y_m"],
            ep["metrics"]["both_feet_landed_s"],
            flush=True,
        )
