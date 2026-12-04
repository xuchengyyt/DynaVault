"""Command shaping for expert 07 from encoder-based CoM estimates and torso gravity."""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class DuckGaitConfig:
    low_speed_command: float = 0.12
    profile: str = "phase"
    speed_reference: float = 0.40
    slow_below_m: float = 0.66
    crouch_gain: float = 1.35
    reduced_gain: float = 0.65
    unload_below_m: float = 0.55
    height_band_m: float = 0.09
    rise_preview_s: float = 0.14
    ankle_trim_rad: float = 0.075
    recovery_accel: float = 0.4
    clearance_gain: float = 0.18
    entry_knee_rad: float = 0.2693231106238877
    entry_knee_rate_rad_s: float = 0.5012651004660585


class DuckGait:
    def __init__(self, model, names, signs, config):
        self.cfg = config
        self.model = model
        self.fk = mujoco.MjData(model)
        self.qpos = [model.joint(name).qposadr[0] for name in names]
        self.signs = signs
        self.torso = model.body("torso_link").id
        self.head = model.geom("head_collision").id
        self.pelvis = model.body("pelvis").id
        self.feet = [model.site(side + "_foot").id for side in ("left", "right")]
        self.knees = [names.index(side + "_knee_joint") for side in ("left", "right")]
        self.ankles = [
            names.index(side + "_ankle_pitch_joint") for side in ("left", "right")
        ]
        self.profile = None
        self.brake_gain = 0.35
        self.catch_angle = 90.0
        self.command_index = None
        self.reset()

    def engage(self, skill, memory, obs, walk):
        # Select the braking schedule once at the first confirmed short-bar frame.
        # A nearly extended right knee retained the original step in calibration.
        if memory is None or memory.remaining is None:
            self.profile = None
        elif skill == 6 and self.profile is None:
            knee = self.knees[1]
            self.profile = self.cfg.profile
            if self.profile == "phase":
                if (
                    obs["joint_pos"][knee] + walk.default[knee]
                    < self.cfg.entry_knee_rad
                ):
                    self.profile = "legacy"
                elif obs["joint_vel"][knee] < self.cfg.entry_knee_rate_rad_s:
                    self.profile = "moderate"
                else:
                    self.profile = "strong"
            if self.profile != "legacy":
                self.brake_gain = 0.65 if self.profile == "strong" else 0.35
                self.catch_angle = 8.0 if self.profile == "strong" else 90.0
        return self.speed is not None or (
            skill == 6 and self.profile in ("moderate", "strong")
        )

    def reset(self):
        self.speed = None
        self.lowered = False
        self.trim_weight = 0.0
        self.gain = self.cfg.crouch_gain
        self.ceiling = None
        self.previous_height = None
        self.previous_x = None
        self.vx = self.vz = 0.0

    def measure(self, angles, torso_up, requested, dt, edge_height):
        # Fixed-base FK plus IMU gravity. Difference the SAME foot's relative
        # CoM displacement at consecutive ticks, including a change of stance.
        self.fk.qpos[self.qpos] = angles * self.signs
        mujoco.mj_kinematics(self.model, self.fk)
        mujoco.mj_comPos(self.model, self.fk)
        rot = self.fk.xmat[self.torso].reshape(3, 3)
        up = rot @ torso_up
        forward = rot[:, 0].copy()
        forward -= up * (forward @ up)
        forward /= max(np.linalg.norm(forward), 0.01)
        feet = self.fk.site_xpos[self.feet]
        com = self.fk.subtree_com[self.pelvis]
        support = int(np.argmin(feet @ up))
        ground = min(feet @ up)
        height = com @ up - ground
        self.head_height = (
            (self.fk.geom_xpos[self.head] @ up)
            - ground
            + self.model.geom_size[self.head, 0]
        )
        if edge_height is not None:
            ceiling = self.fk.xpos[self.torso] @ up - ground + edge_height
            self.ceiling = (
                ceiling if self.ceiling is None else min(self.ceiling, ceiling)
            )
        x = (com - feet) @ forward
        if self.previous_height is None:
            self.vx = requested
        else:
            self.vz = 0.65 * self.vz + 0.35 * np.clip(
                (height - self.previous_height) / dt, -1.5, 1.5
            )
            self.vx = 0.75 * self.vx + 0.25 * np.clip(
                (x[support] - self.previous_x[support]) / dt, -1.0, 2.0
            )
        self.previous_height = height
        self.previous_x = x
        return height

    def command(self, skill, obs, walk, dt, edge_height):
        requested = float(obs["velocity_commands"][0])
        if skill != 6 and (self.speed is None or skill != 0):
            if self.speed is not None:
                self.reset()
            return requested
        angles = obs["joint_pos"] + walk.default
        if self.speed is None:
            self.speed = requested
        if skill == 6:
            height = self.measure(
                angles, -obs["projected_gravity"], requested, dt, edge_height
            )
            predicted = height + self.cfg.rise_preview_s * max(self.vz, 0.0)
            depth = np.clip(
                (self.cfg.unload_below_m - predicted) / self.cfg.height_band_m, 0.0, 1.0
            )
            self.gain = (
                self.cfg.crouch_gain
                + (self.cfg.reduced_gain - self.cfg.crouch_gain) * depth
            )
            if self.ceiling is not None:
                gap = self.ceiling - self.head_height - 0.12 * max(0.0, self.vz)
                threat = np.clip((0.09 - gap) / 0.055, 0.0, 1.0)
                self.gain += threat * self.cfg.clearance_gain
            self.lowered |= height <= self.cfg.slow_below_m
            self.trim_weight = (
                min(1.0, self.trim_weight + 0.12) if self.lowered else 0.0
            )
            overspeed = max(0.0, self.vx - self.cfg.speed_reference)
            brake = max(-0.30, self.cfg.low_speed_command - self.brake_gain * overspeed)
            target = min(requested, brake) if self.lowered else requested
        else:
            self.previous_height = self.previous_x = None
            self.vz = 0.0
            self.trim_weight = max(0.0, self.trim_weight - 0.08)
            target = (
                min(requested, self.cfg.low_speed_command)
                if angles[self.knees].mean() > 1.1
                else requested
            )
        gravity = -obs["projected_gravity"]
        roll = np.arctan2(gravity[1], gravity[2])
        pitch = -np.arcsin(np.clip(gravity[0], -1.0, 1.0))
        omega = obs["base_ang_vel"]
        lean = np.degrees(np.hypot(roll + 0.12 * omega[0], pitch + 0.12 * omega[1]))
        catch = np.clip((lean - self.catch_angle) / 5.0, 0.0, 1.0)
        target += catch * (requested - target)
        self.speed = min(
            requested,
            self.speed
            + np.clip(target - self.speed, -3.0 * dt, self.cfg.recovery_accel * dt),
        )
        result = self.speed
        if skill == 0 and result == requested:
            self.reset()
        return result

    def replace_speed(self, walk, x, forward):
        # The GRU has already selected an expert from depth and gravity. Keep
        # the actor's current entry and its subsequent history in agreement.
        history = walk.history["velocity_commands"]
        if self.command_index is None:
            start = 0
            for name, hist in walk.history.items():
                if name == "velocity_commands":
                    break
                start += len(hist) * hist[-1].size
            self.command_index = start + (len(history) - 1) * history[-1].size
        scale = walk.obs["velocity_commands"]["scale"]
        value = forward * (1.0 if scale == "null" else float(scale))
        history[-1][0] = value
        x[self.command_index] = value

    def crouch_residual(self, residual, walk):
        adjusted = residual * self.gain
        # Keep the sum in the same precision as the calibrated joint corrections.
        trim = np.zeros_like(walk.scale)
        trim[self.ankles] = self.trim_weight * self.cfg.ankle_trim_rad
        return adjusted + trim / walk.scale
