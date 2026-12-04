"""Short overhead-bar routing from depth and encoder-based stance-foot odometry."""

import mujoco
import numpy as np


def overhead_edge(depth, up, rays, offset):
    # Look for a suspended near surface with farther returns immediately below.
    # Use pixel depths and calibration only; no segmentation or obstacle labels.
    z = (rays @ up) * depth
    near = (depth > 0.025) & (depth < 0.75) & (z > -0.32)
    edge = near[:-1] & (depth[1:] > depth[:-1] + 0.22)
    cols = np.any(edge, axis=0)
    if (
        cols.sum() < 0.45 * depth.shape[1]
        or not cols[depth.shape[1] // 2 - 4 : depth.shape[1] // 2 + 4].any()
    ):
        return None
    r, c = np.nonzero(edge)
    forward = np.array([1.0, 0.0, 0.0]) - up * up[0]
    forward /= max(np.linalg.norm(forward), 0.01)
    points = rays[r, c] * depth[r, c, None] + offset
    return float(np.median(points @ forward)), float(np.median(points @ up))


def overhead_front(depth, up, rays, offset):
    edge = overhead_edge(depth, up, rays, offset)
    return edge[0] if edge is not None else None


class OverheadMemory:
    def __init__(self, model, names, signs):
        self.blend = 0.4
        self.gain = 1.25
        self.blind_length = 0.49
        self.rays = None
        self.model = model
        self.fk = mujoco.MjData(model)
        self.joints = [model.joint(name).qposadr[0] for name in names]
        self.signs = signs
        self.feet = [model.site(side + "_foot").id for side in ("left", "right")]
        self.torso = model.body("torso_link").id
        self.previous = None
        self.remaining = None
        self.front = None
        self.edge_height = None
        self.long_frames = 0
        self.long = False

    def observe(self, depth, up, camera):
        if self.rays is None:
            self.rays = (camera.dirs * camera.norm[:, None]).reshape(*depth.shape, 3)
        edge = overhead_edge(depth, up, self.rays, camera.offset)
        self.front, self.edge_height = edge if edge is not None else (None, None)

    def progress(self, angles, up):
        self.fk.qpos[self.joints] = angles * self.signs
        mujoco.mj_kinematics(self.model, self.fk)
        rot = self.fk.xmat[self.torso].reshape(3, 3)
        local = (self.fk.site_xpos[self.feet] - self.fk.xpos[self.torso]) @ rot
        axis = np.array([1.0, 0.0, 0.0]) - up * up[0]
        axis /= max(np.linalg.norm(axis), 0.01)
        heights = local @ up
        front = local @ axis
        i = int(heights.argmin())
        travel = (
            0.0
            if self.previous is None
            else np.clip(self.previous[i] - front[i], -0.04, 0.04)
        )
        self.previous = front
        return float(travel)

    def select(self, native, angles, up):
        if self.remaining is None and self.front is None:
            self.previous = None
            return native
        progress = self.progress(angles, up)
        if self.remaining is not None:
            self.remaining -= progress
        if self.front is not None:
            # Hold until the torso has cleared a possible short bar plus head margin.
            self.remaining = self.front + self.blind_length + 0.13
        if self.remaining is None or self.remaining <= 0:
            self.remaining = None
            self.long_frames = 0
            self.long = False
            return native
        self.long_frames = self.long_frames + 1 if native == 7 else 0
        if self.long_frames >= 15:
            self.long = True
        return 7 if self.long else 6
