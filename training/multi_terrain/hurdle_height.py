"""Perception-only inflation of visible low obstacles and independent foot measurements."""

import mujoco
import numpy as np
from scipy.ndimage import find_objects, label


class DepthHeightMargin:
    def __init__(self, margin_m):
        if not np.isfinite(margin_m) or not 0 <= margin_m <= 0.25:
            raise ValueError("Depth height margin must be in [0, 0.25] m")
        self.margin = margin_m
        self.observed_frames = 0
        self.max_changed_pixels = 0
        self.rays = None
        self.observation = None

    def __call__(self, depth, up, camera):
        self.observation = None
        if self.rays is None:
            self.rays = (camera.dirs * camera.norm[:, None]).reshape(*depth.shape, 3)
            # Invert P = d * (ray00 + u * ray_du + v * ray_dv).
            top = self.rays[0, 0]
            self.projection = np.linalg.inv(
                [top, self.rays[0, 1] - top, self.rays[1, 0] - top]
            )
        valid = (depth > 0.22) & (depth < camera.max_depth - 0.002)
        if valid.sum() < 30:
            return depth
        height = (self.rays @ up) * depth
        # Fit the support level to the lower tail of valid body-frame returns.
        floor = np.percentile(height[valid], 12)
        floor_points = valid & (np.abs(height - floor) < 0.002)
        if floor_points.sum() < 30:
            return depth
        floor = np.median(height[floor_points])
        height = height - floor
        mask = valid & (height >= 0.001) & (height <= 0.301)
        components, count = label(mask, np.ones((3, 3), dtype=bool))
        if not count:
            return depth
        support = np.where(floor_points, depth, 0).max(axis=0)
        selected = np.zeros_like(mask)
        estimates = []
        for index, (rows, cols) in enumerate(find_objects(components), 1):
            if cols.stop - cols.start < 9:
                continue
            rr, cc = np.where(components[rows, cols] == index)
            rr += rows.start
            cc += cols.start
            # An isolated bar has a top and visible ground beyond it.
            if np.mean(support[cc] > depth[rr, cc] + 0.10) < 0.5:
                continue
            # A stair riser continues above the low band. Reject pixels backed
            # by a taller surface at comparable optical depth in the same columns.
            columns = np.unique(cc)
            row_depth = np.full(depth.shape[1], np.inf)
            np.minimum.at(row_depth, cc, depth[rr, cc])
            taller = valid[:, columns] & (height[:, columns] > 0.305)
            adjacent = np.abs(depth[:, columns] - row_depth[columns]) < 0.27
            if np.mean(np.any(taller & adjacent, axis=0)) >= 0.25:
                continue
            selected[rr, cc] = True
            # Relative forward range in the horizontal torso frame, before inflation.
            forward = np.array([1.0, 0.0, 0.0]) - up * up[0]
            forward /= np.linalg.norm(forward).clip(0.01)
            points = self.rays[rr, cc] * depth[rr, cc, None] + camera.offset
            estimates.append(
                (
                    float(np.median(points @ forward)),
                    float(np.quantile(height[rr, cc], 0.97)),
                )
            )
        if estimates:
            self.observation = min(estimates)
        v, u = np.nonzero(selected)
        if not len(u) or self.margin == 0:
            return depth
        # Extrude the observed surface along gravity-up. Z-buffer in optical depth.
        # Samples overlap at G1's camera resolution for the supported range.
        raw = depth[v, u]
        lifted = depth.copy()
        delta = up @ self.projection
        offsets = np.linspace(
            0, self.margin, max(2, int(np.ceil(self.margin / 0.008)) + 1)
        )[1:, None]
        dd, du, dv = (offsets * k for k in delta)
        z = raw + dd
        x = np.rint((raw * u + du) / z).astype(int)
        y = np.rint((raw * v + dv) / z).astype(int)
        h, w = depth.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0)
        np.minimum.at(lifted, (y[inside], x[inside]), z[inside])
        changed = int(np.count_nonzero(depth - lifted > 0.002))
        self.observed_frames += int(changed > 0)
        self.max_changed_pixels = max(self.max_changed_pixels, changed)
        return lifted


class FootClearance:
    """Sole height and exact XZ capsule section at the bar centerline."""

    def __init__(self, model, box):
        self.box = box
        self.center = (box.start + box.end) / 2
        self.ids = np.array(
            [
                [model.geom(f"{side}_foot{i}_collision").id for i in range(1, 8)]
                for side in ("left", "right")
            ]
        )
        self.halves = model.geom_size[self.ids, 1, None]
        self.radius = model.geom_size[self.ids, 0]
        self.minimum = np.full(2, np.inf)
        self.peak = np.full(2, -np.inf)
        self.peak_time = np.zeros(2)
        self.peak_x = np.zeros(2)
        self.first_contact = {}
        self.previous_tail = np.full(2, -np.inf)
        self.crossed_in_lane = np.zeros(2, dtype=bool)
        self.passed_at = None
        self.approached = False
        self.names = {
            int(i): side for ids, side in zip(self.ids, ("left", "right")) for i in ids
        }

    def contact(self, model, d, geom, contact):
        side = self.names.get(geom)
        if side and side not in self.first_contact:
            point = contact.pos
            velocity = np.empty(6)
            mujoco.mj_objectVelocity(
                model, d, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0
            )
            point_velocity = velocity[3:] + np.cross(
                velocity[:3], point - d.geom_xpos[geom]
            )
            self.first_contact[side] = dict(
                time_s=float(d.time),
                x_m=float(point[0]),
                height_m=float(point[2]),
                abs_vertical_normal=float(abs(contact.frame[2])),
                foot_point_vertical_velocity_m_s=float(point_velocity[2]),
            )

    def update(self, d):
        if abs(d.qpos[0] - self.center) > 0.9:
            return
        pos = d.geom_xpos[self.ids]
        self.approached = True
        direction = d.geom_xmat[self.ids].reshape(2, 7, 3, 3)[..., 2]
        halfaxis = self.halves * direction
        a, b = pos - halfaxis, pos + halfaxis
        tail = (np.minimum(a[:, :, 0], b[:, :, 0]) - self.radius).min(axis=1)
        inside = (np.maximum(np.abs(a[:, :, 1]), np.abs(b[:, :, 1])) + self.radius).max(
            axis=1
        ) < self.box.half_width
        crossed = (self.previous_tail <= self.box.end) & (tail > self.box.end)
        self.crossed_in_lane[crossed] = inside[crossed]
        self.previous_tail = tail
        if (
            self.passed_at is None
            and self.crossed_in_lane.all()
            and np.all(tail > self.box.end)
        ):
            self.passed_at = float(d.time)
        near = (abs(pos[:, :, 0].mean(axis=1) - self.center) < 0.23) & (
            np.abs(pos[:, :, 1]).max(axis=1) < self.box.half_width - 0.03
        )
        sole = (np.minimum(a[:, :, 2], b[:, :, 2]) - self.radius).min(axis=1)
        higher = near & (sole > self.peak)
        self.peak[higher] = sole[higher]
        self.peak_time[higher] = d.time
        self.peak_x[higher] = pos[higher, :, 0].mean(axis=1) - self.box.start
        # Lowest capsule point at X=center, constrained to the finite segment.
        dx = b[:, :, 0] - a[:, :, 0]
        dz = b[:, :, 2] - a[:, :, 2]
        length = np.hypot(dx, dz)
        ideal_x = self.center - self.radius * dz * np.sign(dx) / np.maximum(
            length, 1e-12
        )
        t = np.clip((ideal_x - a[:, :, 0]) / np.where(abs(dx) > 1e-10, dx, 1.0), 0, 1)
        t = np.where(abs(dx) > 1e-10, t, (dz < 0).astype(float))
        offset = a[:, :, 0] + t * dx - self.center
        gap = (
            a[:, :, 2]
            + t * dz
            - np.sqrt(np.maximum(0, self.radius**2 - offset**2))
            - self.box.top
        )
        gap = np.where((abs(offset) <= self.radius) & near[:, None], gap, np.inf)
        self.minimum = np.minimum(self.minimum, gap.min(axis=1))

    def report(self):
        return {
            side: dict(
                min_over_bar_center_m=float(low) if np.isfinite(low) else None,
                peak_sole_height_near_bar_m=float(high) if np.isfinite(high) else None,
                peak_time_s=float(self.peak_time[i]) if np.isfinite(high) else None,
                foot_center_x_from_front_at_peak_m=float(self.peak_x[i])
                if np.isfinite(high)
                else None,
                first_contact=self.first_contact.get(side),
            )
            for i, (side, low, high) in enumerate(
                zip(("left", "right"), self.minimum, self.peak)
            )
        }
