"""Measure first-foot placement in the physics replay. These signals never enter the actor."""

from typing import NamedTuple

import mujoco
import numpy as np
from simulator import Rollout


class FootSample(NamedTuple):
    time: float
    root_x: float
    root_vx: float
    center: np.ndarray
    toe: np.ndarray
    load: np.ndarray


class FootfallProbe(Rollout):
    def start(self, m, d, walk):
        super().start(m, d, walk)
        mon = next(iter(self.monitors.values()))
        self.foot_ids = mon.ids
        self.foot_side = {int(g): i for i, gs in enumerate(mon.ids) for g in gs}
        self.surfaces = {m.geom("floor").id, *self.monitors}
        self.trace = []

    def after(self, m, d):
        super().after(m, d)
        load = np.zeros(2)
        wrench = np.empty(6)
        for j, contact in enumerate(d.contact):
            a, b = contact.geom
            if a in self.surfaces:
                a, b = b, a
            if (
                a not in self.foot_side
                or b not in self.surfaces
                or contact.efc_address < 0
            ):
                continue
            if abs(contact.frame[2]) < 0.7:
                continue
            mujoco.mj_contactForce(m, d, j, wrench)
            load[self.foot_side[a]] += abs(contact.frame[2]) * max(wrench[0], 0.0)
        centers = d.geom_xpos[self.foot_ids, 0]
        axis_x = d.geom_xmat[self.foot_ids].reshape(2, 7, 3, 3)[:, :, 0, 2]
        toe = (
            centers
            + abs(axis_x) * m.geom_size[self.foot_ids, 1]
            + m.geom_size[self.foot_ids, 0]
        ).max(1)
        self.trace.append(
            FootSample(d.time, d.qpos[0], d.qvel[0], centers.mean(1), toe, load)
        )


def first_placement(trace, box):
    """A 4 mm toe tolerance catches front-edge strikes between 50 Hz control samples."""
    out = dict(attempted=False, placed=False)
    if not trace:
        return out
    times, roots, speeds, centers, toes, loads = map(np.asarray, zip(*trace))
    arrived = np.flatnonzero(roots >= box.start - 0.40)
    out["approach_time_s"] = (
        round(float(times[arrived[0]]), 3) if len(arrived) else None
    )
    attempts = (toes >= box.start - 0.004) & (abs(roots[:, None] - box.start) < 0.85)
    candidates = np.argwhere(attempts)
    if not len(candidates):
        return out
    first, side = candidates[0]
    out.update(
        attempted=True,
        side=("left", "right")[side],
        approach_vx_m_s=round(float(speeds[first]), 3),
        toe_at_front_s=round(float(times[first]), 3),
    )
    # Require three consecutive load samples. Select the FIRST such placement
    # of the same foot, including a landing in front of the bar after a strike.
    supported = loads[:, side] > 35.0
    if len(trace) - first < 3:
        return out
    windows = np.convolve(
        supported[first:].astype(int), np.ones(3, dtype=int), mode="valid"
    )
    contacts = np.flatnonzero(windows == 3)
    if not len(contacts):
        return out
    idx = first + contacts[0]
    x = centers[idx, side] - box.start
    unloaded = np.flatnonzero(~supported[idx:])
    stop = idx + unloaded[0] if len(unloaded) else len(trace)
    out.update(
        placed=bool(x >= 0.0),
        center_from_front_cm=round(float(100 * x), 2),
        support_time_s=round(float(times[idx]), 3),
        support_delay_s=round(float(times[idx] - times[first]), 3),
        supported_samples=int(stop - idx),
        first_support_n=round(float(loads[idx, side]), 1),
    )
    return out
