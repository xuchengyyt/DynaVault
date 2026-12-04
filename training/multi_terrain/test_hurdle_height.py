"""Regression for metric height inflation in the tilted Hiking camera frame."""

from dataclasses import replace
import unittest
import mujoco
import numpy as np
from courses import make_course
from hurdle_height import DepthHeightMargin
from simulator import sim


def capture(walk, boxes):
    m = sim.scene(0.0, "up-down", boxes)
    d = mujoco.MjData(m)
    for i, name in enumerate(sim.G1.sim_joint_names):
        d.qpos[m.joint(name).qposadr] = walk.default[i] * sim.G1.joint_signs[i]
    mujoco.mj_forward(m, d)
    d.qpos[2] += 0.001 - min(
        d.site(side + "_foot").xpos[2] for side in ("left", "right")
    )
    mujoco.mj_forward(m, d)
    camera = sim.DepthCamera(walk.camera_cfg, walk.obs["depth_image"])
    torso = m.body("torso_link").id
    depth, _ = camera.read(m, d, torso)
    return camera, depth, d.xmat[torso].reshape(3, 3)[2].copy()


class HeightMarginTest(unittest.TestCase):
    def test_projects_visible_bar_up_in_meters(self):
        walk = sim.Policy("parkour_onboard_preview_stair")
        b = make_course("step", 439).boxes[0]
        b = replace(b, start=1.15, end=1.15 + b.end - b.start)
        cam, raw, up = capture(walk, (b,))
        _, taller, _ = capture(walk, (replace(b, top=b.top + 0.10),))
        original = raw.copy()
        padded = DepthHeightMargin(0.10)(raw, up, cam)
        np.testing.assert_array_equal(raw, original)
        expected = raw - taller > 0.03
        actual = raw - padded > 0.03
        overlap = (actual & expected).sum() / (actual | expected).sum()
        self.assertGreater(overlap, 0.8)
        cam, flat, up = capture(walk, ())
        np.testing.assert_array_equal(DepthHeightMargin(0.10)(flat, up, cam), flat)


if __name__ == "__main__":
    unittest.main()
