import unittest
import numpy as np

from courses import make_course
from overhead import OverheadMemory, overhead_front
from simulator import sim


class OverheadTest(unittest.TestCase):
    def test_isolated_overhead_edge(self):
        rays = np.zeros((36, 64, 3))
        rays[..., 0] = 1.0
        off = np.zeros(3)
        up = np.array([0.0, 0.0, 1.0])
        d = np.ones((36, 64))
        self.assertIsNone(overhead_front(d, up, rays, off))
        d[1:4, 4:60] = 0.2
        self.assertAlmostEqual(overhead_front(d, up, rays, off), 0.2)
        rays[..., 2] = -2.0
        self.assertIsNone(overhead_front(d, up, rays, off))

    def test_dropout_while_stationary(self):
        m = sim.scene(0.0, "up-down")
        router = OverheadMemory(m, sim.G1.sim_joint_names, sim.G1.joint_signs)
        angles = np.zeros(len(sim.G1.sim_joint_names))
        up = np.array([0.0, 0.0, 1.0])
        self.assertEqual(router.select(0, angles, up), 0)
        router.front = 0.2
        self.assertEqual(router.select(0, angles, up), 6)
        router.front = None
        for _ in range(100):
            self.assertEqual(router.select(0, angles, up), 6)
        # The latch can release once encoder odometry covers the blind distance.
        router.progress = lambda angles, up: 0.02
        for _ in range(60):
            skill = router.select(0, angles, up)
        self.assertEqual(skill, 0)

    def test_short_bar_dimensions_and_class(self):
        c = make_course("duck", 439)
        b = c.boxes[0]
        self.assertAlmostEqual(2 * b.half_width, 3.2)
        self.assertTrue(0.32 <= b.end - b.start <= 0.44)
        self.assertEqual(c.label(b.start), 6)
        self.assertEqual(
            make_course("duck", 439, duck_length=0.25).boxes[0].bottom, b.bottom
        )
        for bad in [0.0, 0.5, float("nan")]:
            with self.assertRaises(ValueError):
                make_course("duck", 439, duck_length=bad)
        with self.assertRaises(ValueError):
            make_course("flat", 439, duck_span=3.2)
