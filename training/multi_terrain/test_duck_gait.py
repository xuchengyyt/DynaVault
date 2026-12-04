from collections import deque
from types import SimpleNamespace
import unittest

import numpy as np

from duck_gait import DuckGait, DuckGaitConfig
from simulator import sim


class DuckGaitTest(unittest.TestCase):
    def setUp(self):
        m = sim.scene(0.0, "up-down")
        self.gait = DuckGait(
            m, sim.G1.sim_joint_names, sim.G1.joint_signs, DuckGaitConfig()
        )
        zeros = np.zeros(len(sim.G1.sim_joint_names))
        self.walk = SimpleNamespace(default=zeros)
        self.obs = dict(
            velocity_commands=np.array([0.5, 0.0, 0.0]),
            joint_pos=zeros,
            projected_gravity=np.array([0.0, 0.0, -1.0]),
            base_ang_vel=np.zeros(3),
        )

    def test_other_experts_pass_through(self):
        for skill in (0, 1, 2, 3, 7):
            self.assertEqual(
                self.gait.command(skill, self.obs, self.walk, 0.02, None), 0.5
            )
            self.assertIsNone(self.gait.speed)

    def test_braking_is_selected_once_per_obstacle(self):
        memory = SimpleNamespace(remaining=0.5)
        knee = self.gait.knees[1]
        self.obs["joint_vel"] = np.zeros_like(self.obs["joint_pos"])
        self.assertFalse(self.gait.engage(6, memory, self.obs, self.walk))
        self.obs["joint_pos"][knee] = 0.6
        self.assertFalse(self.gait.engage(6, memory, self.obs, self.walk))
        memory.remaining = None
        self.gait.engage(0, memory, self.obs, self.walk)
        memory.remaining = 0.5
        self.obs["joint_vel"][knee] = 1.0
        self.assertTrue(self.gait.engage(6, memory, self.obs, self.walk))
        self.assertEqual(self.gait.profile, "strong")
        self.obs["joint_vel"][knee] = -1.0
        self.assertTrue(self.gait.engage(6, memory, self.obs, self.walk))
        self.assertEqual(self.gait.profile, "strong")

    def test_recovery_speed_ramp(self):
        self.gait.speed = 0.12
        next_speed = self.gait.command(0, self.obs, self.walk, 0.02, None)
        self.assertGreater(next_speed, 0.12)
        self.assertLessEqual(
            next_speed, 0.12 + self.gait.cfg.recovery_accel * 0.02 + 1e-12
        )
        self.assertEqual(self.gait.command(3, self.obs, self.walk, 0.02, None), 0.5)
        self.assertIsNone(self.gait.speed)

    def test_forward_command_and_history_stay_consistent(self):
        h = {
            "gravity": deque([np.ones(3)] * 2),
            "velocity_commands": deque(
                [np.array([0.5, 0.2, -0.1]), np.array([0.5, 0.2, -0.1])]
            ),
        }
        walk = SimpleNamespace(history=h, obs={"velocity_commands": {"scale": "null"}})
        x = np.concatenate([np.asarray(part).ravel() for part in h.values()])
        self.gait.replace_speed(walk, x, 0.14)
        self.assertEqual(x[9], 0.14)
        np.testing.assert_allclose(h["velocity_commands"][-1], [0.14, 0.2, -0.1])
        np.testing.assert_allclose(
            x, np.concatenate([np.asarray(part).ravel() for part in h.values()])
        )
