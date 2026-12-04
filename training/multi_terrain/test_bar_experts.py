"""Checks for hierarchy, height boundaries and per-obstacle score accounting."""

import unittest
import numpy as np
import torch
from bar_experts import BarPolicy, height_class
from model import MultiPolicy
from courses import make_bars


class NestedExpertsTest(unittest.TestCase):
    def test_other_parent_class_cannot_select_a_child(self):
        policy = BarPolicy(MultiPolicy(), 3)
        x = np.zeros(896, dtype=np.float32)
        old = np.ones(29, dtype=np.float32)
        for _ in range(10):
            action, child = policy.select_child(x, 6, old, (0.4, 0.23), None, 0.5)
            self.assertIs(action, old)
            self.assertIsNone(child)
        self.assertEqual(policy.select_child(x, 3, old, (0.39, 0.23), None, 0.5)[1], 2)
        self.assertEqual(
            [height_class(x) for x in (0.0999, 0.10, 0.1999, 0.20, 0.2999)],
            [0, 1, 1, 2, 2],
        )

    def test_gradients_are_private(self):
        policy = BarPolicy(MultiPolicy(), 3)
        child = policy.children04[1]
        child(
            torch.ones(1, 896), torch.tensor([0.21]), torch.tensor([0.14])
        ).sum().backward()
        self.assertTrue(all(p.grad is not None for p in child.parameters()))
        self.assertTrue(
            all(
                p.grad is None
                for i in (0, 2)
                for p in policy.children04[i].parameters()
            )
        )
        self.assertTrue(all(p.grad is None for p in policy.shared.parameters()))

    def test_route_preserves_order_and_local_context(self):
        c = make_bars(439, (27, 5, 15, 21))
        self.assertEqual([round(b.top * 100) for b in c.boxes], [27, 5, 15, 21])
        for b in c.boxes:
            self.assertAlmostEqual(c.context(b.start)[5], b.top, places=5)
        with self.assertRaises(ValueError):
            make_bars(1, [30])
        with self.assertRaises(ValueError):
            make_bars(1, [0])


if __name__ == "__main__":
    unittest.main()
