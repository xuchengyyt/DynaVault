import unittest
from types import SimpleNamespace
import numpy as np
from footfall import FootSample, first_placement


class FirstPlacementTest(unittest.TestCase):
    def sample(self, i, center, toe, load):
        return FootSample(
            i * 0.02,
            0.9,
            0.6,
            np.array([center, 0.6]),
            np.array([toe, 0.7]),
            np.array([load, 300.0]),
        )

    def test_edge_load_counts_even_if_the_same_foot_later_recovers(self):
        samples = [
            self.sample(
                i,
                0.93 if i < 5 else 1.06,
                1.02,
                55.0 if i in (1, 2, 3, 6, 7, 8) else 0.0,
            )
            for i in range(9)
        ]
        result = first_placement(samples, SimpleNamespace(start=1.0))
        self.assertFalse(result["placed"])
        self.assertEqual(result["center_from_front_cm"], -7.0)
        self.assertEqual(result["supported_samples"], 3)

    def test_a_brief_touch_does_not_hide_a_supported_landing(self):
        samples = [
            self.sample(
                i, 0.93 if i < 4 else 1.06, 1.02, 65.0 if i in (1, 4, 5, 6) else 0.0
            )
            for i in range(7)
        ]
        result = first_placement(samples, SimpleNamespace(start=1.0))
        self.assertTrue(result["placed"])
        self.assertEqual(result["support_time_s"], 0.08)
        self.assertEqual(result["side"], "left")


if __name__ == "__main__":
    unittest.main()
