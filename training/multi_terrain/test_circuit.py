import unittest

from circuit import CircuitProgress
from courses import make_circuit, make_course
from simulator import sim


class CircuitTests(unittest.TestCase):
    def test_one_layout_varies_each_family_and_reproduces_from_seed(self):
        c = make_course("circuit", 97)
        self.assertEqual(c, make_circuit(97))
        self.assertNotEqual(c.boxes, make_circuit(98).boxes)
        bars = [b for b in c.boxes if not b.bottom]
        self.assertEqual([round(100 * b.top) for b in bars], [5, 14, 21])
        self.assertGreater(c.boxes[0].start, sim.stair_blocks("up-down")[-1][2])
        self.assertTrue(all(a.end < b.start for a, b in zip(c.boxes, c.boxes[1:])))
        self.assertGreater(c.finish_x, c.boxes[-1].end)
        for short in (False, True):
            a, b = [
                b for b in c.boxes if b.bottom and ((b.end - b.start < 0.5) == short)
            ]
            self.assertGreater(abs((a.end - a.start) - (b.end - b.start)), 0.05)
            self.assertGreater(abs(a.bottom - b.bottom), 0.015)
            self.assertAlmostEqual(c.context(b.start)[6], b.start, places=4)
        with self.assertRaises(ValueError):
            make_circuit(97, [3, 15, 30])

    def test_roof_pass_requires_head_underneath_and_both_feet_past(self):
        c = make_circuit(2)
        roof = next(b for b in c.boxes if b.bottom)
        for y, z, expected in [
            (0, roof.bottom - 0.1, True),
            (roof.half_width + 1, 1.0, False),
            (0, roof.top + 0.1, False),
        ]:
            tracker = CircuitProgress(c, sim.stair_blocks("up-down"))
            feet = [(roof.start, 0)] * 2
            tracker.measure_roof(roof, (roof.start + 0.01, y, z), 0.05, feet, 1.0)
            head = (roof.end + 0.2, 0, 1.0)
            feet[0] = (roof.end + 0.2, 0)
            tracker.measure_roof(roof, head, 0.05, feet, 2.0)
            self.assertNotIn(roof.name, tracker.roof_pass_times)
            feet[1] = feet[0]
            tracker.measure_roof(roof, head, 0.05, feet, 3.0)
            self.assertEqual(roof.name in tracker.roof_pass_times, expected)
