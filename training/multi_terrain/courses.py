"""Physical obstacles and privileged labels used for collecting training data."""

from dataclasses import dataclass
import numpy as np

SKILLS = (
    "walk",
    "ascend",
    "descend",
    "step_over",
    "side_step",
    "hand_vault",
    "duck",
    "crouch_walk",
    "hand_duck",
    "bear_crawl",
    "kneel_crawl",
    "prone_crawl",
)
ACTIVE = (0, 1, 2, 3, 6, 7)
CAPACITY = 16
KINDS = (
    "flat",
    "stairs",
    "step",
    "duck",
    "crouch",
    "step-duck",
    "crouch-step",
    "duck-step",
    "step-crouch",
)


@dataclass(frozen=True)
class Box:
    name: str
    start: float
    end: float
    bottom: float
    top: float
    half_width: float = 1.2


@dataclass(frozen=True)
class Course:
    name: str
    rise: float
    boxes: tuple
    seconds: float
    speed: float

    def label(self, x):
        if self.rise:
            if 1.13 <= x < 3.40:
                return 1
            if 3.99 <= x < 6.05:
                return 2
        for box in self.boxes:
            if box.start - 0.49 <= x < box.end + 0.28:
                return (6 if box.end - box.start < 0.5 else 7) if box.bottom else 3
        return 0

    def context(self):
        # Shared by the simulator and imagination. First three are Hiking's v1 context.
        ctx = [self.rise, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for box in self.boxes:
            offset = 6 if box.bottom else 3
            ctx[offset : offset + 3] = [box.start, box.end, box.bottom or box.top]
        return np.asarray(ctx, dtype=np.float32)


def make_course(kind, seed):
    if kind not in KINDS:
        raise ValueError(f"Unsupported course {kind!r}. Available courses: {KINDS}")
    rng = np.random.default_rng(seed)
    speed = float(rng.uniform(0.47, 0.53))
    rise = float(rng.uniform(0.115, 0.163)) if kind == "stairs" else 0.0
    first = float(rng.uniform(1.6, 2.3))
    second = first + float(rng.uniform(2.0, 2.6))
    boxes = []
    for i, name in enumerate(kind.split("-")):
        start = first if i == 0 else second
        if name == "step":
            boxes.append(
                Box(
                    "hurdle",
                    start,
                    start + rng.uniform(0.055, 0.10),
                    0.0,
                    rng.uniform(0.045, 0.085),
                )
            )
        elif name in ("duck", "crouch"):
            length = (
                rng.uniform(0.10, 0.22) if name == "duck" else rng.uniform(0.70, 1.10)
            )
            clearance = rng.uniform(1.15, 1.22)
            boxes.append(
                Box("overhead", start, start + length, clearance, clearance + 0.16)
            )
        elif name not in ("flat", "stairs"):
            raise ValueError(f"Unknown terrain: {name}")
    end = max((b.end for b in boxes), default=5.8 if rise else 2.4)
    return Course(kind, rise, tuple(boxes), 3.4 + (end + 0.75) / speed, speed)
