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
    layout_seed: int | None = None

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

    def local_bar(self, x):
        bars = [box for box in self.boxes if box.bottom == 0.0]
        return next((b for b in bars if x < b.end + 0.45), bars[-1] if bars else None)

    @property
    def finish_x(self):
        return self.boxes[-1].end + 0.8 if self.name == "circuit" else None

    def context(self, x=None):
        # Shared by the simulator and imagination. First three are Hiking's v1 context.
        ctx = [self.rise, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if x is None and sum(b.bottom == 0 for b in self.boxes) > 1:
            raise ValueError(
                "A multi-bar course needs the current position for local geometry"
            )
        roofs = [box for box in self.boxes if box.bottom]
        if x is None and len(roofs) > 1:
            raise ValueError(
                "A multi-roof course needs the current position for local geometry"
            )
        boxes = self.boxes
        if x is not None:
            roof = next(
                (b for b in roofs if x < b.end + 0.45), roofs[-1] if roofs else None
            )
            boxes = tuple(b for b in (self.local_bar(x), roof) if b is not None)
        for box in boxes:
            offset = 6 if box.bottom else 3
            ctx[offset : offset + 3] = [box.start, box.end, box.bottom or box.top]
        return np.asarray(ctx, dtype=np.float32)


def make_bars(seed, heights_cm=None):
    rng = np.random.default_rng(seed)
    if heights_cm is None:
        heights_cm = np.concatenate(
            (
                [rng.uniform(0.5, 5)],
                rng.uniform(np.arange(5, 30, 5), np.arange(10, 35, 5)),
            )
        )
        rng.shuffle(heights_cm)
    if not len(heights_cm) or not all(
        np.isfinite(h) and 0 < h < 30 for h in heights_cm
    ):
        raise ValueError(
            "Each physical bar height must be strictly between 0 and 30 cm"
        )
    x = float(rng.uniform(1.6, 2.25))
    boxes = []
    for i, h in enumerate(heights_cm):
        width = float(rng.uniform(0.055, 0.11))
        boxes.append(Box(f"bar_{i + 1:02}", x, x + width, 0.0, float(h) / 100))
        x += width + rng.uniform(1.45, 2.10)
    return Course("bars", 0.0, tuple(boxes), 3.8 + (boxes[-1].end + 0.8) / 0.45, 0.5)


def make_course(kind, seed, *, duck_length=None, duck_span=None):
    if duck_length is not None and not 0 < duck_length < 0.5:
        raise ValueError("Short-bar length along travel must be between 0 and 0.5 m")
    if duck_span is not None and not (np.isfinite(duck_span) and duck_span > 0):
        raise ValueError("Short-bar lateral span must be finite and positive")
    if (duck_length is not None or duck_span is not None) and "duck" not in kind.split(
        "-"
    ):
        raise ValueError("Short-bar dimensions require a duck obstacle")
    if kind == "bars":
        return make_bars(seed)
    if kind == "circuit":
        return make_circuit(seed)
    if kind not in KINDS:
        raise ValueError(
            f"Unsupported course {kind!r}. Available courses: {(*KINDS, 'bars', 'circuit')}"
        )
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
                rng.uniform(0.32, 0.44) if name == "duck" else rng.uniform(0.70, 1.10)
            )
            if name == "duck" and duck_length is not None:
                length = duck_length
            span = (3.2 if duck_span is None else duck_span) if name == "duck" else 2.4
            clearance = rng.uniform(1.15, 1.22)
            boxes.append(
                Box(
                    "overhead",
                    start,
                    start + length,
                    clearance,
                    clearance + 0.16,
                    span / 2,
                )
            )
        elif name not in ("flat", "stairs"):
            raise ValueError(f"Unknown terrain: {name}")
    end = max((b.end for b in boxes), default=5.8 if rise else 2.4)
    return Course(kind, rise, tuple(boxes), 3.4 + (end + 0.75) / speed, speed)


def make_circuit(seed, heights_cm=(5, 14, 21)):
    """Continuous route through the six active skills. Lengths run along travel."""
    if len(heights_cm) != 3 or not all(
        np.isfinite(h) and 0 < h < 30 for h in heights_cm
    ):
        raise ValueError(
            "The circuit needs three bar heights strictly between 0 and 30 cm"
        )
    rng = np.random.default_rng(seed)
    rise = float(rng.uniform(0.115, 0.145))
    end = 5.8  # Landing after the up-down staircase in replay.stair_blocks.
    boxes = []
    heights = iter(heights_cm)
    first_roofs = {}
    for name in ("bar_1", "short_1", "bar_2", "long_1", "bar_3", "short_2", "long_2"):
        start = end + rng.uniform(1.55, 2.30)
        kind = name.split("_")[0]
        if kind == "bar":
            end = start + rng.uniform(0.055, 0.095)
            boxes.append(Box(name, start, end, 0.0, float(next(heights)) / 100))
            continue
        short = kind == "short"
        if kind not in first_roofs:
            length = rng.uniform(0.32, 0.44) if short else rng.uniform(0.70, 1.10)
            bottom = rng.uniform(1.185, 1.22)
            first_roofs[kind] = (length, bottom)
        else:
            first_length, first_bottom = first_roofs[kind]
            if short:
                length = (
                    rng.uniform(0.26, 0.30)
                    if first_length > 0.38
                    else rng.uniform(0.45, 0.49)
                )
            else:
                length = (
                    rng.uniform(0.60, 0.68)
                    if first_length > 0.90
                    else rng.uniform(1.12, 1.20)
                )
            bottom = (
                rng.uniform(1.16, 1.18)
                if first_bottom > 1.20
                else rng.uniform(1.22, 1.24)
            )
        end = start + length
        boxes.append(
            Box(name, start, end, bottom, bottom + 0.16, 1.6 if short else 1.2)
        )
    return Course("circuit", rise, tuple(boxes), 5.0 + (end + 1.0) / 0.40, 0.5, seed)
