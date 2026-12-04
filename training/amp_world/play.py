"""Run Hiking with the official SuperMimic-trained actor or a comparison checkpoint."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("HIKING_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ROOT))
import replay  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent",
        choices=[
            "original",
            "world_amp",
            "supermimic_amp",
            "world_amp_legacy",
            "world_task",
        ],
        default="world_amp",
    )
    parser.add_argument("--course", choices=["up", "up-down"])
    parser.add_argument(
        "--straight",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Hiking's heading-error feedback to follow the staircase centerline",
    )
    parser.add_argument("--rise", type=float, default=0.15)
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--seconds", type=float, default=14.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.rise <= 0.3 or not 0 < args.speed <= 1 or args.seconds <= 0:
        parser.error(
            "Expected riser in [0,.3] m, speed in (0,1] m/s and positive duration"
        )
    official = args.agent in ("world_amp", "supermimic_amp")
    if args.course is None:
        args.course = "up-down" if official else "up"
    if args.straight is None:
        args.straight = official
    if args.output is None:
        args.output = HERE / "replays" / args.agent
    original_init = replay.Policy.__init__

    def init(policy, name):
        original_init(policy, name)
        if name == "parkour_onboard_preview_stair" and args.agent != "original":
            if official:
                actor = ROOT / "training/official_supermimic/results/hiking_actor.onnx"
            else:
                tag = "world_amp" if args.agent == "world_amp_legacy" else args.agent
                actor = HERE / "results" / (tag + ".onnx")
            policy.actor = ort.InferenceSession(
                str(actor),
                policy.options,
                providers=["CPUExecutionProvider"],
            )

    with patch.object(replay.Policy, "__init__", init):
        replay.run(args)
