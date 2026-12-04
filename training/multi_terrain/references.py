"""Extract 50 Hz leg-angle reference clips from the two checked public releases."""

import argparse
import hashlib
import io
from pathlib import Path
import struct
import tarfile
import numpy as np
from scipy.spatial.transform import Rotation

LEGS = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
        "hip_pitch",
        "hip_roll",
        "hip_yaw",
        "knee",
        "ankle_pitch",
        "ankle_roll",
    )
]


def prepare(archive, squat, out):
    if (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        != "df645d933fff5415714d26748537c6662713db580ee0746f1c4141931d4d09c5"
    ):
        raise ValueError("Unexpected PHP database release")
    if (
        hashlib.sha256(squat.read_bytes()).hexdigest()
        != "86ee11db4028b6dba8892e5cccac1dc14bc34c78fd3cc49dd0b21fe0a95ec3b0"
    ):
        raise ValueError("Unexpected MoRE squat reference")
    with tarfile.open(archive) as tar:
        f = io.BytesIO(tar.extractfile("database_g1_hurdle.bin").read())

    def array(dim):
        n, k = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(n * k * dim * 4), "<f4").reshape(n, k, dim)

    def ints():
        n = struct.unpack("<I", f.read(4))[0]
        return np.frombuffer(f.read(n * 4), "<i4")

    array(3)
    array(3)
    q = array(4)[:, -29:, :][:, :12, :]
    array(3)
    ints()
    starts, stops = ints(), ints()
    v = (
        Rotation.from_quat(q.reshape(-1, 4), scalar_first=True)
        .as_rotvec()
        .reshape(-1, 12, 3)
    )
    angles = v[:, np.arange(12), [1, 0, 2, 1, 1, 0] * 2]
    refs = {"squat": np.load(squat)[:, 12:24].astype("f"), "names": np.array(LEGS)}
    for i, (a, b) in enumerate(zip(starts, stops)):
        seg = angles[a:b]
        times = np.arange(0, len(seg) - 1, 60 / 50)
        refs[f"hurdle_{i}"] = np.stack(
            [np.interp(times, np.arange(len(seg)), col) for col in seg.T], 1
        ).astype("f")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **refs)
    print({k: len(v) for k, v in refs.items() if k != "names"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("archive", "squat", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    prepare(a.archive, a.squat, a.output)
