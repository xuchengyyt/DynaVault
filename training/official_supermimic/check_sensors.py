"""Check every reward formula against the native simulator using its measured sensor inputs."""

import argparse
from pathlib import Path
import json
from types import SimpleNamespace as NS

import torch
from hiking_env import SensorHeads, sensor_features
from train import (
    Runner,
    create_representation,
    read,
    ImaginedRewards,
    latest,
    WIDTHS,
    sim,
)


def check(path, checkpoint=None):
    ep = read(path)
    walk = sim.Policy("parkour_onboard_preview_stair")
    score = ImaginedRewards(walk)
    rep = create_representation(
        "gencoord", 71, 29, 0.02, 10, score.default, "rep_state"
    )
    stub = NS(
        ipos=torch.as_tensor(sim.scene(0.15).body("torso_link").ipos.copy()).float(),
        _representation=rep,
    )
    st, ctx, actions = Runner.tensors(stub, ep)
    inp = torch.from_numpy(ep["sensor"][:-1]).clone()
    inp[:, :6] -= stub.ipos.repeat(2)
    prop = latest(torch.from_numpy(ep["x"][:-1, :768]), WIDTHS, 8)
    estimated = None
    if checkpoint:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)[
            "sensors"
        ]
        targets = torch.cat((inp, torch.from_numpy(ep["depth"][1:]).flatten(1)), dim=1)
        feats = sensor_features(
            rep.represent(st[1:]), st[1:, :7], ctx[:-1], actions[:-1], prop[:, -29:]
        )
        net = SensorHeads(feats, targets)
        net.load_state_dict(weights)
        net.eval().requires_grad_(False)
        estimated = net(feats)
    modeled = []
    diffs = []
    with torch.no_grad():
        for i in range(0, len(inp), 24):
            sl = slice(i, i + 24)
            state = st[1:][sl]
            cols = score.columns(
                rep.represent(state),
                state[:, :7],
                inp[sl],
                ctx[:-1][sl],
                actions[:-1][sl],
                prop[sl, -29:],
                prop[sl, 6:9],
            )
            known = torch.from_numpy(ep["terms"][:-1][sl])
            diffs.append(score.terms(cols) - known)
            if estimated is not None:
                predicted_columns = score.columns(
                    rep.represent(state),
                    state[:, :7],
                    estimated[sl, :-576],
                    ctx[:-1][sl],
                    actions[:-1][sl],
                    prop[sl, -29:],
                    prop[sl, 6:9],
                )
                modeled.append(score.terms(predicted_columns) - known)
    d = torch.cat(diffs).abs()
    oracle = {k: float(v) for k, v in zip(ep["names"], d.amax(0))}
    if max(oracle.values()) > 1e-5:
        raise ValueError(f"Native sensor/reward mismatch: {oracle}")
    report = {"max_abs_per_term_using_measured_sensors": oracle}
    if modeled:
        m = torch.cat(modeled)
        report["learned_sensor_step_task_mae_on_recorded_states"] = (
            m.sum(-1).abs().mean().item()
        )
        report["learned_camera_depth_mae"] = (
            (estimated[:, -576:] - targets[:, -576:]).abs().mean().item()
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    report = check(args.data, args.checkpoint)
    print(report)
    args.output.write_text(json.dumps(report, indent=2))
