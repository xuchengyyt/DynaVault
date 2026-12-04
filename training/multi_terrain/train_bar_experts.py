"""Fine-tune only parent 04, with separate optimization per height, using SuperMimic BPTT."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from torch import nn
from tensordict import TensorDict
from train_world import (
    MultiRunner,
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
)
from simulator import HERE
from model import load_policy
from bar_experts import BarChild, export_policy, NAMES
from world import ImaginedCourse, matrix_from_quat


class TimedCourse(ImaginedCourse):
    def reset(self, b):
        self.best_progress = None
        self.clean_prob = 1.0
        return super().reset(b)

    def observe(self, embedding):
        obs = super().observe(embedding)
        obs["distance"] = self.ctx[:, 3] - self.aux[:, 0]
        obs["height"] = self.ctx[:, 5]
        return obs

    def step(self, a):
        obs, r, done = super().step(a)
        # Feet are measured in MuJoCo for training the sensor model. In imagination
        # use its predicted ankle pose and velocity so gradients reach the action.
        c = self.score.last_columns
        xyz = c["body_pos_w"][:, self.score.feet]
        rot = matrix_from_quat(
            c["body_quat_w"][:, self.score.feet].reshape(-1, 4)
        ).reshape(-1, 2, 3, 3)
        tips = xyz[:, :, None, :] + torch.einsum("bfij,pj->bfpi", rot, self.sole_points)
        front = tips[..., 0].amax(-1)
        heel = tips[..., 0].amin(-1)
        sole = tips[..., 2].amin(-1)
        overlap = ((front - self.ctx[:, 3:4] + 0.015) / 0.025).sigmoid() * (
            (self.ctx[:, 4:5] + 0.015 - heel) / 0.025
        ).sigmoid()
        low = ((self.ctx[:, 5:6] + 0.03 - sole) / 0.025).sigmoid()
        descent = (-c["body_lin_vel_w"][:, self.score.feet, 2]).clamp(0.0, 1.5)
        risk = overlap * low
        progress = ((heel.amin(1) - self.ctx[:, 4] - 0.015) / 0.035).sigmoid()
        if self.best_progress is None:
            self.best_progress = progress.detach()
        advance = (progress - self.best_progress).clamp_min(0)
        self.best_progress = torch.maximum(self.best_progress, progress)
        self.clean_prob = torch.minimum(
            torch.ones_like(r) * self.clean_prob, 1 - risk.amax(1)
        )
        return (
            obs,
            r
            + advance * (1 + 0.25 * self.clean_prob)
            - (0.045 * risk * (1 + descent)).mean(1),
            done,
        )


class ExpertActor(nn.Module):
    def __init__(self, base, parent, child):
        super().__init__()
        self.base = base
        self.parent = parent
        self.child = child

    def forward(self, obs):
        x, tag = obs["actor"], obs["skill"]
        parent = self.parent.residual(x, tag)
        r = torch.where(
            (tag == 3)[:, None], self.child(x, obs["distance"], obs["height"]), parent
        )
        return self.base(x) + 0.8 * obs["prev_offset"] + 0.2 * r


def starts_by_height(r, paths):
    groups = [[] for _ in NAMES]
    for path in paths:
        e = r.read(path)
        st, c, a = r.tensors(e)
        ids = torch.arange(35, len(st) - 1)
        distance = c[ids, 3] - st[ids, 0]
        ids = ids[(distance < 0.63) & (distance > -0.31)]
        if not len(ids):
            continue
        depth = torch.from_numpy(e["depth"]).flatten(1)
        batch = TensorDict(
            dict(
                state=st[ids],
                sim_ctx=c[ids],
                actor_obs=torch.from_numpy(e["x"])[ids],
                amp=torch.from_numpy(e["amp"])[ids - 1],
                prev_offset=torch.from_numpy(e["a"] - e["base"])[ids - 1],
                depth_history=depth[ids[:, None] + torch.arange(-35, 1)],
            ),
            [len(ids)],
        )
        group = (c[ids, 5] >= 0.10).long() + (c[ids, 5] >= 0.20).long()
        for i in range(3):
            if (group == i).any():
                groups[i].append(batch[group == i])
    return [torch.cat(b) for b in groups]


def train(samples, out, rounds):
    from world import CourseRewards

    class TimingRewards(CourseRewards):
        def terms(self, cols):
            self.last_columns = cols
            return super().terms(cols)

    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "results/policy.pt", out / "warmstart.pt")
    torch.manual_seed(5741)
    torch.set_num_threads(2)
    runner = MultiRunner(
        samples, out, rounds, dynamics_checkpoint=HERE / "results/world_final.pt"
    )
    parent = load_policy(out / "warmstart.pt").requires_grad_(False)
    score = TimingRewards(runner.walk)
    env = TimedCourse(
        runner.dynamics,
        runner._representation,
        runner.heads,
        score,
        runner.amp,
        runner.preview.encoder,
        base=runner.preview.actor,
    )
    env.sole_points = torch.tensor([[-0.054, 0.0, -0.035], [0.132, 0.0, -0.035]])
    cfg = ActorCriticPolicyLearnerCfg(
        batch_size=20, num_batches=2, horizon=32, lr=0.00020
    )
    cfgs = [BarChild(parent) for _ in range(4)]
    agents = [
        ActorCriticPolicyLearner(
            ExpertActor(runner.preview.actor, parent, m),
            deepcopy(runner.policy_learner.critic),
            env,
            cfg,
        )
        for m in cfgs
    ]
    starts = starts_by_height(runner, sorted(samples.glob("train-*.npz")))
    initial = deepcopy(cfgs[0].state_dict())
    record = dict(
        training_transitions=runner.stats["physical_steps"],
        validation_horizon_24_root_error_m=runner.holdout(),
        starts_per_height=[len(bank) for bank in starts],
        updates=[],
        horizon=32,
        height_edges_cm=[10, 20],
        seed=5741,
    )
    for it in range(rounds):
        row = {}
        for g in np.roll(np.arange(3), it % 3):
            bank = starts[g]
            batches = [
                bank[torch.randint(len(bank), (cfg.batch_size,))]
                for _ in range(cfg.num_batches)
            ]
            for index, name in ((g, NAMES[g]), (3, "pooled_" + NAMES[g])):
                stats = agents[index].update(batches)
                row[name] = {k: float(v) for k, v in stats.items()}
                if not all(np.isfinite(list(row[name].values()))):
                    raise RuntimeError(row)
        record["updates"].append(row)
        if (it + 1) in (1, 3, 6, rounds):
            export_policy(parent, cfgs[:3], out / f"split-{it + 1:02}.pt")
            export_policy(parent, cfgs[3:], out / f"pooled-{it + 1:02}.pt")
        print("round", it + 1, flush=True)
    record["parameter_delta_l2"] = [
        float(
            torch.cat(
                [(m.state_dict()[k] - v).flatten() for k, v in initial.items()]
            ).norm()
        )
        for m in cfgs
    ]
    (out / "bar_training.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("samples", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=8)
    args = p.parse_args()
    train(args.samples, args.out, args.rounds)
