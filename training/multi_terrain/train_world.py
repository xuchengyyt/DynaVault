"""Online multi-expert training in the official SuperMimic runner."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np
import torch
from torch import nn
from tensordict import TensorDict
from simulator import ROOT, HERE, make_course, run, sim
from train import (
    Runner,
    HikingReplay,
    FieldSpec,
    WorldModel,
    create_representation,
    WorldModelLearner,
    WorldModelLearnerCfg,
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
    PreviewPolicy,
    EXPORT,
    SensorHeads,
    WIDTHS,
    latest,
)
from courses import ACTIVE
from model import load_policy, save_policy
from world import (
    TraversalDynamics,
    CourseRewards,
    ImaginedCourse,
    SkillStyle,
    RoutedActor,
    features,
)


class BalancedReplay(HikingReplay):
    def sample(self, length, batch):
        if length != 1:
            return super().sample(length, batch)
        candidates = super().sample(1, 10 * batch)
        tags = candidates["skill"][:, 0]
        choices = []
        for skill in ACTIVE:
            ids = torch.where(tags == skill)[0]
            if len(ids):
                choices.append(
                    ids[torch.randint(len(ids), (max(1, batch // len(ACTIVE)),))]
                )
        idx = torch.cat(choices)
        if len(idx) < batch:
            idx = torch.cat([idx, torch.randint(len(tags), (batch - len(idx),))])
        return candidates[idx[:batch]]


class Log:
    def __init__(self, runner):
        self.runner = runner

    def log(self, it, loss_dict, **kwargs):
        r = self.runner
        row = {k: float(v) for k, v in loss_dict.items()}
        if not all(np.isfinite(list(row.values()))):
            raise RuntimeError(f"Nonfinite update: {row}")
        r.stats["updates"].append(row)
        save_policy(r.net, r.out / f"round-{it + 1:02}.pt")
        r.log()
        print("round", it + 1, row, flush=True)


class MultiRunner(Runner):
    def __init__(self, directory, out, rounds, dynamics_checkpoint=None):
        self.out = out
        self.round = 0
        self.env = NS(num_envs=1, reset=lambda: None)
        self.logger = Log(self)
        self.walk = sim.Policy("parkour_onboard_preview_stair")
        self.reward = CourseRewards(self.walk)
        self.ipos = self.reward.ipos
        self._representation = create_representation(
            "gencoord", 71, 29, 0.02, 10, self.reward.default, "rep_state"
        )
        self.dynamics = TraversalDynamics(self._representation, self.walk)
        v1 = torch.load(
            ROOT / "training/official_supermimic/results/training_selected.pt",
            weights_only=True,
        )
        dyn = v1["dynamics"]
        dyn["mlp.0.weight"] = torch.nn.functional.pad(dyn["mlp.0.weight"], (0, 11))
        if dynamics_checkpoint is not None:
            dyn = torch.load(dynamics_checkpoint, weights_only=True)["dynamics"]
        self.dynamics.load_state_dict(dyn)
        self._wm = WorldModel(self._representation, self.dynamics, nn.Identity(), 3, 29)
        schema = {
            k: FieldSpec(v)
            for k, v in dict(
                state=71,
                action=29,
                actor_obs=896,
                amp=670,
                sim_ctx=9,
                depth=576,
                prev_offset=29,
            ).items()
        }
        schema.update(
            skill=FieldSpec(dtype=torch.long),
            terminated=FieldSpec(dtype=torch.bool),
            truncated=FieldSpec(dtype=torch.bool),
        )
        self.replay_buffer = BalancedReplay(schema, 33000, 1)
        self.wcfg = WorldModelLearnerCfg(
            batch_size=48, horizon=8, num_batches=12, lr=0.0004
        )
        self.world_model_learner = WorldModelLearner(
            self.dynamics, self._representation, self.wcfg
        )
        self.pcfg = ActorCriticPolicyLearnerCfg(
            batch_size=24, num_batches=4, horizon=24, lr=0.00008
        )
        self.cfg = NS(
            max_iterations=rounds,
            wm=self.wcfg,
            policy=self.pcfg,
            log_interval=1,
            save_interval=rounds + 1,
            history_length=1,
            replay_ratio=48 * 8 * 12,
        )
        self.net = load_policy(out / "warmstart.pt")
        self.preview = PreviewPolicy(EXPORT)
        self.preview.actor.load_state_dict(v1["actor"])
        self.preview.requires_grad_(False).eval()
        self.actor = RoutedActor(self.net, self.preview.actor)
        eps = [self.read(p) for p in sorted(directory.glob("train-*.npz"))]
        self.valid = [self.read(p) for p in sorted(directory.glob("valid-*.npz"))]
        self.amp = SkillStyle(self.walk)
        self.refs = np.load(HERE / "data/leg_clips.npz")
        self.amp.fit(self.refs, eps, 100)
        xy = [self.insert(e) for e in eps]
        x, y = [torch.cat(v) for v in zip(*xy)]
        self.head_data = (x, y)
        self.heads = SensorHeads(x, y)
        self.heads.fit(x, y, 550)
        self.imag = ImaginedCourse(
            self.dynamics,
            self._representation,
            self.heads,
            self.reward,
            self.amp,
            self.preview.encoder,
            base=self.preview.actor,
        )
        critic = nn.Sequential(
            nn.Linear(78, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1)
        )
        critic.load_state_dict(v1["critic"])
        self.policy_learner = ActorCriticPolicyLearner(
            self.actor, critic, self.imag, self.pcfg
        )
        for _ in range(18):
            loss = self.world_model_learner.update(
                self.replay_buffer.sample(8, 48) for _ in range(8)
            )
        self.stats = {
            "episodes": len(eps),
            "physical_steps": sum(len(e["a"]) for e in eps),
            "updates": [],
            "online": [],
            "pretraining_state_loss": float(loss["Loss/state"]),
        }
        self.log()
        print("prefit complete", self.stats["physical_steps"], flush=True)

    def read(self, path):
        with np.load(path) as data:
            return {k: data[k] for k in data.files if k != "metrics"}

    def sensor_rows(self, e):
        st, c, a = self.tensors(e)
        nxt = st[1:]
        prev = latest(torch.from_numpy(e["x"][:-1, :768]), WIDTHS, 8)[:, -29:]
        x = features(
            self._representation.represent(nxt), nxt[:, :7], c[:-1], a[:-1], prev
        )
        y = torch.from_numpy(e["sensor"][:-1]).clone()
        y[:, :6] -= self.ipos.repeat(2)
        return x, torch.cat([y, torch.from_numpy(e["depth"][1:]).flatten(1)], 1)

    def insert(self, e):
        st, c, a = self.tensors(e)
        self.world_model_learner.update_normalization(st, a)
        cols = {
            k: torch.from_numpy(e[key])
            for k, key in dict(
                actor_obs="x",
                amp="amp",
                depth="depth",
                skill="label",
                terminated="terminated",
            ).items()
        }
        cols.update(
            state=st,
            sim_ctx=c,
            action=a,
            prev_offset=torch.from_numpy(e["a"] - e["base"]),
        )
        cols["depth"] = cols["depth"].flatten(1)
        cols["skill"] = cols["skill"].long()
        cols["terminated"] = cols["terminated"].bool()
        for i in range(1, len(st)):
            row = {
                k: v[i - 1 if k in ("amp", "prev_offset") else i]
                for k, v in cols.items()
            }
            row["truncated"] = torch.tensor(i == len(st) - 1)
            self.replay_buffer.insert(TensorDict(row, []).unsqueeze(0))
        return self.sensor_rows(e)

    def step(self):
        kind = (
            "step-duck",
            "crouch-step",
            "stairs",
            "duck-step",
            "step-crouch",
            "step",
        )[self.round % 6]
        seed = 4000 + self.round
        metrics, e = run(
            make_course(kind, seed),
            "learned",
            self.net,
            collect=True,
            noise=0.035,
            seed=seed,
            height_margin=0.0,
        )
        x, y = self.insert(e)
        self.heads.fit(
            torch.cat((self.head_data[0], x)),
            torch.cat((self.head_data[1], y)),
            30,
            0.0002,
        )
        self.amp.fit(self.refs, [e], 10)
        self.stats["online"].append(
            dict(course=kind, steps=len(e["a"]), success=metrics["success"])
        )
        self.round += 1
        return len(e["a"])

    @torch.no_grad()
    def holdout(self):
        errors = []
        for ep in self.valid:
            st, c, a = self.tensors(ep)
            ids = torch.arange(0, len(st) - 25, 8)
            aux = st[ids, :7]
            rep = self._representation.represent(st[ids])
            for t in range(24):
                aux, rep = self.dynamics(rep, a[ids + t], aux, c[ids + t])
            errors.append((aux[:, :3] - st[ids + 24, :3]).norm(dim=1))
        return float(torch.cat(errors).mean())

    def log(self):
        (self.out / "world_training.json").write_text(json.dumps(self.stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=6)
    a = p.parse_args()
    torch.manual_seed(137)
    torch.set_num_threads(2)
    r = MultiRunner(a.data, a.output, a.rounds)
    with patch(
        "supermimic.runners.supermimic_runner.log_model_artifact", lambda *_: None
    ):
        r.run()
    r.stats["holdout_24_step_position_mean_m"] = r.holdout()
    r.log()
    torch.save(
        dict(
            dynamics=r.dynamics.state_dict(),
            sensors=r.heads.state_dict(),
            critic=r.policy_learner.critic.state_dict(),
            leg_discriminators=r.amp.discs.state_dict(),
        ),
        a.output / "world_final.pt",
    )
