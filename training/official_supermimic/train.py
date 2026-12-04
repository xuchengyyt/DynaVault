"""Official SuperMimic runner and learners with Hiking's task, perception and AMP."""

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
import wandb
from tensordict import TensorDict
from mjlab.utils.lab_api.math import matrix_from_quat
from supermimic.representations import create_representation
from supermimic.replay_buffer import ReplayBuffer, FieldSpec
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.learners.policy_learner import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
)
from supermimic.runners.supermimic_runner import SuperMimicRunner, WorldModel

from observations import ROOT, episode, sim
from hiking_env import (
    StairDynamics,
    SensorHeads,
    ImaginedRewards,
    HikingImagination,
    sensor_features,
)
from experiment import (
    AMP,
    expert_sequences,
    PreviewPolicy,
    export,
    WIDTHS,
    latest,
    EXPORT,
)
from collect import read


class HikingReplay(ReplayBuffer):
    def sample(self, sequence_length, batch_size):
        if sequence_length != 1:
            return super().sample(sequence_length, batch_size)
        window, _ = self.sample_causal(36, batch_size)
        sample = window[:, -1].clone()
        sample["depth_history"] = window["depth"]
        return sample.unsqueeze(1)


class Actor(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, obs):
        return self.net(obs["actor"])


class Logger:
    def __init__(self, runner):
        self.runner = runner

    def log(self, it, loss_dict, **kwargs):
        results = {k: float(v) for k, v in loss_dict.items()}
        if not all(np.isfinite(list(results.values()))):
            raise RuntimeError(f"Non-finite training update: {results}")
        self.runner.training_log.append(results)
        export(
            self.runner.policy_learner.actor.net,
            self.runner.out / f"actor-{it + 1:02}.onnx",
        )
        torch.save(
            dict(
                dynamics=self.runner.dynamics.state_dict(),
                sensors=self.runner.heads.state_dict(),
                critic=self.runner.policy_learner.critic.state_dict(),
                amp=self.runner.amp.discriminator.state_dict(),
                actor=self.runner.actor.net.state_dict(),
            ),
            self.runner.out / f"learner-{it + 1:02}.pt",
        )
        print("completed official actor/critic update", it + 1, results, flush=True)


class Runner(SuperMimicRunner):
    """Only the physical collector, Hiking interfaces, and local logging are task-specific."""

    def __init__(self, data, out, rounds):
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.env = NS(num_envs=1, reset=lambda: None)
        self.training_log = []
        self.collection = []
        self.round = 0
        self.logger = Logger(self)
        self.walk = sim.Policy("parkour_onboard_preview_stair")
        self.reward = ImaginedRewards(self.walk)
        self.ipos = torch.tensor(
            sim.scene(0.15).body("torso_link").ipos.copy(), dtype=torch.float32
        )
        default = torch.tensor(self.walk.default, dtype=torch.float32)
        self._representation = create_representation(
            "gencoord", 71, 29, 0.02, 10, default, "rep_state"
        )
        self.dynamics = StairDynamics(self._representation, self.walk)
        # Local context is encoded by StairDynamics rather than a randomized physics context.
        self._wm = WorldModel(
            representation=self._representation,
            dynamics=self.dynamics,
            sim_context=nn.Identity(),
            num_goals=3,
            num_actions=29,
        )
        self.spec = dict(
            state=71, action=29, actor_obs=896, amp=670, sim_ctx=3, depth=576
        )
        schema = {k: FieldSpec(v) for k, v in self.spec.items()}
        schema.update(
            terminated=FieldSpec(dtype=torch.bool),
            truncated=FieldSpec(dtype=torch.bool),
        )
        self.replay_buffer = HikingReplay(schema, 10000, 1)
        self.wcfg = WorldModelLearnerCfg(
            batch_size=48, num_batches=16, horizon=8, lr=0.001
        )
        self.world_model_learner = WorldModelLearner(
            self.dynamics, self._representation, self.wcfg
        )
        self.pcfg = ActorCriticPolicyLearnerCfg(
            batch_size=12, num_batches=1, horizon=32, lr=0.000002
        )
        self.cfg = NS(
            max_iterations=rounds,
            wm=self.wcfg,
            policy=self.pcfg,
            log_interval=1,
            save_interval=rounds + 1,
            history_length=1,
            replay_ratio=self.wcfg.batch_size * self.wcfg.num_batches * 8,
        )
        self.amp = AMP()
        self.amp.discriminator.load_state_dict(
            torch.load(
                ROOT / "training/amp_world/results/training_state.pt",
                weights_only=True,
                map_location="cpu",
            )["amp"]
        )
        self.expert = expert_sequences()[0]
        self.preview = PreviewPolicy(EXPORT)
        self.preview.encoder.requires_grad_(False).eval()
        self.actor = Actor(self.preview.actor)
        training = [read(p) for p in sorted(data.glob("train-*.npz"))]
        validation = [read(p) for p in sorted(data.glob("valid-*.npz"))]
        if len(training) < 2 or not validation:
            raise ValueError("Collect training and validation episodes first")
        train_rows = [self.insert(e) for e in training]
        x, y = [torch.cat(z) for z in zip(*train_rows)]
        vx, vy = self.sensor_rows(validation[0])
        self.heads = SensorHeads(x, y)
        self.heads.fit(x, y, 380)
        self.head_data = (x, y)
        self.imag = HikingImagination(
            self.dynamics,
            self._representation,
            self.heads,
            self.reward,
            self.amp,
            self.preview.encoder,
        )
        critic = nn.Sequential(
            nn.Linear(78, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1)
        )
        self.policy_learner = ActorCriticPolicyLearner(
            self.actor, critic, self.imag, self.pcfg
        )
        print("prefitting official dynamics", flush=True)
        for _ in range(16):
            stats = self.world_model_learner.update(
                self.replay_buffer.sample(8, 48) for _ in range(12)
            )
        self.validation = validation[0]
        self.checks = {
            "warmup_windows": 16 * 12 * 48,
            "amp_reference_frames": len(self.expert),
            "native_task_terms": len(self.reward.ss.terms),
            "bootstrap_real_steps": sum(len(e["x"]) for e in training),
            "sensor_holdout_depth_mae": float(
                (self.heads(vx)[:, -576:] - vy[:, -576:]).abs().mean()
            ),
            "last_warmup_state_loss": float(stats["Loss/state"]),
        }
        print("warmup", self.checks, flush=True)

    def tensors(self, e):
        x = torch.from_numpy(e["state"]).clone()
        r = matrix_from_quat(x[:, 3:7])
        # Body velocity reported by mjOBJ_BODY is measured at its COM.
        # Use that same point for integrating the torso's root pose.
        x[:, :3] += r @ self.ipos
        return x, torch.from_numpy(e["ctx"]), torch.from_numpy(e["a"])

    def sensor_rows(self, e):
        st, c, a = self.tensors(e)
        nxt = st[1:]
        p = latest(torch.from_numpy(e["x"][:-1, :768]), WIDTHS, 8)[:, -29:]
        feat = sensor_features(
            self._representation.represent(nxt), nxt[:, :7], c[:-1], a[:-1], p
        )
        sensors = torch.from_numpy(e["sensor"][:-1]).clone()
        sensors[:, :6] -= self.ipos.repeat(2)
        return feat, torch.cat(
            [sensors, torch.from_numpy(e["depth"][1:]).flatten(1)], -1
        )

    def insert(self, e):
        st, c, a = self.tensors(e)
        self.world_model_learner.update_normalization(st, a)
        x = torch.from_numpy(e["x"])
        real_amp = torch.from_numpy(e["amp"])
        depth = torch.from_numpy(e["depth"]).flatten(1)
        # Each stored state precedes its executed action. Termination belongs to that action.
        for i in range(1, len(st)):
            vals = {
                "state": st[i],
                "action": a[i],
                "actor_obs": x[i],
                "amp": real_amp[i - 1],
                "sim_ctx": c[i],
                "depth": depth[i],
                "terminated": torch.tensor(bool(e["terminated"][i])),
                "truncated": torch.tensor(i == len(st) - 1),
            }
            self.replay_buffer.insert(TensorDict(vals, []).unsqueeze(0))
        return self.sensor_rows(e)

    def step(self):
        actor_file = self.out / "collect-actor.onnx"
        export(self.actor.net, actor_file)
        h, v, course = [
            (0.13, 0.48, "up-down"),
            (0.15, 0.5, "up"),
            (0.16, 0.53, "up-down"),
            (0.14, 0.51, "up-down"),
        ][self.round % 4]
        ep = episode(h, v, 14, 0.055, 910 + self.round, actor_file, course)
        nx, ny = self.insert(ep)
        hx, hy = self.head_data
        self.heads.fit(torch.cat([hx, nx]), torch.cat([hy, ny]), 32, 0.0002)
        disc = self.amp.discriminator.train().requires_grad_(True)
        neg = torch.from_numpy(ep["amp"][10:])
        for _ in range(12):
            batch = NS(
                actor_states=neg[torch.randint(len(neg), (96,))],
                reference_states=self.expert[torch.randint(len(self.expert), (96,))],
                masks=None,
            )
            losses, _, _ = self.amp.compute_amp_losses(batch)
            self.amp.wasabi_gradient_step(
                sum(getattr(self.amp, k + "_coef", 1.0) * v for k, v in losses.items()),
                {},
            )
        disc.eval().requires_grad_(False)
        self.collection.append(ep["metrics"])
        self.round += 1
        return len(ep["x"])

    def _create_log_dir(self):
        return self.out

    def _init_wandb(self, log_dir):
        wandb.init(mode="disabled", project="hiking-official-local")

    def _cleanup(self):
        wandb.finish()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=4)
    args = p.parse_args()
    torch.manual_seed(1701)
    torch.set_num_threads(2)
    r = Runner(args.data, args.output, args.rounds)
    # Upstream's optional publisher accesses a remote registry. Save all checkpoints locally.
    with patch(
        "supermimic.runners.supermimic_runner.log_model_artifact", lambda *_: None
    ):
        r.run()
    val = r.validation
    st, ctx, act = r.tensors(val)
    ids = torch.arange(8, len(st) - 33, 8)
    with torch.no_grad():
        init = st[ids]
        aux = init[:, :7]
        rep = r._representation.represent(init)
        for j in range(32):
            aux, rep = r.dynamics(rep, act[ids + j], aux, ctx[ids])
            if j + 1 in (1, 7, 32):
                gt = st[ids + j + 1]
                r.checks[f"heldout_{j + 1}step_joint_mae_rad"] = float(
                    (rep[:, 10:39] - gt[:, 7:36]).abs().mean()
                )
                r.checks[f"heldout_{j + 1}step_root_position_error_m"] = float(
                    (aux[:, :3] - gt[:, :3]).norm(dim=-1).mean()
                )
    torch.save(
        dict(
            dynamics=r.dynamics.state_dict(),
            sensors=r.heads.state_dict(),
            amp=r.amp.discriminator.state_dict(),
            critic=r.policy_learner.critic.state_dict(),
            actor=r.actor.net.state_dict(),
        ),
        args.output / "training_final.pt",
    )
    (args.output / "training.json").write_text(
        json.dumps(
            dict(checks=r.checks, updates=r.training_log, fresh=r.collection),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
