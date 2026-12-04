"""Fine-tune the deployed middle-height child with SuperMimic imagined rollouts."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from shutil import copyfile

import torch
from train_bar_experts import TimedCourse, ExpertActor, starts_by_height
from train_world import (
    MultiRunner,
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
)
from world import CourseRewards, matrix_from_quat
from simulator import HERE
from model import load_policy
from bar_experts import export_policy


class FootfallRewards(CourseRewards):
    def terms(self, cols):
        self.last_columns = cols
        return super().terms(cols)


class FootfallCourse(TimedCourse):
    def reset(self, b):
        self.previous_support = None
        return super().reset(b)

    def step(self, action):
        obs, reward, done = super().step(action)
        c = self.score.last_columns
        feet = self.score.feet
        xyz = c["body_pos_w"][:, feet]
        rot = matrix_from_quat(c["body_quat_w"][:, feet].reshape(-1, 4)).reshape(
            -1, 2, 3, 3
        )
        tips = xyz[:, :, None] + torch.einsum("bfij,pj->bfpi", rot, self.sole_points)
        toe = tips[..., 0].amax(-1)
        center = tips[..., 0].mean(-1)
        sole = tips[..., 2].amin(-1)
        start, end = self.ctx[:, 3:4], self.ctx[:, 4:5]
        load = c["net_forces_w_history"][:, -1, feet, 2]
        support = ((load - 45) / 18).sigmoid()
        descent = (-c["body_lin_vel_w"][:, feet, 2]).clamp(0, 1.5)
        # A toe on the near edge cannot provide a centered landing. Accept a
        # supported placement on top as well as a clean floor landing beyond it.
        near_edge = ((toe - start + 0.045) / 0.025).sigmoid() * (
            (start + 0.015 - center) / 0.025
        ).sigmoid()
        low = ((self.ctx[:, 5:6] + 0.035 - sole) / 0.025).sigmoid()
        unsafe = near_edge * low * (descent + 0.45 * support)
        viable = ((center - start - 0.02) / 0.025).sigmoid() * (
            (end + 0.45 - center) / 0.06
        ).sigmoid()
        onset = (
            torch.zeros_like(support)
            if self.previous_support is None
            else (support - self.previous_support).clamp_min(0.0)
        )
        self.previous_support = support
        return obs, reward - 0.50 * unsafe.sum(1) + 0.50 * (viable * onset).sum(1), done


def train(samples, out, rounds):
    out.mkdir(parents=True, exist_ok=True)
    copyfile(HERE / "results/policy.pt", out / "warmstart.pt")
    torch.manual_seed(1481)
    torch.set_num_threads(2)
    r = MultiRunner(
        samples, out, rounds, dynamics_checkpoint=HERE / "results/world_final.pt"
    )
    parent = load_policy(out / "warmstart.pt").requires_grad_(False)
    deployed = load_policy(HERE / "results/bar_experts/policy.pt")
    child = deployed.children04[1]
    before = deepcopy(child.state_dict())
    score = FootfallRewards(r.walk)
    env = FootfallCourse(
        r.dynamics,
        r._representation,
        r.heads,
        score,
        r.amp,
        r.preview.encoder,
        base=r.preview.actor,
    )
    env.sole_points = torch.tensor([[-0.054, 0.0, -0.035], [0.132, 0.0, -0.035]])
    cfg = ActorCriticPolicyLearnerCfg(
        batch_size=24, num_batches=3, horizon=36, lr=0.00028
    )
    learner = ActorCriticPolicyLearner(
        ExpertActor(r.preview.actor, parent, child),
        deepcopy(r.policy_learner.critic),
        env,
        cfg,
    )
    bank = starts_by_height(r, sorted(samples.glob("train-*.npz")))[1]
    info = dict(
        seed=1481,
        horizon=36,
        physical_transitions=r.stats["physical_steps"],
        mid_starts=len(bank),
        updates=[],
    )
    for i in range(1, rounds + 1):
        stats = learner.update(
            [
                bank[torch.randint(len(bank), (cfg.batch_size,))]
                for _ in range(cfg.num_batches)
            ]
        )
        if not all(torch.isfinite(torch.as_tensor(v)).all() for v in stats.values()):
            raise RuntimeError(stats)
        info["updates"].append({k: float(v) for k, v in stats.items()})
        if i in {1, 2, 4, 6, 9, 12, rounds}:
            export_policy(parent, deployed.children04, out / f"mid-{i:02}.pt")
            print("checkpoint", i, flush=True)
    info["mid_delta_l2"] = float(
        torch.cat(
            [(v - before[k]).flatten() for k, v in child.state_dict().items()]
        ).norm()
    )
    (out / "training.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("samples", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=16)
    a = p.parse_args()
    train(a.samples, a.out, a.rounds)
