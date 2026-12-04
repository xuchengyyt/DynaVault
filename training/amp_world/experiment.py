"""Short closed-loop, model-gradient updates for the published Hiking MLP."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
import torch
from torch import nn

from collect import read
from stair_rollout import AMP_WIDTHS, EXPORT, ROOT, WIDTHS, amp_windows, rollout, sim

sys.path.insert(0, str(ROOT / "training"))
from actor_update import actor_loss
from verify_update import PreviewPolicy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.getenv("HIKING_RL", str(HERE / "upstream_rl")))
from instinct_rl.algorithms.wasabi import WasabiAlgoMixin  # noqa: E402
from instinct_rl.modules import Discriminator  # noqa: E402

GAMMA = 0.99
H = 4
STYLE = 0.25
T = torch.as_tensor


class EmptyAux:
    def compute_auxiliary_reward(self, obs_pack):
        return {}


class AMP(WasabiAlgoMixin, EmptyAux):
    def __init__(self):
        super().__init__(
            discriminator_kwargs=dict(hidden_sizes=[1024, 512], nonlinearity="ReLU"),
            discriminator_loss_func="MSELoss",
            discriminator_reward_type="quad",
            discriminator_reward_coef=STYLE,
            discriminator_gradient_penalty_coef=5.0,
            discriminator_weight_decay_coef=3e-4,
            discriminator_logit_weight_decay_coef=0.04,
        )
        self.device = "cpu"
        self.discriminator = Discriminator({"amp": (670,)}, **self.discriminator_kwargs)
        self.discriminator_optimizer = torch.optim.AdamW(
            self.discriminator.parameters(), lr=1.0e-4, betas=(0.9, 0.999)
        )

    def style(self, seq):
        return (
            1 - 0.25 * (self.discriminator(seq).squeeze(-1) - 1).square()
        ).clamp_min(0)

    def fit(self, expert, robot, validation):
        for _ in range(120):
            batch = NS(
                actor_states=robot[torch.randint(len(robot), (96,))],
                reference_states=expert[torch.randint(len(expert), (96,))],
                masks=None,
            )
            losses, _, _ = self.compute_amp_losses(batch)
            # Match the loss-key dispatch used by the upstream WasabiAlgoMixin.update.
            loss = sum(getattr(self, k + "_coef", 1.0) * v for k, v in losses.items())
            self.wasabi_gradient_step(loss, {})
        self.discriminator.eval().requires_grad_(False)
        e, r = validation
        with torch.no_grad():
            expert_logits = self.discriminator(e).flatten().numpy()
            policy_logits = self.discriminator(r).flatten().numpy()
            ranks = rankdata(np.r_[expert_logits, policy_logits])[: len(expert_logits)]
            auc = (ranks.sum() - len(expert_logits) * (len(expert_logits) + 1) / 2) / (
                len(expert_logits) * len(policy_logits)
            )
            own = self.style(r)
            original = self.compute_auxiliary_reward({"amp_policy": r})[
                "discriminator_reward"
            ].flatten()
            assert torch.equal(own, original)
            return dict(
                validation_auc=float(auc),
                reference_style=float(self.style(e).mean()),
                policy_style=float(own.mean()),
                steps=120,
                reference_validation_windows=len(e),
                policy_validation_windows=len(r),
            )


def expert_sequences():
    path = (
        ROOT
        / "data&model/parkour_motion_reference/parkour_motion_without_run_retargetted.npz"
    )
    with np.load(path) as data:
        fps = data["framerate"].item()
        if fps != 50:
            raise ValueError("Expected Hiking's 50 Hz reference")
        idx = [data["joint_names"].tolist().index(n) for n in sim.G1.sim_joint_names]
        jp = data["joint_pos"][:, idx]
        pos = data["base_pos_w"]
        rot = Rotation.from_quat(data["base_quat_w"], scalar_first=True)

    def dv(x):
        return np.diff(x, axis=0, append=x[-1:]) * fps

    angular = (rot[1:] * rot[:-1].inv()).as_rotvec() * fps
    angular = np.vstack((angular, np.zeros(3)))
    features = np.c_[
        rot.inv().apply([0, 0, -1]),
        jp - sim.Policy("parkour_onboard_preview_stair").default,
        0.05 * dv(jp),
        rot.inv().apply(dv(pos)),
        rot.inv().apply(angular),
    ]
    # Split the clip before building history. Leave a gap for forward velocities.
    split = int(0.8 * len(features))
    return [
        T(amp_windows(part)[9:-1])
        for part in (features[: split - 1], features[split + 1 :])
    ]


def windows_flat(x, widths, k):
    return [
        u.reshape(*x.shape[:-1], k, w)
        for u, w in zip(x.split([w * k for w in widths], -1), widths)
    ]


def latest(x, widths, k):
    return torch.cat([u[..., -1, :] for u in windows_flat(x, widths, k)], -1)


def shift(x, widths, k, current):
    return torch.cat(
        [
            torch.cat((u[..., 1:, :], v.unsqueeze(-2)), -2).flatten(-2)
            for u, v in zip(windows_flat(x, widths, k), current.split(widths, -1))
        ],
        -1,
    )


def fields(s):
    x, depth, amp = s.split([768, 128, 670], -1)
    proprio = latest(x, WIDTHS, 8)
    move = latest(amp, AMP_WIDTHS, 10)
    return x, depth, amp, proprio, move


def features(s):
    x, d, amp, p, m = fields(s)
    prev = torch.cat([v[..., -4, :] for v in windows_flat(x, WIDTHS, 8)], -1)
    return torch.cat([p, d, m, prev], -1)


class Regressor(nn.Module):
    def __init__(self, x, y):
        super().__init__()
        for n, z in (
            ("xm", x.mean(0)),
            ("xs", x.std(0).clamp_min(0.015)),
            ("ym", y.mean(0)),
            ("ys", y.std(0).clamp_min(1.0e-5)),
        ):
            self.register_buffer(n, z)
        self.net = nn.Sequential(
            nn.Linear(x.shape[-1], 256),
            nn.ELU(),
            nn.Linear(256, 192),
            nn.ELU(),
            nn.Linear(192, y.shape[-1]),
        )

    def normalized(self, x):
        return self.net(((x - self.xm) / self.xs).clamp(-12, 12))

    def forward(self, x):
        return self.ym + self.ys * self.normalized(x)

    def fit(self, x, y, vx, vy, iters):
        opt = torch.optim.AdamW(self.parameters(), lr=0.0008)
        best = float("inf")
        for i in range(iters):
            ix = torch.randint(len(x), (160,))
            pred = self.normalized(x[ix])
            target = (y[ix] - self.ym) / self.ys
            loss = nn.functional.smooth_l1_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (i + 1) % 40 == 0:
                with torch.no_grad():
                    err = nn.functional.smooth_l1_loss(
                        self.normalized(vx), (vy - self.ym) / self.ys
                    ).item()
                if err < best:
                    best = err
                    keep = copy.deepcopy(self.state_dict())
        self.load_state_dict(keep)
        self.eval().requires_grad_(False)
        return best


def pack(ep, amp):
    x, a, f, r = map(T, [ep[k] for k in ("x", "a", "amp", "terms")])
    s = torch.cat([x[1:], f[:-1]], -1)  # observation for a[t], plus AMP through t-1
    reward = torch.stack((r.sum(-1), STYLE * amp.style(f)), dim=-1).detach()
    g = torch.zeros_like(reward)
    accum = torch.zeros(2)
    for j in reversed(range(len(reward))):
        if ep["terminated"][j]:
            accum = torch.zeros_like(accum)
        accum = reward[j] + GAMMA * accum
        g[j] = accum
    return dict(
        s=s,
        a=a[1:],
        r=r[1:],
        style=reward[1:, 1],
        g=g[1:],
        term=T(ep["terminated"][1:]),
    )


def model_rows(episodes):
    xx, yy, vs, vg = [], [], [], []
    for e in episodes:
        s, sn = e["s"][:-1], e["s"][1:]
        _, d, _, p, m = fields(s)
        _, nd, _, np_, nm = fields(sn)
        # Command and previous action have known transitions and are inserted exactly.
        kinematics = torch.cat(
            (np_[..., :6] - p[..., :6], np_[..., 9:67] - p[..., 9:67]), -1
        )
        y = torch.cat([kinematics, nd - d, nm - m, e["r"][:-1]], -1)
        ok = ~e["term"][:-1]
        xx.append(torch.cat([features(s), e["a"][:-1]], -1)[ok])
        yy.append(y[ok])
        vs.append(features(s)[ok])
        vg.append(e["g"][:-1][ok])
    return [torch.cat(z) for z in (xx, yy, vs, vg)]


def model_step(model, s, a):
    x, d, amp, p, m = fields(s)
    k, dd, dm, terms = model(torch.cat([features(s), a], -1)).split(
        [64, 128, 67, 26], -1
    )
    pn = torch.cat(
        (p[..., :6] + k[..., :6], p[..., 6:9], p[..., 9:67] + k[..., 6:], a), -1
    )
    an = shift(amp, AMP_WIDTHS, 10, m + dm)
    return torch.cat([shift(x, WIDTHS, 8, pn), d + dd, an], -1), terms


def actor_batch(episodes):
    windows = []
    for e in episodes:
        # Avoid stand-up startup and truncation, and reject any physical terminal inside the window.
        for i in range(12, len(e["s"]) - H - 10, 3):
            if not e["term"][i : i + H].any():
                windows.append(
                    [
                        e["s"][i : i + H + 1],
                        e["a"][i : i + H],
                        e["r"][i : i + H].sum(-1),
                        e["style"][i : i + H],
                    ]
                )
    return [torch.stack(z, 1) for z in zip(*windows)]


def gradient_update(initial, model, critic, amp, batch, style_on):
    actor = copy.deepcopy(initial)
    states, actions, task, style = batch

    def step(s, a, t):
        sn, terms = model_step(model, s, a)
        r = terms.sum(-1)
        if style_on:
            r = r + STYLE * amp.style(sn[..., -670:])
        return sn, r

    def value(s, t):
        v = critic(features(s))
        return v[:, 0] + (v[:, 1] if style_on else 0.0)

    loss = actor_loss(
        states,
        actions,
        task + (style if style_on else 0.0),
        torch.ones(task.shape[1], dtype=torch.bool),
        policy=lambda s, t: actor(s[..., :896]),
        model_step=step,
        value=value,
        gamma=GAMMA,
    )
    loss.backward()
    grad = torch.cat([p.grad.flatten() for p in actor.parameters()])
    orig = copy.deepcopy(actor.state_dict())
    # A single policy-gradient step, calibrated solely on training observations.
    x = states[:-1, :, :896].flatten(0, 1)
    with torch.no_grad():
        base = initial(x)
        step_size = 0.001
        for _ in range(4):
            actor.load_state_dict(orig)
            for p in actor.parameters():
                p.add_(p.grad, alpha=-step_size)
            change = float((actor(x) - base).square().mean().sqrt())
            if change <= 0:
                raise RuntimeError("No measurable policy update")
            if abs(change / 0.008 - 1) < 0.01:
                break
            step_size *= 0.008 / change
    return (
        actor,
        grad,
        dict(
            loss=float(loss.detach()),
            gradient_norm=float(grad.norm()),
            train_action_delta_rms=change,
            windows=task.shape[1],
            horizon=H,
        ),
    )


def export(actor, path):
    proto = onnx.load(EXPORT / "actor.onnx")
    params = actor.state_dict()
    changed = set()
    for item in proto.graph.initializer:
        if item.name in params:
            item.CopyFrom(numpy_helper.from_array(params[item.name].numpy(), item.name))
            changed.add(item.name)
    if changed != set(params):
        raise ValueError(changed)
    onnx.checker.check_model(proto)
    onnx.save(proto, path)


def evaluate(ep, amp):
    with torch.no_grad():
        style = amp.style(T(ep["amp"])).numpy()
    x = ep["position"]
    stair = (x >= sim.STAIR_START - 0.2) & (x <= sim.TOP_START + 0.35)
    terms = ep["terms"]
    slide = ep["names"].index("feet_slide")
    m = ep["metrics"]
    return dict(
        **m,
        scored_steps=len(x),
        task_sum=float(terms.sum()),
        style_mean=float(style.mean()),
        stair_style_mean=float(style[stair].mean()) if stair.any() else None,
        stair_samples=int(stair.sum()),
        stair_slide_m_s=float((terms[stair, slide] / (-0.4 * 0.02)).mean())
        if stair.any()
        else None,
        weighted_style_sum=float(STYLE * style.sum()),
        term_sums=dict(zip(ep["names"], terms.sum(0).tolist())),
    )


def main(args):
    torch.set_num_threads(2)
    torch.manual_seed(410)
    args.output.mkdir(parents=True, exist_ok=True)
    train = [read(p) for p in sorted(args.data.glob("train-*.npz"))]
    valid = [read(p) for p in sorted(args.data.glob("validation-*.npz"))]
    if len(train) != 9 or len(valid) != 2:
        raise ValueError("Run collect.py to completion first")
    amp = AMP()
    expert, expert_v = expert_sequences()

    def robot(eps):
        return torch.cat([T(ep["amp"][10:]) for ep in eps])

    report = {"amp": amp.fit(expert, robot(train), (expert_v, robot(valid)))}
    train_p = [pack(e, amp) for e in train]
    valid_p = [pack(e, amp) for e in valid]
    x, y, v, g = model_rows(train_p)
    tx, ty, tv, tg = model_rows(valid_p)
    model = Regressor(x, y)
    critic = Regressor(v, g)
    report["world_model"] = dict(
        train_transitions=len(x),
        validation_transitions=len(tx),
        validation_normalized_huber=model.fit(x, y, tx, ty, 800),
    )
    with torch.no_grad():
        pred = model(tx)[:, -26:].sum(-1)
        true = ty[:, -26:].sum(-1)
        report["world_model"].update(
            heldout_task_mae=float((pred - true).abs().mean()),
            task_mean_baseline_mae=float(
                (y[:, -26:].sum(-1).mean() - true).abs().mean()
            ),
            heldout_task_correlation=float(
                torch.corrcoef(torch.stack([pred, true]))[0, 1]
            ),
        )
    report["value_validation_normalized_huber"] = critic.fit(v, g, tv, tg, 400)
    preview = PreviewPolicy(EXPORT)
    preview.encoder.requires_grad_(False)
    initial = preview.actor.eval()
    batch = actor_batch(
        train_p[6:9]
    )  # fresh, deterministic trajectories of the unchanged initial policy
    agents = {}
    gs = []
    for tag, on in (("world_amp", True), ("world_task", False)):
        agent, grad, stats = gradient_update(initial, model, critic, amp, batch, on)
        gs.append(grad)
        file = args.output / (tag + ".onnx")
        export(agent, file)
        agents[tag] = file
        report[tag] = stats
    report["gradient_cosine_with_without_amp"] = float(
        nn.functional.cosine_similarity(gs[0], gs[1], dim=0)
    )
    report["gradient_difference_relative_to_task"] = float(
        (gs[0] - gs[1]).norm() / gs[1].norm()
    )
    torch.save(
        dict(
            world=model.state_dict(),
            critic=critic.state_dict(),
            amp=amp.discriminator.state_dict(),
        ),
        args.output / "training_state.pt",
    )
    report["evaluations"] = []
    # Predeclared evaluation set. 15 cm is the public replay and two heights are held out.
    for rise in (0.12, 0.15, 0.17):
        result = {"rise": rise}
        for name, path in (("original", None), *agents.items()):
            ep = rollout(rise, 0.5, 14, actor_path=path)
            result[name] = evaluate(ep, amp)
            if name == "original" and rise == 0.15:
                print("default replay", ep["metrics"], flush=True)
        report["evaluations"].append(result)
        print("evaluated", rise, flush=True)
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "evaluations"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    main(p.parse_args())
