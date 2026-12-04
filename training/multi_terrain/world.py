"""SuperMimic generalized-coordinate dynamics for stairs, hurdles and overhangs."""

import torch
from torch import nn
from simulator import ROOT, sim
from hiking_env import (
    Dynamics,
    HikingImagination,
    ImaginedRewards,
    matrix_from_quat,
    sensor_features as stair_features,
    terrain,
)
from experiment import AMP
from references import LEGS


def interval(x, start, end):
    extra = (len(x),) + (1,) * (x.ndim - 1)
    return ((x - start.reshape(extra)) / 0.035).sigmoid() * (
        (end.reshape(extra) - x) / 0.035
    ).sigmoid()


def obstacles(x, c):
    shape = (-1,) + (1,) * (x.ndim - 1)
    box = interval(x, c[:, 3], c[:, 4]) * c[:, 5].reshape(shape)
    roof = interval(x, c[:, 6], c[:, 7]) * (c[:, 8] > 0).reshape(shape)
    return box, roof


def geometry(aux, c, offsets):
    x = aux[:, :1] + offsets
    box, roof = obstacles(x, c)
    floor = terrain(aux, c, offsets) + box
    # Encode overhead *clearance* independently of floor height.
    return torch.cat((floor, roof * (1.5 - c[:, 8:9])), 1)


class TraversalDynamics(Dynamics):
    def __init__(self, rep, walk):
        offsets = torch.linspace(-0.6, 1.2, 11)
        super().__init__(
            rep,
            29,
            22,
            torch.tensor(walk.scale).float(),
            torch.tensor(walk.default).float(),
            hidden_dims=(256, 256, 256),
        )
        self.register_buffer("offsets", offsets)

    def forward(self, state, a, aux, c):
        return super().forward(state, a, aux, geometry(aux, c, self.offsets))


def features(rep, aux, c, a, prev):
    offsets = torch.linspace(-0.6, 2.4, 15, device=rep.device)
    return torch.cat(
        (stair_features(rep, aux, c, a, prev), geometry(aux, c, offsets)), 1
    )


class CourseRewards(ImaginedRewards):
    def heights(self, xy, c):
        x, y = xy.unbind(-1)
        shape = (-1,) + (1,) * (x.ndim - 1)
        inside = (
            (x >= c[:, 3].reshape(shape))
            & (x <= c[:, 4].reshape(shape))
            & (y.abs() < 1.2)
        )
        return super().heights(xy, c) + inside * c[:, 5].reshape(shape)

    def penetration(self, points, c):
        old = super().penetration(points, c)
        x, y, z = points.unbind(-1)
        shape = (-1, 1, 1)
        nearest_x = torch.where(
            (x - c[:, 3].view(shape)).abs() < (x - c[:, 4].view(shape)).abs(),
            c[:, 3].view(shape),
            c[:, 4].view(shape),
        )
        nearest_z = torch.where(
            z.abs() < (z - c[:, 5].view(shape)).abs(), 0.0, c[:, 5].view(shape)
        )
        dx, dz = nearest_x - x, nearest_z - z
        dist = (dx.square() + dz.square() + 1e-12).sqrt()
        w = (
            ((0.05 - dist).clamp_min(0) / dist)
            * (c[:, 5].view(shape) > 0)
            * (y.abs() < 1.2)
        )
        return old + torch.stack((dx * w, torch.zeros_like(x), dz * w), -1)


def skill_at(x, c):
    label = torch.zeros_like(x, dtype=torch.long)
    label = torch.where((c[:, 0] > 0) & (x >= 1.13) & (x < 3.40), 1, label)
    label = torch.where((c[:, 0] > 0) & (x >= 3.99) & (x < 6.05), 2, label)
    label = torch.where(
        (c[:, 5] > 0) & (x >= c[:, 3] - 0.49) & (x < c[:, 4] + 0.28), 3, label
    )
    under = (c[:, 8] > 0) & (x >= c[:, 6] - 0.49) & (x < c[:, 7] + 0.28)
    return torch.where(under, torch.where(c[:, 7] - c[:, 6] < 0.5, 6, 7), label)


class SkillStyle:
    def __init__(self, walk):
        self.original = AMP()
        init = torch.load(
            ROOT / "training/official_supermimic/results/training_selected.pt",
            weights_only=True,
        )
        self.original.discriminator.load_state_dict(init["amp"])
        self.original.discriminator.requires_grad_(False).eval()
        self.joints = [sim.G1.sim_joint_names.index(n) for n in LEGS]
        self.default = torch.tensor(walk.default[self.joints], dtype=torch.float)
        self.discs = nn.ModuleDict(
            {
                k: nn.Sequential(
                    nn.Linear(120, 96),
                    nn.ELU(),
                    nn.Linear(96, 48),
                    nn.ELU(),
                    nn.Linear(48, 1),
                )
                for k in ("step", "low")
            }
        )
        self.skill = None

    def legs(self, hist):
        return (
            hist[:, 30:320].reshape(-1, 10, 29)[:, :, self.joints] + self.default
        ).flatten(1)

    def fit(self, refs, episodes, steps):
        # LSGAN AMP on the 12 corresponding leg joints in a ten-frame window.
        self.discs.requires_grad_(True).train()
        for key, classes in (("step", (3,)), ("low", (6, 7))):
            clips = [
                torch.tensor(refs[k])
                for k in refs.files
                if (k.startswith("hurdle") if key == "step" else k == "squat")
            ]
            pos = torch.cat(
                [v.unfold(0, 10, 1).transpose(1, 2).flatten(1) for v in clips]
            )
            neg = []
            for e in episodes:
                labels = torch.tensor(e["label"]).long()
                # A negative window must lie wholly inside the designated phase.
                active = (
                    torch.isin(labels, torch.tensor(classes)).unfold(0, 10, 1).all(1)
                )
                if active.any():
                    neg.append(self.legs(torch.tensor(e["amp"][9:])[active]))
            if not neg:
                continue
            neg = torch.cat(neg)
            d = self.discs[key]
            opt = torch.optim.AdamW(d.parameters(), lr=0.0004)
            for _ in range(steps):
                real = pos[torch.randint(len(pos), (48,))].requires_grad_()
                fake = neg[torch.randint(len(neg), (48,))]
                score = d(real)
                grad = torch.autograd.grad(score.sum(), real, create_graph=True)[0]
                loss = (
                    (score - 1).square().mean()
                    + (d(fake) + 1).square().mean()
                    + 2 * grad.square().sum(-1).mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.discs.requires_grad_(False).eval()

    def style(self, hist):
        result = self.original.style(hist)
        legs = self.legs(hist)
        for k, mask in (
            ("step", self.skill == 3),
            ("low", (self.skill == 6) | (self.skill == 7)),
        ):
            logit = self.discs[k](legs).flatten()
            result = torch.where(
                mask, (1 - 0.25 * (logit - 1).square()).clamp_min(0), result
            )
        return result


class ImaginedCourse(HikingImagination):
    def __init__(self, *args, base):
        super().__init__(*args, features=features)
        self.base = base
        self.head = torch.tensor([0.0, 0.0, 0.43]) - self.score.ipos

    def reset(self, b):
        self.residual = b["prev_offset"]
        return super().reset(b)

    def observe(self, embedding):
        obs = super().observe(embedding)
        self.current = obs["actor"]
        obs["skill"] = skill_at(self.aux[:, 0], self.ctx)
        obs["prev_offset"] = self.residual
        return obs

    def step(self, a):
        self.amp.skill = skill_at(self.aux[:, 0], self.ctx)
        self.residual = a - self.base(self.current)
        obs, r, done = super().step(a)
        head = self.aux[:, :3] + matrix_from_quat(self.aux[:, 3:]) @ self.head
        _, inside = obstacles(head[:, 0], self.ctx)
        roof_pen = (head[:, 2] + 0.06 + 0.025 - self.ctx[:, 8]).clamp_min(0)
        r = r - 2.0 * inside * roof_pen
        return obs, r, done


class RoutedActor(nn.Module):
    def __init__(self, net, base):
        super().__init__()
        self.policy = net
        self.base = base

    def forward(self, obs):
        return (
            self.base(obs["actor"])
            + 0.8 * obs["prev_offset"]
            + 0.2 * self.policy.residual(obs["actor"], obs["skill"])
        )
