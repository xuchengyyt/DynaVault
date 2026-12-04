"""Hiking observations and original rewards on the official generalized-coordinate dynamics."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from tensordict import TensorDict
from mjlab.utils.lab_api.math import matrix_from_quat, quat_mul
from supermimic.models import Dynamics

from observations import sim
from stair_rollout import Sensors, WIDTHS, AMP_WIDTHS, stair_edges
from hiking_scores import score_tensors
from experiment import latest, shift


def terrain(aux, ctx, offsets):
    """Local terrain samples in world X. Smooth the 2-cm edge for dynamics derivatives."""
    x = aux[:, 0, None] + offsets
    y = aux[:, 1, None]
    left = torch.arange(6, device=x.device) * sim.TREAD + sim.STAIR_START
    right = torch.arange(6, device=x.device) * sim.TREAD + sim.TOP_START + 1.2
    up = torch.sigmoid((x.unsqueeze(-1) - left) / 0.025).sum(-1)
    down = torch.sigmoid((x.unsqueeze(-1) - right) / 0.025).sum(-1)
    end = torch.sigmoid((x - sim.PLATFORM_END) / 0.025) * 6
    height = (up - down * ctx[:, 1:2] - end * (1 - ctx[:, 1:2])) * ctx[:, :1]
    return height * torch.sigmoid((1.8 - y.abs()) / 0.025)


class StairDynamics(Dynamics):
    """Supply local stair geometry to the official Dynamics.forward and integration."""

    def __init__(self, rep, walk):
        offsets = torch.linspace(-0.6, 1.2, 11)
        super().__init__(
            rep,
            29,
            len(offsets),
            torch.tensor(walk.scale, dtype=torch.float32),
            torch.tensor(walk.default, dtype=torch.float32),
            hidden_dims=(256, 256, 256),
        )
        self.register_buffer("offsets", offsets)

    def forward(self, rep_state, action, aux_state, sim_ctx):
        return super().forward(
            rep_state, action, aux_state, terrain(aux_state, sim_ctx, self.offsets)
        )


def sensor_features(rep, aux, ctx, action, prev):
    offsets = torch.linspace(-0.6, 2.4, 15, device=rep.device)
    rot = matrix_from_quat(aux[:, 3:])
    return torch.cat(
        (rep, rot[:, :, 0], aux[:, 1:2], terrain(aux, ctx, offsets), action, prev), -1
    )


class SensorHeads(nn.Module):
    """Predict only sensor readings missing from GenCoord; task rewards keep original formulas."""

    def __init__(self, x, y):
        super().__init__()
        for key, value in dict(
            xm=x.mean(0),
            xs=x.std(0).clamp_min(0.015),
            ym=y.mean(0),
            ys=y.std(0).clamp_min(0.012),
        ).items():
            self.register_buffer(key, value)
        self.net = nn.Sequential(
            nn.Linear(x.shape[1], 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, y.shape[1]),
        )

    def norm(self, x):
        return self.net(((x - self.xm) / self.xs).clamp(-8, 8))

    def forward(self, x):
        return self.ym + self.ys * self.norm(x)

    def fit(self, x, y, n, lr=0.001):
        self.requires_grad_(True)
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        norm_y = ((y - self.ym) / self.ys).clamp(-10, 10)
        for _ in range(n):
            idx = torch.randint(len(y), (128,))
            delta = self.norm(x[idx]) - norm_y[idx]
            # Balance camera and contact/actuator outputs independently of pixel count.
            loss = nn.functional.smooth_l1_loss(
                delta[:, :-576], torch.zeros_like(delta[:, :-576])
            ) + nn.functional.smooth_l1_loss(
                delta[:, -576:], torch.zeros_like(delta[:, -576:])
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.eval().requires_grad_(False)


class ImaginedRewards:
    def __init__(self, walk):
        model = sim.scene(0.15)
        self.ss = Sensors(model, walk, 0.15)
        self.walk = walk

        def t(x):
            return torch.as_tensor(x, dtype=torch.float32)

        self.pattern = t(self.ss.pattern)
        self.feet = torch.from_numpy(self.ss.feet - 1).long()
        self.body_ids = torch.cat(
            (torch.tensor([model.body("pelvis").id - 1]), self.feet)
        )
        self.nb = model.nbody - 1
        self.ipos = t(model.body("torso_link").ipos.copy())
        self.edges = []
        for course in ("up", "up-down"):
            self.edges.append(t(stair_edges(1.0, course)))
        size = max(map(len, self.edges))
        self.edges = torch.stack(
            [torch.cat([e, e[-1:].expand(size - len(e), -1, -1)]) for e in self.edges]
        )
        self.default = t(walk.default)

    def heights(self, xy, ctx):
        x, y = xy.unbind(-1)
        shape = (-1,) + (1,) * (x.ndim - 1)
        count = ((x - sim.STAIR_START) / sim.TREAD).floor().add(1).clamp(0, 6)
        down = ((x - (sim.TOP_START + 1.2)) / sim.TREAD).floor().add(1).clamp(0, 6)
        dual = ctx[:, 1].reshape(shape)
        return (
            (count - down * dual)
            * (1 - (x > sim.PLATFORM_END).float() * (1 - dual))
            * (y.abs() < 1.8)
            * ctx[:, 0].reshape(shape)
        )

    def penetration(self, points, ctx):
        edges = self.edges[ctx[:, 1].long()].clone()
        edges[..., 2] *= ctx[:, 0, None, None]
        a, b = edges.unbind(2)
        v = b - a
        # The nearest valid cylinder has the same local derivative as the full maximum.
        with torch.no_grad():
            p = points.unsqueeze(-2)
            delta = p - a[:, None, None]
            frac = (delta * v[:, None, None]).sum(-1) / v.square().sum(-1)[
                :, None, None
            ].clamp_min(1e-10)
            radial = delta - frac[..., None] * v[:, None, None]
            distance = radial.square().sum(-1).masked_fill((frac < 0) | (frac > 1), 1e6)
            best = distance.argmin(-1)
            active = distance.amin(-1) < 0.05**2
        bi = torch.arange(len(points))[:, None, None]
        av, vv = a[bi, best], v[bi, best]
        dp = av - points
        radial = (
            dp
            - (dp * vv).sum(-1, keepdim=True)
            / vv.square().sum(-1, keepdim=True).clamp_min(1e-10)
            * vv
        )
        dist = radial.norm(dim=-1, keepdim=True).clamp_min(1e-7)
        return active[..., None] * radial * (0.05 - dist).clamp_min(0) / dist

    def columns(self, rep, aux, readings, ctx, act, prev, cmd):
        b = len(rep)
        feet = self.feet
        fp, rv, lv, av, logf, air, contact, tau, acc = readings.split(
            [6, 9, 6, 6, self.nb, 2, 2, 29, 29], -1
        )
        rootq = aux[:, 3:]
        rot = matrix_from_quat(rootq)

        def body(x):
            return torch.einsum("bij,bkj->bki", rot, x.reshape(b, -1, 3))

        feetpos = body(fp) + aux[:, None, :3]
        lin, ang = body(lv), body(av)
        rv = rv.reshape(b, 3, 3)
        theta = rv.norm(dim=-1, keepdim=True)
        qr = torch.cat(
            ((theta / 2).cos(), 0.5 * torch.sinc(theta / (2 * torch.pi)) * rv), -1
        )
        quats = quat_mul(
            rootq[:, None].expand_as(qr).reshape(-1, 4), qr.reshape(-1, 4)
        ).reshape(b, 3, 4)
        footrot = matrix_from_quat(quats[:, 1:])
        delta = torch.einsum("bfij,pj->bfpi", footrot, self.pattern)
        points = feetpos[:, :, None] + delta
        pv = lin[:, :, None] + torch.cross(
            ang[:, :, None].expand_as(delta), delta, dim=-1
        )
        yaw = torch.atan2(footrot[:, :, 1, 0], footrot[:, :, 0, 0])
        xy = (
            feetpos[:, :, None, :2]
            + torch.stack((yaw.cos(), yaw.sin()), -1)[:, :, None]
            * rep.new_tensor([-0.02, 0.10])[None, None, :, None]
        )
        rays = torch.cat([xy, self.heights(xy, ctx)[..., None]], -1)

        def place(values, idx, dim):
            return values.new_zeros((b, self.nb, *dim)).index_copy(1, idx, values)

        forces = logf.clamp(0, 9).expm1()
        return dict(
            joint_pos=rep[:, 10:39],
            joint_vel=rep[:, 39:],
            joint_acc=acc,
            applied_torque=tau,
            body_quat_w=place(quats, self.body_ids, (4,)),
            body_pos_w=place(feetpos, feet, (3,)),
            body_lin_vel_w=place(lin, feet, (3,)),
            body_ang_vel_w=place(ang, feet, (3,)),
            root_lin_vel_b=rep[:, 4:7],
            root_ang_vel_b=rep[:, 7:10],
            projected_gravity_b=rep[:, 1:4],
            heading_w=torch.atan2(rot[:, 1, 0], rot[:, 0, 0]),
            current_contact_time=place(
                contact.clamp_min(0) * (contact > air), feet, ()
            ),
            current_air_time=place(air.clamp_min(0) * (air >= contact), feet, ()),
            net_forces_w_history=torch.stack((forces * 0, forces * 0, forces), -1)[
                :, None
            ],
            points_vel_w=pv,
            penetration_offset=self.penetration(points, ctx),
            rays=rays,
            action=act,
            previous=prev,
            command=cmd,
            terminated=(rep[:, 3] > -np.cos(1.0))
            | ((aux[:, :3] - rot @ self.ipos)[:, 2] < 0.5)
            | (forces[:, self.ss.torso - 1] > 1),
        )

    def terms(self, cols):
        return score_tensors(
            self.ss.terms, cols, self.ss.limits, self.walk, self.ss.vlim
        )


class HikingImagination:
    def __init__(
        self,
        dynamics,
        representation,
        sensors,
        score,
        amp,
        encoder,
        features=sensor_features,
    ):
        self.features = features
        self.dynamics = dynamics
        self.representation = representation
        self.sensors = sensors
        self.score = score
        self.amp = amp
        self.encoder = encoder
        self.max_step_reward = (
            0.25 + 0.02 * sum(max(0, t.weight) for t in score.ss.terms.values()) + 0.02
        )

    def reset(self, b):
        self.rep = self.representation.represent(b["state"])
        self.aux = b["state"][:, :7]
        self.ctx = b["sim_ctx"]
        self.prop = b["actor_obs"][:, :768]
        self.hist = b["amp"]
        self.depth = b["depth_history"].reshape(-1, 36, 18, 32)
        self.cmd = latest(self.prop, WIDTHS, 8)[:, 6:9]
        self.speed = self.cmd[:, :1]
        self.prev = latest(self.prop, WIDTHS, 8)[:, -29:]
        return self.observe(b["actor_obs"][:, 768:])

    def observe(self, embedding):
        return TensorDict(
            dict(
                actor=torch.cat([self.prop, embedding], -1),
                critic=torch.cat([self.rep, self.aux, self.cmd], -1),
            ),
            [len(self.rep)],
        )

    def step(self, a):
        self.aux, self.rep = self.dynamics(self.rep, a, self.aux, self.ctx)
        r = self.rep
        y = self.sensors(self.features(r, self.aux, self.ctx, a, self.prev))
        readings, depth = y[:, :-576], y[:, -576:].reshape(-1, 1, 18, 32).clamp(0, 1)
        cols = self.score.columns(
            r, self.aux, readings, self.ctx, a, self.prev, self.cmd
        )
        terms = self.score.terms(cols)
        move = torch.cat(
            [r[:, 1:4], r[:, 10:39] - self.score.default, 0.05 * r[:, 39:], r[:, 4:10]],
            -1,
        )
        self.hist = shift(self.hist, AMP_WIDTHS, 10, move)
        rew = terms.sum(-1) + 0.25 * self.amp.style(self.hist)
        yaw = cols["heading_w"]
        torso_pos = (
            self.aux[:, :3] - matrix_from_quat(self.aux[:, 3:]) @ self.score.ipos
        )
        error = (
            torch.atan2(-torso_pos[:, 1], torch.full_like(yaw, sim.STRAIGHT_LOOKAHEAD))
            - yaw
        )
        wz = (2 * torch.atan2(error.sin(), error.cos())).clamp(-1, 1) * self.ctx[:, 2]
        self.cmd = torch.cat(
            (self.speed, torch.zeros_like(self.speed), wz[:, None]), -1
        )
        self.prev = a
        frame = torch.cat(
            [
                0.25 * r[:, 7:10],
                r[:, 1:4],
                self.cmd,
                r[:, 10:39] - self.score.default,
                0.05 * r[:, 39:],
                a,
            ],
            -1,
        )
        self.prop = shift(self.prop, WIDTHS, 8, frame)
        self.depth = torch.cat([self.depth[:, 1:], depth], 1)
        embedding = self.encoder(self.depth[:, ::5])
        # Smooth the same fall boundaries for the official survival-weighted BPTT.
        tilt_prob = torch.sigmoid((r[:, 3] + np.cos(1.0)) / 0.018)
        low_prob = torch.sigmoid((0.5 - torso_pos[:, 2]) / 0.018)
        torso_force = cols["net_forces_w_history"][:, 0, self.score.ss.torso - 1, 2]
        contact_prob = torch.sigmoid((torso_force - 1.0) / 0.06)
        done = 1 - (1 - tilt_prob) * (1 - low_prob) * (1 - contact_prob)
        return self.observe(embedding), rew, done
