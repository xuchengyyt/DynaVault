"""Measure local policy gradients on real rollouts of the released stair MLP. No weight files are changed."""

import argparse
import copy
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import onnx
from onnx import numpy_helper
import torch
from torch import nn

from actor_update import actor_loss

START = (190, 225, 260)  # sim times 3.80, 4.50, 5.20 seconds
H = 4
GAMMA = 0.99
DT = 0.02
WEIGHT = -3.0  # Hiking's flat_orientation_l2, InstinctLab G1Rewards
PENALTY = WEIGHT * DT


class PreviewPolicy(nn.Module):
    """Differentiable equivalent of these particular two deployment ONNX graphs."""

    def __init__(self, path):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(8, 4, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2304, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(896, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 29),
        )
        for filename, target, layers in [
            (
                "0-depth_encoder.onnx",
                self.encoder,
                {
                    0: "conv.conv.0",
                    3: "head.model.0",
                    5: "head.model.2",
                    7: "head.model.4",
                },
            ),
            ("actor.onnx", self.actor, {0: "0", 2: "2", 4: "4", 6: "6"}),
        ]:
            graph = onnx.load(path / filename).graph
            arrays = {
                item.name: torch.from_numpy(numpy_helper.to_array(item).copy())
                for item in graph.initializer
            }
            target.load_state_dict(
                {
                    f"{i}.{k}": arrays[f"{name}.{k}"]
                    for i, name in layers.items()
                    for k in ("weight", "bias")
                }
            )

    def forward(self, proprio, depth):
        return self.actor(torch.cat((proprio, self.encoder(depth)), dim=-1))


def collect(sim, network):
    wanted = {t for start in START for t in range(start, start + H)}
    snapshots, observations, commands = {}, {}, {}
    tick = -1
    errors = []
    original_action, original_step = sim.Policy.action, mujoco.mj_step

    def observe(policy, obs, depth):
        nonlocal tick
        tick += 1
        action = original_action(policy, obs, depth)
        if tick >= 50:  # The first second uses a separate stand checkpoint.
            history = np.concatenate(
                [np.asarray(h).ravel() for h in policy.history.values()]
            )
            args = (
                torch.from_numpy(history[None].astype(np.float32)),
                torch.from_numpy(depth[None].astype(np.float32)),
            )
            with torch.no_grad():
                errors.append(float(np.abs(network(*args).numpy()[0] - action).max()))
            if tick in wanted:
                observations[tick], commands[tick] = args, action.copy()
        return action

    def snapshot(model, data):
        if tick in wanted and tick not in snapshots:
            snapshots[tick] = (model, copy.copy(data))
        return original_step(model, data)

    with (
        TemporaryDirectory() as out,
        patch.object(sim.Policy, "action", observe),
        patch.object(mujoco, "mj_step", snapshot),
        redirect_stdout(StringIO()),
    ):
        sim.run(
            SimpleNamespace(
                rise=0.15,
                speed=0.5,
                seconds=14.0,
                output=Path(out),
                video=False,
                live=False,
            )
        )
    if len(errors) != 650 or max(errors) > 1e-4 or snapshots.keys() != wanted:
        raise RuntimeError(
            f"Baseline replay or ONNX parity failed: {len(errors)}, {max(errors, default=None)}"
        )
    return snapshots, observations, commands, errors


class Physics:
    def __init__(self, sim, model):
        self.model = model
        self.gains = sim.Policy("parkour_onboard_preview_stair")
        joints = [model.joint(n).id for n in sim.G1.sim_joint_names]
        self.qp, self.qv = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.signs = sim.G1.joint_signs
        self.rng = np.random.default_rng(17)
        self.fit_count = 0
        self.torso = model.body("torso_link").id

    def state(self, data):
        return np.r_[data.qpos, data.qvel, -data.xmat[self.torso].reshape(3, 3)[2, :2]]

    def advance(self, data, action):
        goal = (self.gains.default + self.gains.scale * action) * self.signs
        for _ in range(round(DT / self.model.opt.timestep)):
            torque = (
                self.gains.kp * (goal - data.qpos[self.qp])
                - self.gains.kd * data.qvel[self.qv]
            )
            data.qfrc_applied[self.qv] = np.clip(
                torque, -self.gains.limit, self.gains.limit
            )
            mujoco.mj_step(self.model, data)
        mujoco.mj_forward(self.model, data)
        return self.state(data)

    def linearize(self, initial, action):
        state = self.state(initial)
        nq, nv = self.model.nq, self.model.nv

        def evaluate(x, u):
            d = copy.copy(initial)
            d.qpos[:] = x[:nq]
            d.qvel[:] = x[nq : nq + nv]
            mujoco.mj_normalizeQuat(self.model, d.qpos)
            mujoco.mj_forward(self.model, d)
            return self.advance(d, u)

        base = evaluate(state, action)

        # Fit a local forward model x_next = base + A dx + B du using
        # supervised targets from independently perturbed MuJoCo transitions.
        # The last two state channels are derived torso tilt; they carry no
        # independent state information at the start of a physics step.
        dim = nq + nv + action.size
        scales = np.r_[np.full(nq, 2e-4), np.full(nv, 5e-3), np.full(action.size, 1e-2)]
        noise = self.rng.standard_normal((3 * dim, dim))
        targets = []
        for row in noise:
            delta = row * scales
            x = state.copy()
            x[: nq + nv] += delta[: nq + nv]
            targets.append(evaluate(x, action + delta[nq + nv :]) - base)
        ridge = 1e-5
        coefficients = np.linalg.solve(
            noise.T @ noise + ridge * np.eye(dim), noise.T @ np.stack(targets)
        )
        slopes = coefficients.T / scales
        A = np.zeros((state.size, state.size))
        A[:, : nq + nv] = slopes[:, : nq + nv]
        self.fit_count += len(noise)
        return (
            torch.from_numpy(base),
            torch.from_numpy(A),
            torch.from_numpy(slopes[:, nq + nv :]),
        )


def check(start, physics, snapshots, observations, commands, network):
    # Probe just the effect of the first decision. Later controls are the actual logged
    # actions, held fixed identically in autograd and in the independent MuJoCo check.
    data = copy.copy(snapshots[start][1])
    actions = np.asarray([commands[start + t] for t in range(H)], dtype=np.float64)
    measured = [physics.state(data)]
    linear = []
    for action in actions:
        linear.append(physics.linearize(data, action))
        measured.append(physics.advance(data, action))
    states = torch.from_numpy(np.asarray(measured))[:, None]
    controls = torch.from_numpy(actions)[:, None]
    rewards = PENALTY * states[1:, :, -2:].square().sum(-1)
    first = network(*observations[start]).double()
    first.retain_grad()

    def forward(s, u, t):
        base, A, B = linear[t]
        pred = base + (s - states[t]) @ A.T + (u - controls[t]) @ B.T
        return pred, PENALTY * pred[:, -2:].square().sum(-1)

    def zero_value(s, t):
        return s.new_zeros(s.shape[0])

    network.zero_grad(set_to_none=True)
    loss = actor_loss(
        states,
        controls,
        rewards,
        torch.zeros(1, dtype=torch.bool),
        policy=lambda s, t: first if t == 0 else controls[t],
        model_step=forward,
        value=zero_value,
        gamma=GAMMA,
    )
    loss.backward()
    qgrad = -first.grad.detach().numpy()[0]
    norm = float(np.linalg.norm(qgrad))
    if norm == 0:
        raise RuntimeError("No first-action gradient")
    direction = qgrad / norm

    def native_return(delta):
        d = copy.copy(snapshots[start][1])
        total = 0.0
        for t, action in enumerate(actions):
            state = physics.advance(d, action + delta if t == 0 else action)
            total += GAMMA**t * PENALTY * (state[-2:] @ state[-2:])
        return float(total)

    eps = 0.001
    forward_error = abs(-loss.item() - native_return(0.0))
    fd = (native_return(eps * direction) - native_return(-eps * direction)) / (2 * eps)
    # Take one small update to the actor's last bias only and test that parameter
    # change in native physics; each independent window starts at original weights.
    bias = network.actor[-1].bias
    with torch.no_grad():
        before = bias.clone()
        bias.add_(-eps * bias.grad / torch.linalg.vector_norm(bias.grad))
        changed = network(*observations[start]).double() - first
        bias.copy_(before)
    gain = native_return(changed.numpy()[0]) - native_return(0.0)
    actor_grad = float(
        torch.sqrt(sum(p.grad.square().sum() for p in network.actor.parameters()))
    )
    if not all(p.grad is None for p in network.encoder.parameters()):
        raise RuntimeError("The frozen visual encoder received a parameter gradient")
    return dict(
        time_s=round(start * DT, 2),
        horizon=H,
        score_forward_abs_error=forward_error,
        autograd_directional_derivative=norm,
        mujoco_central_difference=fd,
        relative_error=abs(fd - norm) / max(norm, 1e-12),
        score_gain_after_bias_update=gain,
        actor_grad_norm=actor_grad,
    )


def main():
    default = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, default=default)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.workspace))
    import replay as sim

    torch.set_num_threads(1)
    net = PreviewPolicy(
        args.workspace / "data&model/checkpoints/parkour_onboard_preview_stair/exported"
    )
    net.encoder.eval().requires_grad_(False)
    snapshots, obs, commands, errors = collect(sim, net)
    physics = Physics(sim, snapshots[START[0]][0])
    result = dict(
        policy_frames=len(errors),
        onnx_max_action_error=max(errors),
        test_term="flat_orientation_l2 only",
        coefficient=WEIGHT,
        control_dt=DT,
        later_actions="held at logged values",
        encoder_weights="frozen",
        last_bias_step_norm=0.001,
        local_dynamics="supervised local ridge fit to perturbed MuJoCo transitions",
        windows=[check(t, physics, snapshots, obs, commands, net) for t in START],
    )
    result["world_model_fit_transitions"] = physics.fit_count
    report = json.dumps(result, indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
