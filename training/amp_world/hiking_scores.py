"""Evaluate the released G1 reward configuration on native MuJoCo sensor readings."""

from __future__ import annotations

import ast
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAB = (
    Path(os.getenv("HIKING_INSTINCTLAB") or HERE.parents[1] / "third_party/InstinctLab")
    / "source/instinctlab/instinctlab"
)


class Entity:
    def __init__(self, name, **attrs):
        self.name = name
        self.joint_ids = self.body_ids = slice(None)
        self.__dict__.update(attrs)


def inverse_rotate(q, x):
    v = q[..., 1:]
    x = x.expand_as(v)
    t = 2 * torch.cross(v, x, dim=-1)
    return x - q[..., :1] * t + torch.cross(v, t, dim=-1)


def configure(joints, bodies):
    # Load the actual term declarations and their upstream function bodies without
    # starting Isaac Sim. Postponed annotations keep Isaac-specific type hints inert.
    path = LAB / "tasks/parkour/config/parkour_env_cfg.py"
    decl = next(
        n
        for n in ast.parse(path.read_text()).body
        if getattr(n, "name", "") == "G1Rewards"
    )
    specs = {
        stmt.targets[0].id: stmt.value
        for stmt in decl.body
        if isinstance(stmt, ast.Assign)
    }
    functions = {
        next(k.value.attr for k in stmt.keywords if k.arg == "func")
        for stmt in specs.values()
    }
    namespace = dict(
        torch=torch, SceneEntityCfg=Entity, quat_apply_inverse=inverse_rotate
    )
    for src in [
        HERE / "isaac_rewards.py",
        LAB / "envs/mdp/rewards/regularizations.py",
        LAB / "envs/mdp/rewards/volume_points.py",
        LAB / "tasks/parkour/mdp/rewards.py",
    ]:
        nodes = [
            n
            for n in ast.parse(src.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name in functions
        ]
        prefix = ast.parse("from __future__ import annotations").body
        exec(compile(ast.Module(prefix + nodes, []), str(src), "exec"), namespace)
    assignments = [s for s in decl.body if isinstance(s, ast.Assign)]
    cfg = dict(
        mdp=NS(**{n: namespace[n] for n in functions}),
        SceneEntityCfg=Entity,
        RewTerm=NS,
        math=math,
    )
    exec(compile(ast.Module(assignments, []), str(path), "exec"), cfg)
    terms = {n: cfg[n] for n in specs}
    for term in terms.values():
        term.params = getattr(term, "params", {})
        for ent in term.params.values():
            if not isinstance(ent, Entity):
                continue
            for attr, items in (("joint", joints), ("body", bodies)):
                patterns = getattr(ent, attr + "_names", None)
                if not patterns:
                    continue
                patterns = [patterns] if isinstance(patterns, str) else patterns
                ids = [
                    i
                    for i, item in enumerate(items)
                    if any(re.fullmatch(p, item) for p in patterns)
                ]
                if not ids:
                    raise ValueError((patterns, items))
                setattr(ent, attr + "_ids", ids)
    terms["feet_at_plane"].params["height_offset"] = (
        0.058  # G1ParkourEnvCfg ShoeConfigMixin
    )
    return terms


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


class Scene(dict):
    @property
    def sensors(self):
        return self


def score(terms, records, limits, walk, vel_limit):
    columns = {key: tensor(np.stack([r[key] for r in records])) for key in records[0]}
    return score_tensors(terms, columns, limits, walk, vel_limit)


def score_tensors(terms, columns, limits, walk, vel_limit):
    column = columns.__getitem__
    example = column("action")
    n = len(example)

    def constant(x):
        x = torch.as_tensor(x, device=example.device, dtype=example.dtype)
        return x.unsqueeze(0).expand(n, *x.shape)

    scene = Scene()
    data = NS(
        **{
            k: column(k)
            for k in (
                "joint_pos",
                "joint_vel",
                "joint_acc",
                "applied_torque",
                "body_quat_w",
                "body_pos_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
                "root_lin_vel_b",
                "root_ang_vel_b",
                "projected_gravity_b",
                "heading_w",
            )
        }
    )
    data.default_joint_pos = constant(walk.default)
    data.joint_effort_limits = constant(walk.limit)
    data.soft_joint_vel_limits = constant(vel_limit)
    data.soft_joint_pos_limits = constant(limits)
    data.GRAVITY_VEC_W = constant([0, 0, -1])
    scene["robot"] = NS(
        data=data,
        actuators={"pd": NS(joint_indices=slice(None), stiffness=constant(walk.kp))},
    )
    scene["contact_forces"] = NS(
        data=NS(
            **{
                k: column(k)
                for k in (
                    "net_forces_w_history",
                    "current_air_time",
                    "current_contact_time",
                )
            }
        )
    )
    scene["leg_volume_points"] = NS(
        data=NS(
            points_vel_w=column("points_vel_w"),
            penetration_offset=column("penetration_offset"),
        )
    )
    for j, side in enumerate(("left", "right")):
        scene[side + "_height_scanner"] = NS(data=NS(ray_hits_w=column("rays")[:, j]))
    cmd = column("command")
    env = NS(
        scene=scene,
        command_manager=NS(get_command=lambda _: cmd),
        termination_manager=NS(terminated=column("terminated").bool()),
        action_manager=NS(action=column("action"), prev_action=column("previous")),
    )
    return torch.stack(
        [term.func(env, **term.params) * term.weight * 0.02 for term in terms.values()],
        -1,
    )
