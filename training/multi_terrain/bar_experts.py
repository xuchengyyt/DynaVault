"""Specialists nested inside forward step-over (parent action 04)."""

from copy import deepcopy
import torch
from torch import nn
from model import MultiPolicy
from courses import SKILLS

NAMES = ("low", "mid", "high")


def height_class(meters):
    return int(meters >= 0.10) + int(meters >= 0.20)


class BarChild(nn.Module):
    """A full independent copy of the old step-over trunk and action head."""

    def __init__(self, parent):
        super().__init__()
        self.trunk = deepcopy(parent.shared[0])
        self.geometry = nn.Linear(2, 48, bias=False)
        self.output = nn.Linear(48, 29)
        with torch.no_grad():
            self.geometry.weight.zero_()
            self.output.weight.copy_(parent.heads.weight[3 * 29 : 4 * 29])
            self.output.bias.copy_(parent.heads.bias[3 * 29 : 4 * 29])
        self.requires_grad_(True)

    def forward(self, x, distance, height):
        cues = torch.stack((distance.clamp(-1.0, 1.0), 4 * height), -1)
        return self.output(torch.nn.functional.elu(self.trunk(x) + self.geometry(cues)))


class BarPolicy(MultiPolicy):
    def __init__(self, parent, count):
        super().__init__()
        self.load_state_dict(parent.state_dict())
        self.requires_grad_(False)
        self.children04 = nn.ModuleList([BarChild(parent) for _ in range(count)])
        self.reset_child()

    def reset_child(self):
        self.range = None
        self.height = None
        self.locked = None

    @torch.no_grad()
    def select_child(
        self, x, skill, residual, detected, oracle_height, speed, oracle_distance=None
    ):
        if self.range is not None:
            self.range -= max(0.0, float(speed)) * 0.02
            if self.range < -0.46:
                self.reset_child()
        if detected is not None:
            distance, height = detected
            if self.range is None or abs(distance - self.range) < 0.50:
                if self.range is None:
                    self.range, self.height = distance, height
                else:
                    self.range = 0.55 * self.range + 0.45 * distance
                    self.height = 0.8 * self.height + 0.2 * height
        if skill != 3:
            return residual, None
        if oracle_height is not None:
            height, distance = oracle_height, oracle_distance
            group = height_class(height)
        elif self.height is not None:
            height, distance = self.height, self.range
            if self.locked is None:
                self.locked = height_class(height)
            group = self.locked
        else:
            return residual, None
        child = self.children04[group if len(self.children04) > 1 else 0]
        r = child(
            torch.from_numpy(x)[None],
            torch.tensor([distance], dtype=torch.float32),
            torch.tensor([height], dtype=torch.float32),
        )
        return r[0].numpy(), group


def export_policy(parent, children, path):
    torch.save(
        {
            "skills": list(SKILLS),
            "policy": parent.state_dict(),
            "bar_children": [c.state_dict() for c in children],
        },
        path,
    )
