"""Hiking action residuals and a recurrent camera-based expert router."""

import torch
from torch import nn
from courses import ACTIVE, CAPACITY, SKILLS


class MultiPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "enabled", torch.tensor([i in ACTIVE for i in range(CAPACITY)])
        )
        self.register_buffer("mean", torch.zeros(179))
        self.register_buffer("std", torch.ones(179))
        self.gate = nn.GRU(179, 64, batch_first=True)
        self.classifier = nn.Linear(64, CAPACITY)
        self.shared = nn.Sequential(nn.Linear(896, 48), nn.ELU())
        self.heads = nn.Linear(48, CAPACITY * 29)
        nn.init.zeros_(self.heads.weight)
        nn.init.zeros_(self.heads.bias)

    def logits(self, feat, hidden=None):
        h, hidden = self.gate(((feat - self.mean) / self.std).clamp(-8, 8), hidden)
        return self.classifier(h).masked_fill(~self.enabled, -1e4), hidden

    def residual(self, x, skill):
        out = self.heads(self.shared(x)).reshape(-1, CAPACITY, 29)
        return out[torch.arange(len(x), device=x.device), skill]

    @torch.no_grad()
    def selected_residual(self, x, skill):
        return self.residual(torch.from_numpy(x)[None], torch.tensor([skill]))[
            0
        ].numpy()

    @torch.no_grad()
    def infer(self, x, feat, history, oracle):
        tick, hidden, selected = (0, None, 0) if history is None else history
        if tick % 5 == 0:
            logits, hidden = self.logits(torch.from_numpy(feat)[None, None], hidden)
            selected = int(logits[0, 0].argmax())
        skill = selected if oracle is None else oracle
        r = self.selected_residual(x, skill)
        return skill, r, (tick + 1, hidden, selected)


def load_policy(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(saved["skills"]) != SKILLS:
        raise ValueError("Invalid expert ordering")
    model = MultiPolicy()
    model.load_state_dict(saved["policy"])
    if "bar_children" in saved:
        from bar_experts import BarPolicy

        states = saved["bar_children"]
        if len(states) not in (1, 3):
            raise ValueError("Expected a pooled control or three step-over specialists")
        model = BarPolicy(model, len(states))
        for module, state in zip(model.children04, states):
            module.load_state_dict(state)
    return model.eval()


def save_policy(model, path):
    torch.save({"skills": list(SKILLS), "policy": model.state_dict()}, path)
