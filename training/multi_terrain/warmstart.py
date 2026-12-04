"""Fit visual routing labels and initialize action heads from native collection."""

import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from model import MultiPolicy, save_policy
from courses import ACTIVE, SKILLS


def data(directory, split):
    episodes = []
    for path in sorted(directory.glob(f"{split}-*.npz")):
        with np.load(path) as d:
            episodes.append(
                {k: torch.as_tensor(d[k]) for k in ("x", "label", "target", "gate")}
            )
    return episodes


def train(directory, out):
    torch.manual_seed(131)
    torch.set_num_threads(2)
    train, valid = (data(directory, k) for k in ("train", "valid"))
    net = MultiPolicy()
    X, Y, T = [torch.cat([ep[k] for ep in train]) for k in ("x", "label", "target")]
    Y = Y.long()
    groups = [torch.where(Y == s)[0] for s in ACTIVE]
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    for i in range(380):
        idx = torch.cat([g[torch.randint(len(g), (64,))] for g in groups])
        loss = F.smooth_l1_loss(net.residual(X[idx], Y[idx]), T[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    def pack(episodes):
        return (
            pad_sequence([e["gate"][::5] for e in episodes], batch_first=True),
            pad_sequence(
                [e["label"][::5].long() for e in episodes],
                batch_first=True,
                padding_value=-100,
            ),
        )

    x, y = pack(train)
    vx, vy = pack(valid)
    net.mean.copy_(x[y != -100].mean(0))
    net.std.copy_(x[y != -100].std(0).clamp_min(0.015))
    counts = Y.bincount(minlength=16)
    w = counts.clamp_min(1).float().rsqrt()
    best = -1
    for epoch in range(150):
        for ids in torch.randperm(len(x)).split(9):
            logits, _ = net.logits(x[ids])
            loss = F.cross_entropy(logits.transpose(1, 2), y[ids], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 5 == 0:
            with torch.no_grad():
                pred = net.logits(vx)[0].argmax(-1)
                recalls = {
                    SKILLS[s]: float((pred[vy == s] == s).float().mean())
                    for s in ACTIVE
                }
                balanced = np.mean(list(recalls.values()))
                if balanced > best:
                    best = balanced
                    save_policy(net, out / "warmstart.pt")
                    stats = dict(
                        epoch=epoch,
                        valid_recall=recalls,
                        train_frames={SKILLS[s]: int(counts[s]) for s in ACTIVE},
                        train_episodes=len(train),
                        valid_episodes=len(valid),
                        valid_balanced_accuracy=balanced,
                    )
    (out / "warmstart.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    train(a.data, a.output)
