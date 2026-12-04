"""Verify direct style gradients, action export, and the extent of the task-score coverage."""

import argparse
import json
from pathlib import Path
import onnxruntime as ort
import torch
import torch.nn.functional as F
from experiment import (
    AMP,
    EXPORT,
    GAMMA,
    STYLE,
    PreviewPolicy,
    Regressor,
    actor_batch,
    actor_loss,
    gradient_update,
    model_rows,
    model_step,
    pack,
    read,
)


def main(data, out):
    torch.set_num_threads(2)
    w = torch.load(out / "training_state.pt", map_location="cpu", weights_only=True)
    amp = AMP()
    amp.discriminator.load_state_dict(w["amp"])
    amp.discriminator.requires_grad_(False)
    eps = [read(p) for p in sorted(data.glob("train-*.npz"))]
    packed = [pack(e, amp) for e in eps]
    x, y, v, g = model_rows(packed)
    model, critic = Regressor(x, y), Regressor(v, g)
    for k, m in (("world", model), ("critic", critic)):
        m.load_state_dict(w[k])
        m.requires_grad_(False)
    batch = actor_batch(packed[6:])
    s, a, task, style = batch
    initial = PreviewPolicy(EXPORT).actor.eval()

    def slope(kind):
        def step(st, act, t):
            sn, terms = model_step(model, st, act)
            r = terms.sum(-1) if kind == "task" else STYLE * amp.style(sn[..., -670:])
            return sn, r

        # No critic in this diagnostic. Only the four immediate rewards provide gradients.
        loss = actor_loss(
            s,
            a,
            task if kind == "task" else style,
            torch.zeros(task.shape[1], dtype=torch.bool),
            policy=lambda st, t: initial(st[..., :896]),
            model_step=step,
            value=lambda st, t: st.new_zeros(len(st)),
            gamma=GAMMA,
        )
        return torch.cat(
            [x.flatten() for x in torch.autograd.grad(loss, initial.parameters())]
        )

    task_grad, style_grad = slope("task"), slope("style")
    raw = torch.cat([torch.from_numpy(e["terms"]) for e in eps])
    info = dict(
        direct_task_gradient_norm=task_grad.norm().item(),
        direct_weighted_style_gradient_norm=style_grad.norm().item(),
        direct_gradient_cosine=F.cosine_similarity(task_grad, style_grad, dim=0).item(),
        task_terms=len(eps[0]["names"]),
        nonzero_train_ticks=dict(
            zip(eps[0]["names"], (raw.abs() > 1e-10).sum(0).tolist())
        ),
        onnx_parity={},
    )
    for tag, on in (("world_amp", True), ("world_task", False)):
        actor, _, _ = gradient_update(initial, model, critic, amp, batch, on)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(out / (tag + ".onnx")), options, providers=["CPUExecutionProvider"]
        )
        test = s[0, :30, :896]
        outputs = [
            session.run(None, {session.get_inputs()[0].name: v.numpy()[None]})[0][0]
            for v in test
        ]
        import numpy as np

        err = float(np.abs(np.array(outputs) - actor(test).detach().numpy()).max())
        if err > 1e-4:
            raise ValueError(f"Export parity failed for {tag}: {err}")
        info["onnx_parity"][tag] = err
    assert info["task_terms"] == 26 and info["direct_weighted_style_gradient_norm"] > 0
    (out / "audit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.data, args.output)
