"""Short, on-policy, trajectory-anchored model-based actor update for Hiking."""

import torch


def _anchor(observed, prediction):
    """Use the measured value in the forward pass and the local model Jacobian in backward."""
    if observed.shape != prediction.shape:
        raise ValueError(
            f"Recorded and predicted shapes differ: {observed.shape}, {prediction.shape}"
        )
    return observed.detach() + (prediction - prediction.detach())


def actor_loss(
    states, actions, rewards, bootstrap, *, policy, model_step, value, gamma=0.99
):
    """Compute an actor loss on unbroken, time-major, on-policy windows.

    states: [H+1,B,D] augmented state, actions: [H,B,A], rewards: [H,B].
    bootstrap: [B] bool; true also for time limits using the pre-reset state.
    Bucket interrupted windows by length; no window may cross an episode reset.
    policy(state, t) replays the original observation pipeline and sampling noise.
    model_step(state, action, t) returns differentiable next state and step reward.
    value(state, t) returns [B]. Freeze model, value and AMP weights outside this
    function while retaining their input Jacobians. Use fresh data for each actor update.
    """
    if (
        actions.ndim != 3
        or states.ndim != 3
        or states.shape[:2] != (actions.shape[0] + 1, actions.shape[1])
    ):
        raise ValueError(
            "Expected time-major state/action windows with an extra final state"
        )
    if (
        rewards.shape != actions.shape[:2]
        or bootstrap.shape != rewards.shape[1:]
        or actions.shape[0] == 0
    ):
        raise ValueError("Invalid time-major reward or bootstrap shape")
    state = states[0].detach()
    total = torch.zeros_like(rewards[0])
    for t, action in enumerate(actions):
        action = _anchor(action, policy(state, t))
        predicted_state, predicted_reward = model_step(state, action, t)
        total = total + gamma**t * _anchor(rewards[t], predicted_reward)
        state = _anchor(states[t + 1], predicted_state)
    final_value = value(state, len(actions))
    if final_value.shape != bootstrap.shape:
        raise ValueError("Value must return one scalar per trajectory")
    return -(total + gamma ** len(actions) * bootstrap * final_value).mean()
