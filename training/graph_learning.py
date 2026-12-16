"""Episode-return policy gradient over existing graph routes.

The router stays frozen while collecting an episode. Updates use the original
on-policy probabilities once, not repeated stale step-wise bandit updates.
Missing reward intervals break returns. No rewards enter routing observations.
"""

import math

from submission.call_graph import FEATURE_DIM, finite


def episode_update(
    router,
    choices,
    rewards,
    costs,
    durations,
    *,
    split,
    learning_rate=0.02,
    gamma_per_second=0.99,
):
    if split != "train":
        raise ValueError("router learning is allowed only on registered train games")
    if not choices or not len(choices) == len(rewards) == len(costs) == len(durations):
        raise ValueError("empty or misaligned episode")
    if not 0 < learning_rate <= 1 or not 0 < gamma_per_second <= 1:
        raise ValueError("invalid policy-gradient hyperparameters")
    for c in choices:
        if not c.sampled or c.revision != router.updates:
            raise ValueError("episode needs frozen on-policy exploration")
        if len(c.features) != FEATURE_DIM or len(c.probabilities) != len(
            router.weights
        ):
            raise ValueError("invalid route choice")
        if any(not math.isfinite(v) for v in (*c.features, *c.probabilities)):
            raise ValueError("non-finite route choice")
    returns = [None] * len(choices)
    future = 0.0
    for i in reversed(range(len(choices))):
        cost = finite(costs[i], "cost")
        dt = finite(durations[i], "duration")
        if dt < 0 or cost < 0:
            raise ValueError("negative cost/duration")
        if rewards[i] is None:
            future = 0.0
            continue
        future = (
            finite(rewards[i], "measured reward") - cost + gamma_per_second**dt * future
        )
        returns[i] = future
    valid = [i for i, v in enumerate(returns) if v is not None]
    if not valid:
        return {"updates": router.updates, "used": 0, "missing": len(choices)}
    gradients = [[0.0] * FEATURE_DIM for _ in router.weights]
    for i in valid:
        c = choices[i]
        advantage = max(-5.0, min(5.0, returns[i] - router.baseline))
        for k, g in enumerate(gradients):
            scale = advantage * (float(k == c.index) - c.probabilities[k]) / len(valid)
            for j, x in enumerate(c.features):
                g[j] += scale * x
    norm = math.sqrt(sum(x * x for row in gradients for x in row))
    factor = min(1.0, 1.0 / max(norm, 1e-12))
    for w, g in zip(router.weights, gradients):
        for j in range(FEATURE_DIM):
            w[j] += learning_rate * factor * g[j]
    mean_return = sum(returns[i] for i in valid) / len(valid)
    router.baseline = 0.9 * router.baseline + 0.1 * mean_return
    router.updates += 1
    return {
        "updates": router.updates,
        "used": len(valid),
        "missing": len(choices) - len(valid),
        "mean_return": mean_return,
        "gradient_norm": norm,
        "returns": returns,
    }
