"""Serializable model-call DAGs and a small cost-aware, query-conditioned router.

Inspired by GPTSwarm/MaAS; this is a bounded route-pool baseline, not their
full graph-search/supernet reproduction. No model/GPU dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


def finite(value, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(label + " must be finite")
    return float(value)


@dataclass(frozen=True)
class CallNode:
    id: str
    role: str
    inputs: tuple[str, ...] = ()
    thinking: bool = False
    max_tokens: int = 256

    def __post_init__(self):
        if not isinstance(self.id, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]{0,39}", self.id
        ):
            raise ValueError("invalid node id")
        if self.role not in {"perceive", "plan", "review", "action"}:
            raise ValueError("unknown node role")
        if type(self.thinking) is not bool:
            raise ValueError("thinking must be boolean")
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 4096:
            raise ValueError("node max_tokens must be in [1, 4096]")
        if not isinstance(self.inputs, (tuple, list)) or any(
            not isinstance(x, str) for x in self.inputs
        ):
            raise ValueError("inputs must contain node ids")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("duplicate dependency")


@dataclass(frozen=True)
class CallGraph:
    name: str
    nodes: tuple[CallNode, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]{0,39}", self.name
        ):
            raise ValueError("invalid graph name")
        object.__setattr__(self, "nodes", tuple(self.nodes))
        if not 1 <= len(self.nodes) <= 8 or not all(
            isinstance(n, CallNode) for n in self.nodes
        ):
            raise ValueError("graph needs 1..8 CallNodes")
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate node id")
        actions = [n for n in self.nodes if n.role == "action"]
        if len(actions) != 1:
            raise ValueError("graph needs exactly one action node")
        by_id = {n.id: n for n in self.nodes}
        if any(i not in by_id for n in self.nodes for i in n.inputs):
            raise ValueError("unknown dependency")
        self.ordered()  # Reject cycles, including disconnected cycles.
        ancestors = set()

        def visit(key):
            if key not in ancestors:
                ancestors.add(key)
                for dep in by_id[key].inputs:
                    visit(dep)

        visit(actions[0].id)
        if ancestors != set(ids):
            raise ValueError("all nodes must feed the final action")

    def ordered(self):
        pending = list(self.nodes)
        result = []
        done = set()
        while pending:
            ready = [n for n in pending if set(n.inputs) <= done]
            if not ready:
                raise ValueError("cycle in call graph")
            for node in ready:
                result.append(node)
                done.add(node.id)
                pending.remove(node)
        return tuple(result)

    @property
    def tokens(self):
        return sum(n.max_tokens for n in self.nodes)


def default_graphs():
    action = CallNode("action", "action")
    plan = CallNode("plan", "plan", thinking=True, max_tokens=512)
    review = CallNode("review", "review", ("plan",), max_tokens=256)
    return (
        CallGraph("direct", (action,)),
        CallGraph("planned", (plan, CallNode("action", "action", ("plan",)))),
        CallGraph(
            "reviewed", (plan, review, CallNode("action", "action", ("plan", "review")))
        ),
    )


@dataclass(frozen=True)
class GraphConfig:
    graphs: tuple[CallGraph, ...] = field(default_factory=default_graphs)
    max_calls: int = 3
    max_completion_tokens: int = 1024
    max_time_s: float = 8.0
    explore: bool = False
    seed: int = 0
    call_penalty: float = 0.02
    token_penalty: float = 0.0001
    latency_penalty: float = 0.01

    def __post_init__(self):
        object.__setattr__(self, "graphs", tuple(self.graphs))
        if not 1 <= len(self.graphs) <= 32 or not all(
            isinstance(g, CallGraph) for g in self.graphs
        ):
            raise ValueError("graphs must contain 1..32 CallGraphs")
        if len({g.name for g in self.graphs}) != len(self.graphs):
            raise ValueError("duplicate graph name")
        if type(self.max_calls) is not int or not 1 <= self.max_calls <= 8:
            raise ValueError("max_calls must be in [1, 8]")
        if (
            type(self.max_completion_tokens) is not int
            or not 1 <= self.max_completion_tokens <= 32768
        ):
            raise ValueError("invalid completion token budget")
        if not 0 < finite(self.max_time_s, "max_time_s") <= 30:
            raise ValueError("max_time_s must be in (0, 30]")
        if type(self.explore) is not bool or type(self.seed) is not int:
            raise ValueError("invalid exploration settings")
        for name in ("call_penalty", "token_penalty", "latency_penalty"):
            if finite(getattr(self, name), name) < 0:
                raise ValueError("cost penalties must be nonnegative")
        if not self.feasible():
            raise ValueError("no graph fits call/token budgets")

    def feasible(self):
        return tuple(
            i
            for i, g in enumerate(self.graphs)
            if len(g.nodes) <= self.max_calls and g.tokens <= self.max_completion_tokens
        )

    @classmethod
    def load(cls, path):
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        graphs = value.pop("graphs", None)
        if graphs is not None:
            value["graphs"] = tuple(
                CallGraph(g["name"], tuple(CallNode(**n) for n in g["nodes"]))
                for g in graphs
            )
        return cls(**value)


FEATURE_VERSION = 1
FEATURE_DIM = 24


def routing_features(obs, memory="", last_error="", uncertainty=0.5, new_game=False):
    """Cheap public-context features; no rewards, private score reader or image embeddings."""

    def bounded(v, scale=1):
        try:
            return min(1.0, max(0.0, finite(v, "feature") / scale))
        except ValueError:
            return 0.0

    failed = bool(last_error) or obs.last_action.get("ok") is False
    previous = obs.history[-1][1] if obs.history else None
    features = [
        1.0,
        float(new_game),
        float(failed),
        bounded(uncertainty),
        bounded(obs.last_action.get("wall_latency_s", 0), 8),
        bounded(obs.info.get("remaining_s", 60), 60),
        bounded(obs.program_left_s, 2),
        float(previous is not None and previous == obs.image),
    ] + [0.0] * 16
    text = " ".join(
        str(x)
        for x in (obs.info.get("description", ""), obs.info.get("controls", ""), memory)
    )
    words = re.findall(r"\w+", text.lower())[:256]
    for word in words:
        digest = hashlib.sha256(word.encode()).digest()
        features[8 + digest[0] % 16] += (1 if digest[1] & 1 else -1) / max(
            1, len(words)
        ) ** 0.5
    return tuple(features)


@dataclass(frozen=True)
class RouteChoice:
    index: int
    features: tuple[float, ...]
    probabilities: tuple[float, ...]
    sampled: bool
    revision: int


class AdaptiveRouter:
    """Masked softmax controller, deterministic inference / on-policy REINFORCE training."""

    def __init__(self, config: GraphConfig):
        self.config = config
        self.rng = random.Random(config.seed)
        self.weights = [[0.0] * FEATURE_DIM for _ in config.graphs]
        self.baseline = 0.0
        self.updates = 0
        for graph, weights in zip(config.graphs, self.weights):
            # Explicit cold-start priors; they are not learned game performance.
            if graph.name == "direct":
                weights[:4] = [1.0, -1.0, -2.0, -1.5]
            elif graph.name == "planned":
                weights[:4] = [0.3, 2.0, 0.0, 1.5]
            elif graph.name == "reviewed":
                weights[:4] = [-0.5, 0.0, 3.0, 2.5]

    def select(self, features):
        features = tuple(finite(v, "routing feature") for v in features)
        if len(features) != FEATURE_DIM:
            raise ValueError("wrong routing feature dimension")
        feasible = self.config.feasible()
        logits = []
        for graph, weights in zip(self.config.graphs, self.weights):
            cost = (
                self.config.call_penalty * len(graph.nodes)
                + self.config.token_penalty * graph.tokens
            )
            logits.append(sum(w * x for w, x in zip(weights, features)) - cost)
        peak = max(logits[i] for i in feasible)
        exp = [
            math.exp(logits[i] - peak) if i in feasible else 0.0
            for i in range(len(logits))
        ]
        total = sum(exp)
        probabilities = tuple(x / total for x in exp)
        if self.config.explore:
            index = self.rng.choices(range(len(exp)), weights=probabilities, k=1)[0]
        else:
            index = max(feasible, key=lambda i: probabilities[i])
        return RouteChoice(
            index, features, probabilities, self.config.explore, self.updates
        )

    def update(self, choice, utility, learning_rate=0.02):
        utility = finite(utility, "utility")
        rate = finite(learning_rate, "learning_rate")
        if not 0 < rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not choice.sampled or choice.revision != self.updates:
            raise ValueError("router training requires fresh on-policy exploration")
        advantage = max(-10.0, min(10.0, utility - self.baseline))
        for i, weights in enumerate(self.weights):
            coefficient = (
                rate * advantage * (float(i == choice.index) - choice.probabilities[i])
            )
            for j, feature in enumerate(choice.features):
                weights[j] += coefficient * feature
        self.baseline = 0.9 * self.baseline + 0.1 * utility
        self.updates += 1
        return {"utility": utility, "advantage": advantage, "updates": self.updates}

    def _signature(self):
        payload = {"feature_version": FEATURE_VERSION, "config": asdict(self.config)}
        # Evaluation can load a trained router without keeping exploration enabled.
        payload["config"].pop("explore")
        payload["config"].pop("seed")
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def save(self, path):
        import os
        import tempfile

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        value = {
            "version": 1,
            "signature": self._signature(),
            "weights": self.weights,
            "baseline": self.baseline,
            "updates": self.updates,
            "rng_state": self.rng.getstate(),
        }
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(value, handle, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, path):
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if value.get("version") != 1 or value.get("signature") != self._signature():
            raise ValueError("router checkpoint/config mismatch")
        weights = value.get("weights")
        if not isinstance(weights, list) or len(weights) != len(self.weights):
            raise ValueError("wrong router checkpoint shape")
        checked = []
        for row in weights:
            if not isinstance(row, list) or len(row) != FEATURE_DIM:
                raise ValueError("wrong router checkpoint shape")
            checked.append([finite(v, "router weight") for v in row])
        baseline = finite(value.get("baseline"), "baseline")
        updates = value.get("updates")
        if type(updates) is not int or updates < 0:
            raise ValueError("invalid update count")
        rng = random.Random()
        if "rng_state" in value:
            state = value["rng_state"]
            try:
                rng.setstate((state[0], tuple(state[1]), state[2]))
            except (TypeError, ValueError, IndexError):
                raise ValueError("invalid router random state") from None
        else:
            rng.setstate(self.rng.getstate())
        self.weights, self.baseline, self.updates = checked, baseline, updates
        self.rng = rng
