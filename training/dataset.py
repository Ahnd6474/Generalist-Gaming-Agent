"""Append-only, image-backed episodes and episode-safe world-model windows."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .env import StepResult


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


class EpisodeWriter:
    def __init__(
        self,
        root: Path,
        *,
        game_id: str,
        provenance: dict,
        split: str,
        seed: int,
        policy: str,
    ):
        self.path = root / f"{game_id}_{seed}_{uuid4().hex[:12]}"
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "frames").mkdir()
        self.metadata = {
            "schema_version": 1,
            "game_id": game_id,
            "provenance": provenance,
            "split": split,
            "seed": seed,
            "policy": policy,
            "mode": "fixed_step",
            "status": "recording",
            "started_unix_s": time.time(),
            "transitions": 0,
        }
        _write_json(self.path / "episode.json", self.metadata)
        self.handle = (self.path / "transitions.jsonl").open("w", encoding="utf-8")
        self.previous = None
        self.closed = False

    def _observation(self, obs):
        number = self.metadata["transitions"] + (1 if self.previous is not None else 0)
        relative = f"frames/{number:06d}.jpg"
        (self.path / relative).write_bytes(obs.image)
        return {
            "image": relative,
            "image_sha256": hashlib.sha256(obs.image).hexdigest(),
            "frame": obs.frame,
            "elapsed_s": obs.elapsed_s,
            "info": obs.info,
            "held": obs.held,
            "program": obs.program,
            "program_left_s": obs.program_left_s,
            "last_action": obs.last_action,
        }

    def start(self, initial: StepResult):
        if self.previous is not None:
            raise RuntimeError("episode already started")
        self.previous = self._observation(initial.observation)
        self.metadata["initial_reading"] = initial.info["reading"]
        self.metadata["step_frames"] = initial.observation.info["grid_frames"]
        self.metadata["episode_ended"] = initial.terminated or initial.truncated

    def append(self, action, result: StepResult):
        if self.closed or self.previous is None:
            raise RuntimeError("start the episode before recording transitions")
        following = self._observation(result.observation)
        record = {
            "schema_version": 1,
            "step": self.metadata["transitions"],
            "observation": self.previous,
            "action": asdict(action),
            "next_observation": following,
            "action_accepted": bool(result.observation.last_action.get("ok")),
            "accepted_frame": result.info.get("accepted_frame"),
            "applied_frame": result.info.get("applied_frame"),
            "action_schedule": result.info.get("action_schedule", []),
            "reward": result.reward,
            "reward_valid": result.reward is not None,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "info": result.info,
        }
        self.handle.write(
            json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        )
        self.handle.flush()
        self.previous = following
        self.metadata["transitions"] += 1
        self.metadata["final_reading"] = result.info["reading"]
        self.metadata["normalized_score"] = result.info["normalized_score"]
        self.metadata["episode_ended"] = result.terminated or result.truncated

    def finish(self, *, error: str | None = None):
        if self.closed:
            return
        self.handle.close()
        self.closed = True
        status = (
            "failed"
            if error
            else ("complete" if self.metadata.get("episode_ended") else "interrupted")
        )
        self.metadata.update(status=status, ended_unix_s=time.time())
        if error:
            self.metadata["error"] = error[:500]
        _write_json(self.path / "episode.json", self.metadata)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, _):
        self.finish(error=None if kind is None else kind.__name__)


def _checked_image(episode: Path, observation: dict, load: bool):
    path = (episode / observation["image"]).resolve()
    if not path.is_relative_to(episode.resolve()):
        raise ValueError("image path escapes episode")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != observation["image_sha256"]:
        raise ValueError(f"trajectory image checksum mismatch: {path}")
    return data if load else str(path)


def iter_sequences(root: Path, length: int, *, stride=1, split=None, load_images=False):
    """Yield contiguous transitions, never crossing an episode or split.

    Images are JPEG bytes when load_images=True, otherwise verified file paths.
    reward_valid and action_accepted are masks; unavailable rewards remain None.
    """
    if type(length) is not int or length < 1 or type(stride) is not int or stride < 1:
        raise ValueError("length and stride must be positive integers")
    if not root.is_dir():
        raise FileNotFoundError(f"trajectory directory does not exist: {root}")
    for metadata_path in sorted(root.glob("*/episode.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["status"] != "complete" or (split and metadata["split"] != split):
            continue
        episode = metadata_path.parent
        rows = deque(maxlen=length)
        count = 0
        with (episode / "transitions.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["step"] != count:
                    raise ValueError("noncontiguous trajectory step indices")
                if rows and rows[-1]["next_observation"] != row["observation"]:
                    raise ValueError("trajectory observation chain is broken")
                if rows and (rows[-1]["terminated"] or rows[-1]["truncated"]):
                    raise ValueError("trajectory continues after episode end")
                rows.append(row)
                count += 1
                if len(rows) == length and (count - length) % stride == 0:
                    window = list(rows)
                    observations = [window[0]["observation"]] + [
                        item["next_observation"] for item in window
                    ]
                    yield {
                        "episode": str(episode),
                        "metadata": metadata,
                        "transitions": window,
                        "images": [
                            _checked_image(episode, obs, load_images)
                            for obs in observations
                        ],
                        "reward_valid": [item["reward_valid"] for item in window],
                        "action_accepted": [item["action_accepted"] for item in window],
                    }
        if count != metadata["transitions"]:
            raise ValueError("trajectory length does not match episode metadata")
