"""Fixed-step pixel environment sharing GGA input semantics and its 20 Hz clock.

This training mode pauses between calls. Use the original competition harness
to measure real-time policy performance; fixed-step speed is not a Kaggle score.
"""

from __future__ import annotations

import asyncio
import functools
import math
import secrets
import threading
import time
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from urllib.parse import quote

from gga.browser import GameBrowser, _AssetHandler, _blank
from gga.protocol import Action, Observation, tools, validate
from gga.scoring import normalize
from gga.state import instrument

from .registry import GameDefinition, get_game


class TrainingBrowser(GameBrowser):
    """Override only asset-root and loading; do not edit the competition harness."""

    def __init__(self, game: GameDefinition, seed: int):
        super().__init__(game.spec, reader=game.reader)
        self.definition = game
        self.seed = seed & 0xFFFFFFFF
        self._headless = True

    async def start(self):
        patched = instrument(self.reader, self.spec.asset_root)
        token = secrets.token_hex(16)
        handler = functools.partial(
            _AssetHandler,
            directory=str(self.spec.asset_root),
            patched=patched,
            token=token,
        )
        self._assets_server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self._assets_server.serve_forever, daemon=True).start()
        self._url = f"http://127.0.0.1:{self._assets_server.server_port}/{token}/{quote(self.spec.entry)}"
        try:
            await self._launch()
        except BaseException:
            await self.close()
            raise
        self._start_clock()

    async def _load(self):
        await self.page.goto(self._url, wait_until="load", timeout=60_000)
        self._loaded = True
        if self.definition.init_script:
            await self.page.evaluate(self.definition.init_script)
        await self.page.add_style_tag(content=self.CANVAS_CSS % "" + self.NO_SCROLL_CSS)
        deadline = time.monotonic() + 60
        from .readiness import readiness
        requirement = readiness(self.spec.id)
        ready_frames = 0
        load_frames = 0
        # Stop loading as soon as the reader and the renderer are ready; do not
        # silently play 15 seconds of an auto-starting external game off camera.
        while time.monotonic() < deadline:
            await self.run_frames(1)
            load_frames += 1
            reading = await self.read()
            if requirement:
                ui_ready = await self.page.evaluate(requirement["script"])
                ready_frames = ready_frames + 1 if ui_ready else 0
                if load_frames > requirement["maximum_frames"]:
                    raise RuntimeError("start UI did not become visible and clickable within bounded pre-episode wait")
                if load_frames < requirement["minimum_frames"] or ready_frames < requirement["consecutive_frames"]:
                    continue
            if reading["state"] not in {"loading", "unavailable"}:
                image = await self._capture()
                if image and not _blank(image):
                    break
        else:
            raise RuntimeError(
                "game or score reader did not become ready within 60 seconds"
            )
        # The public Asteroid build changes CSS canvas size without refreshing
        # Phaser input scaling. Fix viewport mapping once, outside the score reader.
        await self.page.evaluate(
            "() => {if(typeof __trainingFixViewport==='function')__trainingFixViewport();}"
        )
        await self.inputs.focus()
        await self.inputs.release()
        self.load_readiness = {"load_frames": load_frames, "ui_check": bool(requirement),
                               "consecutive_ready_frames": ready_frames, "automatic_inputs": 0}


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    reward: float | None
    terminated: bool
    truncated: bool
    info: dict


class RewardTracker:
    """Difference of current raw metrics, never the episode's running maximum."""

    def __init__(self, scoring: dict):
        self.scoring = scoring
        self.previous: float | None = None
        self.best: float | None = None

    def update(self, reading: dict) -> tuple[float | None, float | None]:
        if not reading.get("metric_valid"):
            # A missing reading breaks the reward interval; do not invent a zero.
            self.previous = None
            return None, self.normalized()
        current = reading["value"]
        reward = None if self.previous is None else current - self.previous
        if reward is not None and self.scoring.get("direction") == "minimize":
            reward = -reward
        self.previous = current
        if self.best is None:
            self.best = current
        elif self.scoring.get("direction") == "minimize":
            self.best = min(self.best, current)
        else:
            self.best = max(self.best, current)
        return reward, self.normalized()

    def normalized(self):
        if self.best is None:
            return None
        return normalize(
            self.best,
            self.scoring["reference"],
            self.scoring.get("direction", "maximize"),
            self.scoring.get("floor", 0),
        )


class BrowserEnv:
    def __init__(
        self, game: str | GameDefinition, *, max_seconds=600.0, step_frames=4, seed=0
    ):
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be positive and finite")
        if type(step_frames) is not int or step_frames <= 0:
            raise ValueError("step_frames must be a positive integer")
        self.game = get_game(game) if isinstance(game, str) else game
        self.max_frames = max(1, round(max_seconds * 20))
        self.step_frames = step_frames
        self.seed = seed
        self._runner: asyncio.Runner | None = None
        self.browser: TrainingBrowser | None = None
        self._done = True

    def reset(self, *, seed: int | None = None) -> StepResult:
        self.close()
        if seed is not None:
            self.seed = seed
        self._runner = asyncio.Runner()
        self.reward = RewardTracker(self.game.spec.scoring)
        try:
            self.browser = TrainingBrowser(self.game, self.seed)
            self._runner.run(self.browser.start())
            self._done = False
            return self._runner.run(self._result({}))
        except BaseException:
            self.close()
            raise

    async def _result(
        self, last_action: dict, execution: dict | None = None
    ) -> StepResult:
        b = self.browser
        jpeg = await b._capture()
        reading = await b.read()
        reward, score = self.reward.update(reading)
        elapsed = b.elapsed()
        terminated = reading["state"] == "terminal"
        truncated = b.episode_frame >= self.max_frames
        self._done = terminated or truncated
        spec = self.game.spec
        # Privileged score, details and provenance remain outside Observation.
        observation = Observation(
            image=jpeg,
            elapsed_s=elapsed,
            frame=b.episode_frame,
            info={
                "description": spec.description,
                "controls": spec.controls,
                "remaining_s": max(0, (self.max_frames - b.episode_frame) / 20),
                "width": spec.viewport[0],
                "height": spec.viewport[1],
                "fps": 20,
                "grid_frames": self.step_frames,
                "watchdog_frames": 200,
                "max_keys": 8,
                "max_steps": 200,
            },
            frames=[(elapsed, jpeg)],
            held=b.held(),
            program=b.inputs.program(b._vstart),
            program_left_s=b.program_left(),
            last_action=last_action,
        )
        return StepResult(
            observation,
            reward,
            terminated,
            truncated,
            {
                "reading": reading,
                "normalized_score": score,
                "reward_valid": reward is not None,
                "mode": "fixed_step",
                "seed": self.seed,
                "split": self.game.split,
                **(execution or {}),
            },
        )

    def step(self, action: Action) -> StepResult:
        if self._done or self.browser is None:
            raise RuntimeError(
                "reset the environment before stepping a finished episode"
            )
        params = validate(action.tool, action.params, *self.game.spec.viewport)
        return self._runner.run(self._step(action.tool, params))

    async def _step(self, tool, params):
        b = self.browser
        accepted_frame = b.episode_frame
        schedule = []
        try:
            result = await b.inputs.start_at_point(tool, params)
            last = {"tool": tool, "ok": True, "frame": accepted_frame, **result}
            if tool != "skip":
                schedule = b.inputs.program(b._vstart)
        except ValueError as error:
            last = {
                "tool": tool,
                "ok": False,
                "error": str(error),
                "frame": accepted_frame,
            }
        await b.inputs.advance(min(self.step_frames, self.max_frames - b.episode_frame))
        if b.off_game():
            raise RuntimeError("game navigated away from its bundle")
        if b.inputs.drops:
            raise RuntimeError(f"input program was lost: {b.inputs.drops[-1]['code']}")
        return await self._result(
            last,
            {
                "accepted_frame": accepted_frame,
                "applied_frame": schedule[0]["start_frame"] if schedule else None,
                "action_schedule": schedule,
            },
        )

    def tools(self):
        return tools(*self.game.spec.viewport)

    def close(self):
        if self._runner is not None:
            try:
                if self.browser is not None:
                    self._runner.run(self.browser.close())
            finally:
                self._runner.close()
                self._runner = None
                self.browser = None
                self._done = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
