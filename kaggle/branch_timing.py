"""Deterministic simulated inference latency and finite-horizon native returns."""
from __future__ import annotations


class RolloutBoundary(BaseException):
    """A game/branch time budget ended while the agent was reasoning."""


def timed_env(game, seed, cfg):
    from training.env import BrowserEnv, TrainingBrowser, RewardTracker
    import asyncio
    from training_clock import rate_for, training_script_scope
    clock_rate = rate_for(cfg, game.spec.id)

    class ReplayBrowser(TrainingBrowser):
        async def _capture(self):
            if cfg['branch'].get('lossless_capture'):
                # Training evidence is compared byte-for-byte after decoding.
                # JPEG adds a lossy colour conversion to compositor readback.
                import base64
                shot = await self._cdp.send('Page.captureScreenshot',
                    {'format': 'png', 'fromSurface': True})
                full = base64.b64decode(shot['data'])
                self._last = (self.elapsed(), full)
                return full
            return await super()._capture()

        async def _launch(self):
            from replay_rendering import raster_scope
            with raster_scope(cfg['branch'].get('deterministic_raster', False)), training_script_scope(clock_rate > 1):
                return await super()._launch()

        async def _load(self):
            # Game audio noise generation consumes Math.random using the native
            # (wall-time) AudioContext clock. In paused branch collection this
            # changes future object positions even at identical virtual frames.
            # Disable audio creation in the TRAINING sandbox before game code;
            # real-game evaluation continues to use the untouched runtime.
            await self.page.add_init_script("""globalThis.AudioContext = undefined;
                globalThis.webkitAudioContext = undefined;""")
            if cfg['branch'].get('boot_frames'):
                # Native readiness can occur at frame4 OR5 depending on async
                # engine loading. An episode starting there has different RNG
                # and pixels despite an identical episode frame counter.
                await self.page.goto(self._url, wait_until='load', timeout=60_000)
                self._loaded = True
                if self.definition.init_script:
                    await self.page.evaluate(self.definition.init_script)
                await self.page.add_style_tag(content=self.CANVAS_CSS % '' + self.NO_SCROLL_CSS)
                await self.page.evaluate('() => document.fonts.ready.then(() => true)')
                await self.run_frames(cfg['branch']['boot_frames'])
                from training.readiness import readiness
                requirement = readiness(self.spec.id)
                if requirement and not await self.page.evaluate(requirement['script']):
                    raise ValueError('UI not ready at fixed training boot frame')
                reading = await self.read()
                if reading['state'] in {'loading','unavailable'}:
                    raise ValueError('engine not ready at fixed training boot frame')
                await self.page.evaluate("() => {if(typeof __trainingFixViewport==='function')__trainingFixViewport();}")
                await self.inputs.focus()
                await self.inputs.release()
                await self._capture()
                self.load_readiness = {'load_frames':cfg['branch']['boot_frames'],
                    'ui_check':bool(requirement),'fixed_boot':True,'automatic_inputs':0}
            else:
                await super()._load()
            # Keep initial asset/readiness frames identical to the old runtime.
            # Still paint every virtual frame; only remove the 20Hz wall cap.
            if clock_rate > 1:
                await self.page.evaluate('(rate) => { globalThis.__ggaTrainingRate = rate; }', clock_rate)

    class TimedEnv(BrowserEnv):
        def __init__(self):
            super().__init__(game, seed=seed, max_seconds=cfg['branch']['train_seconds'],
                             step_frames=cfg['branch']['step_frames'])
            self.stop_frame = self.max_frames
            self.last_action = {}
            self.latest = None
            self.readings = []

        def reset(self, **kwargs):
            self.close()
            if kwargs.get('seed') is not None:
                self.seed = kwargs['seed']
            self.readings = []
            self.last_action = {}
            self._runner = asyncio.Runner()
            self.reward = RewardTracker(self.game.spec.scoring)
            try:
                self.browser = ReplayBrowser(self.game, self.seed)
                self._runner.run(self.browser.start())
                if cfg['branch'].get('settle_rendering'):
                    # Fonts can finish asynchronously after the first canvas
                    # paint. Wait while paused, then repaint at fixed frames.
                    self._runner.run(self.browser.page.evaluate('() => document.fonts.ready.then(() => true)'))
                    self._runner.run(self.browser.inputs.advance(cfg['branch'].get('initial_settle_frames',4)))
                self._done = False
                self.latest = self._runner.run(self._result({}))
                self.record()
                return self.latest
            except BaseException:
                self.close()
                raise

        async def _result(self, *args, **kwargs):
            # lockstep synchronizes animations BEFORE game RAF callbacks. A new
            # transition created inside that callback otherwise runs on wall
            # time until the next virtual frame. Freeze only these newborn
            # animations at their first frame before publishing training pixels.
            # Existing paused animations retain lockstep's virtual currentTime.
            await self.browser.page.evaluate("""() => {
                for (const a of document.getAnimations()) {
                    if (a.playState === 'running' || a.pending) {
                        a.pause(); a.currentTime = 0;
                    }
                }
            }""")
            return await super()._result(*args, **kwargs)

        def record(self):
            item = {'frame': self.latest.observation.frame, 'reading': self.latest.info['reading']}
            if not self.readings or self.readings[-1] != item:
                self.readings.append(item)

        def peek(self):
            # A public handout belongs to a virtual frame. Re-capturing the
            # compositor repeatedly at the SAME frame introduced render-only
            # differences between slow generation and fast response replay.
            if self.latest is not None and self.latest.observation.frame == self.browser.episode_frame:
                return self.latest
            self.latest = self._runner.run(self._result(self.last_action))
            self.record()
            return self.latest

        def at_limit(self):
            return self._done or self.browser.episode_frame >= min(self.max_frames, self.stop_frame)

        def charge(self, frames):
            n = max(0, min(frames, self.max_frames-self.browser.episode_frame,
                           self.stop_frame-self.browser.episode_frame))
            if n:
                self._runner.run(self.browser.inputs.advance(n))
            return self.peek()

        def step(self, action):
            if self.at_limit():
                raise RolloutBoundary('time ended before physical execution')
            interval = self.step_frames
            self.step_frames = min(interval, self.stop_frame-self.browser.episode_frame)
            try:
                self.latest = super().step(action)
            finally:
                self.step_frames = interval
            self.last_action = self.latest.observation.last_action
            self.record()
            return self.latest

    return TimedEnv()


def native_return(readings, start_frame, start_value, game, cfg):
    """Discount new native high-water marks; a reset cannot farm old progress.

    The1.0 discount recovers undiscounted outcome improvement. Calls consume
    simulated game frames rather than gaining reward merely for being cheaper.
    """
    if cfg.get('reward_repair'):
        from repair_rewards import decorate
        from call_advantage import native_ledger
        points=[{'frame':r['frame'],'elapsed_s':r['frame']/20,'reading':r['reading']} for r in readings]
        points,_=decorate(points,[],cfg['reward_repair'])
        ledger=native_ledger(points,game.spec.id,game.spec.scoring,cfg)
        return sum(e['reward'] for e in ledger['events'] if points[e['point']]['frame']>start_frame)
    from branch_rollout import task_value
    gamma = cfg['branch'].get('discount_per_second', 1.)
    if not 0 < gamma <= 1:
        raise ValueError('native discount must be in(0,1]')
    best, result = start_value, 0.
    for item in readings:
        if item['frame'] < start_frame:
            continue
        value = task_value(item['reading'], game.spec.scoring, cfg, game.spec.id)
        if value > best:
            result += (value-best)*gamma**((item['frame']-start_frame)/20)
            best = value
    return result
