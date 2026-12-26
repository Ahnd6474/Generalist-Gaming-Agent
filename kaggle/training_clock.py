"""Opt-in faster painted-frame pacing for training; official clocks stay intact."""
from contextlib import contextmanager
from contextvars import ContextVar

_selected = ContextVar('branch_training_clock', default=False)


def accelerated_script(script):
    old = 'due = Math.max(due, now) + FRAME_MS;'
    new = 'due = Math.max(due, now) + FRAME_MS / Math.max(1, Math.min(3, W.__ggaTrainingRate || 1));'
    if script.count(old) != 1:
        raise ValueError('unrecognized lockstep pacing; refuse training clock patch')
    return script.replace(old, new)


@contextmanager
def training_script_scope(enabled):
    """Context-local selection also keeps concurrent nontraining launches normal."""
    if not enabled:
        yield
        return
    from gga import lockstep
    if not getattr(lockstep.lockstep_script, '_training_selector', False):
        original = lockstep.lockstep_script
        def selected():
            script = original()
            return accelerated_script(script) if _selected.get() else script
        selected._training_selector = True
        lockstep.lockstep_script = selected
    token = _selected.set(True)
    try:
        yield
    finally:
        _selected.reset(token)


def rate_for(cfg, game):
    settings = cfg.get('collection_optimization', {})
    rate = settings.get('training_clock_rate', 1)
    if rate not in (1, 2, 3):
        raise ValueError('training clock rate must be 1, 2 or 3')
    # A fast clock is allowed only for games whose parity check actually passed.
    if rate > 1 and game not in settings.get('fast_clock_verified_games', []):
        return 1
    return rate
