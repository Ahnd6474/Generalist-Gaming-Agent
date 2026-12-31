"""Training-only deterministic raster settings; official evaluation is untouched."""
from contextlib import contextmanager
from contextvars import ContextVar

_selected = ContextVar('branch_replay_raster', default=False)
FLAGS = ['--disable-gpu-rasterization', '--disable-accelerated-2d-canvas',
         '--disable-skia-runtime-opts', '--force-color-profile=srgb']


@contextmanager
def raster_scope(enabled):
    from gga import browser
    if not getattr(browser.chromium_args, '_replay_selector', False):
        original = browser.chromium_args
        def selected(headless):
            args = original(headless)
            return args + FLAGS if _selected.get() else args
        selected._replay_selector = True
        browser.chromium_args = selected
    token = _selected.set(enabled)
    try:
        yield
    finally:
        _selected.reset(token)
