import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from scripts import watch_critic_ppo as monitor
from scripts.prepare_critic_ppo import ROOT


class MonitorRetryTests(unittest.TestCase):
    def test_manual_and_background_snapshot_cannot_download_simultaneously(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            path=Path(folder)/'monitor.lock'
            with monitor.snapshot_lock(path) as first:
                self.assertTrue(first)
                with monitor.snapshot_lock(path) as second:self.assertFalse(second)
            with monitor.snapshot_lock(path) as released:self.assertTrue(released)

    def test_pending_failed_attempts_are_recovered_without_duplicate_download(self):
        first = {'file': 'episode-0000.pt', 'sha256': 'a'}
        pending = {'file': 'episode-0001.pt', 'sha256': 'b'}
        cache = {'entries': {'0': first}, 'attempts': {'0': [first], '1': [pending]}}
        self.assertEqual(monitor.buffer_members(cache), [first, pending])
        cache['attempts']['1'][0] = {'file': '../outside.pt', 'sha256': 'b'}
        with self.assertRaisesRegex(ValueError, 'invalid buffer'):
            monitor.buffer_members(cache)

    def test_terminal_summary_error_does_not_restart_downloads(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            out=Path(folder)
            (out/'latest-status.json').write_text(json.dumps({'kernel_status':{'status':'COMPLETE'}}))
            with patch.object(monitor,'OUT',out),patch.object(monitor,'snapshot',side_effect=KeyError('game')) as snapshot,patch.object(monitor.time,'sleep') as sleep:
                monitor.monitor()
            snapshot.assert_called_once();sleep.assert_not_called()
            self.assertFalse(json.loads((out/'monitor-terminal-error.json').read_text())['automatic_retry'])

    def test_retry_after_is_honored(self):
        error=RuntimeError('rate limited')
        error.response=SimpleNamespace(status_code=429,headers={'Retry-After':'900'})
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            with patch.object(monitor,'OUT',Path(folder)),patch.object(monitor,'snapshot',side_effect=[error,True]),patch.object(monitor.time,'sleep') as sleep:
                monitor.monitor()
            sleep.assert_called_once_with(900.)

    def test_normal_polling_defaults_to_five_minutes(self):
        with patch.object(monitor,'snapshot',side_effect=[False,True]),patch.object(monitor.time,'sleep') as sleep:
            monitor.monitor()
        sleep.assert_called_once_with(300)

    def test_short_polling_is_rejected_before_any_request(self):
        with patch.object(monitor,'snapshot') as snapshot:
            with self.assertRaises(ValueError):monitor.monitor(poll_seconds=1)
        snapshot.assert_not_called()


if __name__=='__main__':unittest.main()
