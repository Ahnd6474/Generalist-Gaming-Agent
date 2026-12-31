import json
from pathlib import Path
import tempfile
import unittest

from human_play.tower_bursts import gestures, bursts, compile_sequence, screen_counters, supported_changes, tower_candidates, apply_idle_quota, ROOT
from tower_burst_data import load_tower_bursts
from human_sft_data import sha


def event(index, kind, t, buttons=(), keys=(), pointer=(10, 20), segment=0):
    return {'event_id': index, 'kind': kind, 't': t, 'buttons': list(buttons), 'keys': list(keys),
        'pointer': pointer, 'viewport': {'width': 100, 'height': 100}, 'active_segment': segment}


class TowerBurstsTests(unittest.TestCase):
    def test_actual_release_stays_with_press_and_drag(self):
        events = [event(0, 'pointerdown', 1, ['left']), event(1, 'pointermove', 1.1, ['left'], pointer=(30, 40)),
            event(2, 'pointerup', 1.2, pointer=(30, 40))]
        units = gestures(events)
        self.assertEqual(len(units), 1)
        target = compile_sequence(units, (200, 200))
        self.assertEqual(target['args']['steps'], [
            {'keys': [], 'buttons': ['left'], 'x': 20, 'y': 40, 'duration_ms': 100},
            {'keys': [], 'buttons': ['left'], 'x': 60, 'y': 80, 'duration_ms': 100},
            {'keys': [], 'buttons': [], 'x': 60, 'y': 80, 'duration_ms': 0}])

    def test_incomplete_and_blur_ended_holds_are_not_invented_releases(self):
        for events in [[event(0, 'keydown', 0, keys=['1'])],
                [event(0, 'pointerdown', 0, ['left']), event(1, 'blur', .2)]]:
            with self.assertRaisesRegex(ValueError, 'open|blur'):
                compile_sequence(gestures(events), (100, 100))

    def test_quiet_gap_boundaries_do_not_split_a_held_gesture(self):
        events = [event(0, 'pointerdown', 0, ['left']), event(1, 'pointerup', 3),
            event(2, 'pointerdown', 3.5, ['left']), event(3, 'pointerup', 3.6),
            event(4, 'pointerdown', 7, ['left']), event(5, 'pointerup', 7.1)]
        units = gestures(events); groups = bursts(units, 2.5)
        self.assertEqual([len(g['units']) for g in groups], [2, 1])
        with self.assertRaisesRegex(ValueError, 'horizon'):
            compile_sequence([units[0]], (100, 100))

    def test_pause_or_viewport_boundary_cannot_join_controls(self):
        events = [event(0, 'pointerdown', 0, ['left']), event(1, 'pointerup', .1, segment=1)]
        self.assertFalse(gestures(events)[0]['closed'])
        events = [event(0, 'pointerdown', 0, ['left']), event(1, 'pointerup', .1)]
        events[1]['viewport']['width'] = 200
        with self.assertRaisesRegex(ValueError, 'viewport'):
            compile_sequence(gestures(events), (200, 200))

    def test_native_pause_cannot_complete_a_pending_gesture(self):
        events = [event(0, 'pointerdown', 0, ['left']),
            {**event(1, 'pause_state', .1), 'paused': True}, event(2, 'pointerup', .2)]
        self.assertFalse(gestures(events)[0]['closed'])

    def test_wait_quota_and_review_sidecar_agree(self):
        rows = [{'id': str(i), 'split': 'train', 'kind': 'tower_complete_observed_gesture'} for i in range(4)]
        rows += [{'id': str(i+4), 'split': 'train', 'kind': 'tower_observed_idle_prefix', 'situation_id': name+':idle'}
            for i, name in enumerate(['a', 'b'])]
        segments = [{'id': name, 'following_idle': {'selected_wait_row': True}} for name in ['a', 'b']]
        review = []; result = apply_idle_quota(rows, segments, review)
        self.assertEqual(len(result), 5)
        self.assertTrue(segments[0]['following_idle']['selected_wait_row'])
        self.assertFalse(segments[1]['following_idle']['selected_wait_row'])
        self.assertTrue(segments[1]['following_idle']['supported_candidate_before_quota'])
        self.assertEqual(len(review), 1)

    def test_persistent_placement_requires_two_frames_and_absent_baseline(self):
        before = {'centers': [[100, 100]]}; after1 = {'centers': [[100, 100], [200, 200], [300, 300]]}
        after2 = {'centers': [[101, 100], [201, 200]]}
        self.assertEqual(supported_changes(before, after1, after2), [[200, 200]])

    def test_ocr_keeps_missing_counters_unknown_and_does_not_invent_kills(self):
        def t(text, top=80):return {'text': text, 'score': .99, 'box': [0, top, 100, top+15]}
        result = screen_counters([t('3/20 ★150 SCORE'), t('Wave 3 - 2 left', 300)])
        self.assertEqual((result['wave'], result['score']), (3, 150))
        self.assertTrue(result['wave_running_text'])
        self.assertIsNone(result['gold']); self.assertNotIn('kill_points', result)
        self.assertIsNone(screen_counters([t('Send Wave 3', 300)])['wave'])

    def test_real_hover_preview_is_not_accepted_as_placed_tower(self):
        folder = ROOT/'human_play/recordings/20261226T033941-b217793798/images'
        if not folder.exists():self.skipTest('local evidence fixture absent')
        ghost = tower_candidates(folder/'0000101.jpg')['centers']
        placed = tower_candidates(folder/'0000151.jpg')['centers']
        self.assertEqual(ghost, [])
        self.assertEqual(len(placed), 2)


class TowerLoaderTests(unittest.TestCase):
    def bundle(self, folder, *, release_only=False, future=False):
        for split in ['train', 'validation']:
            state = {'held': {'keys': [], 'buttons': []}}
            row = {'id': split, 'split_group': split, 'split': split, 'human_observed_input': True,
                'native_event_verified': False, 'ppo_eligible': False, 'kind': 'tower_complete_observed_gesture',
                'sft_weight': 1., 'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': json.dumps(state)}]}],
                'supervision': {'future_results_in_prompt': False, 'prompt_capture_completed_s': 2 if future else 0,
                    'observed_start_s': 1}, 'target': {'op': 'tool', 'name': 'sequence', 'args': {'steps':
                        ([{'keys': [], 'buttons': ['left'], 'duration_ms': 100}] if not release_only else [])
                        + [{'keys': [], 'buttons': [], 'duration_ms': 0}]}}}
            (folder/(split+'.jsonl')).write_text(json.dumps(row)+'\n', encoding='utf-8')
        spec = {'schema': 'gga-human-observed-sft-v1', 'rows': 1, 'validation_rows': 1,
            'files_sha256': {s+'.jsonl': sha(folder/(s+'.jsonl')) for s in ['train', 'validation']}}
        (folder/'manifest.json').write_text(json.dumps(spec), encoding='utf-8')

    def test_explicit_loader_keeps_recording_splits_and_weights(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            folder = Path(name); self.bundle(folder)
            records, _ = load_tower_bursts(folder, allow_human_observed_inputs=True)
            self.assertEqual(records['train'][0]['source_weight'], 1.)
            with self.assertRaises(ValueError):load_tower_bursts(folder)

    def test_release_only_regression_cannot_be_loaded_as_an_actor_label(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            folder = Path(name); self.bundle(folder, release_only=True)
            with self.assertRaisesRegex(ValueError, 'release-only'):
                load_tower_bursts(folder, allow_human_observed_inputs=True)

    def test_future_capture_cannot_be_loaded(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as name:
            folder = Path(name); self.bundle(folder, future=True)
            with self.assertRaisesRegex(ValueError, 'future'):
                load_tower_bursts(folder, allow_human_observed_inputs=True)


if __name__ == '__main__':unittest.main()
