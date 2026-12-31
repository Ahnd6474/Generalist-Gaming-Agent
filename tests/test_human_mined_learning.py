"""Leakage, explicit OCR provenance and observation/program alignment."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from human_play.mine_learning import add_history, check_alignment, choose_holdout, phase_evidence, action_end
from human_play.paths import ROOT
from human_mined_data import load_mined
from human_sft_data import sha


def row():
    return {'source_episode': 'ep', 'source_recording': 'r', 'source_event': 1, 'source_view_seq': 2,
        'active_elapsed_s': 2., 'active_segment': 0, 'situation_phase': 'play',
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': json.dumps({'game': {'width': 100, 'height': 80}})}]}],
        'target': {'op': 'tool', 'name': 'sequence', 'args': {'steps': [{'keys': [], 'buttons': [], 'duration_ms': 0}]}},
        'supervision': {'timing': {'observed_window_ms': 0}}}


class MinedLearningTests(unittest.TestCase):
    def test_history_uses_completed_past_labels_and_same_episode_only(self):
        current = row(); previous = row(); previous['source_view_seq'] = 1
        event = {'active_elapsed_s': 1.}
        wrong = copy.deepcopy(previous); wrong['source_episode'] = 'other'
        result = add_history(current, [(previous, event, 1.5), (previous, event, 2.1), (wrong, event, 1.5)])
        state = json.loads(result['messages'][0]['content'][0]['text'])
        self.assertEqual(len(state['recent_requests_not_confirmed_execution']), 1)
        self.assertNotIn('recent_requests_not_confirmed_execution', json.loads(current['messages'][0]['content'][0]['text']))
        self.assertFalse(result['supervision']['future_results_in_prompt'])

    def test_recent_history_is_bounded_and_pause_segments_do_not_mix(self):
        previous = row(); previous['source_view_seq'] = 1
        wrong = copy.deepcopy(previous); wrong['active_segment'] = 1
        entries = [(previous, {'active_elapsed_s': .5 + i / 10}, 1.) for i in range(5)] + [(wrong, {'active_elapsed_s': 1.}, 1.)]
        result = add_history(row(), entries)
        self.assertEqual(result['supervision']['past_input_context'], 2)

    def test_quantized_motor_end_cannot_be_treated_as_completed_early(self):
        r = row(); r['target']['args']['steps'][0]['duration_ms'] = 50
        self.assertEqual(action_end(r, {'active_elapsed_s': 1.}), 1.05)

    def test_history_uses_capture_start_when_legacy_row_completion_time_is_later(self):
        r = row(); state = json.loads(r['messages'][0]['content'][0]['text']); state['elapsed_s'] = 1.4
        r['messages'][0]['content'][0]['text'] = json.dumps(state)
        previous = row(); previous['source_view_seq'] = 1
        result = add_history(r, [(previous, {'active_elapsed_s': 1.}, 1.5)])
        self.assertEqual(result['supervision']['past_input_context'], 0)

    def source(self):
        frame = {'seq': 2, 'elapsed_wall_s': 1.9, 'capture_after': {'performance_ms': 1900,
            'viewport': {'width': 100, 'height': 80}}}
        return {'events': {1: {'performance_ms': 2000, 'active_elapsed_s': 2.}},
            'frames': {2: frame}, 'frame_list': [frame], 'event_list': [], 'frame_end_times': {3: 4.}}

    def test_capture_that_finishes_after_input_is_rejected(self):
        source = self.source(); episode = {'start_frame': 0, 'end_frame': 3}
        self.assertIsNone(check_alignment(row(), source, episode))
        source['frames'][2]['capture_after']['performance_ms'] = 2001
        self.assertEqual(check_alignment(row(), source, episode), 'image_capture_after_input')

    def test_uncertain_episode_and_resize_are_rejected(self):
        source = self.source(); episode = {'start_frame': 0, 'end_frame': 3}; r = row()
        r['episode_boundary_uncertain'] = True
        self.assertEqual(check_alignment(r, source, episode), 'uncertain_episode')
        r.pop('episode_boundary_uncertain'); r['target']['args']['steps'][0]['duration_ms'] = 500
        source['frame_list'].append({'seq': 3, 'elapsed_wall_s': 2.2,
            'capture_after': {'viewport': {'width': 110, 'height': 80}}})
        self.assertEqual(check_alignment(r, source, episode), 'resize_during_action')

    def test_literal_terminal_words_required_for_screen_phase(self):
        self.assertIsNone(phase_evidence([{'text': 'SCORE 9000'}]))
        self.assertEqual(phase_evidence([{'text': 'GAME OVER'}]), ('result_failure', 'GAME OVER'))
        self.assertEqual(phase_evidence([{'text': 'YOU WIN'}])[0], 'result_success')

    def test_holdout_preserves_whole_recording_and_single_recording_game(self):
        sources = {name: {'meta': {'game': game}} for name, game in [('a', 'one'), ('b', 'two'), ('c', 'two')]}
        self.assertEqual(choose_holdout(sources), {'c'})

    def test_ocr_loader_requires_opt_in_and_keeps_human_input_false(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            root = Path(tmp)
            r = {'split': 'train', 'native_event_verified': False, 'ppo_eligible': False,
                'ocr_supervision': True, 'human_observed_input': False,
                'supervision': {'future_results_in_prompt': False}, 'messages': []}
            (root / 'train.jsonl').write_text(json.dumps(r) + '\n')
            spec = {'schema': 'gga-human-screen-aux-sft-v1', 'rows': 1,
                'files_sha256': {'train.jsonl': sha(root / 'train.jsonl')}}
            (root / 'manifest.json').write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, 'authorization'):
                load_mined(root)
            loaded, _ = load_mined(root, allow_ocr_supervision=True)
            self.assertIs(loaded[0]['human_observed_input'], False)
            (root / 'train.jsonl').write_text('{}\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                load_mined(root, allow_ocr_supervision=True)


if __name__ == '__main__': unittest.main()
