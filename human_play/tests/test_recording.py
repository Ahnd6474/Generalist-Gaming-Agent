"""Recording format/conversion tests; no success screening of user datasets."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from human_play.paths import ROOT,configure_runtime
configure_runtime()
import training  # noqa: F401 -- Registers the official protocol import path.
from human_play.recording import convert_plays,write_json


class HumanRecordingTests(unittest.TestCase):
    def fixture(self,root):
        from PIL import Image
        folder=root/'raw'/'session1';(folder/'images').mkdir(parents=True)
        Image.new('RGB',(100,80),'#345678').save(folder/'images/0000000.jpg')
        write_json(folder/'session.json',{'id':'session1','game':'test_game','seed':1,'source':'automated-test',
            'description':'Visible test scene','controls':'ArrowLeft moves. Click and scroll.', 'viewport':[100,80],
            'goal':'Try a direction.','status':'complete','data_audit_performed':False})
        frame={'seq':0,'image':'images/0000000.jpg','elapsed_wall_s':0,
               'capture_before':{'raf':1,'performance_ms':0,'keys':[],'buttons':[],'pointer':None},
               'capture_after':{'raf':1,'performance_ms':10,'keys':[],'buttons':[],'pointer':None}}
        (folder/'frames.jsonl').write_text(json.dumps(frame)+'\n',encoding='utf-8')
        events=[{'event_id':0,'kind':'keydown','key':'ArrowLeft','keys':['ArrowLeft'],'buttons':[],
                    'pointer':None,'performance_ms':20,'view_seq':0,'trusted':True},
                {'event_id':1,'kind':'keyup','key':'ArrowLeft','keys':[],'buttons':[],
                    'pointer':None,'performance_ms':220,'view_seq':0,'trusted':True},
                {'event_id':2,'kind':'note','text':'The direction still needs testing.','view_seq':0},
                {'event_id':3,'kind':'wheel','dx':0,'dy':120,'performance_ms':300,'view_seq':0}]
        (folder/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events),encoding='utf-8')
        return folder

    def test_all_representable_inputs_and_notes_are_converted_without_reward_or_approval(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            root=Path(temp);raw=self.fixture(root);result=convert_plays([raw],root/'converted')
            rows=[json.loads(s) for s in (root/'converted/train.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(result['rows'],4);self.assertFalse(result['data_audit_performed'])
            self.assertFalse(result['success_filter_applied'])
            self.assertTrue(all(r['audit_status']=='deferred' and r['native_event_verified'] is False for r in rows))
            self.assertEqual(rows[0]['target']['args']['steps'][0]['duration_ms'],200)
            self.assertEqual(rows[0]['target']['args']['steps'][-1]['keys'],[])
            self.assertEqual(rows[2]['target']['name'],'notes');self.assertEqual(rows[3]['target']['name'],'scroll')
            self.assertTrue((root/'converted.zip').is_file())

    def test_original_recording_is_unchanged_and_note_is_not_inserted_into_earlier_prompt(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            root=Path(temp);raw=self.fixture(root)
            hashes={p.relative_to(raw).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.rglob('*') if p.is_file()}
            convert_plays([raw],root/'converted')
            self.assertEqual(hashes,{p.relative_to(raw).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.rglob('*') if p.is_file()})
            first=json.loads((root/'converted/train.jsonl').read_text(encoding='utf-8').splitlines()[0])
            self.assertNotIn('The direction still needs testing.',json.dumps(first['messages']))

    def test_events_without_a_prior_frame_are_retained_as_unmapped_not_given_future_pixels(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            root=Path(temp);raw=self.fixture(root)
            with (raw/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'event_id':4,'kind':'keydown','view_seq':-1})+'\n')
            convert_plays([raw],root/'converted')
            missing=[json.loads(s) for s in (root/'converted/unmapped-events.jsonl').read_text().splitlines()]
            self.assertEqual(missing[0]['raw_event']['event_id'],4)

    def test_existing_verified_only_loader_cannot_mistake_drafts_for_audited_data(self):
        from train_multigame import load_data
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            root=Path(temp);raw=self.fixture(root);convert_plays([raw],root/'converted')
            with self.assertRaisesRegex(ValueError,'unverified'):load_data(root/'converted')

    def test_converter_uses_each_frame_size_after_a_window_resize(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            root=Path(temp);raw=self.fixture(root)
            path=raw/'frames.jsonl';frame=json.loads(path.read_text(encoding='utf-8'))
            # The game specification remains100x80; the saved visible viewport
            # changed to160x120. Targets must use the actual screenshot bounds.
            frame['image_size']=[160,120]
            path.write_text(json.dumps(frame)+'\n',encoding='utf-8')
            convert_plays([raw],root/'converted')
            row=json.loads((root/'converted/train.jsonl').read_text(encoding='utf-8').splitlines()[0])
            state=json.loads(row['messages'][0]['content'][0]['text'])
            self.assertEqual([state['game']['width'],state['game']['height']],[160,120])

    def test_hidpi_pointer_is_mapped_to_the_saved_image_without_modifying_raw_data(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            root=Path(temp);raw=self.fixture(root)
            path=raw/'frames.jsonl';frame=json.loads(path.read_text(encoding='utf-8'))
            frame['image_size']=[200,160]
            frame['capture_after'].update(viewport={'width':100,'height':80},pointer=[30,40])
            path.write_text(json.dumps(frame)+'\n',encoding='utf-8')
            events=raw/'events.jsonl';values=[json.loads(s) for s in events.read_text(encoding='utf-8').splitlines()]
            values[0]['pointer']=[30,40]
            values.append({'event_id':4,'kind':'pointerdown','buttons':['left'],'keys':[],
                           'pointer':[30,40],'performance_ms':350,'view_seq':0,'trusted':True})
            events.write_text(''.join(json.dumps(v)+'\n' for v in values),encoding='utf-8')
            convert_plays([raw],root/'converted')
            rows=[json.loads(s) for s in (root/'converted/train.jsonl').read_text(encoding='utf-8').splitlines()]
            row=rows[0]
            self.assertNotIn('x',row['target']['args']['steps'][0])
            self.assertNotIn('y',row['target']['args']['steps'][0])
            pointer=next(r for r in rows if r['source_event']==4)
            self.assertEqual([pointer['target']['args']['steps'][0]['x'],pointer['target']['args']['steps'][0]['y']],[60,80])
            self.assertEqual(json.loads(row['messages'][0]['content'][0]['text'])['held']['pointer'],[60,80])
            self.assertEqual(json.loads(events.read_text(encoding='utf-8').splitlines()[0])['pointer'],[30,40])


if __name__=='__main__':unittest.main()
