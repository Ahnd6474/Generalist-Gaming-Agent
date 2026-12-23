import copy
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'kaggle'))
from sft_loss import FIELDS, encode_fields, terms, summarize
from multigame_data import continue_after_tool


class LossFieldsTest(unittest.TestCase):
    def test_field_alignment_unicode_escaping_nested_coordinates_and_eos(self):
        class Tokenizer:
            unk_token_id=-1
            def __call__(self,text,**kw):
                return {'input_ids':[ord(c) for c in text], 'offset_mapping':[(i,i+1) for i in range(len(text))]}
            def encode(self,text,**kw):return [ord(c) for c in text]
            def convert_tokens_to_ids(self,token):return 0
        target={'op':'tool','name':'sequence','args':{'steps':[{'x':123,'y':456,'duration_ms':500}]},'memory':'관찰 "사실" \\n'}
        ids,tags=encode_fields(Tokenizer(),target)
        text=json.dumps(target,ensure_ascii=False,separators=(',',':'))
        self.assertEqual(ids[:-1],[ord(c) for c in text])
        self.assertEqual(tags[-1],FIELDS.index('syntax_eos'))
        for value,field in [('123','coordinates'),('456','coordinates'),('500','arguments'),('sequence','action_selection'),('관찰','memory')]:
            start=text.index(value)
            self.assertTrue(all(tags[i]==FIELDS.index(field) for i in range(start,start+len(value))))

    def test_default_legacy_ce_and_explicit_field_weight_gradient(self):
        import torch
        p=torch.tensor([-1.,-3.,-9.,-9.],requires_grad=True)
        labels=[FIELDS.index('action_selection'),FIELDS.index('coordinates'),FIELDS.index('memory'),FIELDS.index('memory')]
        old,stats=terms(p,labels)
        self.assertEqual(float(old.detach()),5.5)
        weighted,_=terms(p,labels,{'action_selection':1,'coordinates':1,'memory':0})
        self.assertEqual(float(weighted.detach()),2.)
        weighted.backward()
        torch.testing.assert_close(p.grad,torch.tensor([-.5,-.5,0.,0.]))
        agg=summarize([stats,stats])
        self.assertEqual(agg['memory']['tokens'],4)
        self.assertEqual(agg['memory']['token_ce'],9.)
        with self.assertRaises(ValueError):terms(p,labels,{'unknown':1})
        with self.assertRaises(ValueError):terms(p,None,{'memory':1})
        with self.assertRaises(ValueError):terms(p,labels,{'memory':float('nan')})

    def test_actual_stream_update_reports_separate_component_nll(self):
        import torch
        from tests.test_game_pipeline import PipelineTest
        from pipeline_policy import stream_update
        p,ctx,records,cfg=PipelineTest().toy()
        records=records[:2]
        for i,r in enumerate(records):
            r['sample'].old_logps=None
            r['sample'].sft_fields=[FIELDS.index('coordinates' if i else 'action_selection')]
            r['weight']=1.
        expected=[-p.log_distribution(r['sample'])[0,r['sample'].tokens[0]].item() for r in records]
        cfg.update(minibatch_calls_per_rank=2)
        report=stream_update(p,ctx,records,cfg,supervised=True)
        fields=report['minibatches'][0]['loss_fields']
        self.assertAlmostEqual(fields['action_selection']['token_ce'],expected[0],places=12)
        self.assertAlmostEqual(fields['coordinates']['token_ce'],expected[1],places=12)
        self.assertAlmostEqual(report['minibatches'][0]['loss'],sum(expected)/2,places=12)


class ContinuationLabelsTest(unittest.TestCase):
    def row(self):
        return {'id':'source','role':'main','split':'train','native_event_verified':True,
            'target':{'op':'act','tool':'click','params':{'x':212,'y':570}},
            'messages':[{'role':'user','content':[{'type':'text','text':json.dumps({'game':{'width':800,'height':900}})},
                {'type':'text','text':json.dumps({'active_agent':'main','task':'Hit the visible target',
                    'returned_results':[{'agent':'critic','result':{'summary':'Use the visible target'}}]})}]}]}

    def test_read_result_keeps_verified_action_task_and_existing_child_advice(self):
        source=self.row(); saved=copy.deepcopy(source)
        fixed=continue_after_tool(source,{'value':'Observed controls'},'notes','Observed controls')
        self.assertEqual(source,saved)
        self.assertEqual(fixed['target']['tool'],'click')
        self.assertEqual(fixed['target']['params'],source['target']['params'])
        self.assertEqual(fixed['target']['memory'],'Observed controls')
        state=json.loads(fixed['messages'][0]['content'][1]['text'])
        self.assertTrue(state['task'].startswith('Hit the visible target'))
        self.assertEqual(len(state['returned_results']),2)
        self.assertFalse(fixed['supervision']['native_after_query_verified'])
        self.assertFalse(fixed['native_event_verified'])
        self.assertEqual(fixed['supervision']['source_row'],'source')

    def test_productive_source_wait_is_retained_and_unverified_source_refused(self):
        source=self.row();source['target']={'op':'act','tool':'skip','params':{}}
        self.assertEqual(continue_after_tool(source,{},'vision')['target']['tool'],'skip')
        source['native_event_verified']=False
        with self.assertRaises(ValueError):continue_after_tool(source,{},'vision')

    def test_multiline_native_request_updates_final_public_read_state(self):
        from agent_runtime import payloads
        source=self.row()
        parts=source['messages'][0]['content']
        parts.append({'type':'text','text':json.dumps({'public_tool_state':{'already_inspected_this_observation':False}})})
        source['messages'][0]['content']='\n'.join(p['text'] for p in parts)
        fixed=continue_after_tool(source,{'objects':[]},'vision')
        state,_,_=payloads(fixed['messages'])
        self.assertTrue(state['public_tool_state']['already_inspected_this_observation'])
        self.assertEqual(state['returned_results'][-1]['tool'],'vision')


if __name__=='__main__':unittest.main()
