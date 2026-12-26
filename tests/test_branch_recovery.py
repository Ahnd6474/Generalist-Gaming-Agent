import json
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from branch_reuse import collection_schedule,validation_allowed,checked_rows,ContextOwnership
from grounded_candidates import proposal_pool
from training_clock import accelerated_script,rate_for,training_script_scope


class RecoveryTests(TestCase):
    def cfg(self):
        from scripts.prepare_branch_sft_round import configuration
        return configuration({'selected':{'trainable_sha256':'fixed'},'selection_eval_seeds':[2675001,2675002]})

    def test_train_first_and_validation_has_both_a_time_cap_and_a_success_stop(self):
        cfg=self.cfg();plan=collection_schedule(cfg)
        self.assertTrue(all(split=='train' for split,_,_ in plan[:len(cfg['train_games'])]))
        self.assertFalse(validation_allowed(cfg,{'validation':{'passed':True}},0,0))
        self.assertFalse(validation_allowed(cfg,{},6,0))
        self.assertFalse(validation_allowed(cfg,{},0,900))
        self.assertTrue(validation_allowed(cfg,{},1,100))

    def evidence(self,controls,labels,objects=(),held=None):
        state={'frame':0,'game':{'width':100,'height':100,'controls':controls},'held':held or {}}
        return {'state':state,'info':state['game'],'frame':0,'objects':objects,'labels':[
            {'text':text,'center':[50,50],'box':[40,40,60,60]} for text in labels],
            'rectangles':[],'image_sha256':'public'}

    def request(self):
        from structured_actions import operation_schema
        properties={'click':{'x':{'type':'integer'},'y':{'type':'integer'},'button':{'enum':['left']}},
            'press_key':{'key':{'type':'string'},'hold_ms':{'type':'integer'}},
            'find_ui':{'query':{'type':'string'}},'vision':{},
            'hold_pointer':{'x':{'type':'integer'},'y':{'type':'integer'},'button':{'enum':['left']},
                            'keys':{'type':'array','items':{'type':'string'}},'duration_ms':{'type':'integer'}}}
        cards={name:{'parameters':{'type':'object','properties':p,'required':list(p),
            'additionalProperties':False}} for name,p in properties.items()}
        return {'response_schema':operation_schema(cards,['skill'],'main'),'metadata':{'agent_role':'main'}}

    def test_visible_power_up_and_menu_decoration_do_not_hide_start(self):
        evidence=self.evidence('Enter starts or restarts. Click Start.',['POWER UP'],[
            {'kind':'ball','box':[20,20,30,30]}])
        with patch('grounded_candidates.public_evidence',return_value=evidence):values,_=proposal_pool(self.request())
        self.assertTrue(any(p['value'].get('name')=='click' for p in values))
        keys=[p for p in values if p['value'].get('name')=='press_key' and p['value']['args']['key']=='Enter']
        self.assertEqual(len(keys),1)

    def test_fire_hold_uses_current_pointer_and_documented_movement_only(self):
        evidence=self.evidence('Click Play to start. ArrowUp moves. Hold left mouse to fire continuously.',
                               ['PＬA9'],held={'pointer':[25,60]})
        with patch('grounded_candidates.public_evidence',return_value=evidence):values,_=proposal_pool(self.request())
        holds=[p['value']['args'] for p in values if p['value'].get('name')=='hold_pointer']
        self.assertEqual({(v['x'],v['y']) for v in holds},{(25,60)})
        self.assertEqual({tuple(v['keys']) for v in holds},{(),('ArrowUp',)})
        self.assertTrue(any(p['value'].get('name')=='click' for p in values))
        evidence['state']['held']={}
        with patch('grounded_candidates.public_evidence',return_value=evidence):values,_=proposal_pool(self.request())
        self.assertFalse(any(p['value'].get('name')=='hold_pointer' for p in values))

    def test_clock_changes_only_one_pacing_expression_and_requires_verified_game(self):
        import training  # noqa: F401 -- Registers the official protocol import path.
        from gga import lockstep
        original=lockstep.lockstep_script()
        fast=accelerated_script(original)
        self.assertIn('W.__ggaTrainingRate',fast)
        cfg=self.cfg();cfg['collection_optimization']['training_clock_rate']=3
        self.assertEqual(rate_for(cfg,'unverified'),1)
        cfg['collection_optimization']['fast_clock_verified_games']=['verified']
        self.assertEqual(rate_for(cfg,'verified'),3)
        with training_script_scope(True):self.assertEqual(lockstep.lockstep_script(),fast)
        self.assertEqual(lockstep.lockstep_script(),original)
        with self.assertRaises(ValueError):accelerated_script('unknown version')

    def test_collection_cap_stops_before_spending_another_call(self):
        from branch_rollout import CaptureBackend
        backend=CaptureBackend(None,cfg={'collection_deadline_unix':1})
        with self.assertRaisesRegex(InterruptedError,'wall-time cap'):backend.before_call()

    def test_reserved_context_does_not_consume_the_failure_sampling_budget(self):
        import time
        from grounded_collection import collect_teacher_corrections
        response={'choices':[{'finish_reason':'stop','message':{'content':'{"op":"tool","name":"skip","args":{}}'}}]}
        factual={'seed':1,'calls':[{'request':{},'response':response} for _ in range(3)]}
        cfg={'deadline_unix':time.time()+60,'evaluation_reserve_seconds':0,
             'branch':{'nodes_per_episode':2,'candidates':4},'collection_optimization':{'policy_draws':0}}
        accept=iter([False,True,True])
        with (patch('grounded_collection.select_failures',return_value=[{'index':i} for i in range(3)]) as selected,
              patch('grounded_collection.make_candidates',side_effect=ValueError('no supported candidates')) as candidates):
            rows,reports=collect_teacher_corrections(None,None,factual,cfg,None,accept_context=lambda request:next(accept))
        self.assertEqual(selected.call_args.args[1],3)
        self.assertEqual(candidates.call_count,2);self.assertEqual(len(reports),3)

    def test_reused_rows_require_real_context_hash_split_and_native_pair(self):
        from correction_data import correction_row
        from tests.test_branch_credit import request
        cfg=self.cfg();game=cfg['train_games'][0]
        req=request();req['metadata']={'agent_role':'main'}
        row=correction_row(req,{'op':'tool','name':'click','args':{'x':15,'y':15}},game,2781001,
            kind='root-correction',evidence={'prefix_verified':True,'paired_gains':[.1,.2]})
        self.assertEqual(len(checked_rows([row,row],cfg,'train')),1)
        for change in [{'seed':2783001},{'id':'invented'},
                       {'evidence':{'prefix_verified':True,'paired_gains':[.1,0]}}]:
            with self.subTest(change=change),self.assertRaises(ValueError):checked_rows([{**row,**change}],cfg,'train')

    def test_context_ownership_prevents_late_validation_from_evicting_training(self):
        from correction_data import context_key
        from tests.test_branch_credit import request
        req=request();key=context_key(req)
        ownership=ContextOwnership([],[])
        self.assertTrue(ownership.accept(req,'train'))
        self.assertFalse(ownership.accept(req,'validation'))
        row={'id':key,'supervision_kind':'root-correction'}
        self.assertEqual(ownership.filter([row],'validation'),[])
        self.assertEqual(ownership.filter([row],'train'),[row])
        self.assertFalse(ownership.accept(req,'train'))
        protected=ContextOwnership([],[row])
        self.assertFalse(protected.accept(req,'train'))

    def test_replay_mismatch_retries_with_original_clock_without_weakening_fingerprint(self):
        from grounded_collection import replay_fork
        from branch_rollout import ReplayMismatch
        cfg=self.cfg();cfg['collection_optimization']['training_clock_rate']=3
        calls=[]
        def fake(*args,**kwargs):
            calls.append(args[6]['collection_optimization']['training_clock_rate'])
            if len(calls)==1:raise ReplayMismatch('pixels differ')
            return {'valid':True,'replay_verified':True}
        with patch('grounded_collection.fork',side_effect=fake):
            value=replay_fork(None,None,None,0,None,1,cfg,None)
        self.assertEqual(calls,[3,1]);self.assertEqual(value['prefix_attempts'],2)
        self.assertEqual(value['prefix_failures'],['pixels differ'])
        self.assertEqual(cfg['collection_optimization']['training_clock_rate'],3)

    def test_recovery_notebook_pins_source_and_contains_all_new_modules(self):
        import ast,tempfile
        from scripts.prepare_branch_recovery import build
        certificate={'files_sha256':{'before.json':'placeholder'},'eval_seeds':[2785001,2785002]}
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            build(certificate,out=Path(temp),publish=False)
            nb=json.loads((Path(temp)/'deploy/branch-recovery.ipynb').read_text(encoding='utf-8'))
            texts=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
            for text in texts:compile(text,'cell','exec')
            embedded=next(t for t in texts if t.startswith('SOURCES = '))
            sources=ast.literal_eval(embedded.splitlines()[0].split(' = ',1)[1])
            self.assertTrue({'branch_reuse.py','training_clock.py','clock_validation.py'}<=set(sources))
            setup=next(t for t in texts if "prior=[p.parent" in t)
            self.assertIn("CFG['reuse_collection']",setup)
            tree=ast.parse(setup)
            cfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                and any(isinstance(v,ast.Name) and v.id=='CFG' for v in n.targets))
            self.assertTrue(cfg['reuse_before_evaluation'])
            self.assertEqual(cfg['collection_optimization']['training_clock_rate'],3)
            self.assertEqual(cfg['collection_optimization']['continuation'],'policy')
            self.assertEqual(cfg['collection_budget']['max_validation_seconds'],900)
            meta=json.loads((Path(temp)/'deploy/kernel-metadata.json').read_text())
            self.assertEqual(meta['kernel_sources'],['flowkite/gga-failure-branch-sft/2'])

    def test_cancelled_source_can_use_a_verified_portable_dataset(self):
        import tempfile
        from scripts.prepare_branch_recovery import build
        certificate={'files_sha256':{'before.json':'placeholder'},'eval_seeds':[2785001,2785002],
            'snapshot_dataset':'flowkite/gga-policy-branch-reuse-v1','reuse_archive_sha256':'archive-sha'}
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as temp:
            build(certificate,out=Path(temp),publish=False)
            meta=json.loads((Path(temp)/'deploy/kernel-metadata.json').read_text())
            self.assertEqual(meta['kernel_sources'],[])
            self.assertIn(certificate['snapshot_dataset'],meta['dataset_sources'])
            nb=json.loads((Path(temp)/'deploy/branch-recovery.ipynb').read_text(encoding='utf-8'))
            text='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
            self.assertIn("branch-policy-reuse.zip",text)
            self.assertIn("prior_root=unpack",text)
