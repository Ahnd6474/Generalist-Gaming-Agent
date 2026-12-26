import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from branch_credit import Candidate
from correction_data import teacher_winner
from collection_efficiency import RolloutCache,screened_comparisons
from record_mining import paired_gain,mine_node,merge_rows,load_reuse_dataset
from tests.test_branch_credit import request


def outcome(value,seed=1,**extra):
    return dict(task_return=value,valid=True,replay_verified=True,suffix_seed=seed,**extra)


class CollectionReuseTests(unittest.TestCase):
    def test_screening_preserves_two_pair_winner_and_skips_only_impossible_confirmations(self):
        cs=[Candidate({'a':i},'factual' if i==0 else 'forced') for i in range(4)]
        values=[[.2,.3],[.1,.8],[.5,.6],[.6,.2]];calls=[]
        def execute(c,rep):
            i=cs.index(c);calls.append((i,rep));return outcome(values[i][rep],rep),[]
        result,_,cost=screened_comparisons(cs,execute,margin=.001)
        full={c.key:[outcome(v,j) for j,v in enumerate(values[i])] for i,c in enumerate(cs)}
        self.assertEqual(teacher_winner(cs,result,.001),teacher_winner(cs,full,.001))
        self.assertNotIn((1,1),calls);self.assertIn((3,1),calls)
        self.assertEqual(cost['skipped_confirmations'],1)

    def test_screening_disabled_keeps_all_mc_repetitions(self):
        cs=[Candidate({'a':i},'forced') for i in range(4)]
        _,_,cost=screened_comparisons(cs,lambda c,r:(outcome(0,r),[]),margin=.001,screen=False)
        self.assertEqual(cost['executed_comparisons'],8)

    def test_cache_survives_restart_and_invalidates_weights_prefix_code_and_seed(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            identity={'weights':'A','runtime':'runtime','code':'code'}
            cfg={'branch':{'horizon':12},'rollout':{}}
            cache=RolloutCache(folder,identity);key=cache.key('prefix',1,{'a':1},20,cfg)
            cache.put(key,outcome(.5),[{'request':'actual context'}])
            fresh=RolloutCache(folder,identity)
            self.assertEqual(fresh.get(key)['records'][0]['request'],'actual context')
            for changed in ['weights','runtime','code']:
                altered=RolloutCache(folder,{**identity,changed:'different'})
                self.assertIsNone(altered.get(altered.key('prefix',1,{'a':1},20,cfg)))
            self.assertNotEqual(key,cache.key('prefix2',1,{'a':1},20,cfg))
            self.assertNotEqual(key,cache.key('prefix',1,{'a':1},21,cfg))
            self.assertNotEqual(key,cache.key('prefix',1,{'a':1},20,{**cfg,'branch':{'horizon':20}}))

    def test_corrupt_and_unverified_cache_cannot_supply_labels(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            cache=RolloutCache(folder,{'weights':'A','runtime':'B','code':'C'})
            cache.put('k',{**outcome(.5),'replay_verified':False},[])
            self.assertIsNone(cache.get('k'))
            cache.put('k',outcome(.5),[])
            path=Path(folder)/'k.json.gz';item=json.loads(gzip.decompress(path.read_bytes()))
            item['payload']['outcome']['task_return']=999
            path.write_bytes(gzip.compress(json.dumps(item).encode()))
            with self.assertRaisesRegex(ValueError,'integrity'):cache.get('k')

    def test_unequal_seed_pairs_missing_repetition_and_cost_only_gain_are_rejected(self):
        self.assertIsNone(paired_gain([outcome(2,1),outcome(2,2)],[outcome(0,1),outcome(0,3)],.001))
        self.assertIsNone(paired_gain([outcome(2,1)],[outcome(0,1)],.001))
        self.assertIsNone(paired_gain([outcome(0,1,cost=0),outcome(0,2,cost=0)],
            [outcome(0,1,cost=1),outcome(0,2,cost=1)],.001))

    def test_record_mining_accepts_policy_alternative_without_inventing_ppo(self):
        r=request();r['metadata']={'agent_role':'main'}
        values=[{'op':'tool','name':'skip','args':{}},
                {'op':'tool','name':'click','args':{'x':15,'y':15}}]
        cs=[Candidate(values[0],'factual'),Candidate(values[1],'policy',[0])]
        f={'source':'policy','game':'g','seed':1,'version':1110,
            'calls':[{'request':r,'response':{'choices':[{'message':{'content':json.dumps(values[0])}}]}}]}
        node={'call_index':0,'candidates':[c.__dict__ for c in cs],
            'outcomes':{c.key:[outcome(i,j) for j in [1,2]] for i,c in enumerate(cs)}}
        rows,pairs,context=mine_node(f,node)
        self.assertEqual(len(rows),1);self.assertEqual(len(pairs),1)
        self.assertFalse(rows[0]['ppo_eligible']);self.assertEqual(rows[0]['target'],values[1])
        node['candidates'][0]['key']='tampered'
        with self.assertRaises(ValueError):mine_node(f,node)

    def test_conflicting_labels_quarantined_and_validation_context_protected(self):
        old={'id':'x','supervision_kind':'root-correction','target':{'a':1}}
        extra={**old,'target':{'a':2}}
        merged,audit=merge_rows([old],[extra,{'id':'heldout','target':{'a':2},'supervision_kind':'root-correction'}],[{'id':'heldout'}])
        self.assertEqual(merged,[old]);self.assertEqual(len(audit['conflicts']),1)
        self.assertEqual(audit['blocked_validation_contexts'],1)

    def test_retry_resets_teacher_state_before_reconstructing_prefix(self):
        from grounded_collection import replay_fork
        from branch_rollout import ReplayMismatch
        teacher=SimpleNamespace(is_public_teacher=True,reset=lambda:None)
        with patch.object(teacher,'reset') as reset,patch('grounded_collection.fork',side_effect=[ReplayMismatch('pixels'),outcome(.5)]) as run:
            result=replay_fork(continuation=teacher)
        self.assertEqual(result['prefix_attempts'],2);reset.assert_called_once();self.assertEqual(run.call_count,2)

    def test_positive_teacher_suffixes_are_saved_even_without_a_root_winner(self):
        from grounded_collection import collect_teacher_corrections
        r=request();r['metadata']={'agent_role':'main'}
        values=[{'op':'tool','name':'skip','args':{}},{'op':'tool','name':'click','args':{'x':15,'y':15}}]
        cs=[Candidate(v,'factual' if i==0 else 'forced') for i,v in enumerate(values)]
        factual={'calls':[{'request':r,'response':{}}],'version':944,'seed':1}
        cfg={'deadline_unix':1e20,'branch':{'nodes_per_episode':1,'candidates':4,'min_margin':.001},
             'sampling_seed':1,'collection_optimization':{'policy_draws':0,'paired_screening':True,'harvest_positive_suffixes':True}}
        teacher=SimpleNamespace(records=[{'request':'preserved actual request'}])
        with patch('grounded_collection.select_failures',return_value=[{'index':0}]),\
             patch('grounded_collection.choice',return_value=values[0]),\
             patch('grounded_collection.make_candidates',return_value=cs),\
             patch('policy_continuation.make_continuation',return_value=teacher),\
             patch('grounded_collection.replay_fork',return_value={**outcome(.2),'actions':[],'continuation_source':'public-teacher'}),\
             patch('grounded_collection.suffix_rows',return_value=[{'id':'a','supervision_kind':'unused'}]):
            rows,reports=collect_teacher_corrections(SimpleNamespace(),SimpleNamespace(spec=SimpleNamespace(id='g')),factual,cfg,None)
        self.assertIsNone(reports[0]['winner']);self.assertEqual(len(rows),3)
        self.assertTrue(all(r['supervision_kind']=='verified-positive-demonstration' for r in rows))
        self.assertIn('teacher_records',reports[0])

    def test_reuse_loader_requires_pinned_manifest_and_rejects_split_contamination(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as directory:
            folder=Path(directory)
            row={'id':'train','game':'g','seed':1,'role':'main','native_verified':True,
                'ppo_eligible':False,'supervision_kind':'root-correction'}
            (folder/'correction-train.json').write_text(json.dumps([row]))
            (folder/'correction-validation.json').write_text(json.dumps([{**row,'id':'val','seed':2}]))
            def certify():
                proof={'schema':'gga-record-reuse-v1','files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('correction-*.json')}}
                manifest=folder/'record-reuse-manifest.json';manifest.write_text(json.dumps(proof))
                return hashlib.sha256(manifest.read_bytes()).hexdigest()
            digest=certify();gate={'min_rows':1,'min_root_corrections':1,'min_rows_per_game':1,'min_seeds_per_game':1}
            cfg={'train_games':['g'],'eval_seeds':[9],'dataset':{'train_gate':gate,'validation_gate':gate}}
            train,val,quality=load_reuse_dataset(folder,digest,cfg)
            self.assertTrue(quality['train']['passed'])
            with self.assertRaises(ValueError):load_reuse_dataset(folder,'wrong',cfg)
            (folder/'correction-validation.json').write_text(json.dumps([{**row,'seed':2}]))
            with self.assertRaisesRegex(ValueError,'context split'):load_reuse_dataset(folder,certify(),cfg)


if __name__=='__main__':unittest.main()
