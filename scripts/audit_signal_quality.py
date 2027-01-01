"""CPU-only held-seed comparison using pre-action features in saved traces."""
import json,time,zipfile
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from synchronous_ppo import write_json,file_sha
from guarded_outcome_reward import advantages
from signal_quality import DEFAULT,prepare,advance,fold_map


OUT=ROOT/'.tools/signal-quality-v1';SOURCE=ROOT/'.tools/guarded-outcome-ppo-v1'


def load(source=SOURCE,rounds=(0,),policy_by_round=None):
    policy_by_round=policy_by_round or {0:200420}
    rows=[];captures={}
    prefixes=tuple(f'round-{r}-' for r in rounds)
    with zipfile.ZipFile(source/'output/training-audit.zip') as z:
        for n in z.namelist():
            if not n.startswith(prefixes):continue
            folder=n.rsplit('/',1)[0]
            if n.endswith('transitions.jsonl'):
                for line in z.read(n).decode().splitlines():
                    for call in json.loads(line).get('calls',[]):
                        if 'value_capture' in call:
                            value=call['value_capture']
                            if not value['prefix_only'] or value['future_response_in_features']:raise ValueError('post-action feature contamination')
                            captures[(folder,call['sample_id'])]=(value['public_aux'],value['role'])
            elif n.endswith('call-value-credit.json'):
                added=json.loads(z.read(n))['calls'];policy=policy_by_round[int(n.split('-',2)[1])]
                for r in added:r['policy']=policy
                rows.extend(added)
    for r in rows:
        r['public_aux'],r['public_role']=captures[(r['episode'],r['sample_id'])]
    return rows


def summary(rows):
    import numpy as np
    a=np.asarray([r['advantage'] for r in rows]);seeds={}
    for r in rows:seeds.setdefault((r['game'],r['seed']),[]).append(r['advantage'])
    return {'calls':len(rows),'mean_abs_advantage':float(abs(a).mean()),'p95_abs_advantage':float(np.quantile(abs(a),.95)),
        'amplitude_above3':int((abs(a)>3).sum()),'positive_calls':int((a>0).sum()),'negative_calls':int((a<0).sum()),
        'unique_game_seed_clusters':len(seeds)}


def main():
    started=time.perf_counter();rows=load();cfg=json.loads((SOURCE/'deployment.json').read_text())['config']
    cfg['signal_quality']=dict(DEFAULT);cfg['cost_multipliers']=cfg['initial_cost_multipliers']
    folds=fold_map(rows,DEFAULT);control=[];candidate=[];reports=[]
    for held in [0,1]:
        train=[r for r in rows if folds[(r['game'],str(r['seed']))]!=held]
        test=[r for r in rows if folds[(r['game'],str(r['seed']))]==held]
        cold,_=prepare(train,cfg);state=advance(cold,cfg);local={**cfg,'signal_quality_state':state}
        actor,report=prepare(test,local);candidate.extend(actor);control.extend(advantages(test,cfg))
        reports.append({'fold':held,'train_seed_groups':len({(r['game'],r['seed']) for r in train}),
            'test_seed_groups':len({(r['game'],r['seed']) for r in test}),
            'baseline_allowed':[g for g,v in state['baseline']['quality'].items() if v['allowed']],
            'baseline_sources':report['baseline_sources']})
    cold,_=prepare(rows,cfg);state=advance(cold,cfg);write_json(OUT/'input/signal-state.json',state)
    write_json(OUT/'cached-public-rows.json',rows)
    report={'source_policy':200420,'source_archive_sha256':file_sha(SOURCE/'output/training-audit.zip'),
        'recorded_calls':len(rows),'eligible_calls':len(candidate),'control':summary(control),'candidate':summary(candidate),
        'folds':reports,'full_past_model_quality':state['baseline']['quality'],
        'full_past_baseline_allowed':[g for g,v in state['baseline']['quality'].items() if v['allowed']],
        'state_sha256':file_sha(OUT/'input/signal-state.json'),'cpu_seconds':time.perf_counter()-started,
        'additional_model_calls':0,'GPU_training_done':False,'gradient_variance_measured':False,
        'scope':'held-seed CPU advantage-amplitude/baseline check; amplitude reduction alone is not improved policy-gradient SNR or game score'}
    write_json(OUT/'audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='full_past_model_quality'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
