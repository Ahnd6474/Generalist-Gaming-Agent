"""Rescore completed trace ledgers without generating actions or loading a model."""
import copy,json,time,zipfile
from collections import Counter
from types import SimpleNamespace
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from verified_call_credit import decorate,DEFAULT
from synchronous_ppo import write_json,file_sha


def main():
    started=time.perf_counter();root=ROOT/'.tools/signal-quality-ppo-v1';cfg=json.loads((root/'deployment.json').read_text())['config']
    cfg['credit_assignment']=dict(DEFAULT);report={'episodes':0,'read_calls':0,'old_read_positive_future':0,'new_read_positive':0,'read_credit_total':0.,
        'memory_events':Counter(),'memory_cost_total':0.,'memory_native_pair_reward':0.,'memory_local_pair_reward':0.,'per_game':{}}
    with zipfile.ZipFile(root/'output/training-audit.zip') as z:
        for name in z.namelist():
            if not name.startswith('round-0-') or not name.endswith('call-value-credit.json'):continue
            data=json.loads(z.read(name));folder=name.rsplit('/',1)[0]
            rows=[json.loads(x) for x in z.read(folder+'/transitions.jsonl').decode().splitlines()]
            captures={c['sample_id']:c['value_capture'] for row in rows for c in row.get('calls',[]) if 'value_capture' in c}
            records=copy.deepcopy(data['calls']);game=records[0]['game'] if records else folder.split('-')[3]
            if not records:continue
            for r in records:r['sample']=SimpleNamespace(id=r['sample_id'],value_start=captures[r['sample_id']]['start'])
            original=data['native_ledger']['score_total'];out,ledger=decorate(records,copy.deepcopy(data['native_ledger']),rows,cfg,game)
            proof=ledger['call_credit'];report['episodes']+=1;report['read_calls']+=proof['read_calls']
            read=[r for r in out if r['actor_credit_scope']=='verified-read-local']
            report['old_read_positive_future']+=sum(r['mc_return']>0 for r in read)
            report['new_read_positive']+=sum(r['actor_task_return']>0 for r in read)
            report['read_credit_total']+=proof['read_credit_total'];report['memory_cost_total']+=proof['memory_cost_total']
            report['memory_events'].update(e['kind'] for e in proof['memory_events'])
            if game=='general_memory_v1':
                report['memory_native_pair_reward']+=original;report['memory_local_pair_reward']+=proof['memory_local_positive_total']+proof['read_credit_total']
            assert original==ledger['score_total'],'native objective changed'
            assert all(abs(r['actor_task_return'])<=.00500001 for r in read),'read inherited episode reward'
            report['per_game'].setdefault(game,[]).append({'episode':folder,'reads':proof['read_calls'],
                'read_credit':proof['read_credit_total'],'memory_cost':proof['memory_cost_total']})
    report['memory_events']=dict(report['memory_events']);report.update(cpu_seconds=time.perf_counter()-started,
        source_zip_sha256=file_sha(root/'output/training-audit.zip'),model_calls_added=0,counterfactual_causal_claim=False)
    write_json(ROOT/'.tools/verified-credit-ppo-v1/offline-audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='per_game'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
