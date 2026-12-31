"""Audit existing actual-play records; no fresh GPU episodes or teacher actions."""
import json,zipfile
from collections import Counter
from human_play.paths import ROOT,configure_runtime
configure_runtime()


def main():
    from agent_runtime import payloads
    root=ROOT/'.tools/chain-replay-repair-v2';metrics=json.loads((root/'output/after.json').read_text())
    used=Counter();available=Counter();roles=Counter();memory=0;count=0;episodes=[]
    with zipfile.ZipFile(root/'output/training-audit.zip') as z:
        for metric in metrics:
            g=metric['game'];seed=metric['seed'];name=f'after-{g}-{seed}/transitions.jsonl'
            ts=[json.loads(l) for l in z.read(name).decode().splitlines()]
            xy=Counter((t['action']['params'].get('x'),t['action']['params'].get('y')) for t in ts if t['action']['tool']=='click')
            last=[t['reading_after'].get('details',{}) for t in ts]
            ep={k:metric.get(k) for k in ['game','seed','raw_score','last_details','started','repeated_steps','fallback_steps','action_counts']}
            ep['top_clicks']=[{'xy':list(xy),'count':n} for xy,n in xy.most_common(3)]
            if g=='general_memory_v1':
                ep['max_moves']=max(d.get('moves',0) for d in last)
                ep['progress_resets']=sum(b.get('moves',0)<a.get('moves',0) or b.get('pairs',0)<a.get('pairs',0) for a,b in zip(last,last[1:]))
            episodes.append(ep)
            for t in ts:
                for c in t.get('calls',[]):
                    count+=1;roles[c['role']]+=1
                    s,_,_=payloads(c['messages']);memory+=bool(s.get('memory'))
                    if s.get('allowed_callees'):available['subagents']+=1
                    for branch in c['response_schema'].get('oneOf',[]):
                        for n in branch.get('properties',{}).get('name',{}).get('enum',[]):
                            if n in ['notes','recall_observation','track_objects','predict_point','run_skill']:available[n]+=1
                    v=json.loads(c['response']['choices'][0]['message']['content']);used[v.get('name',v.get('op'))]+=1
    result={'policy':200420,'scope':'12 existing actual episodes, four games, three seeds; no claim of all37-game coverage',
        'model_calls':count,'roles':dict(roles),'used':dict(used),'available':dict(available),
        'nonempty_actor_memory_calls':memory,'fallback_steps':sum(r['fallback_steps'] for r in metrics),
        'episodes':episodes,'new_gpu_experiment':False,'ppo_started':False}
    p=root/'behavior-audit.json';p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='episodes'},ensure_ascii=False))


if __name__=='__main__':main()
