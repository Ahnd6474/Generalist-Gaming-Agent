"""Read-only collector audit from a frozen live log and existing local forks."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def events(raw):
    items=[]
    for line in raw.splitlines():
        if line.startswith('data: '):
            try:items.append(json.loads(line[6:]))
            except ValueError:pass
    if not items:
        try:items=json.loads('\n'.join(l for l in raw.splitlines() if not l.startswith('SNAPSHOT_READ_ENDED ')))
        except ValueError:items=[]
    return items


def analyze(raw):
    nodes=[];gates=[];evals=[];warnings=[]
    for event in events(raw):
        for line in event.get('data','').splitlines():
            if line.startswith('BRANCH_SFT_NODE '):
                nodes.append({**json.loads(line[len('BRANCH_SFT_NODE '):]),'log_time_s':event.get('time')})
            elif line.startswith('BRANCH_SFT_DATA_GATE '):
                gates.append({'log_time_s':event.get('time'),'quality':json.loads(line[len('BRANCH_SFT_DATA_GATE '):])})
            elif line.startswith('GROUNDED_REAL_GAME '):evals.append(event.get('time'))
            elif 'Kwargs passed to `processor.__call__`' in line:warnings.append(event.get('time'))
    totals={}
    for split in ['train','validation']:
        chosen=[n for n in nodes if n['split']==split]
        totals[split]={'observed_nodes':len(chosen),'winner_nodes_before_context_dedup':sum(bool(n.get('winner')) for n in chosen),
            'outer_rejections':sum(bool(n.get('rejected')) for n in chosen),
            'no_winner_with_unreported_inner_reason':sum(not n.get('winner') and not n.get('rejected') for n in chosen),
            'candidate_counts':dict(Counter(n['candidate_count'] for n in chosen if n.get('candidate_count')))}
    elapsed=[]
    for left,right in zip(nodes,nodes[1:]):
        if (left['game'],left['seed'],left['split'])==(right['game'],right['seed'],right['split']) and not right.get('rejected'):
            elapsed.append({'game':right['game'],'split':right['split'],'candidates':right['candidate_count'],
                            'seconds':right['log_time_s']-left['log_time_s']})
    by_game={}
    for game in sorted({n['game'] for n in nodes}):
        rows=[n for n in nodes if n['game']==game]
        by_game[game]={'nodes':len(rows),'outer_rejections':sum(bool(n.get('rejected')) for n in rows),
            'winner_nodes':sum(bool(n.get('winner')) for n in rows),
            'reasons':dict(Counter(n['rejected'] for n in rows if n.get('rejected')))}
    drops=[]
    for before,after in zip(gates,gates[1:]):
        b,a=before['quality']['train'],after['quality']['train']
        if a['root_corrections']<b['root_corrections']:
            drops.append({'time_s':after['log_time_s'],'before_roots':b['root_corrections'],
                'after_roots':a['root_corrections'],'before_rows':b['unique_rows'],'after_rows':a['unique_rows'],
                'validation_before':before['quality']['validation']['root_corrections'],
                'validation_after':after['quality']['validation']['root_corrections']})
    warning_gaps=[b-a for a,b in zip(warnings,warnings[1:]) if 0<b-a<10]
    latest=gates[-1] if gates else None
    episodes=[];previous=max(evals,default=None);validation_passed=False
    for checkpoint in gates:
        preceding=[n for n in nodes if n['log_time_s']<=checkpoint['log_time_s']]
        if not preceding:continue
        last=preceding[-1]
        if previous is not None and checkpoint['log_time_s']>=previous:
            episodes.append({'game':last['game'],'split':last['split'],'seed':last['seed'],
                'seconds':checkpoint['log_time_s']-previous,
                'validation_had_already_passed':validation_passed})
        previous=checkpoint['log_time_s']
        validation_passed=checkpoint['quality']['validation']['passed']
    schedule={split:{'completed_episodes':sum(r['split']==split for r in episodes),
        'wall_s':sum(r['seconds'] for r in episodes if r['split']==split)} for split in ['train','validation']}
    schedule['validation_after_gate_passed_s']=sum(r['seconds'] for r in episodes
        if r['split']=='validation' and r['validation_had_already_passed'])
    schedule['definition']='Approximate episode wall time between data-gate log records, including factual play, branches and storage.'
    return {'splits':totals,'by_game':by_game,'retained_train_root_drops':drops,'latest_committed_quality':latest,
        'schedule_timing':schedule,
        'observed_nodes':len(nodes),'node_times':elapsed,
        'node_time_summary':{'count':len(elapsed),'median_s':statistics.median(r['seconds'] for r in elapsed) if elapsed else None,
            'max_s':max((r['seconds'] for r in elapsed),default=None),
            'definition':'time between completed nodes within one factual trajectory; not GPU inference time'},
        'processor_warning_gap_median_s':statistics.median(warning_gaps) if warning_gaps else None,
        'processor_warning_gaps_are_not_a_gpu_profile':True,
        'last_before_evaluation_log_s':max(evals,default=None),
        'last_node_log_s':nodes[-1]['log_time_s'] if nodes else None,
        'inner_replay_failure_counts_available':False,'nodes':nodes}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'.tools/branch-sft-round-v1')
    a=p.parse_args();out=a.root/'audit';out.mkdir(exist_ok=True)
    raw=(a.root/'gpu-live.log').read_text(encoding='utf-8')
    (out/'live-snapshot.log').write_text(raw,encoding='utf-8')
    result=analyze(raw);result.update(checked_at=datetime.now(timezone.utc).isoformat(),
        source_snapshot_sha256=hashlib.sha256(raw.encode()).hexdigest(),source_version=2)
    local=a.root/'local-browser-smoke/result.json'
    if local.exists():
        smoke=json.loads(local.read_text());outcomes=[r for node in smoke['reports'] for rs in node.get('outcomes',{}).values() for r in rs]
        result['existing_local_scripted_probe']={'scope':smoke['scope'],
            'executed_forks':len(outcomes),'sum_fork_wall_s':sum(r.get('wall_s',0) for r in outcomes),
            'median_fork_wall_s':statistics.median(r.get('wall_s',0) for r in outcomes),
            'replay_verified':sum(bool(r.get('replay_verified')) for r in outcomes),
            'suffix_calls':sum(r.get('suffix_calls',0) for r in outcomes),
            'not_a_profile_of_the_running_linux_gpu':True}
    (out/'collection-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['nodes','node_times']},ensure_ascii=False))


if __name__=='__main__':main()
