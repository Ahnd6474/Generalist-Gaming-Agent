"""Monitor the exact credit trial, then compare its fixed seeds to both controls."""
import json
from scripts import watch_critic_ppo as watch
from scripts.prepare_critic_ppo import ROOT,dump
OUT=ROOT/'.tools/verified-credit-ppo-v1'


def compare():
    state=json.loads((OUT/'latest-status.json').read_text())
    retrieval=json.loads((OUT/'retrieval.json').read_text())
    if state['kernel_status']['status']!='COMPLETE' or retrieval['download_errors']:raise ValueError('verified completed output required')
    candidate=json.loads((OUT/'output/comparison.json').read_text())
    controls={name:json.loads((ROOT/path/'output/comparison.json').read_text())['after'] for name,path in
        [('previous_ppo','.tools/full-buffer-ppo-v1'),('signal_only','.tools/signal-quality-ppo-v1')]}
    cases={(r['game'],r['seed']) for r in candidate['before']}
    if len(cases)!=12 or {(r['game'],r['seed']) for r in candidate['after']}!=cases:raise ValueError('paired12 cases required')
    for name,rows in controls.items():
        if {(r['game'],r['seed']) for r in rows}!=cases:raise ValueError('control seed mismatch: '+name)
    versions={'initial':candidate['before'],**controls,'credit_candidate':candidate['after']}
    means={name:sum(r['normalized_score'] for r in rows)/12 for name,rows in versions.items()}
    by_game=[]
    for game in sorted({r['game'] for r in candidate['after']}):
        by_game.append({'game':game,**{name:{'raw':[r['raw_score'] for r in sorted(rows,key=lambda x:x['seed']) if r['game']==game],
            'mean_normalized':sum(r['normalized_score'] for r in rows if r['game']==game)/3} for name,rows in versions.items()}})
    step=state.get('latest_optimizer_step') or {};report={'mean_normalized':means,'by_game':by_game,
        'loss':step.get('loss'),'gradient_norm':step.get('gradient_norm'),'batch_diagnostic':step.get('batch_diagnostic'),
        'update_movement':step.get('update_movement'),'promotion_automatic':False,
        'scope':'same3seeds,4games,real-time variance; not official Kaggle score; previous PPO used2updates, signal and credit trials1update'}
    dump(OUT/'comparison-versus-controls.json',report)
    print(json.dumps({'comparison_ready':True,'means':means},ensure_ascii=False),flush=True)


if __name__=='__main__':
    watch.OUT=OUT
    watch.monitor()
    compare()
