# Exact training clock parity. Mismatches retain the original clock.
import copy
import json
from pathlib import Path
import time

def verify(cfg,ocr,games=None):
    from branch_rollout import env_for,fingerprint
    from training.registry import get_game
    from gga.protocol import Action
    from agent_runtime import start_hint
    from decision_guard import keys_for
    results=[]
    for index,name in enumerate(games or cfg['train_games']):
        game=get_game(name,store=Path(cfg['runtime'])/'data/games');observed=[];durations=[];actions=None
        for rate in [1,3]:
            local=copy.deepcopy(cfg);local['branch']['train_seconds']=20
            local['collection_optimization'].update(training_clock_rate=rate,fast_clock_verified_games=[name])
            tick=time.perf_counter();snapshots=[]
            with env_for(game,2789901+index,local) as env:
                result=env.reset();snapshots.append(fingerprint(result))
                if actions is None:
                    hint=start_hint(game.spec.controls) or {};value=hint.get('candidate')
                    start=Action('skip',{})
                    if value:start=Action(value['name'],value['args'])
                    else:
                        import re,unicodedata
                        labels=ocr(result.observation.image)
                        starts=[r for r in labels if re.match(r'^(start|play|power up|begin)\b',
                            unicodedata.normalize('NFKC',r['text']).strip(),re.I) and r.get('score',0)>=.8]
                        if starts:
                            box=starts[0]['box'];start=Action('click',{'x':round((box[0]+box[2])/2),
                                'y':round((box[1]+box[3])/2),'button':'left'})
                    keys=[k for k in keys_for(game.spec.controls) if k not in {'Enter','Escape','Space'}]
                    actions=[start,Action('skip',{}),Action('press_key',{'key':keys[0],'hold_ms':100}) if keys else Action('skip',{}),
                             Action('skip',{}),Action('skip',{})]
                for action in actions:
                    env.charge(26);result=env.step(action);snapshots.append(fingerprint(result))
            durations.append(time.perf_counter()-tick);observed.append(snapshots)
        differences=[{'checkpoint':i,'fields':[k for k in left if left[k]!=right.get(k)]}
            for i,(left,right) in enumerate(zip(*observed)) if left!=right]
        row={'game':name,'seed':2789901+index,'passed':not differences,
             'checkpoints':len(observed[0]),'differences':differences,'wall_1x_s':durations[0],
             'wall_3x_s':durations[1],'whole_episode_speedup':durations[0]/durations[1],
             'scope':'scripted inputs, exact decoded pixels and complete native/public fingerprints; no Qwen'}
        results.append(row);print('TRAINING_CLOCK_PARITY',json.dumps(row),flush=True)
    return {'games':results,'verified_games':[r['game'] for r in results if r['passed']],
            'official_evaluation_modified':False,'rate':3}
