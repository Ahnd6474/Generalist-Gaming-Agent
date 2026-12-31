"""Repeated reset+real input pixel verification, with no model or training labels."""
import json, time
from pathlib import Path


def verify(cfg, output, repeats=4, games=None):
    from branch_rollout import env_for,fingerprint
    from training.registry import get_game
    from gga.protocol import Action
    from pipeline_common import dump
    results=[]
    for g in games or ['general_tower_v2','asteroid_capitalist']:
        factual=json.loads(next((Path(cfg['reuse_collection'])/'collection').glob(g+'-*/factual.json')).read_text())
        # These explicitly marked TEST inputs are never candidate proposals,
        # SFT labels or evaluation actions. Exercise the menu->playing transition
        # even when the source model's first six actions never hit Play.
        start={'general_tower_v2':(400,535),'asteroid_capitalist':(800,625)}[g]
        actions=[{'tool':'click','params':{'x':start[0],'y':start[1],'button':'left'}}]
        actions.extend(s['action'] for s in factual['steps'][:6] if s.get('action'))
        game=get_game(g,store=Path(cfg['runtime'])/'data/games');baseline=None
        for repeat in range(repeats):
            failures=[]
            for attempt in range(cfg['branch'].get('replay_prefix_attempts',4)):
                points=[]
                with env_for(game,factual['seed'],cfg) as env:
                    r=env.reset();points.append(fingerprint(r))
                    if cfg.get('render_debug_dir'):
                        d=Path(cfg['render_debug_dir']);d.mkdir(parents=True,exist_ok=True);(d/f'{g}-{repeat}-{attempt}-0.png').write_bytes(r.observation.image)
                    for item in actions:
                        env.charge(20)
                        r=env.step(Action(item['tool'],item['params']));points.append(fingerprint(r))
                        if cfg.get('render_debug_dir'):(d/f'{g}-{repeat}-{attempt}-{len(points)-1}.png').write_bytes(r.observation.image)
                        if repeat%2:time.sleep(.1)
                differences=[] if baseline is None else [
                    {'point':i,'fields':[k for k in a if a[k]!=b.get(k)]}
                    for i,(a,b) in enumerate(zip(baseline,points)) if a!=b]
                if not differences:break
                failures.append(differences)
            baseline=baseline or points
            results.append({'game':g,'repeat':repeat,'points':len(points),'differences':differences,
                'prefix_attempts':attempt+1,'rejected_prefix_attempts':len(failures),'passed':not differences})
            print('REPLAY_RENDER_CHECK',json.dumps(results[-1]),flush=True)
    report={'passed':all(r['passed'] for r in results),'results':results,
        'scope':'scripted recorded inputs; exact full decoded pixels/native/held/program; no model labels',
        'profile':{k:cfg['branch'].get(k) for k in ['boot_frames','lossless_capture','deterministic_raster']},
        'official_evaluation_modified':False}
    dump(output,report)
    if not report['passed']:raise ValueError('training replay rendering remains nondeterministic')
    return report
