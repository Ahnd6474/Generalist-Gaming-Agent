"""CPU browser smoke checks of the six pinned genre/style expansion builds."""
from __future__ import annotations
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'.tools/official-relay-check/site')]


def main():
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.env import BrowserEnv
    from training.registry import get_game
    from gga.protocol import Action
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store',type=Path,default=ROOT/'external_games/diversity-v2/games')
    p.add_argument('--out',type=Path,default=ROOT/'.tools/genre-expansion-check-v1')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(Path(os.environ['LOCALAPPDATA'])/'ms-playwright'))
    catalog=json.loads((a.store.parent/'expansion-curriculum.json').read_text());rows=[]
    for item in catalog['games']:
        gid=item['id']
        try:
            game=get_game(gid,a.store)
            with BrowserEnv(game,seed=2186001,max_seconds=5,step_frames=2) as env:
                state=env.reset();initial=state.info['reading']
                if 'blackjack' in gid:
                    # Geometry is read only from visible labels; no game variables.
                    from kaggle.rendered_teacher import capture,middle
                    for label in ['25','DEAL']:
                        view=capture(env);button=next(e for e in view['elements'] if e['tag']=='button' and e['text'].strip().upper()==label)
                        x,y=middle(button);state=env.step(Action('click',{'x':x,'y':y},{}))
                        for _ in range(2):state=env.step(Action('skip',{},{}))
                elif 'hextris' in gid:state=env.step(Action('click',{'x':400,'y':450},{}))
                else:state=env.step(Action('skip',{},{}))
                reading=state.info['reading'];(a.out/(gid+'.jpg')).write_bytes(state.observation.image)
                rows.append({'game':gid,'passed':reading.get('metric_valid') is True and reading['state'] in {'playing','terminal'},
                             'initial':initial,'after':reading,'asset_sha_checked':True,'policy_evaluated':False})
        except Exception as error:rows.append({'game':gid,'passed':False,'error':repr(error)})
        report={'games':rows,'complete':len(rows)==len(catalog['games']),'passed':sum(r['passed'] for r in rows),'total':len(catalog['games'])}
        (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print('EXPANSION_BROWSER',json.dumps(rows[-1]),flush=True)
    if report['passed']!=report['total']:raise SystemExit(1)


if __name__=='__main__':main()
