"""Collect and audit demonstrations for six genre/style expansion games."""
from __future__ import annotations
import argparse,json,sys,os
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]
import collect_missing_demonstrations as common
from collect_diverse_demonstrations import dump,export,digest


def accepted(gid,reading):
    if not reading.get('metric_valid'):return False
    value=reading['value'];d=reading.get('details',{})
    if 'blackjack' in gid:return reading['state']=='terminal' and value>=17
    if 'bowling' in gid:return reading['state']=='terminal' and value>=85
    if 'mini_golf' in gid:return value>=1
    if 'pixel_painter' in gid:return value>=3
    if 'pixel_hop' in gid:return value>=100 and d.get('lives',0)>=3
    if 'hextris' in gid:return value>=3
    return False


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'.tools/expansion-demonstrations-v1')
    p.add_argument('--games',nargs='+');p.add_argument('--train-seeds',type=int,default=1);p.add_argument('--validation-seeds',type=int,default=1)
    p.add_argument('--seed-base',type=int,default=2290000);p.add_argument('--max-steps',type=int,default=1800)
    a=p.parse_args();store=ROOT/'external_games/diversity-v2/games';catalog=json.loads((store.parent/'expansion-curriculum.json').read_text());games=a.games or [g['id'] for g in catalog['games']]
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'images').mkdir(exist_ok=True)
    files=['scripts/collect_expansion_demonstrations.py','scripts/collect_missing_demonstrations.py','kaggle/expansion_teachers.py','kaggle/missing_teachers.py','kaggle/rendered_teacher.py','submission/public_tools.py']
    lock={'games':games,'seed_base':a.seed_base,'train_seeds':a.train_seeds,'validation_seeds':a.validation_seeds,'max_steps':a.max_steps,
          'source_sha256':{n:digest(ROOT/n) for n in files},'game_sha256':{g:digest(store/g/'game.json') for g in games}}
    if (a.out/'collection-lock.json').exists() and json.loads((a.out/'collection-lock.json').read_text())!=lock:raise ValueError('identity changed')
    dump(a.out/'collection-lock.json',lock)
    for n in files:
        dst=a.out/'provenance'/n;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/n).read_bytes())
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(Path(os.environ['LOCALAPPDATA'])/'ms-playwright'))
    import missing_teachers
    from expansion_teachers import ExpansionTeacher
    from offline_ocr import OCRProcess
    episodes=[]
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr,patch.object(common,'accepted',accepted),patch.object(missing_teachers,'MissingTeacher',ExpansionTeacher),patch('ui_grounding.public_ui',lambda raw,frame:{'frame':frame,'rectangles':[],'status':'not_computed_for_rendered_expert'}),patch('ui_grounding.refine_click',lambda action,obs:action):
        for gi,gid in enumerate(games):
            for split,count,delta in [('train',a.train_seeds,0),('validation',a.validation_seeds,1000000)]:
                for j in range(count):
                    seed=a.seed_base+gi*100+delta+j;path=a.out/'episodes'/f'{gid}-{seed}.json'
                    if path.exists():episode=json.loads(path.read_text(encoding='utf-8'))
                    else:
                        try:episode=common.collect(gid,seed,split,store,a.out,ocr,a.max_steps)
                        except Exception as error:episode={'summary':{'game':gid,'seed':seed,'split':split,'accepted':False,'rows':0,'error':repr(error)},'rows':[],'audit_steps':[]}
                        dump(path,episode)
                    episodes.append(episode);proof=export(episodes,a.out);proof.update(teacher='rendered visible-state expert',limitations='successfully verified bounded task segments; no learned-policy or official-score claim',target_games=games);dump(a.out/'manifest.json',proof)
                    print('EXPANSION_EPISODE',json.dumps(episode['summary']),flush=True)


if __name__=='__main__':main()
