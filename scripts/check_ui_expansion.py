"""Exercise readiness, start clicks, fit, reader validity and seeded resets."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]
from scripts.prepare_ui_expansion import STORE
from collect_diverse_demonstrations import dump


def exercise(gid, seed, out, ocr):
    from training.env import BrowserEnv, TrainingBrowser
    from training.registry import get_game
    from gga.protocol import Action
    from scene_tools import SceneTools
    from scripts.audit_diversity_ui import UI_JS
    store=STORE if gid!='general_tower_v2' else ROOT/'.tools/genre-training-v1/game-runtime/data/games'
    errors=[];external=[];base=TrainingBrowser._load
    async def load(browser):
        browser.page.on('pageerror',lambda e:errors.append(str(e)))
        def request(req):
            if not req.url.startswith(('http://127.0.0.1:','data:','blob:')):external.append(req.url)
        browser.page.on('request',request)
        await base(browser)
    records=[]
    with patch.object(TrainingBrowser,'_load',load), BrowserEnv(get_game(gid,store),seed=seed,max_seconds=10) as env:
        result=env.reset();initial=result.info['reading'];ready=env.browser.load_readiness
        layout=env._runner.run(env.browser.page.evaluate(UI_JS))
        proof={'initial':initial,'readiness':ready,'initial_image_sha256':hashlib.sha256(result.observation.image).hexdigest(),'layout':layout}
        (out/(gid+f'-{seed}-initial.jpg')).write_bytes(result.observation.image)
        def step(action):
            nonlocal result
            result=env.step(action);records.append({'tool':action.tool,'params':action.params,'reading':result.info['reading'],'execution':result.observation.last_action})
        if gid=='general_tower_v2':
            scene=SceneTools(ocr=ocr);scene.observe(result.observation)
            target=scene.find_ui('Start Game');proof['start_ui']=target
            if target['status']!='unique':raise ValueError('Tower start label not unique')
            x,y=map(round,target['target']['center']);step(Action('click',{'x':x,'y':y},{}))
            for _ in range(3):step(Action('skip',{},{}))
            if result.info['reading']['state']!='playing':raise ValueError('Tower input did not start game')
        elif 'diegeist' in gid:
            for key in ['Enter','ArrowUp','Enter','Enter']:
                step(Action('press_key',{'key':key,'hold_ms':1},{}));step(Action('skip',{},{}))
            if result.info['reading']['state']!='playing':raise ValueError('dungeon run did not start')
        else:
            # Stars begin above the followed camera. Sample after falling into
            # view: an early star-free crop cannot test RNG diversity.
            for _ in range(40 if 'phaser_platformer' in gid else 8):step(Action('skip',{},{}))
        if any(r['execution'].get('ok') is not True for r in records):raise ValueError('input rejected')
        proof.update(final=result.info['reading'],steps=records,page_errors=errors,external_requests=external,
                     final_image_sha256=hashlib.sha256(result.observation.image).hexdigest())
        (out/(gid+f'-{seed}-final.jpg')).write_bytes(result.observation.image)
        return proof,result.observation.image


def main():
    from offline_ocr import OCRProcess
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'.tools/ui-expansion-browser-v1')
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(Path(os.environ['LOCALAPPDATA'])/'ms-playwright'))
    rows=[]
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr:
        for gid in ['independent_diegeist_v1','independent_phaser_platformer_v1','diverse_pixel_painter_v3','general_tower_v2']:
            first,image=exercise(gid,2699001,a.out,ocr)
            # Keep first screenshots rather than overwrite them on a reset check.
            repeat_dir=a.out/'repeat';repeat_dir.mkdir(exist_ok=True)
            repeat,second=exercise(gid,2699001,repeat_dir,ocr)
            x=np.asarray(Image.open(io.BytesIO(image)).convert('RGB'),dtype=float)
            y=np.asarray(Image.open(io.BytesIO(second)).convert('RGB'),dtype=float)
            error=float(np.abs(x-y).mean())
            geometry=all(c['visible_fraction']>.99 for c in first['layout']['canvases'])
            row={'game':gid,'first':first,'repeat':repeat,'same_seed_reading_equal':first['final']==repeat['final'],
                 'same_seed_image_mae':error,'canvas_fully_visible':geometry,
                 'passed':not first['page_errors'] and not repeat['page_errors'] and not first['external_requests'] and not repeat['external_requests']
                          and first['final']==repeat['final'] and error<.5 and geometry}
            if gid in {'independent_diegeist_v1','independent_phaser_platformer_v1'}:
                changed,third=exercise(gid,2699002,a.out,ocr)
                row['different_seed_image_changed']=image!=third
                row['passed']=row['passed'] and image!=third and not changed['page_errors']
            rows.append(row);dump(a.out/(gid+'.json'),row)
            print('UI_BROWSER_CHECK',json.dumps({k:v for k,v in row.items() if k not in ['first','repeat']}),flush=True)
    dump(a.out/'report.json',{'complete':True,'total':len(rows),'passed':sum(r['passed'] for r in rows),'games':rows,'neural_policy_evaluated':False})
    if not all(r['passed'] for r in rows):raise SystemExit('browser verification failed')


if __name__=='__main__':main()
