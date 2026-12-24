"""Real browser + local OCR functional check; scripted actor, not model skill."""
from __future__ import annotations
import json,sys,time
from dataclasses import asdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


def main():
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.env import BrowserEnv
    from training.registry import get_game
    from agent_runtime import make_agent,payloads
    from offline_ocr import OCRProcess
    from pipeline_common import dump
    out=ROOT/'.tools/interaction-harness-v1';out.mkdir(exist_ok=True)
    class FixtureActor:
        def __init__(self):self.requests=[]
        def complete(self,request):
            self.requests.append(request)
            state,_,_=payloads(request['messages'])
            found=next((r['result'] for r in reversed(state.get('returned_results',[])) if r.get('tool')=='find_ui'),None)
            if found is None:
                target={'op':'tool','name':'find_ui','args':{'query':'Start Game'}}
            elif len(self.requests)==2:
                assert found['status']=='unique',found
                x,y=found['target']['center']
                target={'op':'tool','name':'run_skill','args':{'mode':'probe',
                    'prediction':'the visible Start Game label disappears after this tap',
                    'actions':[{'tool':'click','params':{'x':round(x),'y':round(y)}}],
                    'goal':{'kind':'text_disappeared','query':'Start Game'},'duration_ms':5000}}
            else:target={'op':'tool','name':'skip','args':{}}
            return {'_sample_id':len(self.requests),'choices':[{'message':{'content':json.dumps(target)}}]}
    started=time.perf_counter()
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr:
        game=get_game('general_tower_v2',store=ROOT/'.tools/game-pipeline-v1/runtime/data/games')
        with BrowserEnv(game,max_seconds=12,seed=1916001) as env:
            result=env.reset();actor=FixtureActor();agent=make_agent(actor,interaction=True,ocr=ocr)
            (out/'before.jpg').write_bytes(result.observation.image)
            rows=[]
            for i in range(10):
                action=agent.step(result.observation,env.tools())
                result=env.step(action)
                row={'step':i,'action':asdict(action),'execution':result.observation.last_action,
                    'reading_outside_actor':result.info['reading'],'trace':agent.last_trace}
                rows.append(row)
                print('INTERACTION_FIXTURE',i,action.tool,result.info['reading']['state'],flush=True)
                if agent.toolbox.skills.runs:break
            (out/'after.jpg').write_bytes(result.observation.image)
            runs=[v['result'] for v in agent.toolbox.skills.runs.values()]
            # OCR latency is part of the bounded runtime. A slow local machine
            # may honestly return uncertain instead of claiming a postcondition.
            assert runs and runs[-1]['status'] in {'predicate_observed','uncertain'},runs
            if runs[-1]['status']=='uncertain':
                assert runs[-1]['reason']=='experiment budget expired',runs
            assert result.info['reading']['state']=='playing',result.info
            assert all(r['execution'].get('ok') for r in rows)
            dump(out/'browser-smoke.json',{'fixture_backend':True,'learned_model':False,
                'environment':'actual Chromium + fixed-step BrowserEnv; not realtime score benchmark',
                'usable_for_training':False,'game':'general_tower_v2','wall_s':time.perf_counter()-started,
                'model_requests':len(actor.requests),'experiments':runs,'steps':rows,
                'native_menu_to_playing':True,'predicate_verified':runs[-1]['status']=='predicate_observed',
                'passed_components':['OCR target','native dispatch','menu to playing','result return','bounded input release']})
            print('INTERACTION_BROWSER_PASS',len(rows),len(actor.requests),flush=True)


if __name__=='__main__':main()
