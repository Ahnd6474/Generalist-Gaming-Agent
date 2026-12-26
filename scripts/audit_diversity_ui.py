"""Inspect live UI layouts and screenshot-only find_ui without changing a policy.

Visible DOM button boxes are audit references, never actor inputs. Canvas-only
affordances are reported as unlabelled, not counted as detected/missed buttons.
"""
from __future__ import annotations
import argparse,hashlib,html,json,os,sys,time
from collections import Counter
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]

UI_JS="""() => {
 const b=e=>{const r=e.getBoundingClientRect();return [r.left,r.top,r.right,r.bottom]};
 const intersect=(a,c)=>[Math.max(a[0],c[0]),Math.max(a[1],c[1]),Math.min(a[2],c[2]),Math.min(a[3],c[3])];
 const area=a=>Math.max(0,a[2]-a[0])*Math.max(0,a[3]-a[1]);
 const hidden=e=>{for(let p=e;p;p=p.parentElement){const s=getComputedStyle(p);if(s.display==='none'||s.visibility==='hidden'||+s.opacity===0)return true;}return false;};
 const reference=e=>{
   if(hidden(e))return null;const box=b(e);if(!area(box))return null;
   let clipped=intersect(box,[0,0,innerWidth,innerHeight]);
   for(let p=e.parentElement;p;p=p.parentElement){const s=getComputedStyle(p);
     if(['hidden','clip','scroll','auto'].includes(s.overflowX)||['hidden','clip','scroll','auto'].includes(s.overflowY))clipped=intersect(clipped,b(p));}
   const x=(box[0]+box[2])/2,y=(box[1]+box[3])/2;
   const hit=x>=0&&y>=0&&x<innerWidth&&y<innerHeight?document.elementFromPoint(x,y):null;
   const actual=(e.innerText||(['button','submit','reset'].includes(e.type)?e.value:'')||'').trim();
   return {tag:e.tagName.toLowerCase(),text:(actual||e.getAttribute('aria-label')||e.getAttribute('title')||'').trim().slice(0,80),
     label_kind:actual?'visible_text':'accessibility_or_icon',
     box,visible_box:clipped,visible_fraction:area(clipped)/area(box),enabled:!e.disabled,
     center_hit:!!hit&&(hit===e||e.contains(hit)),type:e.getAttribute('type')||null};};
 const controls=[...document.querySelectorAll('button,input,select,a[role=button],.swatch')].map(reference).filter(Boolean).slice(0,160);
 const canvases=[...document.querySelectorAll('canvas')].map(reference).filter(Boolean);
 return {viewport:[innerWidth,innerHeight],controls,canvases,document_size:[document.documentElement.scrollWidth,document.documentElement.scrollHeight]};
}"""


def evaluate_refs(scene,refs,max_queries):
    tests=[];used=set()
    for ref in refs:
        query=ref['text']
        if ref.get('label_kind')!='visible_text' or not ref['enabled'] or ref['visible_fraction']<.99 or not ref['center_hit'] or not query or len(query)>32 or '\n' in query or query in used:continue
        used.add(query);start=time.perf_counter();result=scene.find_ui(query)
        target=result.get('target');box=ref['box'];point=target.get('center') if target else None
        hit=bool(point and box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3])
        tests.append({'query':query,'reference_box':box,'status':result['status'],'hit_reference':hit,
                      'target':target,'candidates':result.get('candidates',[]),'elapsed_ms':(time.perf_counter()-start)*1000})
        if len(tests)>=max_queries:break
    return tests


def dump(path,value):
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)


def main():
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.env import BrowserEnv
    from training.registry import get_game
    from scene_tools import SceneTools
    from offline_ocr import OCRProcess
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',type=Path,default=ROOT/'.tools/genre-training-v1/game-runtime')
    p.add_argument('--out',type=Path,default=ROOT/'.tools/diversity-ui-audit-v2')
    p.add_argument('--games',nargs='+');p.add_argument('--max-queries',type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);(a.out/'screens').mkdir(exist_ok=True)
    cert=json.loads((a.runtime/'runtime-manifest.json').read_text());games=a.games or cert['available_games']
    if set(games)-set(cert['available_games']):raise ValueError('unknown game')
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(Path(os.environ['LOCALAPPDATA'])/'ms-playwright'))
    layouts=[(gid,None) for gid in games]+[(gid,(1280,720)) for gid in ['diverse_pixel_painter_v2','general_tower_v2','diverse_blackjack_v2','general_memory_v1'] if gid in games]
    identity={'games':games,'layouts':[[gid,list(vp) if vp else None] for gid,vp in layouts],
              'max_queries':a.max_queries,'runtime_manifest_sha256':hashlib.sha256((a.runtime/'runtime-manifest.json').read_bytes()).hexdigest(),
              'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['scripts/audit_diversity_ui.py','kaggle/scene_tools.py','kaggle/ui_grounding.py']}}
    lock=a.out/'ui-lock.json'
    if lock.exists() and json.loads(lock.read_text())!=identity:raise ValueError('audit identity changed; use new output')
    dump(lock,identity);rows=[]
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr:
        for gid,viewport in layouts:
            key=gid+('-1280x720' if viewport else '-default');path=a.out/(key+'.json')
            if path.exists():row=json.loads(path.read_text(encoding='utf-8'))
            else:
                try:
                    game=get_game(gid,a.runtime/'data/games')
                    if viewport:game=replace(game,spec=replace(game.spec,viewport=viewport))
                    with BrowserEnv(game,seed=2460001,max_seconds=1) as env:
                        result=env.reset();initial_image=result.observation.image
                        from gga.protocol import Action
                        for _ in range(3):
                            if result.terminated or result.truncated:break
                            result=env.step(Action('skip',{},{}))
                        obs=result.observation
                        refs=env._runner.run(env.browser.page.evaluate(UI_JS));image_name='screens/'+key+'.jpg';(a.out/image_name).write_bytes(obs.image)
                        scene=SceneTools(ocr=ocr);scene.observe(obs)
                        tests=evaluate_refs(scene,refs['controls'],a.max_queries)
                        row={'game':gid,'layout':list(game.spec.viewport),'alternative_layout':viewport is not None,
                             'image':image_name,'image_sha256':hashlib.sha256(obs.image).hexdigest(),
                             'initial_state':result.info['reading']['state'],'ui':refs,'find_ui_tests':tests,
                             'sample_frame':obs.frame,'initial_image_sha256':hashlib.sha256(initial_image).hexdigest(),
                             'scope':'early screen after12 passive fixed-step frames; DOM references only for audit, not actor; no gameplay performance test'}
                except Exception as error:row={'game':gid,'alternative_layout':viewport is not None,'error':repr(error)}
                dump(path,row)
            rows.append(row)
            tests=[t for r in rows for t in r.get('find_ui_tests',[]) if not r['alternative_layout']]
            controls=[c for r in rows if not r['alternative_layout'] for c in r.get('ui',{}).get('controls',[])]
            report={'schema':'gga-diversity-ui-audit-v1','complete':len(rows)==len(layouts),'layouts':rows,
                'default_games':sum(not r['alternative_layout'] for r in rows),'reference_queries':len(tests),
                'find_ui_hits':sum(t['hit_reference'] for t in tests),'unique_wrong_targets':sum(t['status']=='unique' and not t['hit_reference'] for t in tests),
                'statuses':dict(Counter(t['status'] for t in tests)),
                'partial_or_offscreen_controls':sum(c['visible_fraction']<.99 for c in controls),
                'visible_unlabelled_controls':sum(c['visible_fraction']>.99 and c['center_hit'] and not c['text'] for c in controls),
                'no_dom_control_games':[r['game'] for r in rows if not r['alternative_layout'] and not r.get('ui',{}).get('controls') and 'error' not in r],
                'caveats':['Initial screens only; up to3 short, fully visible enabled DOM labels per game.',
                    'Canvas-only buttons/icons not counted as successes or misses.',
                    'This does not measure model inference, learned UI grounding, gameplay or official scores.']}
            dump(a.out/'ui-report.json',report)
            print('UI_AUDIT',json.dumps({'game':gid,'layout':row.get('layout'),'queries':len(row.get('find_ui_tests',[])),
                'hits':sum(t['hit_reference'] for t in row.get('find_ui_tests',[])),'error':row.get('error')}),flush=True)
    cards=[]
    for r in rows:
        if 'image' not in r:continue
        tests='; '.join(f"{t['query']}: {t['status']} / {'hit' if t['hit_reference'] else 'miss'}" for t in r['find_ui_tests'])
        cards.append('<article><h3>'+html.escape(r['game'])+' '+str(r['layout'])+'</h3><a href="'+r['image']+'"><img loading="lazy" src="'+r['image']+'"></a><p>'+html.escape(tests or 'No eligible DOM text-button references')+'</p></article>')
    title='Game diversity / UI audit'
    page='<html lang="ko"><meta charset="utf-8"><title>'+title+'</title><style>body{font:15px system-ui;background:#eef2f5;padding:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}article{background:white;padding:16px;border-radius:10px}img{width:100%;height:360px;object-fit:contain}h3{overflow-wrap:anywhere}p{line-height:1.5}</style><h1>'+title+'</h1><p>Actual initial screenshots; detector results against visible DOM controls. No learned-policy performance claims.</p><main>'+''.join(cards)+'</main></html>'
    (a.out/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':main()
