"""Preserve original Pong observations/inputs and make a silent offline viewer.

While a Kaggle run is active its output APIs may return404. Wait read-only;
never stop/relaunch the paired evaluation or replace it with a synthetic replay.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
ROUND=ROOT/'.tools/human-mixed-sft-v1';OUT=ROUND/'pong-review'
CASES=[f'{arm}-human-general_pong_v1-{seed}' for seed in [2895001,2895002] for arm in ['before','after']]


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(path)


def lines(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def log_analysis():
    actions=defaultdict(dict);scores={}
    log=ROUND/'gpu-live.log'
    if log.is_file():
        for raw in log.read_text(encoding='utf-8').splitlines():
            if not raw.startswith('data: '):continue
            try:event=json.loads(raw[6:])
            except ValueError:continue
            for text in event.get('data','').splitlines():
                if text.startswith('ALIGNED_PLAY ') and 'general_pong_v1-' in text:
                    p=text.split();actions[p[1]][int(p[2])]={'step':int(p[2]),'tool':p[3],'repeat_count':int(p[4]),'latency_s':float(p[5])}
                elif text.startswith('GROUNDED_REAL_GAME '):
                    r=json.loads(text[len('GROUNDED_REAL_GAME '):])
                    if r['game']=='general_pong_v1':scores[r['arm']+'-general_pong_v1-'+str(r['seed'])]=r
    result={}
    for name,steps in actions.items():
        values=list(steps.values());result[name]={'logged_steps':len(values),'tools':dict(Counter(r['tool'] for r in values)),
            'repeat_ge3':sum(r['repeat_count']>=3 for r in values),
            'mean_decision_latency_s':statistics.mean(r['latency_s'] for r in values),
            'score_report':scores.get(name),'motion_or_hits_visually_verified':False}
    dump(OUT/'log-analysis.json',{'scope':'stdout-only supplementary analysis; visual review is recorded separately','cases':result})
    return result


def image_refs(value):
    if isinstance(value,dict):
        if isinstance(value.get('image'),str) and isinstance(value.get('image_sha256'),str):yield value['image'],value['image_sha256']
        for child in value.values():yield from image_refs(child)
    elif isinstance(value,list):
        for child in value:yield from image_refs(child)


def trace_summary(ep,rows):
    details=[]
    for r in rows:
        reading=r.get('reading_after',{})
        if reading.get('details'):details.append({'elapsed_s':r.get('elapsed_s'),'state':reading.get('state'),
            'value':reading.get('value'),'details':{k:v for k,v in reading['details'].items() if k!='private_delta'}})
    sources=Counter(r.get('action',{}).get('meta',{}).get('source','unspecified') for r in rows)
    return {'seed':ep['seed'],'policy_version':ep.get('policy_version'),'raw_score':ep.get('raw_best'),
        'started_s':ep.get('first_playing_observation_s'),'steps':len(rows),'action_sources':dict(sources),
        'final_reading':details[-1] if details else None,
        'score_timeline':details,'images_are_sampled_observations':True,'all_ball_contacts_counted':False}


def viewer(cases):
    data=json.dumps(cases,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><meta charset="utf-8"><title>Pong actual observation comparison</title>
<style>body{font:15px system-ui;background:#171c25;color:#edf1f6;margin:24px}h1{font-size:24px}.muted{color:#b5c4da}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}img{max-width:100%;max-height:64vh}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#222b39;padding:12px}input{width:55%}button,select{padding:8px}@media(max-width:800px){.pair{display:block}}</style>
<h1>Pong 학습 전후: 원본 관측 화면·실제 입력</h1>
<p class="muted">관측 프레임 재생이며 연속 영상이 아닙니다. 관측 사이 움직임·모든 반사 횟수는 확정할 수 없습니다. 영상 합성·새 게임 재현·음성은 없습니다.</p>
<select id="seed"><option>2895001</option><option>2895002</option></select> <button id="play">재생</button>
<input id="time" type="range" min="0" max="120" step="0.05" value="0"> <span id="label"></span>
<div class="pair"><section><h2>학습 전</h2><p id="bs"></p><div id="bt"></div><img id="bi"><pre id="bp"></pre></section>
<section><h2>SFT 후</h2><p id="as"></p><div id="at"></div><img id="ai"><pre id="ap"></pre></section></div>
<script>const cases=__DATA__;const slider=document.getElementById('time'),seed=document.getElementById('seed');let playing=false,last=0;
function show(){let t=Number(slider.value);document.getElementById('label').textContent=t.toFixed(2)+'초';
for(const [arm,prefix]of [['before','b'],['after','a']]){let c=cases[arm+'-human-general_pong_v1-'+seed.value],rs=c.rows;
let r=rs[0];for(let x of rs){if(x.observation.elapsed_s<=t)r=x;else break}let o=r.observation;
document.getElementById(prefix+'i').src=c.folder+'/'+o.image;
document.getElementById(prefix+'s').textContent='최종 판독 '+c.final_score+' (내 점수:상대 점수), 평가 길이 '+c.episode_end_s.toFixed(2)+'초'+(c.overview_subset?' · 핵심 관측 부분집합':'');
document.getElementById(prefix+'t').textContent='원본 관측 '+o.elapsed_s.toFixed(2)+'초, frame '+o.frame+(t>rs[rs.length-1].observation.elapsed_s?' · 이 판의 마지막 저장 관측':'');
document.getElementById(prefix+'p').textContent=JSON.stringify({observation_time:o.elapsed_s,held:o.held,program:o.program,action:r.action,execution:r.execution,reading_before:r.reading_before,reading_after:r.reading_after,inference_s:r.inference_s,trace:r.trace},null,2)}}
slider.oninput=show;seed.onchange=show;document.getElementById('play').onclick=()=>{playing=!playing;last=performance.now();document.getElementById('play').textContent=playing?'정지':'재생'};
function tick(now){if(playing){slider.value=Math.min(Number(slider.max),Number(slider.value)+(now-last)/1000);show();if(Number(slider.value)>=Number(slider.max))playing=false}last=now;requestAnimationFrame(tick)}show();requestAnimationFrame(tick);
</script>'''.replace('__DATA__',data)
    (OUT/'index.html').write_text(html,encoding='utf-8')


def overview_rows(rows):
    """Keep original observations around score changes and across the full run."""
    indices={0,len(rows)-1}
    for i in range(12):indices.add(round(i*(len(rows)-1)/11))
    previous=None
    for i,row in enumerate(rows):
        reading=row.get('reading_after') or {}
        score=(reading.get('value'),(reading.get('details') or {}).get('opponent'))
        if score!=previous:
            indices.update(range(max(0,i-1),min(len(rows),i+2)))
        previous=score
    return [rows[i] for i in sorted(indices)]


def collect(api,overview=False):
    from scripts.fetch_ui_training_result import fetch
    import posixpath
    summaries={};cases={};refs={};next_request=0.0
    def get(name,target,expected=None):
        nonlocal next_request
        if target.is_file() and (expected is None or hashlib.sha256(target.read_bytes()).hexdigest()==expected):return
        for attempt in range(8):
            try:
                time.sleep(max(0,next_request-time.monotonic()))
                next_request=time.monotonic()+2.0
                fetch(api,'flowkite',1,name,target,expected,slug='gga-human-mixed-sft',prefix='gga-human-mixed-results/');return
            except Exception as error:
                if attempt==7:raise
                response=getattr(error,'response',None)
                if getattr(response,'status_code',None)==429:
                    # Respect API cooldown; no concurrent requests or GPU rerun.
                    try:delay=float(response.headers.get('Retry-After',60))
                    except ValueError:delay=60
                    delay=max(delay,min(60*(attempt+1),300))
                    print('Download rate limited; cooldown seconds:',delay,flush=True)
                    while delay>0:
                        pause=min(delay,60);time.sleep(pause);delay-=pause
                else:time.sleep(min(2**attempt,8))
    for name in CASES:
        folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
        for filename in ['episode.json','transitions.jsonl']:get(name+'/'+filename,folder/filename)
        ep=json.loads((folder/'episode.json').read_text(encoding='utf-8'));rows=lines(folder/'transitions.jsonl')
        selected=overview_rows(rows) if overview else rows
        selected_images=[r['observation'] for r in selected] if overview else rows
        for ref,digest in image_refs(selected_images):
            target=(folder/ref).resolve()
            if not target.is_relative_to(folder.resolve()):raise ValueError('unsafe screenshot ref')
            remote=posixpath.join(name,ref)
            if remote in refs and refs[remote][1]!=digest:raise ValueError('inconsistent screenshot hash')
            refs[remote]=(target,digest)
        summaries[name]=trace_summary(ep,rows)
        final=summaries[name]['final_reading'] or {}
        cases[name]={'folder':name,'rows':selected,'all_trace_rows':len(rows),'overview_subset':overview,
            'final_score':str(final.get('value'))+':'+str(final.get('details',{}).get('opponent')),
            'episode_end_s':ep.get('render_stats',{}).get('game_s',120.0)}
    for i,(remote,(path,digest)) in enumerate(refs.items()):
        get(remote,path,digest)
        print('Original observation files verified:',i+1,'/',len(refs),flush=True)
    dump(OUT/'trace-analysis.json',{'scope':'original published evaluation traces, no synthetic replay',
        'cases':summaries,'screenshots_sha256_verified':len(refs),'continuous_video':False,'overview_subset':overview})
    viewer(cases)
    return {'episodes':len(cases),'screenshots':len(refs),'viewer':str(OUT/'index.html'),'overview_subset':overview}


def main(watch,overview=False):
    from scripts.kaggle_identity import api_for
    OUT.mkdir(parents=True,exist_ok=True);log_analysis();api=api_for('flowkite');start=time.monotonic()
    while True:
        state=json.loads(str(api.kernels_status('flowkite/gga-human-mixed-sft/1')))
        if state['status']=='COMPLETE':
            result=collect(api,overview);dump(OUT/'status.json',{'phase':'original-traces-ready','checked_at':datetime.now(timezone.utc).isoformat(),**result});return
        dump(OUT/'status.json',{'phase':'waiting-for-published-original-output','checked_at':datetime.now(timezone.utc).isoformat(),
            'kernel_status':state,'visual_model_gameplay_inspected':False,'output_api_probe_status':404,
            'training_or_evaluation_interrupted':False,'new_gpu_run_submitted':False})
        if not watch or state['status'] not in {'QUEUED','RUNNING'} or time.monotonic()-start>12*3600:return
        time.sleep(60)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--overview',action='store_true');a=p.parse_args()
    try:main(a.watch,a.overview)
    except Exception as error:
        dump(OUT/'status.json',{'phase':'collector-error','error_type':type(error).__name__,'detail':str(error).split('https://')[0][:500]})
        raise
