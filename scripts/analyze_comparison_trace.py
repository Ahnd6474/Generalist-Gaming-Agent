"""Audit public decision records and create an offline original-frame viewer."""
import argparse,collections,hashlib,json
from pathlib import Path


def analyze(folder):
    folder=folder.resolve();rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text(encoding='utf-8').splitlines()]
    checked=set();games={}
    for row in rows:
        ref=row['screenshot'];path=(folder/ref['path']).resolve()
        if not path.is_relative_to(folder):raise ValueError('image outside trace folder')
        if ref['path'] not in checked:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=ref['sha256']:raise ValueError('screenshot SHA mismatch')
            checked.add(ref['path'])
        game=row.get('public_game_id') or 'unidentified'
        entry=games.setdefault(game,{'decisions':0,'tools':collections.Counter(),'sources':collections.Counter(),
            'coordinates':collections.Counter(),'model_calls':0,'ack_ok':0,'ack_error':0,'first_s':row['elapsed_s']})
        entry['decisions']+=1;entry['last_s']=row['elapsed_s']
        action=row.get('requested_action') or {};entry['tools'][action.get('tool','missing')]+=1
        entry['sources'][action.get('meta',{}).get('source','baseline_direct')]+=1
        p=action.get('params',{})
        if 'x' in p and 'y' in p:entry['coordinates'][(p['x'],p['y'])]+=1
        entry['model_calls']+=len(row.get('model_calls',[]))
        ack=row.get('previous_execution_ack') or {}
        if row.get('previous_decision_id') is not None and 'ok' in ack:
            entry['ack_ok' if ack['ok'] else 'ack_error']+=1
    for value in games.values():
        value['tools']=dict(value['tools']);value['sources']=dict(value['sources'])
        value['coordinates']=[{'x':p[0],'y':p[1],'count':n} for p,n in value['coordinates'].most_common()]
    report={'decisions':len(rows),'verified_screenshots':len(checked),'games':games,
        'warning':'Requested xy and accepted inputs are not proof of a game transition; inspect the next original frame.'}
    (folder/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    data=json.dumps(rows,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><meta charset="utf-8"><title>Public game decision trace</title>
<style>body{font:15px system-ui;margin:20px;background:#171b22;color:#edf1f6}select{width:100%;padding:10px}main{display:grid;grid-template-columns:minmax(0,3fr) minmax(300px,2fr);gap:20px;margin-top:15px}img{width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#222936;padding:12px;max-height:70vh;overflow:auto}details{margin-top:12px}h1{font-size:22px}p{color:#c8d3e0}@media(max-width:850px){main{display:block}}</style>
<h1>화면·모델 응답·요청 좌표·다음 실행 결과</h1><p>원본 공개 화면이다. 입력 수락은 시작·득점 성공을 뜻하지 않는다. 마지막 입력은 다음 관측이 없어 확인되지 않을 수 있다.</p>
<select id="decisions"></select><main><section><img id="frame"><pre id="observation"></pre></section><section><pre id="response"></pre><details><summary>전체 모델 요청·응답·하네스 기록</summary><pre id="full"></pre></details></section></main>
<script>const rows=__DATA__;const choose=document.getElementById('decisions');
rows.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${r.public_game_id} | ${r.elapsed_s}s | frame ${r.frame} | decision ${r.decision_id}`;choose.append(o)});
function show(){const r=rows[Number(choose.value)||0];document.getElementById('frame').src=r.screenshot.path;
document.getElementById('observation').textContent=JSON.stringify({frame:r.frame,elapsed_s:r.elapsed_s,held:r.held,previous_decision_id:r.previous_decision_id,previous_execution_ack:r.previous_execution_ack},null,2);
document.getElementById('response').textContent=JSON.stringify({raw_model_reply:r.raw_model_reply,model_replies:(r.model_calls||[]).map(c=>c.response||c.error),requested_action:r.requested_action},null,2);
document.getElementById('full').textContent=JSON.stringify(r,null,2)}choose.addEventListener('change',show);show();</script>'''.replace('__DATA__',data)
    (folder/'index.html').write_text(html,encoding='utf-8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
    print(json.dumps(analyze(a.folder),ensure_ascii=False))
