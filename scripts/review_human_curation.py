"""Produce a local before/after review of curation decisions from raw images."""
from collections import defaultdict
import html
import json
from pathlib import Path

from human_play.paths import HOME,configure_runtime
configure_runtime()
from human_sft_data import lines


def write(root):
    root=Path(root);source=HOME/'sft/mined-learning-v2'
    rows={r['id']:r for split in ['train','validation'] for r in lines(source/'actor'/(split+'.jsonl'))}
    groups=defaultdict(list)
    for item in lines(root/'curation-ledger.jsonl'):
        if len(groups[(item['status'],item['reason'])])<3:groups[(item['status'],item['reason'])].append(item)
    cards=[]
    for (status,reason),items in groups.items():
        for item in items:
            row=rows[item['id']]
            image=next(p['path'] for p in reversed(row['messages'][0]['content']) if p['type']=='image')
            before='../mined-learning-v2/actor/'+image
            after=item['evidence'].get('after_frame')
            images=f'<figure><img loading="lazy" src="{html.escape(before,quote=True)}"><figcaption>입력 전</figcaption></figure>'
            if after is not None:
                following=f'../../recordings/{row["source_recording"]}/images/{after:07d}.jpg'
                if (root/following).is_file():
                    images+=f'<figure><img loading="lazy" src="{html.escape(following,quote=True)}"><figcaption>후속 기록 화면</figcaption></figure>'
            detail=html.escape(json.dumps({'target':row['target'],'evidence':item['evidence']},ensure_ascii=False,indent=2))
            cards.append(f'<article><h2>{html.escape(status+" / "+reason)}</h2><p>{html.escape(row["game"])}</p><div class="pictures">{images}</div><pre>{detail}</pre></article>')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>사람 자료 정제 근거</title>
<style>body{font-family:system-ui;background:#17191e;color:#eee;margin:24px}article{background:#252932;border-radius:12px;padding:16px;margin:20px 0}h2{font-size:18px}.pictures{display:flex;gap:12px}figure{margin:0;flex:1;max-width:50%}img{width:100%;max-height:480px;object-fit:contain}pre{white-space:pre-wrap;font-size:12px;overflow-wrap:anywhere}</style>
<h1>사람 기록 정제 근거</h1><p>train: 선별 행동 시연 · review: 효과/맥락 불명으로 보류 · exclude: 중복/비게임 입력 제외. 선별은 최적 행동 또는 개별 인과 효과 검증을 뜻하지 않습니다.</p>
<p>현재 파일은 로컬 원본을 참조합니다. 보류 사례를 성공 정답이나 PPO negative로 자동 변환하지 않습니다.</p>'''+''.join(cards)+'</html>'
    (root/'curation-review.html').write_text(page,encoding='utf-8')
    return len(cards)


if __name__=='__main__':
    print('REVIEW_EXAMPLES',write(HOME/'sft/curated-learning-v3'))
