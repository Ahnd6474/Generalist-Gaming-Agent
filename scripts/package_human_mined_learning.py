"""Create a review page and a self-contained, CRC-checked training archive."""
import argparse
from collections import defaultdict
import html
import json
from pathlib import Path
import zipfile

from human_play.paths import ROOT, configure_runtime
configure_runtime()
from human_sft_data import sha, lines


def package(root):
    root = Path(root).resolve()
    if not root.is_relative_to(ROOT / 'human_play/sft'):
        raise ValueError('human training folder required')
    preflight = json.loads((root / 'preflight.json').read_text(encoding='utf-8'))
    if not preflight['passed']:
        raise ValueError('preflight did not pass')
    archive = root.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError('archive already exists; preserve previous package')
    report = json.loads((root / 'build-report.json').read_text(encoding='utf-8'))
    cards = []
    for category in ['actor', 'auxiliary']:
        by_task = defaultdict(list)
        for row in lines(root / category / 'train.jsonl'):
            key = row['game'] if category == 'actor' else row['role']
            if len(by_task[key]) < 2:
                by_task[key].append(row)
        for key, rows in by_task.items():
            for row in rows:
                images = [p['path'] for m in row['messages'] for p in m['content'] if p['type'] == 'image']
                picture = f'{category}/{images[-1]}'
                target = html.escape(json.dumps(row['target'], ensure_ascii=False, indent=2))
                cards.append(f'<article><h2>{html.escape(category+" / "+key)}</h2>'
                    f'<p>{html.escape(row["source_recording"])} · {html.escape(row["split"])}</p>'
                    f'<img loading="lazy" src="{html.escape(picture, quote=True)}"><pre>{target}</pre></article>')
    page = ('<!doctype html><html lang="ko"><meta charset="utf-8"><title>사람 기록 학습 자료</title>'
        '<style>body{font-family:system-ui;margin:24px;background:#15171b;color:#eef1f5}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}'
        'article{padding:16px;background:#242830;border-radius:12px}img{width:100%;max-height:420px;object-fit:contain}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}h2{font-size:17px}</style>'
        '<h1>사람 기록에서 만든 학습 자료</h1><p>Actor는 관측된 사람 입력. Auxiliary는 OCR 자동 주석이며 사람이 도구를 사용했다는 정답이 아닙니다.</p>'
        '<p>검증은 Tower의 별도 녹화 한 개입니다. 성공 검증·게임 재생·모델 학습은 수행하지 않았습니다.</p>'
        '<main>' + ''.join(cards) + '</main></html>')
    (root / 'preview.html').write_text(page, encoding='utf-8')
    explanation = f'''# Mined human learning data

- Actor: {report['actor_train']} train / {report['actor_validation']} validation rows. Actual observed input windows and past-only context.
- Auxiliary: {report['auxiliary_train']} train / {report['auxiliary_validation']} validation rows. Offline OCR pseudo-labels for perceive/critic returns, not human tool usage.
- Validation is a whole held-out Tower recording, not independent validation across all games.
- Read actor/manifest.json and auxiliary/manifest.json; all referenced training images are included.
- Human and OCR inputs require explicit opt-in via kaggle/human_mined_data.py. Actor is also compatible with load_human().
- Keep native_event_verified=false and ppo_eligible=false. Grammar/timing/integrity checks do not certify task success.
- Recommended initial OCR loss weight: 0.25; this is a planned setting, not a measured optimum.
- Full target JSON needs at least {preflight['required_max_response_tokens']} output tokens with the recorded Qwen tokenizer. Never silently truncate action programs.
- analysis-only files retained in the original local folder reference raw recordings and are excluded from this portable training archive.
- No model training, game replay, upload or running-job changes were performed by this package builder.
'''
    (root / 'README.md').write_text(explanation, encoding='utf-8')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for folder in ['actor', 'auxiliary']:
            for p in sorted((root / folder).rglob('*')):
                if p.is_file():
                    z.write(p, p.relative_to(root).as_posix())
        for name in ['README.md', 'preview.html', 'build-report.json', 'preflight.json', 'excluded-actions.jsonl']:
            z.write(root / name, name)
        for name in ['curation-ledger.jsonl','review.jsonl','auxiliary-excluded.jsonl']:
            if (root/name).is_file():z.write(root/name,name)
    with zipfile.ZipFile(archive) as z:
        error = z.testzip()
        if error:
            raise ValueError('archive CRC error: ' + error)
    receipt = {'archive': str(archive), 'bytes': archive.stat().st_size,
        'sha256': sha(archive), 'zip_crc_verified': True,
        'actor_manifest_sha256': sha(root / 'actor/manifest.json'),
        'auxiliary_manifest_sha256': sha(root / 'auxiliary/manifest.json'),
        'preflight_sha256': sha(root / 'preflight.json'),
        'source_builder_sha256': sha(ROOT / report.get('source_builder', 'human_play/mine_learning.py')),
        'training_started': False, 'uploaded': False}
    (root / 'package-receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('root', nargs='?', type=Path,
        default=ROOT / 'human_play/sft/mined-learning-v2')
    package(parser.parse_args().root)
