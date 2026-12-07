"""Check additive collection and validate the newly downloaded transitions."""
import hashlib
import json
import math
import shutil
import sqlite3
from pathlib import Path
from collect import ROOT, DATA, STATE, connect, atomic_json, stamp

def main():
    backup = Path((STATE / 'expansion5_backup.txt').read_text(encoding='utf-8'))
    old = sqlite3.connect(str(backup / 'manifest.sqlite3'))
    old.row_factory = sqlite3.Row
    c = connect()
    old_rows = old.execute('SELECT * FROM files').fetchall()
    rows = c.execute('SELECT * FROM files').fetchall()
    indexed = {x['id']:x for x in rows}
    preserved = 0
    for row in old_rows:
        assert row['id'] in indexed
        if row['status'] == 'complete':
            now = indexed[row['id']]
            assert now['status']=='complete' and now['sha256']==row['sha256']
            assert (DATA / now['path']).stat().st_size == row['bytes']
            preserved += 1
    old_ids = {x['id'] for x in old_rows}
    new = [x for x in rows if x['id'] not in old_ids]
    github = [x for x in new if x['path'].startswith('raw/github/')]
    hf = [x for x in new if x['path'].startswith('raw/huggingface/')]
    planned = sum(x['expected_size'] if x['expected_size'] is not None else x['bytes'] for x in rows)
    downloaded = sum(x['bytes'] for x in rows)
    free = shutil.disk_usage(DATA).free
    validation = dict(status='pending')
    source = 'webxos/arachnid_RL'
    data_row = next((x for x in hf if x['path'].endswith('/data/train.jsonl') and x['status']=='complete'), None)
    if data_row:
        raw = (DATA / data_row['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == data_row['sha256']
        assert data_row['split']=='train'
        samples = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
        required = {'state','action','reward','next_state','done'}
        for item in samples:
            assert required.issubset(item)
            assert math.isfinite(float(item['reward']))
            assert isinstance(item['done'],bool)
            for field in ('state','next_state'):
                state = json.loads(item[field]) if isinstance(item[field],str) else item[field]
                assert isinstance(state,dict)
        hashes = {hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest() for x in samples}
        validation = dict(status='verified', source=source, rows=len(samples), distinct_exact_rows=len(hashes),
                          actions=sorted({str(x['action']) for x in samples}),
                          terminal_records=sum(x['done'] for x in samples),
                          note='All JSON lines parsed; state/action/reward/done fields checked; no image observations. Human origin is provider-reported, not independently established.')
    report = dict(updated_utc=stamp(), backup=str(backup), preserved_completed_files=preserved,
                  preservation_scope='Prior IDs retained; completed manifest hashes and file sizes unchanged, without rehashing prior files',
                  total_files=len(rows), planned_bytes=planned,
                  completed_bytes=sum(x['bytes'] for x in rows if x['status']=='complete'),
                  downloaded_including_partial_bytes=downloaded, free_bytes=free,
                  projected_free_after_queue_bytes=free-(planned-downloaded),
                  new_files=len(new), new_complete=sum(x['status']=='complete' for x in new),
                  new_github=len(github), new_github_complete=sum(x['status']=='complete' for x in github),
                  new_hf_files=len(hf), new_hf_complete=sum(x['status']=='complete' for x in hf),
                  new_completed_bytes=sum(x['bytes'] for x in new if x['status']=='complete'),
                  validation=validation,
                  errors=[dict(path=x['path'],status=x['status'],error=x['error']) for x in rows if x['error']])
    atomic_json(STATE / 'expansion5_report.json', report)
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
