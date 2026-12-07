"""Record additive expansion and preservation of prior completed data."""
import json
import shutil
import sqlite3
from collect import ROOT, DATA, STATE, connect, atomic_json, stamp

def main():
    backup = (STATE / 'expansion4_backup.txt').read_text(encoding='utf-8')
    old = sqlite3.connect(backup + '/manifest.sqlite3')
    old.row_factory = sqlite3.Row
    current = connect()
    previous = old.execute("SELECT * FROM files WHERE status='complete'").fetchall()
    for row in previous:
        now = current.execute('SELECT * FROM files WHERE id=?', (row['id'],)).fetchone()
        assert now and now['status'] == 'complete' and now['sha256'] == row['sha256']
        assert (DATA / now['path']).stat().st_size == row['bytes']
    old_ids = {x[0] for x in old.execute('SELECT id FROM files')}
    rows = current.execute('SELECT * FROM files').fetchall()
    new = [x for x in rows if x['id'] not in old_ids]
    baby = [x for x in new if '/babyai-' in x['path']]
    github = [x for x in new if x['path'].startswith('raw/github/')]
    planned = sum(x['expected_size'] if x['expected_size'] is not None else x['bytes'] for x in rows)
    complete_bytes = sum(x['bytes'] for x in rows if x['status']=='complete')
    downloaded = sum(x['bytes'] for x in rows)
    free = shutil.disk_usage(DATA).free
    report = dict(updated_utc=stamp(), backup=backup, preserved_completed_files=len(previous),
                  preservation_scope='Manifest SHA256 and local file sizes unchanged; old files not rehashed',
                  total_files=len(rows), planned_bytes=planned, completed_bytes=complete_bytes,
                  downloaded_including_partial_bytes=downloaded, free_bytes=free,
                  projected_free_after_queue_bytes=free-(planned-downloaded),
                  new_files=len(new), new_github=len(github), new_github_complete=sum(x['status']=='complete' for x in github),
                  new_github_bytes=sum(x['bytes'] for x in github),
                  babyai_files=len(baby), babyai_complete=sum(x['status']=='complete' for x in baby),
                  babyai_tasks=len({x['path'].split('/')[-2] for x in baby}),
                  babyai_bytes=sum(x['expected_size'] for x in baby),
                  errors=[dict(path=x['path'],status=x['status'],error=x['error']) for x in rows if x['error']])
    atomic_json(STATE / 'expansion4_report.json', report)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
