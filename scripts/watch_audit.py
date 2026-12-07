"""Audit newly completed downloads until collection ends; no notifications.

Initial snapshot remains archived. New files never enter the curated catalog
until exhaustive checks finish. User STOP is sticky across login restarts.
"""
import json
import shutil
import subprocess
import sys
import time
from collect import DATA,ROOT,connect,atomic_json,stamp
from audit_all import snapshot,current_result

def main():
    audit=DATA/'audit';initial=audit/'snapshot.initial.json'
    if not (audit/'completion_summary.initial.json').exists():
        subprocess.run([sys.executable,'scripts/summarize_audit.py'],cwd=ROOT,check=True)
        summary=json.loads((audit/'completion_summary.json').read_text(encoding='utf-8'))
        if not summary['snapshot_audit_and_repairs_complete']:raise ValueError('Initial full audit/repair stages are incomplete')
        shutil.copy2(DATA/'curated/catalog.jsonl',audit/'catalog.initial.jsonl')
        shutil.copy2(DATA/'curated/validation_summary.json',audit/'validation_summary.initial.json')
        shutil.copy2(DATA/'curated/verification.json',audit/'verification.initial.json')
        shutil.copy2(audit/'snapshot.json',initial)
        shutil.copy2(audit/'report.json',audit/'report.initial.json')
        atomic_json(audit/'completion_summary.initial.json',summary)
    if not initial.exists() and (audit/'snapshot.json').exists():shutil.copy2(audit/'snapshot.json',initial)
    if not (audit/'report.initial.json').exists() and (audit/'report.json').exists():shutil.copy2(audit/'report.json',audit/'report.initial.json')
    while not (audit/'STOP').exists():
        rows=snapshot();new=[r for r in rows if current_result(r) is None]
        c=connect();pending=c.execute("SELECT COUNT(*) FROM files WHERE status!='complete'").fetchone()[0];c.close()
        atomic_json(audit/'watch_status.json',dict(updated_utc=stamp(),mode='validating' if new else 'waiting_for_downloads',
            new_completed_files_waiting=len(new),collector_unfinished_files=pending,current_complete_files=len(rows)))
        if new:
            subprocess.run([sys.executable,'scripts/audit_all.py','--refresh','--workers','4'],cwd=ROOT,check=True)
            subprocess.run([sys.executable,'scripts/audit_supplement.py'],cwd=ROOT,check=True)
            subprocess.run([sys.executable,'scripts/verify_metadata.py'],cwd=ROOT,check=True)
            subprocess.run([sys.executable,'scripts/build_audit_catalog.py'],cwd=ROOT,check=True)
            subprocess.run([sys.executable,'scripts/summarize_audit.py'],cwd=ROOT,check=True)
        elif pending==0:
            atomic_json(audit/'watch_status.json',dict(updated_utc=stamp(),mode='complete',current_complete_files=len(rows),new_completed_files_waiting=0,collector_unfinished_files=0));return
        else:time.sleep(30)
    atomic_json(audit/'watch_status.json',dict(updated_utc=stamp(),mode='stopped_by_request'))

if __name__=='__main__':main()
