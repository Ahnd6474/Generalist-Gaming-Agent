"""Resume audit and rebuild derived corrections after a Windows restart."""
import subprocess
import sys
import argparse
from collect import ROOT

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--wait-for-pid',type=int)
    args=parser.parse_args()
    if args.wait_for_pid:
        # Attach the finishing/repair stages to an already-running baseline audit.
        # On login after a power loss, Start-Audit launches without this argument.
        subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',
            'Wait-Process -Id '+str(args.wait_for_pid)+' -ErrorAction SilentlyContinue'],check=False)
    commands=[
        [sys.executable,'scripts/audit_all.py','--workers','4','--retry-errors']+(['--refresh'] if args.refresh else []),
        [sys.executable,'scripts/audit_supplement.py'],
        [sys.executable,'scripts/repair_archives.py'],
        [sys.executable,'scripts/repair_png_profiles.py'],
        [sys.executable,'scripts/restore_official_assets.py'],
        [sys.executable,'scripts/index_miniwob.py'],
        [sys.executable,'scripts/repair_action_coverage.py'],
        ['py','-3.11','scripts/validate_official_actions.py'],
        [sys.executable,'scripts/curate_miniwob.py'],
        [sys.executable,'scripts/verify_curated.py'],
        [sys.executable,'scripts/verify_metadata.py'],
        [sys.executable,'scripts/build_audit_catalog.py'],
        [sys.executable,'scripts/summarize_audit.py']]
    for command in commands:subprocess.run(command,cwd=ROOT,check=True)
    if args.follow:subprocess.run([sys.executable,'scripts/watch_audit.py'],cwd=ROOT,check=True)

if __name__=='__main__':main()
