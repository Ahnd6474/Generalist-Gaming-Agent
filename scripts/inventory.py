"""Index downloaded environments without extracting or executing their code."""
import hashlib
import json
from pathlib import Path
import zipfile
from collect import DATA, STATE, connect, atomic_json, stamp


def main():
    c = connect()
    games = []
    for row in c.execute("SELECT * FROM files WHERE status='complete' AND split='environment'"):
        if row['purpose'] == 'format_reader_reference':
            continue
        archive = DATA / row['path']
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            if row['source'].startswith('abagames/'):
                entries = [n for n in names if '/docs/' in n and n.endswith('/main.js')]
            elif row['source'] == 'convergence-ai/webgames':
                entries = [n for n in names if n.endswith('.tsx') and '/src/pages/' in n and not n.endswith('.test.tsx')]
            elif row['source'] == 'NnopponS/100-games':
                entries = [n for n in names if n.endswith('/index.html') and n.count('/') == 2]
            elif row['source'] == 'Farama-Foundation/miniwob-plusplus':
                entries = [n for n in names if '/html/miniwob/' in n and n.endswith('.html')]
            else:
                entries = [n for n in names if n.endswith('.html') and '/node_modules/' not in n]
            for member in entries:
                payload = z.read(member)
                digest = hashlib.sha256(payload).hexdigest()
                # Keep all games from the same repository together to avoid family leakage.
                family = 'abagames' if row['source'].startswith('abagames/') else row['source']
                bucket = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) % 10
                games.append(dict(source=row['source'], revision=row['revision'], archive=str(archive),
                                  member=member, sha256=digest, license=row['license'],
                                  suggested_split='validation' if bucket < 2 else 'train',
                                  kind='environment_source_not_demonstration', runtime_verified=False))
    unique = {}
    for g in games:
        unique.setdefault(g['sha256'], []).append(g)
    for duplicates in unique.values():
        canonical = min(duplicates, key=lambda g: (g['source'], g['member']))
        for g in duplicates:
            g['suggested_split'] = canonical['suggested_split']
    atomic_json(STATE / 'environment_inventory.json', dict(updated_utc=stamp(), candidates=len(games),
        distinct_source_files=len(unique), note='Candidate entry files, not a verified playable-game count. Browser runtimes and dependencies still need validation.',
        games=games))
    print(json.dumps({'candidates':len(games), 'distinct_source_files':len(unique)}))
    c.close()


if __name__ == '__main__':
    main()
