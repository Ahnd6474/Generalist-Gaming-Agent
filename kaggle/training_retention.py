"""Opt-in retention of this run's complete checkpoints and consumed tensor cache."""
from __future__ import annotations

import json
import shutil
from pathlib import Path


def prune_checkpoints(out, keep, identity, verify):
    if keep is None:
        return []
    if type(keep) is not int or keep < 2:
        raise ValueError('keep at least two recent complete checkpoints')
    out=Path(out).resolve()
    root=out/'checkpoints'
    latest=json.loads((out/'latest.json').read_text())['checkpoint']
    protected={Path(latest).name,'initial','sft-final','bootstrap','best'}
    if (out/'best-evaluation.json').exists():
        protected.add(Path(json.loads((out/'best-evaluation.json').read_text())['checkpoint']).name)
    folders=sorted([p for p in root.iterdir() if p.is_dir() and (p/'checkpoint.json').is_file()],
                   key=lambda p:p.stat().st_mtime_ns,reverse=True)
    protected.update(p.name for p in folders[:keep])
    removed=[]
    for p in folders:
        if p.name in protected or p.name.endswith('.partial'):
            continue
        if p.is_symlink() or p.resolve().parent!=root:
            raise ValueError('checkpoint retention path escaped this run')
        if verify(p)['identity']!=identity:
            raise ValueError('retention refuses a foreign checkpoint')
        shutil.rmtree(p)
        removed.append(p.name)
    if removed:
        with (out/'retention.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'removed_complete_checkpoints':removed,'protected':sorted(protected)})+'\n')
    return removed


def record_evaluation(out, episodes, checkpoint, train_games):
    """Select on fixed validation seeds of TRAIN games; held-out Cavebots excluded."""
    from pipeline_common import dump
    import math

    out=Path(out).resolve()
    selected=[e for e in episodes if e['game'] in set(train_games)]
    if not selected or any(e['status']!='complete' for e in selected):
        raise ValueError('best selection needs complete validation episodes')
    scores=[float(e['normalized_score'] or 0) if e.get('reward_valid',True) else 0. for e in selected]
    if any(not math.isfinite(x) or not 0<=x<=1 for x in scores):
        raise ValueError('best selection needs bounded native scores')
    current={'score':sum(scores)/len(scores),'checkpoint':str(Path(checkpoint).resolve().relative_to(out)),
        'policy_version':selected[0]['policy_version'],'episodes':len(selected),
        'criterion':'mean bounded native task score on fixed validation seeds, invalid ledgers score0',
        'heldout_games_excluded':['cavebots'],'official_kaggle_score':False}
    path=out/'best-evaluation.json'
    previous=json.loads(path.read_text()) if path.exists() else None
    if previous is None or current['score']>previous['score']:
        dump(path,current)
    return current


def prune_consumed_tensors(out, cycle):
    out=Path(out).resolve()
    removed=[]
    for rank in out.glob('rank-*'):
        for folder in rank.glob(f'cycle-{cycle}-*-candidate-*'):
            path=folder/'rollout.pt'
            if not path.exists():
                continue
            if rank.is_symlink() or folder.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(out):
                raise ValueError('tensor retention path escaped this run')
            if json.loads((folder/'episode.json').read_text())['status']!='complete':
                raise ValueError('cannot prune incomplete rollout tensors')
            path.unlink()
            removed.append(path.relative_to(out).as_posix())
    if removed:
        with (out/'retention.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'committed_cycle':cycle,'removed_consumed_tensor_cache':removed,
                                'raw_transitions_images_retained':True})+'\n')
    return removed
