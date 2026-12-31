"""Explicitly separate executed-model rehearsal from native-verified teachers."""
import json
from pathlib import Path
from human_sft_data import inside,sha,lines


def load_rehearsal(root,expected_sha):
    root=Path(root);manifest=inside(root,'manifest.json')
    if sha(manifest)!=expected_sha:raise ValueError('rehearsal manifest differs')
    spec=json.loads(manifest.read_text())
    if spec['schema']!='gga-observed-model-rehearsal-v1':raise ValueError('unexpected rehearsal input')
    for name,digest in spec['files_sha256'].items():
        if sha(inside(root,name))!=digest:raise ValueError('rehearsal file differs')
    rows=lines(root/'train.jsonl')
    if len(rows)!=spec['rows']:raise ValueError('rehearsal count differs')
    for row in rows:
        if row.get('native_event_verified') is not False or row.get('ppo_eligible') is not False:
            raise ValueError('model rehearsal must not change teacher/PPO provenance')
        if row.get('model_observed_input') is not True:raise ValueError('not an observed model decision')
    return rows,spec
