"""Package verified Tower replacements, screen evidence and raw metadata."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from human_play.paths import HOME, configure_runtime
configure_runtime()
from human_sft_data import sha
from human_play.tower_bursts import dump


def package(root):
    root = root.resolve(); preflight = json.loads((root/'preflight.json').read_text())
    if not preflight['passed']:
        raise ValueError('complete preflight required')
    actor = json.loads((root/'actor/manifest.json').read_text())
    if sha(root/'actor/manifest.json') != preflight['manifest_sha256']:
        raise ValueError('manifest differs from checked artifact')
    archive = root.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError('archive already exists; preserve it')
    for name, digest in actor['files_sha256'].items():
        if sha(root/'actor'/name) != digest:
            raise ValueError('actor file changed')
    for rid, proofs in actor['source_raw_files_sha256'].items():
        for name, digest in proofs.items():
            source = HOME/'recordings'/rid/name
            if sha(source) != digest:
                raise ValueError('raw metadata changed')
            target = root/'source-metadata'/rid/name
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    for name in ['kaggle/tower_burst_data.py', 'kaggle/human_mined_data.py', 'kaggle/human_sft_data.py',
            'kaggle/human_input_program.py', 'human_play/tower_bursts.py', 'scripts/check_tower_bursts.py']:
        target = root/'toolkit'/name
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT/name, target)
    members = {f.relative_to(root).as_posix(): sha(f) for f in root.rglob('*') if f.is_file() and f.name != 'bundle-manifest.json'}
    dump(root/'bundle-manifest.json', {'schema': 'gga-tower-burst-portable-v1', 'files_sha256': members,
        'actor_manifest_sha256': sha(root/'actor/manifest.json'), 'preflight_passed': True,
        'raw_images_included': 'only prompt/outcome review images, all byte-identical copies',
        'all_raw_event_frame_and_session_metadata_included': True, 'training_started': False})
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for f in sorted(root.rglob('*')):
            if f.is_file():z.write(f, f.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:raise ValueError('archive CRC failed: '+bad)
    proof = {'archive': str(archive.relative_to(ROOT)), 'bytes': archive.stat().st_size,
        'sha256': sha(archive), 'crc_verified': True, 'member_count': len(members)+1,
        'all_source_metadata_hashes_verified': True}
    dump(ROOT/'.tools'/('package-'+root.name+'.json'), proof)
    print(json.dumps(proof, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root', type=Path); package(p.parse_args().root)
