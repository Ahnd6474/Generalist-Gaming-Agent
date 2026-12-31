"""Package checked per-game action replacements, not a new GPU experiment."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import HOME,configure_runtime
configure_runtime()
from human_sft_data import sha
from human_play.tower_bursts import dump


def package(root):
    root=root.resolve()
    if not root.is_relative_to(HOME/'sft'):raise ValueError('project human SFT output required')
    archive=root.with_suffix('.zip')
    if archive.exists():raise FileExistsError('preserve previous archive')
    proof=json.loads((root/'preflight.json').read_text());spec=json.loads((root/'actor/manifest.json').read_text())
    if not proof['passed'] or sha(root/'actor/manifest.json')!=proof['actor_manifest_sha256']:raise ValueError('verified actor manifest required')
    for name,digest in spec['files_sha256'].items():
        if sha(root/'actor'/name)!=digest:raise ValueError('actor file changed')
    for rid,files in spec['source_raw_files_sha256'].items():
        for name,digest in files.items():
            source=HOME/'recordings'/rid/name
            if sha(source)!=digest:raise ValueError('original raw metadata changed')
            target=root/'source-metadata'/rid/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        for name in ['episodes.jsonl','boundaries.jsonl','observations.jsonl']:
            source=HOME/'annotations'/rid/name
            if source.exists():
                target=root/'source-annotations'/rid/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    sources=['human_play/game_units.py','human_play/game_evidence.py','human_play/tower_bursts.py','human_play/paths.py',
        'kaggle/game_unit_data.py','kaggle/human_mined_data.py','kaggle/human_sft_data.py','kaggle/human_input_program.py',
        'scripts/check_game_units.py','scripts/package_game_units.py']
    for name in sources:
        target=root/'toolkit'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    shutil.copyfile(ROOT/'docs/game_outcome_data.md',root/'README.md')
    members={f.relative_to(root).as_posix():sha(f) for f in root.rglob('*') if f.is_file() and f.name!='bundle-manifest.json'}
    dump(root/'bundle-manifest.json',{'schema':'gga-game-outcome-portable-v1','files_sha256':members,
        'actor_manifest_sha256':proof['actor_manifest_sha256'],'preflight_passed':True,
        'scope':'selected input screenshots, audit outcome screenshots, raw metadata; not every raw image',
        'native_event_certified':False,'training_started':False})
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for file in sorted(root.rglob('*')):
            if file.is_file():z.write(file,file.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('archive CRC failure')
        for name,digest in members.items():
            import hashlib
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:raise ValueError('archive member differs: '+name)
    result={'archive':str(archive.relative_to(ROOT)),'bytes':archive.stat().st_size,'sha256':sha(archive),
        'crc_and_all_member_hashes_verified':True,'member_count':len(members)+1,'upload_started':False,'training_started':False}
    dump(ROOT/'.tools'/('package-'+root.name+'.json'),result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);package(p.parse_args().root)
