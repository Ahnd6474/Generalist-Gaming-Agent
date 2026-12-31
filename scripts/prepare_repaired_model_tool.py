"""Merge preserved model demonstrations with old prefixes into a private input."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/model-tool-replay-v1'
SAVED=ROOT/'.tools/model-tool-branch-v1/replay-repair'
LEGACY=ROOT/'.tools/branch-sft-recovery-v1'
DATASET='flowkite/gga-model-tool-replay-records-v1'
KERNEL='flowkite/gga-model-tool-replay-sft'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(*,out=OUT,saved=SAVED,base=LEGACY,dataset=DATASET,kernel=KERNEL,
            session=388217720,source_dir='source-v2',efficient=False):
    from scripts.prepare_model_tool_sft import build
    out=Path(out).resolve();saved=Path(saved).resolve();base=Path(base).resolve()
    if any(not p.is_relative_to(ROOT/'.tools') for p in [out,saved,base]):raise ValueError('project .tools paths required')
    backup=json.loads((saved/'backup.json').read_text())
    if backup['session_id']!=session or not backup['zip_crc_verified'] or sha(Path(backup['archive']))!=backup['sha256']:
        raise ValueError('model data backup not verified')
    root=out/'reuse-source';root.mkdir(parents=True,exist_ok=True)
    selected={}
    legacy_source=base/('reuse-source' if (base/'reuse-source').is_dir() else 'source')
    proof_path=base/'reuse-certificate.json' if legacy_source.name=='reuse-source' else legacy_source/'reuse-certificate.json'
    old_proof=json.loads(proof_path.read_text())
    for name,expected in old_proof['files_sha256'].items():
        source=legacy_source/name
        if sha(source)!=expected:raise ValueError('legacy prefix changed: '+name)
        selected[name]=source
    # Replace matching prefixes with the same/new actual model records. Keep
    # historical validation ownership, but never count teacher labels for SFT.
    for name in backup['files_sha256']:
        relative=name.removeprefix('gga-model-tool-results/')
        source=saved/source_dir/relative
        if sha(source)!=backup['files_sha256'][name]:raise ValueError('saved model file changed')
        if relative.endswith('/factual.json') or relative in {'before.json','status.json','environment.json','collection-summary.json'}:
            selected[relative]=source
    for name,source in selected.items():
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    for filename in ['correction-train.json','correction-validation.json']:
        legacy=[r for r in json.loads((legacy_source/filename).read_text())
                if r.get('evidence',{}).get('continuation_source')!='policy']
        new=json.loads((saved/source_dir/filename).read_text())
        (root/filename).write_text(json.dumps(legacy+new,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    previous=json.loads((base/'deployment.json').read_text())['config']
    before=json.loads((root/'before.json').read_text())
    expected={(g,s) for g in previous['eval_games'] for s in previous['eval_seeds']}
    if len(before)!=76 or {(r['game'],r['seed']) for r in before}!=expected:raise ValueError('incomplete baseline')
    files={str(p.relative_to(root)).replace('\\','/'):sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
    upload=out/'reuse-upload';upload.mkdir(exist_ok=True)
    archive=upload/'branch-policy-reuse.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in sorted(files):z.write(root/name,name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('merged archive CRC failed')
    identity=json.loads((saved/'cancel-receipt.json').read_text())
    certificate={'source':identity['kernel']+'/'+str(identity['version'])+' + verified legacy prefixes',
        'session_id':session,'initial_trainable_sha256':previous['initial_trainable_sha256'],
        'eval_seeds':previous['eval_seeds'],'files_sha256':files,'snapshot_dataset':dataset,
        'reuse_archive_sha256':sha(archive),'factual_records':sum(n.endswith('/factual.json') for n in files),
        'source_backup_sha256':backup['sha256'],'backup_scope':backup['scope'],
        'before_evaluation_scope':old_proof['before_evaluation_scope'],
        'original_model_rows_preserved':backup['train_rows_preserved']}
    (out/'reuse-certificate.json').write_text(json.dumps(certificate,indent=2)+'\n',encoding='utf-8')
    (upload/'dataset-metadata.json').write_text(json.dumps({'title':'GGA efficient model records v1' if efficient else 'GGA model tool replay records v1',
        'id':dataset,'licenses':[{'name':'other'}]},indent=2)+'\n',encoding='utf-8')
    result=build(out,reuse_certificate=certificate,kernel=kernel,efficient=efficient)
    # Count accepted labels after all policy/provenance/query filters. Raw model
    # data is retained in the input; excluded rows are not silently erased.
    sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
    from branch_reuse import checked_rows
    rows=json.loads((root/'correction-train.json').read_text())
    accepted=checked_rows(rows,result['config'],'train')
    report={'preserved_model_rows':backup['train_rows_preserved'],'accepted_model_rows':len(accepted),
        'accepted_roots':sum(r['supervision_kind']=='root-correction' for r in accepted),
        'legacy_rows_are_audit_only':True,'factual_records':certificate['factual_records'],
        'archive_sha256':certificate['reuse_archive_sha256'],'archive_bytes':archive.stat().st_size}
    (out/'reuse-audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('REPAIRED_MODEL_REUSE_READY',json.dumps(report),flush=True)
    return report


if __name__=='__main__':prepare()
