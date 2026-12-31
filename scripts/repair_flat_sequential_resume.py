"""Support Kaggle's expanded audit ZIP while keeping every file hash verified."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from scripts.prepare_critic_ppo import ROOT, dump, sha


def prepare():
    prior=ROOT/'.tools/sequential-ppo-v2';out=ROOT/'.tools/sequential-ppo-v3'
    if out.exists():raise FileExistsError('preserve prepared retry')
    d=json.loads((prior/'deployment.json').read_text())
    stage=prior/'resume-input'
    members={}
    with zipfile.ZipFile(stage/'source-training-audit.zip') as z:
        for item in z.infolist():
            if not item.is_dir():members[item.filename]=hashlib.sha256(z.read(item)).hexdigest()
    verifier='''
EXPANDED_AUDIT_FILES=__MEMBERS__
def verify_resume_files(root, certificate):
    root=Path(root).resolve()
    for member, expected in certificate['files_sha256'].items():
        path=(root/member).resolve()
        assert path.is_relative_to(root), 'Unsafe resume path: '+member
        if path.is_file():
            assert sha(path)==expected, 'Resume Input changed: '+member
        elif member=='source-training-audit.zip':
            # Kaggle expands nested ZIPs and removes their container. Verify
            # each original member against hashes pinned in this notebook.
            folder=root/'source-training-audit'
            for name, digest in EXPANDED_AUDIT_FILES.items():
                file=(folder/name).resolve()
                assert file.is_relative_to(folder) and file.is_file() and sha(file)==digest, 'Expanded audit changed: '+name
        else:
            raise FileNotFoundError('Resume Input missing: '+member)
'''.replace('__MEMBERS__',repr(members))
    # Exercise the exact notebook verifier against both possible Input layouts.
    env={'Path':Path,'sha':sha};exec(verifier,env)
    certificate=json.loads((stage/'resume-manifest.json').read_text())
    env['verify_resume_files'](stage,certificate)
    flat=out/'input-layout-test'
    shutil.copytree(stage,flat,ignore=shutil.ignore_patterns('source-training-audit.zip'))
    with zipfile.ZipFile(stage/'source-training-audit.zip') as z:
        for name in members:
            target=(flat/'source-training-audit'/name).resolve()
            if not target.is_relative_to(flat.resolve()):raise ValueError('unsafe audit member')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
    env['verify_resume_files'](flat,certificate)
    changed=flat/'source-training-audit'/next(iter(members))
    original=changed.read_bytes();changed.write_bytes(original+b'changed')
    try:env['verify_resume_files'](flat,certificate)
    except AssertionError:pass
    else:raise ValueError('corrupt expanded audit was not rejected')
    changed.write_bytes(original)
    nb=json.loads((prior/'deploy'/d['notebook_name']).read_text())
    old="""for member, expected in resume_cert['files_sha256'].items():
    path=(SEQUENTIAL_RESUME_ROOT/member).resolve()
    assert path.is_relative_to(SEQUENTIAL_RESUME_ROOT) and sha(path)==expected, 'Resume Input changed: '+member
"""
    cell=next(c for c in nb['cells'] if c.get('id')=='branch-sft-config')
    code=''.join(cell['source'])
    if old not in code:raise ValueError('resume verification block differs')
    code=code.replace(old,verifier+'\nverify_resume_files(SEQUENTIAL_RESUME_ROOT,resume_cert)\n')
    cell.update(source=code.splitlines(keepends=True),outputs=[],execution_count=None)
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec')
    dump(out/'deploy'/d['notebook_name'],nb)
    shutil.copyfile(out/'deploy'/d['notebook_name'],ROOT/'kaggle'/d['notebook_name'])
    shutil.copyfile(prior/'deploy/kernel-metadata.json',out/'deploy/kernel-metadata.json')
    shutil.copytree(prior/'isolated-controller',out/'isolated-controller')
    shutil.copyfile(prior/'startup-config.json',out/'startup-config.json')
    shutil.copyfile(prior/'dataset-upload.json',out/'dataset-upload.json')
    d.update(notebook_sha256=sha(out/'deploy'/d['notebook_name']),expected_prior_version=2,expected_version=3,
             prepared_only=True,source_failure_preserved=str(prior),expanded_resume_layout_verified=True)
    for k in ['submitted_at','submitted_url','submitted_version']:d.pop(k,None)
    dump(out/'deployment.json',d)
    dump(out/'input-layout-proof.json',{'archive_layout_verified':True,'expanded_layout_verified':True,
        'tampered_expanded_file_rejected':True,'audit_members':len(members),'policy_and_harness_sources_unchanged':True})
    print('FLAT_RESUME_LAYOUT_VERIFIED',len(members),'audit files; no checkpoint/cache changes')


if __name__=='__main__':prepare()
