"""Verify both intact and Kaggle-expanded nested training ZIP layouts.

When Kaggle removes the nested ZIP, its pinned inner manifests and every
training/validation image and row file must still match. Never bypass hashes.
"""
import hashlib
import json
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def member(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('unsafe input member: '+name)
    return path


def verify_curated(root,manifests):
    checked=0
    for category,expected in manifests.items():
        folder=member(root,category);manifest=member(folder,'manifest.json')
        if not manifest.is_file() or sha(manifest)!=expected:raise ValueError('curated manifest changed: '+category)
        spec=json.loads(manifest.read_text(encoding='utf-8'))
        for relative,digest in spec['files_sha256'].items():
            path=member(folder,relative)
            if not path.is_file() or sha(path)!=digest:raise ValueError('curated file missing/corrupt: '+category+'/'+relative)
            checked+=1
    return checked


def prepare_input(root,work,manifests):
    root=Path(root).resolve();work=Path(work)
    proof=json.loads(member(root,'followup-input-manifest.json').read_text(encoding='utf-8'))
    if proof['schema']!='gga-curated-followup-input-v1':raise ValueError('wrong followup input schema')
    archive_name='curated-learning-v3.zip';archive=member(root,archive_name)
    if archive_name not in proof['files_sha256']:raise ValueError('missing archive identity')
    outer_checked=0
    for relative,digest in proof['files_sha256'].items():
        path=member(root,relative)
        if relative==archive_name and not path.is_file():continue
        if not path.is_file() or sha(path)!=digest:raise ValueError('followup file missing/corrupt: '+relative)
        outer_checked+=1
    if archive.is_file():
        from multigame_data import unpack
        curated=unpack(archive,work/'curated-data');representation='intact-zip'
    else:
        candidates=[]
        for folder in [root/'curated-learning-v3',root/'curated',root]:
            if all((folder/c/'manifest.json').is_file() and sha(folder/c/'manifest.json')==h for c,h in manifests.items()):
                candidates.append(folder)
        if len(candidates)!=1:raise ValueError('nested ZIP absent and no unique pinned expanded curated folder')
        curated=candidates[0];representation='kaggle-expanded-folder'
    inner_checked=verify_curated(curated,manifests)
    return curated,{'representation':representation,'outer_files_verified':outer_checked,
        'curated_files_verified':inner_checked,'curated_manifest_hashes_verified':True,
        'archive_sha256':proof['files_sha256'][archive_name],
        'archive_bytes_available':archive.is_file(),'verification_bypassed':False}
