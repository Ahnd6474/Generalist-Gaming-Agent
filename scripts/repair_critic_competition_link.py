"""Only restore competition linkage; preserve actor, notebook, Inputs and OFF."""
import json
import shutil
from scripts.prepare_critic_ppo import ROOT,sha,dump


def main():
    prior=ROOT/'.tools/critic-ppo-hyeonsoo15-v1';out=ROOT/'.tools/critic-ppo-hyeonsoo15-v2'
    if out.exists():raise FileExistsError('preserve fixed-link revision')
    d=json.loads((prior/'deployment.json').read_text());proof=json.loads((prior/'preflight.json').read_text())
    shutil.copytree(prior/'deploy',out/'deploy')
    shutil.copytree(prior/'isolated-controller',out/'isolated-controller')
    for name in ['startup-config.json','dataset-upload.json','data-upload.json','dependencies-upload.json']:
        shutil.copyfile(prior/name,out/name)
    metadata=json.loads((out/'deploy/kernel-metadata.json').read_text());before=dict(metadata)
    metadata['competition_sources']=['generalist-gaming-agent'];dump(out/'deploy/kernel-metadata.json',metadata)
    if {k:v for k,v in before.items() if k!='competition_sources'}!={k:v for k,v in metadata.items() if k!='competition_sources'}:
        raise ValueError('only competition linkage may change')
    if metadata['enable_internet'] is not False:raise ValueError('Internet OFF required')
    if sha(out/'deploy'/d['notebook_name'])!=proof['notebook_sha256']:raise ValueError('notebook source changed')
    for name,digest in d['source_files_sha256'].items():
        if sha(out/'isolated-controller'/name)!=digest:raise ValueError('source changed')
    d.update(expected_prior_version=1,expected_version=2,
        competition_link_fix=True,previous_hardware_failure=str(prior/'hardware-audit.json'),
        preserved_notebook_sha256=proof['notebook_sha256'],metadata_change_only='competition_sources',
        deployment_note='restore missing competition Input; keep Internet OFF and all runtime/model settings')
    dump(out/'deployment.json',d)
    proof.update(competition_link_verified=True,internet_off_verified=True,
        reused_verified_preflight_from=str(prior),unchanged_source_inputs_and_notebook=True)
    dump(out/'preflight.json',proof)
    dump(out/'metadata-fix-audit.json',{'before':before,'after':metadata,
        'changed_fields':['competition_sources'],'source_and_input_changed':False,
        'prior_evidence':'flowkite UI GPUv2 T4 without competition ->GPUv3 RTX Pro6000 with competition; both Internet OFF'})
    print('COMPETITION_LINK_REVISION_PREPARED',d['kernel'],'version2','Internet OFF',flush=True)


if __name__=='__main__':main()
