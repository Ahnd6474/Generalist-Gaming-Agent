"""Remove neutral cleanup labels and query-only failed starts, preserving raw audits."""
import argparse,collections,hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def physical(step):
    if not step.get('execution',{}).get('ok'):return False
    action=step['action']
    if action['tool'] in {'click','move','press_key','scroll'}:return True
    return action['tool']=='sequence' and any(s.get('keys') or s.get('buttons')
        for s in action.get('params',{}).get('steps',[]))


def curate(source,out):
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    source=source.resolve();out=out.resolve()
    if not source.is_relative_to(ROOT) or not out.is_relative_to(ROOT):raise ValueError('use project paths')
    if (out/'manifest.json').exists():raise FileExistsError('curated inputs are immutable')
    manifest=json.loads((source/'manifest.json').read_text());kept=[];rejected=[];episodes={}
    for name,expected in manifest['files_sha256'].items():
        path=(source/name).resolve()
        if not path.is_relative_to(source) or sha(path)!=expected:raise ValueError('source differs: '+name)
    for line in (source/'train.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line);reason=None
        if row.get('sft_weight')==2:
            if row['target'].get('name')=='release_inputs':reason='neutral demonstration boundary, not an action target'
            eid=row['source_episode']
            if eid not in episodes:episodes[eid]=json.loads((source/'episodes'/f'{eid}.json').read_text())
            if not any(physical(s) for s in episodes[eid]['steps']):reason='episode has no accepted physical control; queries plus release cannot certify action demonstrations'
        if reason:rejected.append({'id':row['id'],'game':row['game'],'reason':reason})
        else:kept.append(row)
    files=set()
    for row in kept:
        for message in row['messages']:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part.get('type')=='image':files.add(part['path'])
    out.mkdir(parents=True,exist_ok=True)
    for name in sorted(files):
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,target)
    (out/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in kept),encoding='utf-8')
    new=[r for r in kept if r.get('sft_weight')==2]
    proof={**manifest,'rows':len(kept),'new_tool_rows':len(new),'retention_rows':len(kept)-len(new),
        'games':dict(collections.Counter(r['game'] for r in kept)),
        'roles':dict(collections.Counter(r['role'] for r in kept)),
        'tools':dict(collections.Counter(r['target'].get('name') for r in kept if r['target'].get('op')=='tool')),
        'new_tools':dict(collections.Counter(r['target'].get('name') for r in new)),
        'new_tool_games':dict(collections.Counter(r['game'] for r in new)),
        'curation':{'source_manifest_sha256':sha(source/'manifest.json'),'removed_rows':len(rejected),
            'reasons':dict(collections.Counter(r['reason'] for r in rejected))},
        'files_sha256':{name:sha(out/name) for name in sorted(files|{'train.jsonl'})}}
    for name,data in [('manifest.json',proof),('curation-rejections.json',rejected)]:
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in proof.items() if k!='files_sha256'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'.tools/interaction-teachers-v1')
    p.add_argument('--out',type=Path,default=ROOT/'.tools/interaction-teachers-curated-v1');a=p.parse_args();curate(a.source,a.out)
