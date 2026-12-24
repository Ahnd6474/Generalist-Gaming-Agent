"""Republish controller-only fixes without altering a frozen input dataset."""
import argparse,ast,hashlib,json
from scripts.prepare_tool_learning import ROOT,sha,dump
from scripts.build_game_pipeline import CONTROLLERS


def prepare(source,out,games=None):
    source=source.resolve();out=out.resolve()
    if not source.is_relative_to(ROOT) or not out.is_relative_to(ROOT):raise ValueError('use project paths')
    if (out/'deployment.json').exists():raise FileExistsError('keep prepared sources pinned')
    nb=json.loads((source/'deploy/context-budget.ipynb').read_text());sources=ast.literal_eval(ast.parse(''.join(nb['cells'][3]['source'])).body[0].value)
    for name in [*CONTROLLERS,'frozen_policy.py','context_budget_evaluation.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    nb['cells'][3]['source']=('SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n").splitlines(keepends=True)
    if games:
        setup=''.join(nb['cells'][6]['source'])
        setup=setup.replace('CONFIG.update(input=',f"CONFIG['evaluation_games']={games!r}\nCONFIG.update(input=",1)
        setup=setup.replace("'cases':32",f"'cases':{2*len(games)}")
        nb['cells'][6]['source']=setup.splitlines(keepends=True)
        nb['cells'][0]['source']+=[f'\n이번 후속 실행은 {games!r}의 기존 두 시드만 검사합니다. 전체 목록에서의 sampling seed 인덱스는 유지합니다.\n']
    for i,c in enumerate(nb['cells']):
        c['id']='frozen-retry-'+out.name+'-'+str(i)
        if c['cell_type']=='code':c['execution_count']=None;c['outputs']=[];compile(''.join(c['source']),'frozen retry'+str(i),'exec')
    dump(out/'deploy/context-budget.ipynb',nb)
    dump(out/'deploy/kernel-metadata.json',json.loads((source/'deploy/kernel-metadata.json').read_text()))
    proof=json.loads((source/'deployment.json').read_text());proof.update(parent=str(source.relative_to(ROOT)),
        notebook_sha256=sha(out/'deploy/context-budget.ipynb'),sources_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()})
    if games:proof.update(cases=2*len(games),evaluation_games=games)
    dump(out/'deployment.json',proof)
    print('FROZEN_RETRY_PREPARED',out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=__import__('pathlib').Path,required=True);p.add_argument('--out',type=__import__('pathlib').Path,required=True);p.add_argument('--games',nargs='+')
    a=p.parse_args();prepare(a.source,a.out,a.games)
