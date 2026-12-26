"""Select exact frozen weights only after both full paired evaluations finish."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def valid(row):
    return (row.get('status')=='complete' and row.get('reward_valid',True)
            and type(row.get('raw_score')) in (float,int) and math.isfinite(row['raw_score'])
            and type(row.get('normalized_score')) in (float,int) and math.isfinite(row['normalized_score']))


def select(reports):
    cases=None;condition=None;groups=defaultdict(list)
    for owner,report in reports.items():
        if report['schema']!='gga-paired-sft-evaluation-v1':raise ValueError('wrong source report')
        if report.get('official_kaggle_score') is not False:raise ValueError('unexpected score scope')
        if condition is not None and condition!=report['condition']:raise ValueError('different source evaluation conditions')
        condition=report['condition']
        game_ids={r['game'] for r in report['games']};seeds=report['condition']['eval_seeds']
        expected={(g,s) for g in game_ids for s in seeds}
        if cases is not None and cases!=expected:raise ValueError('different source evaluation cases')
        cases=expected
        for phase in ['before','after']:
            rows=report[phase];lookup={(r['game'],r['seed']):r for r in rows}
            if set(lookup)!=expected or len(lookup)!=len(rows):raise ValueError('incomplete source evaluation')
            digest=report[phase+'_weights_sha256']
            if not digest:raise ValueError('missing source weight identity')
            groups[digest].append({'owner':owner,'phase':phase,'rows':rows})
    common=set(cases)
    for runs in groups.values():
        for run in runs:common&={(r['game'],r['seed']) for r in run['rows'] if valid(r)}
    if not common:raise ValueError('no common valid native score cases')
    ranking=[]
    for digest,runs in groups.items():
        rows=[r for run in runs for r in run['rows']];per_game=defaultdict(list)
        for r in rows:
            if (r['game'],r['seed']) in common:per_game[r['game']].append(r['normalized_score'])
        score=statistics.mean(statistics.mean(values) for values in per_game.values())
        started=sum(bool(r.get('started')) for r in rows)/len(rows)
        repeated=sum(r.get('repeated_steps',0) for r in rows)/max(1,sum(r.get('valid_action_steps',0) for r in rows))
        ranking.append({'trainable_sha256':digest,'started_fraction':started,'common_native_score_mean':score,
            'repeated_action_fraction':repeated,'runs':[{'owner':r['owner'],'phase':r['phase']} for r in runs],
            'selection_key':[started,score,-repeated]})
    ranking.sort(key=lambda x:x['selection_key'],reverse=True)
    return {'schema':'gga-branch-sft-selection-v1','selected':ranking[0],'ranking':ranking,
        'criterion':'start success, then equal-game common-valid native mean, then fewer repeated actions',
        'common_valid_cases':len(common),'games_in_common_scores':len({g for g,s in common}),
        'selection_is_development_evaluation':True,'missing_scores_are_zero':False,
        'selection_eval_seeds':sorted({s for g,s in cases}),'fresh_branch_evaluation_seeds':[2785001,2785002]}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'.tools/branch-sft-round-v1')
    a=p.parse_args();root=a.root.resolve()
    if not root.is_relative_to(ROOT/'.tools'):raise ValueError('project output required')
    reports={owner:json.loads((root/'sources'/owner/'comparison.json').read_text()) for owner in ['dannyahn','flowkite']}
    choice=select(reports);selected=choice['selected'];run=selected['runs'][0]
    if run['phase']=='before':
        checkpoint=ROOT/'.tools/grounded-resume-source-v1/source/checkpoints/sft-final'
    else:checkpoint=root/'sources'/run['owner']/'checkpoints/sft-final'
    cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        path=(checkpoint/name).resolve()
        if not path.is_relative_to(checkpoint.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('selected checkpoint missing/corrupt: '+name)
    info=json.loads((checkpoint/'policy.json').read_text())
    if info['trainable_sha256']!=selected['trainable_sha256']:raise ValueError('report/checkpoint digest differs')
    choice.update(checkpoint=str(checkpoint),policy_version=info['policy_version'],
        checkpoint_manifest_sha256=hashlib.sha256((checkpoint/'checkpoint.json').read_bytes()).hexdigest(),
        all_checkpoint_files_verified=True)
    (root/'selection.json').write_text(json.dumps(choice,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('BRANCH_SFT_SELECTION',json.dumps(choice,ensure_ascii=False))


if __name__=='__main__':main()
