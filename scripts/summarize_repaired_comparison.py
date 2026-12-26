"""Combine completed short cases after an explicit session-timeout continuation."""
import argparse,hashlib,json,statistics,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'generalist-gaming-agent'))
from gga.scoring import normalize,floor_of


def summarize(root,continuation,allow_partial=False):
    def read(p):return json.loads(p.read_text(encoding='utf-8'))
    base_path=root/'gemma4/output/calibration/comparison.json'
    first_path=root/'policy1110/output/calibration/comparison.json'
    next_path=continuation/'policy1110/output/calibration/comparison.json'
    base=read(base_path);first=read(first_path)
    next_report=read(next_path) if next_path.exists() else None
    complete=bool(next_report and next_report['completed'])
    if not complete and not allow_partial:raise ValueError('off_line is incomplete; use --allow-partial to report a missing score without imputation')
    if not complete:next_report={'results':[],'minutes':1,'seed_salt':first['seed_salt']}
    assert base['completed'] and not first['completed']
    assert len(base['results'])==4 and len(first['results'])==3
    if complete:assert len(next_report['results'])==1 and next_report['games']==['off_line']
    assert all(r['minutes']==1 for r in [base,first,next_report])
    assert base['seed_salt']==first['seed_salt']==next_report['seed_salt']
    policy_outputs=[root/'policy1110/output']+([continuation/'policy1110/output'] if complete else [])
    patches=[read(p/'calibration/harness-patch.json') for p in policy_outputs]
    assert all(p==patches[0] for p in patches),'harness or checkpoint changed between cases'
    outputs=[root/'gemma4/output']+policy_outputs
    proofs=[read(p/'calibration/reader-proof.json') for p in outputs]
    assert all(p==proofs[0] for p in proofs),'reader definition changed'
    envs=[read(p/'calibration/environment.json') for p in outputs]
    assert all('RTX PRO 6000' in p['device'].upper() for p in envs)
    assert len({p['gateway_sha256'] for p in envs})==1
    actual=first['results']+next_report['results'];assert len({r['game_id'] for r in actual})==len(actual)
    for r in base['results']+actual:
        stats=r.get('render_stats') or {}
        assert r['score'] is not None and r['status']=='ok' and r['elapsed_s']==60
        assert not stats.get('reader_lost') and not stats.get('observer_failures')
        assert not stats.get('state_s',{}).get('unavailable',0)
    old=read(ROOT/'.tools/score-calibration-v2/policy1110/output/calibration/comparison.json')
    registry=read(ROOT/'generalist-gaming-agent/games.json');registry=registry.get('games',registry)
    rows=[]
    for b in base['results']:
        game=b['game_id'];r=next((v for v in actual if v['game_id']==game),None)
        previous=next(v for v in old['results'] if v['game_id']==game)
        loss=previous['render_stats'].get('reader_lost')
        assert not loss or loss['at_s']>60,'old first minute has reader loss'
        raw=previous['render_stats']['best_by_minute'][0]
        sc=registry[game]['scoring']
        before=0. if raw is None else normalize(raw,sc['reference'],sc['direction'],floor_of(sc))
        assert b['seed']==previous['seed'] and (r is None or r['seed']==b['seed'])
        rows.append({'game':game,'seed':b['seed'],'old_first_minute':before,'repaired_first_minute':r['normalized_score'] if r else None,
            'gemma_first_minute':b['normalized_score'],'repair_delta':r['normalized_score']-before if r else None,
            'case_complete':r is not None,'source_version':(5 if game=='off_line' else 4) if r else None,
            'menu_s':r['render_stats']['state_s'].get('menu',0) if r else None,
            'terminal_s':r['render_stats']['state_s'].get('terminal',0) if r else None,
            'actions':r['comparison_metrics']['actions'] if r else None,
            'sources':r['comparison_metrics']['action_sources'] if r else None,
            'rpc_mean_s':r['comparison_metrics']['rpc_mean_s'] if r else None})
    report={'completed':complete,'completed_policy_cases':len(actual),'completed_baseline_cases':4,
        'official_score':False,'estimate_usable':False,'minutes':1,'seeds_per_game':1,
        'same_weights':True,'same_repaired_harness_between_cases':True,'reader_coverage_complete':True,
        'rows':rows,'old_first_minute_mean':statistics.fmean(r['old_first_minute'] for r in rows),
        'repaired_first_minute_mean':statistics.fmean(r['repaired_first_minute'] for r in rows) if complete else None,
        'gemma_first_minute_mean':statistics.fmean(r['gemma_first_minute'] for r in rows),
        'source_reports_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base_path,first_path,next_path] if p.exists()},
        'limitations':['One paired seed and60seconds per game; no significance or ten-minute/official score inference.',
            'Old comparison is its recorded first-minute native best, not the old ten-minute total.',
            'Session timeout interrupted v4; only full completed cases retained. off_line is a declared separate v5 continuation with restored sampler episode and runtime counters.',
            'A new session retains hardware/model/runtime conditions but may change physical inference timing.']}
    if not complete:
        report['continuation_state']=read(continuation/'state.json')
        report['limitations'].append('off_line remains unmeasured after the continuation timed out during model initialization. No four-game policy mean or missing-game score is imputed.')
    target=root/('paired-repaired-results.json' if complete else 'partial-repaired-results.json')
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'.tools/score-calibration-v4')
    p.add_argument('--continuation',type=Path,default=ROOT/'.tools/score-calibration-v5');p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args();summarize(a.root.resolve(),a.continuation.resolve(),a.allow_partial)
