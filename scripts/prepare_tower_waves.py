"""Quarantine coincident Tower labels; retain complete and partial wave records."""
import hashlib,json,zipfile
from collections import Counter
from human_play.paths import ROOT,configure_runtime
configure_runtime()


def main():
    from tower_wave_data import split_waves,eligible
    source=ROOT/'.tools/chain-replay-repair-v2/output';out=ROOT/'.tools/tower-wave-v1';out.mkdir(exist_ok=True)
    rows=json.loads((source/'correction-train.json').read_text());clean=[];quarantine=[]
    audit=json.loads((source.parent/'tower-audit/analysis.json').read_text())
    causal={r['id']:r['category'] for r in audit['labels']}
    for row in rows:
        if eligible(row):clean.append(row)
        else:quarantine.append({'row':row,'reason':causal.get(row['id'],'unverified-wave-or-clock'),
            'clock_and_complete_wave_verified':False,'do_not_train_as_positive':True})
    episodes=[]
    for arm,experiment in [('baseline','balanced-chain-sft-v1'),('after','chain-replay-repair-v2')]:
        with zipfile.ZipFile(ROOT/'.tools'/experiment/'output/training-audit.zip') as z:
            for seed in [9845001,9845002,9845003]:
                label=f'{arm}-general_tower_v2-{seed}'
                ts=[json.loads(l) for l in z.read(label+'/transitions.jsonl').decode().splitlines()]
                for episode in split_waves(ts):
                    episode.update(source=label,seed=seed,split='validation',legacy_speed_not_verified=True)
                    episodes.append(episode)
    for name,value in [('train-clean.json',clean),('quarantine-tower.json',quarantine),('wave-episodes.json',episodes)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False),encoding='utf8')
    report={'training_rows_retained':len(clean),'tower_rows_quarantined':len(quarantine),
        'reasons':dict(Counter(r['reason'] for r in quarantine)),'wave_units':len(episodes),
        'observed_complete_waves':sum(e['complete'] for e in episodes),
        'positive_training_waves':sum(e['positive_demonstration'] for e in episodes),
        'native_history_and_held_input_preserved':True,'legacy_evaluation_seeds_not_used_for_training':True,
        'ppo_started':False,'source_checkpoint':200420}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    manifest={'schema':'tower-wave-supervision-v1','files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.glob('*.json') if p.name!='manifest.json'},'raw_source_preserved':True}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
