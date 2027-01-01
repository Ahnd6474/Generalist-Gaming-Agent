"""Exercise the exact unpaused Game/DeltaTrainingBrowser initialization path."""
import json
from human_play.paths import ROOT,configure_runtime
configure_runtime()


def main(config=None,output=None):
    from context_experiment import setup
    from critic_gameplay import native_lifecycle_readers
    from training.delta_telemetry import DeltaTrainingBrowser
    from training import delta_telemetry
    from tower_environment import check_reading
    from gga.state import instrument
    cfg=json.loads((config or ROOT/'.tools/outcome-cost-ppo-v1/startup-config.json').read_text())
    rollout,_=setup(cfg,check_model_environment=False);rows=[]
    with native_lifecycle_readers(rollout):
        for game_id in ['general_tower_v2','general_maze_v1']:
            definition=delta_telemetry.instrument_delta(rollout.get_game(game_id))
            paths=[h.path for h in definition.reader.hooks]
            assert len(paths)==len(set(paths)), 'duplicate hooks overwrite earlier edits'
            patched=instrument(definition.reader,definition.spec.asset_root)
            game=rollout.Game(game_id);game.spec,game.reader=definition.spec,definition.reader
            game._browser=DeltaTrainingBrowser(definition,9935001)
            try:
                game.initialize({'minutes':.25,'wall_s':90});obs=game.get_observation();game.get_score()
                reading=game.reading
                assert reading['state'] not in {'loading','unavailable'},reading
                assert 'private_delta' in reading['details'],reading
                if game_id=='general_tower_v2':
                    assert check_reading(reading)['speed']==1
                    entry=patched[definition.spec.entry].decode()
                    assert '__ggaTowerWaveAudit=' in entry and 'get speed(){return 1;}' in entry
                rows.append({'game':game_id,'state':reading['state'],'frame':obs.frame,
                    'private_delta':True,'tower_audit':bool(reading['details'].get('tower_audit')),
                    'unique_pinned_hooks':True,'load_s':game.load_s})
            finally:game.stop()
    out=output or ROOT/'.tools/outcome-cost-ppo-v2';out.mkdir(exist_ok=True)
    report={'passed':True,'cases':rows,'scope':'real unpaused initialization only; no model performance or training labels'}
    (out/'realtime-browser-check.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    main(a.config,a.out)
