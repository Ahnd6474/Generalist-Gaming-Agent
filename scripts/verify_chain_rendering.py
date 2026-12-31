"""Local replay-rendering regression using recorded inputs, never training labels."""
import json
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from replay_verification import verify
if __name__=='__main__':
    from context_experiment import setup
    cfg=json.loads((ROOT/'.tools/balanced-chain-sft-v1/startup-config.json').read_text());setup(cfg,check_model_environment=False)
    cfg['branch']={**cfg['chain_branch'],'boot_frames':12,'lossless_capture':True,'deterministic_raster':True,'replay_prefix_attempts':4}
    cfg['collection_optimization']['training_clock_rate']=1
    cfg['reuse_collection']=str(ROOT/'.tools/balanced-chain-sft-v1/output')
    cfg['render_debug_dir']=str(ROOT/'.tools/chain-replay-repair-v2/transition-pixels')
    verify(cfg,ROOT/'.tools/chain-replay-repair-v2/browser-replay-check.json',repeats=6)
