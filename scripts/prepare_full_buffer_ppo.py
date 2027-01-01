"""Reuse the98-case unchanged actor buffer; no success gate, one full round/step."""
from scripts import prepare_guarded_target_continuation as base
base.OUT=base.ROOT/'.tools/full-buffer-ppo-v1'
if __name__=='__main__':base.prepare(training_revision=True)
