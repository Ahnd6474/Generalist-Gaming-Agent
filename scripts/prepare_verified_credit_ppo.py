"""One controlled attribution change from200420, same98-case signal trial plan."""
from scripts import prepare_signal_quality_ppo as base
base.OUT=base.ROOT/'.tools/verified-credit-ppo-v1'
if __name__=='__main__':base.prepare(verified_credit=True)
