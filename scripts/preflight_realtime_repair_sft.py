"""Check the exact isolated native-MSE notebook before spending GPU time."""
from scripts.prepare_realtime_repair_sft import OUT
from scripts.preflight_game_outcome_sft import check
from realtime_repair_data import load_records

if __name__=='__main__':check(OUT,data_loader=load_records,entrypoint='realtime_repair_cycle.py')
