"""Preflight the exact new loader, data, prompts and isolated worker."""
from scripts.prepare_goal_chain_sft import OUT
from scripts.preflight_game_outcome_sft import check
from goal_chain_data import load_records

if __name__=='__main__':check(OUT,data_loader=load_records,entrypoint='goal_chain_cycle.py')
