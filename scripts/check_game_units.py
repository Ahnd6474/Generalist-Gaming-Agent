"""Verify all-game recorded controls, held endpoints, outcome splits and budgets."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import HOME,configure_runtime
configure_runtime()
from human_play.tower_bursts import Recording,compile_sequence,INPUT_EVENTS,dump
from human_play.game_units import candidate_windows,control_window,CLICK_GAMES
from human_sft_data import sha
from game_unit_data import load_game_units
from gga.protocol import validate


def check(root,tokenizer=None):
    root=root.resolve();manifest=json.loads((root/'actor/manifest.json').read_text())
    required=set(json.loads((root/'split-plan.json').read_text()))
    records,_=load_game_units(root/'actor',allow_human_observed_inputs=True,require_games=required)
    cache=ROOT/'.tools/game-unit-evidence-v1';sources={rid:Recording(HOME/'recordings'/rid,cache) for rid in manifest['source_raw_files_sha256']}
    clicks={rid:{round(u['start_s'],7):u for u,error in candidate_windows(rec) if not error} for rid,rec in sources.items() if rec.meta['game'] in CLICK_GAMES}
    plans=json.loads((root/'split-plan.json').read_text());images={s:set() for s in records};seen=set();counts=[];memory=0;histories=0;prefixes=0;physical_ids=set()
    event_maps={rid:{e['event_id']:e for e in rec.events} for rid,rec in sources.items()}
    for split,rows in records.items():
        for row in rows:
            if row['id'] in seen:raise ValueError('duplicate row identity')
            seen.add(row['id']);rec=sources[row['source_recording']];proof=row['supervision'];start=proof['observed_start_s'];end=proof['observed_end_s']
            event_ids=list(row['source_events'])
            if row.get('initial_state_anchor_event_id') is not None:event_ids.append(row['initial_state_anchor_event_id'])
            for event_id in event_ids:
                event=event_maps[rec.id][event_id]
                if event.get('recorder_control') or event.get('recorder_paused') or event.get('during_pause') or event.get('trusted') is False:raise ValueError('paused/recorder/untrusted input in target')
                physical_ids.add((rec.id,event_id))
            before=rec.frame_by_id[row['source_view_seq']];state=json.loads(row['messages'][0]['content'][0]['text'])
            if before['end_t']>start:raise ValueError('future capture completion')
            lower=proof.get('split_context_lower_s',0.)
            for message in row['messages']:
                for part in message['content']:
                    if part['type']=='image':
                        f=rec.frame_by_id[int(Path(part['path']).stem)]
                        if f['end_t']>start or f['t']<lower:raise ValueError('future or cross-split image context')
                        images[split].add(sha(root/'actor'/part['path']))
            for prior in state.get('recent_requests_not_confirmed_execution',[]):
                histories+=1
                if prior['observed_end_s']>before['t'] or prior['observed_start_s']<lower:raise ValueError('future/cross-split input history')
            for card in state.get('memory',{}).get('cards',{}).values():
                memory+=1
                if card['last_seen_s']>before['t'] or card['last_seen_s']<lower or card['last_seen_frame']>before['seq']:raise ValueError('future/cross-board Memory history')
            for frame_id in proof.get('past_card_observation_frames',[]):
                memory+=1
                observed=rec.frame_by_id[frame_id]
                if observed['end_t']>before['t'] or observed['t']<lower or frame_id>=before['seq']:raise ValueError('future/cross-board Memory image history')
                if not any(p['type']=='image' and int(Path(p['path']).stem)==frame_id for m in row['messages'] for p in m['content']):raise ValueError('missing actual Memory history image')
            if row['kind'].startswith('tower_'):
                if row['kind']=='tower_complete_observed_gesture':
                    unit=next(g for g in rec.units if [e['event_id'] for e in g['events'] if e['kind'] in INPUT_EVENTS]==row['source_events'])
                    target=compile_sequence([unit],before['image_size'])
                else:target=row['target']
            elif row['game'] in CLICK_GAMES:
                unit=clicks[rec.id][round(start,7)];target=unit['target']
                if unit.get('ambiguous_immediate_blur_ids',[])!=proof.get('ambiguous_immediate_blur_ids',[]):raise ValueError('focus event provenance changed')
            else:
                unit=control_window(rec,start,end,motion=row['game']=='general_pong_v1');target=unit['target'];prefixes+=not unit['closed']
            if target!=row['target']:raise ValueError('target differs from raw input sequence')
            validate(target['name'],target['args'],state['game']['width'],state['game']['height'])
            plan=plans[row['game']]
            if plan['method'].startswith('purged'):
                if split=='train' and proof['outcome_end_s']>plan['train_outcomes_end_by_s']:raise ValueError('training outcome crosses embargo')
                if split=='validation' and start<plan['validation_actions_start_s']:raise ValueError('validation action crosses embargo')
            if tokenizer:
                n=len(tokenizer.encode(json.dumps(target,ensure_ascii=False,separators=(',',':')),add_special_tokens=False));counts.append(n)
                if n>512:raise ValueError('response budget exceeded')
    overlap=images['train']&images['validation']
    if overlap:raise ValueError('identical prompt images cross splits')
    for rid,proofs in manifest['source_raw_files_sha256'].items():
        if proofs!=sources[rid].source_hashes:raise ValueError('original raw metadata changed')
    if manifest['builder_sha256']!=sha(ROOT/'human_play/game_units.py') or manifest['evidence_code_sha256']!=sha(ROOT/'human_play/game_evidence.py'):
        raise ValueError('final builder/evidence code differs from the source used to build data')
    proof={'passed':True,'rows':len(seen),'train_rows':len(records['train']),'validation_rows':len(records['validation']),
        'games':sorted(required),'per_game_split_counts':{g:{s:sum(r['game']==g for r in rows) for s,rows in records.items()} for g in sorted(required)},
        'targets_reconstructed_from_raw':True,'closed_loop_held_prefixes_verified':prefixes,
        'past_input_entries_verified':histories,'past_memory_card_entries_verified':memory,
        'source_input_event_flags_verified':len(physical_ids),
        'prompt_image_hash_overlap':len(overlap),'split_groups_disjoint':True,'future_prompt_content':False,
        'target_token_max':max(counts) if counts else None,'original_raw_hashes_verified':True,
        'actor_manifest_sha256':sha(root/'actor/manifest.json'),
        'runtime_GPU_training_or_model_evaluation_performed':False,'native_event_or_optimality_certified':False}
    dump(root/'preflight.json',proof);print(json.dumps(proof,ensure_ascii=False,indent=2));return proof


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--tokenizer',type=Path);args=p.parse_args();tokenizer=None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(str(args.tokenizer),local_files_only=True)
    check(args.root,tokenizer)
