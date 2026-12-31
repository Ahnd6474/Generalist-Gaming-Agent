"""Separate model-selected calls from physical/automatic execution in saved traces."""
import argparse
from collections import Counter
import json
import hashlib
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
READS={'find_ui','track_objects','scene_snapshot','verify_transition','inspect_experiment','skill_library','crop','vision','effect'}
INPUTS={'click','move','press_key','sequence','drag','scroll','hold_pointer','release_inputs'}


def inspect(rows):
    counts=Counter();choices=Counter();delegates=Counter();sources=Counter();seen=set();streak=0
    for row in rows:
        counts['decisions']+=1
        action=row['action'];meta=action.get('meta',{});sources[str(meta.get('source','unspecified'))]+=1
        physical=action['tool'] in INPUTS
        counts['physical_input_steps']+=physical
        counts['visual_controller_steps']+=bool(meta.get('visual_skill'))
        for call in row.get('calls',[]):
            role=call.get('role','unknown');counts['model_calls']+=1
            try:value=json.loads(call['response']['choices'][0]['message']['content'])
            except (ValueError,KeyError,IndexError,TypeError):counts['malformed_model_json']+=1;continue
            op=value.get('op');name=value.get('name',value.get('tool',''))
            choices[f'{role}:{op}:{name}']+=1
            if role!='main':continue
            counts['main_calls']+=1
            if op=='call':delegates[str(value.get('agent'))]+=1
            if op=='tool' and name in READS:counts['main_read_choices']+=1;streak+=1
            if op=='tool' and name=='run_skill':counts['main_run_skill_choices']+=1
            if op in {'tool','act'} and name in INPUTS:counts['main_direct_input_choices']+=1
            if name=='skip':counts['main_skip_choices']+=1
            if value.get('memory') or value.get('memory_update') or value.get('memory_patch'):counts['nonempty_main_memory_payloads']+=1
        counts['maximum_read_choices_before_physical_step']=max(counts['maximum_read_choices_before_physical_step'],streak)
        if physical:streak=0
        for event in row.get('trace',{}).get('events',[]):
            tool=event.get('tool_call',{});result=event.get('tool_result',{})
            if not isinstance(result,dict) or tool.get('name') not in READS:continue
            counts['executed_read_tools']+=1
            if result.get('status') in {'error','invalid','unsupported'} or result.get('error'):counts['read_tool_error_results']+=1
            image=result.get('image_sha256')
            if image:
                key=(tool['name'],json.dumps(tool.get('args',{}),sort_keys=True),image)
                counts['duplicate_read_same_public_image']+=key in seen;seen.add(key)
    return {'counts':dict(counts),'model_choices':dict(choices),'main_subagent_calls':dict(delegates),'action_sources':dict(sources)}


def analyze(archive,out):
    cases=[]
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith('/transitions.jsonl'):continue
            folder=name.split('/')[0];arm='before' if folder.startswith('before-') else 'after' if folder.startswith('after-') else 'unknown'
            rows=[json.loads(l) for l in z.read(name).decode().splitlines()]
            game=next((g for g in ['general_tower_v2','general_target_v1'] if g in folder),'unknown')
            cases.append({'episode':folder,'game':game,'arm':arm,**inspect(rows)})
    groups={}
    for arm in ['before','after']:
        for game in ['general_tower_v2','general_target_v1']:
            selected=[r for r in cases if r['arm']==arm and r['game']==game];merged={}
            for field in ['counts','model_choices','main_subagent_calls','action_sources']:
                c=Counter()
                for r in selected:c.update(r[field])
                if field=='counts' and selected:c['maximum_read_choices_before_physical_step']=max(r[field].get('maximum_read_choices_before_physical_step',0) for r in selected)
                merged[field]=dict(c)
            groups[arm+':'+game]={'episodes':len(selected),**merged}
    value={'scope':'saved Tower/Target traces only; model choices distinguished from physical/automatic execution',
        'source_archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'raw_call_counts_are_not_tool_success_rates':True,'groups':groups,'cases':cases}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:{'episodes':v['episodes'],'counts':v['counts'],'subagent_calls':v['main_subagent_calls']} for k,v in groups.items()},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not a.archive.resolve().is_relative_to(ROOT) or not a.out.resolve().is_relative_to(ROOT):raise ValueError('project files required')
    analyze(a.archive,a.out)
