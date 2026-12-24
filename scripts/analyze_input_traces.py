"""Summarize actual public choices, accepted input and native outcomes separately."""
import argparse,json,statistics
from collections import Counter
from pathlib import Path


def analyze(folder):
    rows=[json.loads(line) for line in (folder/'transitions.jsonl').read_text(encoding='utf-8').splitlines()]
    choices=Counter();sources=Counter();errors=Counter();lag=[];clicks=[];guarded=0;compacted=0
    for row in rows:
        action=row.get('action',{});meta=action.get('meta',{});sources[meta.get('source','unknown')]+=1
        execution=row.get('execution',{});tool=action.get('tool')
        if row.get('trace',{}).get('status')=='fallback':errors[row['trace'].get('error','unknown')]+=1
        for call in row.get('calls',[]):
            try:
                value=json.loads(call['response']['choices'][0]['message']['content'])
                choices[value.get('name',value.get('op','unknown'))]+=1
            except (KeyError,TypeError,ValueError):choices['unparsed']+=1
            compacted+=bool(call.get('context_budget'))
            committed=bool(call.get('decision_guard',{}).get('idle_commitment'))
            for message in call.get('messages',[]):
                content=message.get('content','')
                if not isinstance(content,str):continue
                for line in content.replace('<image>','\n').splitlines():
                    try:state=json.loads(line)
                    except ValueError:continue
                    if isinstance(state,dict):committed|=bool(state.get('current_decision',{}).get('input_or_delegate_required'))
            guarded+=committed
        if tool=='click' and execution.get('ok'):
            frame=row.get('observation',{}).get('frame');run=execution.get('run_frame')
            delay=run-frame if isinstance(frame,int) and isinstance(run,int) else None
            if delay is not None:lag.append(delay)
            clicks.append({'step':row.get('step'),'point':action.get('args',action.get('params',{})),
                'basis_frame':frame,'run_frame':run,'lag_frames':delay,'source':meta.get('source'),
                'public_motion':meta.get('public_motion'),
                'native_after':row.get('reading_after',{}).get('details',{})})
    final=next((r.get('reading_after',{}).get('details',{}) for r in reversed(rows) if r.get('reading_after',{}).get('details')), {})
    return {'episode':folder.name,'decisions':len(rows),'model_choices':dict(choices),'physical_sources':dict(sources),
        'fallback_count':sum(errors.values()),'fallback_errors':dict(errors),
        'compacted_calls':compacted,'idle_commitment_calls':guarded,
        'accepted_clicks':len(clicks),'median_click_lag_frames':statistics.median(lag) if lag else None,
        'final_native_details':final,'clicks':clicks}


def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    result=[analyze(d) for d in sorted(args.folder.glob('bounded-*')) if any(k in d.name for k in ('memory','target')) and (d/'transitions.jsonl').is_file()]
    if not result:raise ValueError('no actual focus traces')
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k not in {'clicks','fallback_errors'}} for r in result],indent=2))


if __name__=='__main__':main()
