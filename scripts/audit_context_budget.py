"""Measure saved live prompts with the real tokenizer and recorded image overhead."""
import argparse,copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


def restore(call):
    messages=[];images=iter(call['images'])
    for message in call['messages']:
        if message['role']!='user':messages.append(copy.deepcopy(message));continue
        parts=[]
        for i,chunk in enumerate(message['content'].split('<image>')):
            if i:parts.append({'type':'image','path':next(images)})
            for line in chunk.splitlines():
                if line:parts.append({'type':'text','text':line})
        messages.append({'role':'user','content':parts})
    return {'messages':messages,'response_schema':call['response_schema'],'max_tokens':192,'metadata':{'agent_role':call['role']}}


def audit(folder,out):
    from transformers import AutoTokenizer
    from agent_runtime import payloads
    from context_budget import compact,encode_with_budget
    from types import SimpleNamespace
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'.tools/kaggle-gga-v1/v4-output/gga-longtrain-results/checkpoints/sft-final/processor',local_files_only=True)
    def count(request):
        encoded=tokenizer.apply_chat_template(request['messages'],tokenize=True,return_dict=True,
            add_generation_prompt=True,enable_thinking=False)
        return len(encoded['input_ids'])
    records=[];reproductions=[]
    for path in sorted(folder.glob('before-*/transitions.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            for call in json.loads(line).get('calls',[]):
                request=restore(call);text_count=count(request)
                recorded=call['response']['usage']['prompt_tokens']
                # The same images/template remain. Their per-call runtime token
                # overhead is calibrated once, rather than guessed from pixels.
                offset=recorded-text_count
                encode=lambda value:{'input_ids':SimpleNamespace(shape=(1,count(value)+offset))}
                level1,changes=compact(request);level2,_=compact(request,2)
                records.append({'episode':path.parent.name,'sample_id':call['sample_id'],'recorded_prompt_tokens':recorded,
                    'level1_tokens':count(level1)+offset,'level2_tokens':count(level2)+offset,'changes':changes})
                state=payloads(request['messages'])[0]
                candidates=[r for r in state.get('returned_results',[]) if r.get('tool')=='track_objects' and r.get('result',{}).get('tracks')]
                if not candidates or len(reproductions)>=12:continue
                # Explicit stress reproduction, not a claim that the failed
                # request itself was captured (failed encodes produce no call).
                stressed=copy.deepcopy(request)
                for part in stressed['messages'][1]['content']:
                    if part.get('type')!='text':continue
                    try:value=json.loads(part['text'])
                    except ValueError:continue
                    if 'returned_results' not in value:continue
                    value['returned_results']=[copy.deepcopy(candidates[-1]) for _ in range(3)]
                    part['text']=json.dumps(value,separators=(',',':'))
                before=count(stressed)+offset
                if before+200<=8192:continue
                encoded=encode_with_budget(stressed,encode,8192)
                assert encoded['input_ids'].shape[-1]+200<=8192
                reproductions.append({'episode':path.parent.name,'before_tokens':before,**stressed['metadata']['context_budget']})
    if not records:raise ValueError('no actual saved live requests')
    result={'schema':'gga-context-budget-audit-v1','scope':'actual live prompt text; actual recorded image/template token overhead; CPU tokenizer replay, no model generation or score claim',
        'calls':len(records),'maximum_recorded_tokens':max(r['recorded_prompt_tokens'] for r in records),
        'maximum_level1_tokens':max(r['level1_tokens'] for r in records),'maximum_level2_tokens':max(r['level2_tokens'] for r in records),
        'stress_reproductions':reproductions,'records':records}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in {'records','stress_reproductions'}},indent=2))
    print('stress_cases',len(reproductions),'before_max',max((r['before_tokens'] for r in reproductions),default=None),'after_max',max((r['after_tokens'] for r in reproductions),default=None))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=ROOT/'.tools/tool-learning-v1/output-v1/gga-tool-learning-results/rank-0')
    p.add_argument('--out',type=Path,default=ROOT/'.tools/context-budget-v1/replay-audit.json');a=p.parse_args();audit(a.folder,a.out)
