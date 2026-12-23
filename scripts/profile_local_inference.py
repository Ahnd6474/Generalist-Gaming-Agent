"""CPU component measurements on actual captured inputs; no model download."""
import argparse,base64,io,json,os,platform,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


def measure(function,repetitions):
    values=[]
    for _ in range(repetitions):
        started=time.perf_counter();function();values.append(time.perf_counter()-started)
    return {'median_s':statistics.median(values),'max_s':max(values),'n':len(values)}


def run(out):
    from PIL import Image
    from transformers import AutoTokenizer
    from lmformatenforcer import JsonSchemaParser,TokenEnforcer,CharacterLevelParserConfig
    from structured_actions import tokenizer_data,order_required
    from pipeline_common import dump
    folder=ROOT/'.tools/context-ablation-v1'
    cases=json.loads((folder/'output-v2/gga-context-results/frozen-inputs.json').read_text())
    choices=json.loads((folder/'output-v2/gga-context-results/frozen-results.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'.tools/kaggle-gga-v1/v4-output/gga-longtrain-results/checkpoints/sft-final/processor',local_files_only=True)
    started=time.perf_counter();data=tokenizer_data(tokenizer,len(tokenizer));cold=time.perf_counter()-started
    metrics=[]
    for case in cases[:4]:
        request=case['request'];texts=[];images=[]
        for m in request['messages']:
            if isinstance(m['content'],str):texts.append(m['content']);continue
            for p in m['content']:
                if p['type']=='text':texts.append(p['text'])
                elif p['type']=='image':images.append((folder/'evidence-v2/gga-context-results'/p['path']).read_bytes())
        text='\n'.join(texts)
        choice=next(r['choice'] for r in choices if r['case_id']==case['case_id'] and r['condition']=='full' and r['valid'])
        raw=json.dumps(order_required(choice,request['response_schema']),separators=(',',':'))
        tokens=tokenizer.encode(raw,add_special_tokens=False);prefix=tokenizer.encode('assistant',add_special_tokens=False)
        def parser_replay():
            enforcer=TokenEnforcer(data,JsonSchemaParser(request['response_schema'],config=CharacterLevelParserConfig(
                max_consecutive_whitespaces=1,force_json_field_order=True,max_json_array_length=8)))
            ids=list(prefix)
            for token in tokens:
                allowed=enforcer.get_allowed_tokens(ids).allowed_tokens
                if token not in allowed:raise ValueError('BPE replay differs from schema support at '+str(len(ids)-len(prefix))+': '+repr(tokenizer.decode([token])))
                ids.append(token)
        def image_work():
            for image in images:
                im=Image.open(io.BytesIO(image)).convert('RGB');im.resize((240,270)).tobytes()
        metrics.append({'case_id':case['case_id'],'game':case['game'],'kind':case['kind'],
            'text_characters':len(text),'response_tokens':len(tokens),
            'text_tokenization_only':measure(lambda:tokenizer.encode(text),10),
            'jpeg_decode_resize_only':measure(image_work,10),
            'json_parser_bpe_replay_only':measure(parser_replay,3)})
    dump(out,{'scope':'CPU components only; no model/vision encoder/GPU inference or gameplay score',
        'platform':platform.platform(),'logical_cpus':os.cpu_count(),'tokenizer':'actual Qwen3-VL policy712',
        'token_enforcer_tokenizer_table_cold_s':cold,'cases':metrics})
    print(json.dumps({'cold_table_s':cold,'metrics':metrics},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'.tools/eval-throughput-v1/local-cpu-profile.json')
    run(p.parse_args().out)
