"""Refine empty-episode exclusions and check every auxiliary text field."""
from collections import Counter
import argparse
import gzip
import json
from pathlib import Path
import pyarrow.compute as pc
import pyarrow.parquet as pq
from collect import DATA,atomic_json,stamp

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args()
    changed=[]
    for path in (DATA/'audit/results').glob('*.json'):
        result=json.loads(path.read_text(encoding='utf-8'));source=result['source']
        if result['status']=='error':continue
        if 'unique_images_decoded' in result['stats']:result['stats']['image_decode_operations']=result['stats'].pop('unique_images_decoded')
        overlay=DATA/result['overlay']
        with gzip.open(overlay,'rt',encoding='utf-8') as f:issues=[json.loads(x) for x in f]
        original=list(issues)
        if '/babyai-' in result['path'] and result['issues'].get('trajectory_length_mismatch'):
            table=pq.read_table(DATA/result['path'],columns=['discrete_actions','text_observations','discrete_observations','rewards'])
            lengths={name:pc.list_value_length(table[name]).to_pylist() for name in table.column_names}
            for item in issues:
                i=item['record']
                if item['code']=='trajectory_length_mismatch' and isinstance(i,int) and all(v[i]==0 for v in lengths.values()):item['code']='empty_episode'
        if source in ('asgaardlab/GameplayCaptions','saital/browser-agent-phase1-sft-action-only') and result['path'].endswith('.parquet') and not result.get('auxiliary_text_fields_checked'):
            reader=pq.ParquetFile(DATA/result['path']);columns=[n for n in reader.schema_arrow.names if n!='image'];idx=0
            for batch in reader.iter_batches(columns=columns,batch_size=256):
                for row in batch.to_pylist():
                    if source=='asgaardlab/GameplayCaptions':
                        for name,value in row.items():
                            if not isinstance(value,str) or not value.strip():issues.append(dict(record=idx,code='empty_or_invalid_text_field',operation='exclude',field=name))
                    else:
                        messages=row.get('messages') or []
                        if not messages or messages[-1].get('role')!='assistant' or not messages[-1].get('content','').strip():issues.append(dict(record=idx,code='missing_assistant_target',operation='exclude',field='messages'))
                    idx+=1
            result['auxiliary_text_fields_checked']=True
        # This is idempotent: remove duplicate issue entries before publication.
        distinct={json.dumps(x,sort_keys=True):x for x in issues};issues=list(distinct.values())
        result['issues']=dict(Counter(x['code'] for x in issues))
        result['status']='filtered' if issues else 'pass';result['supplement_updated_utc']=stamp()
        temp=overlay.with_suffix('.gz.part')
        with gzip.open(temp,'wt',encoding='utf-8') as f:
            for x in issues:f.write(json.dumps(x,ensure_ascii=False)+'\n')
        temp.replace(overlay);atomic_json(path,result)
        if issues:changed.append(dict(path=result['path'],issues=result['issues']))
    atomic_json(DATA/'audit/supplement.json',dict(updated_utc=stamp(),files_with_issues=changed))
    from audit_all import build_report
    build_report(json.loads((DATA/'audit/snapshot.json').read_text(encoding='utf-8'))['files'],args.partial)
    print(json.dumps(dict(files_with_issues=len(changed))))

if __name__=='__main__':main()
