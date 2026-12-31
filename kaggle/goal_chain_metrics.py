"""Actual UI-result following and Tower kill/reset/sale events, not raw bonuses."""
import math
from pathlib import Path
from human_sft_data import lines
from pipeline_common import dump


def inspect_trace(rows):
    result={'max_towers':0,'max_kill_points':0,'pre_wave_placement':False,'first_placement_s':None,
        'restarts_with_progress_loss':0,'tower_removals_with_gold_refund':0,'unique_start_ui_results':0,
        'start_center_clicked':0,'start_box_clicked':0,'start_confirmed_after_result':0,'min_lives':None,'last_lives':None,'max_wave':0,
        'max_hits':None,'max_misses':None}
    for row in rows:
        b=row['reading_before'].get('details',{});a=row['reading_after'].get('details',{});action=row['action']
        result['max_towers']=max(result['max_towers'],a.get('towers',0))
        result['max_kill_points']=max(result['max_kill_points'],a.get('kill_points',0))
        result['max_wave']=max(result['max_wave'],a.get('wave',0))
        for native,field in [('hits','max_hits'),('misses','max_misses')]:
            if type(a.get(native)) is int:result[field]=max(result[field] or 0,a[native])
        if type(a.get('lives')) is int:
            result['min_lives']=a['lives'] if result['min_lives'] is None else min(result['min_lives'],a['lives'])
            result['last_lives']=a['lives']
        if a.get('towers',0)>b.get('towers',0):
            if result['first_placement_s'] is None:result['first_placement_s']=row['elapsed_s']
            if b.get('wave')==0:result['pre_wave_placement']=True
        if a.get('towers',0)<b.get('towers',0):
            if a.get('towers')==0 and a.get('gold')==180 and a.get('lives')==20:result['restarts_with_progress_loss']+=1
            elif a.get('gold',0)>b.get('gold',0):result['tower_removals_with_gold_refund']+=1
        for event in row.get('trace',{}).get('events',[]):
            call=event.get('tool_call',{});value=event.get('tool_result',{})
            query=''.join(str(call.get('args',{}).get('query','')).lower().split())
            if call.get('name')!='find_ui' or query not in {'start','startgame'} or value.get('status')!='unique':continue
            target=value.get('target',{});center=target.get('center');box=target.get('box')
            if not center or not box:continue
            result['unique_start_ui_results']+=1;point=None
            if action['tool']=='click':point=[action['params']['x'],action['params']['y']]
            elif action['tool']=='sequence':
                p=next((s for s in action['params']['steps'] if 'x' in s and s.get('buttons')),None)
                if p:point=[p['x'],p['y']]
            if point:
                result['start_center_clicked']+=math.dist(point,center)<=2
                result['start_box_clicked']+=box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3]
            result['start_confirmed_after_result']+=row['reading_before']['state']=='menu' and row['reading_after']['state'] in {'playing','terminal'}
    return result


def export(out,sets):
    out=Path(out);cases=[]
    for arm,rows in sets.items():
        for row in rows:
            if row['game'] not in {'general_tower_v2','general_target_v1'}:continue
            folder=out/f'{arm}-{row["game"]}-{row["seed"]}';stats=inspect_trace(lines(folder/'transitions.jsonl'))
            cases.append({'arm':arm,'game':row['game'],'seed':row['seed'],'started':row['started'],
                'raw_score':row.get('raw_score'),'repeated_steps':row.get('repeated_steps'),**stats})
    dump(out/'goal-behavior-analysis.json',{'cases':cases,'official_kaggle_score':False,
        'scope':'native readings + actually returned public UI geometry + actual executed coordinates'})
