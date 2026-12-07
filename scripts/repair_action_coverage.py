"""Fill lossless right-click and single-key mappings in the existing index.

Chords, text insertion, drag origins, scrolling pointer position and unknown
durations remain unmapped; source timing is not claimed to match GGA.
"""
import json
import sqlite3
from index_miniwob import action_candidate
from collect import DATA,atomic_json,stamp

def main():
    db=sqlite3.connect(DATA/'processed/miniwob/index.sqlite3')
    candidates=db.execute("SELECT episode_id,step,source_action,width,height FROM steps WHERE compatibility='unsupported_action' AND json_extract(source_action,'$.action') IN ('right_click','key')").fetchall()
    mapped=0
    with db:
        for eid,step,raw,w,h in candidates:
            action,status=action_candidate(json.loads(raw),w,h)
            if action is not None:
                db.execute('UPDATE steps SET gga_candidate=?,compatibility=? WHERE episode_id=? AND step=?',(json.dumps(action),status,eid,step));mapped+=1
    db.close();result=dict(updated_utc=stamp(),new_mappings=mapped,note='Requires original protocol.validate before publication; raw action and native timing preserved.')
    atomic_json(DATA/'audit/action_mapping_repairs.json',result);print(json.dumps(result))

if __name__=='__main__':main()
