"""Index complete screenshot/action shards; never extract or execute archive code.

Click/move candidates require the separate original Kaggle schema validator.
Raw actions, images and failures remain available with immutable provenance.
"""
import hashlib
import json
import math
from pathlib import PurePosixPath
import sqlite3
import struct
import tarfile
from collect import DATA, STATE, connect, atomic_json, stamp

SOURCE='gavinlaw/miniwob-qwen3vl4b-rollouts'

def coordinate_candidate(action, width, height):
    if not isinstance(action,dict) or action.get('action') not in ('left_click','right_click','mouse_move'):
        return None, 'unsupported_action'
    xy=action.get('coordinate')
    if not isinstance(xy,(list,tuple)) or len(xy)!=2:
        return None,'invalid_coordinate'
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1000 for v in xy):
        return None,'invalid_coordinate'
    if width<=0 or height<=0: return None,'invalid_dimensions'
    x=min(width-1,int(xy[0]*width/1000)); y=min(height-1,int(xy[1]*height/1000))
    params=dict(x=x,y=y)
    if action['action']=='right_click':params['button']='right'
    return dict(tool='move' if action['action']=='mouse_move' else 'click',params=params), 'candidate_needs_official_schema_validation'

def action_candidate(action,width,height):
    if isinstance(action,dict) and action.get('action')=='key':
        keys=action.get('keys')
        if isinstance(keys,list) and len(keys)==1 and isinstance(keys[0],str):
            return dict(tool='press_key',params=dict(key=keys[0])),'candidate_needs_official_schema_validation'
        return None,'unsupported_action'
    return coordinate_candidate(action,width,height)

def dimensions(archive, member):
    item=archive.getmember(member) if isinstance(member,str) else member
    if not item.isfile():raise ValueError('Screenshot is not a regular file')
    with archive.extractfile(item) as f: head=f.read(24)
    if head[:8]!=b'\x89PNG\r\n\x1a\n' or head[12:16]!=b'IHDR':raise ValueError('Invalid PNG header')
    return struct.unpack('>II',head[16:24])

def main():
    out=DATA/'processed/miniwob'; out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(str(out/'index.sqlite3')); db.execute('PRAGMA journal_mode=WAL'); db.execute('PRAGMA synchronous=FULL')
    db.executescript('''CREATE TABLE IF NOT EXISTS shards(path TEXT PRIMARY KEY,sha256 TEXT,episodes INTEGER,steps INTEGER,updated TEXT);
      CREATE TABLE IF NOT EXISTS episodes(id TEXT PRIMARY KEY,shard TEXT,member TEXT,task TEXT,goal TEXT,success INTEGER,terminated INTEGER,semantic_hash TEXT);
      CREATE TABLE IF NOT EXISTS steps(episode_id TEXT,step INTEGER,image_member TEXT,width INTEGER,height INTEGER,source_action TEXT,gga_candidate TEXT,compatibility TEXT,latency_s REAL,exec_error TEXT,PRIMARY KEY(episode_id,step));''')
    source=connect()
    rows=source.execute("SELECT * FROM files WHERE source=? AND status='complete' AND path LIKE '%.tar' ORDER BY path",(SOURCE,)).fetchall()
    for row in rows:
        old=db.execute('SELECT sha256 FROM shards WHERE path=?',(row['path'],)).fetchone()
        if old:
            if old[0]!=row['sha256']:raise ValueError('Indexed immutable shard changed')
            continue
        assert row['sha256']==row['expected_sha256']
        episodes=steps=0
        with db, tarfile.open(DATA/row['path']) as archive:
            members={m.name:m for m in archive.getmembers() if m.isfile()}
            for name,member in members.items():
                if not name.endswith('/episode.json'):continue
                if member.size>10_000_000:raise ValueError('Unexpected episode metadata size')
                with archive.extractfile(member) as f: ep=json.load(f)
                task=ep.get('task_type',ep.get('task')); records=ep.get('steps',[]); screenshots=ep.get('screenshots',[])
                eid=hashlib.sha256((row['sha256']+'\0'+name).encode()).hexdigest()
                semantic=hashlib.sha256(json.dumps({k:ep.get(k) for k in ('task_type','task','task_idx','goal','steps','screenshots','trusted')},sort_keys=True).encode()).hexdigest()
                goal=ep.get('goal')
                # Some tasks retain structured utterance/fields instead of text.
                if not isinstance(goal,(str,type(None))):goal=json.dumps(goal,ensure_ascii=False,sort_keys=True)
                if not isinstance(task,(str,type(None))):task=json.dumps(task,ensure_ascii=False,sort_keys=True)
                db.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?)',(eid,row['path'],name,task,goal,int(ep.get('trusted')==1),int(bool(ep.get('terminated'))),semantic))
                aligned=len(screenshots)==len(records)+1
                for i,record in enumerate(records):
                    action=record.get('action',record.get('arguments')); image=None; width=height=None; candidate=None; status='unverified_image_alignment'
                    if aligned:
                        image=str(PurePosixPath(name).parent/screenshots[i])
                        try:
                            width,height=dimensions(archive,members[image])
                            candidate,status=action_candidate(action,width,height)
                        except KeyError:
                            status='missing_source_screenshot'
                        except (ValueError,struct.error):
                            status='invalid_source_screenshot'
                    error=record.get('exec_error')
                    if error:
                        candidate=None; status='source_execution_error'
                    db.execute('INSERT INTO steps VALUES(?,?,?,?,?,?,?,?,?,?)',(eid,i,image,width,height,json.dumps(action),json.dumps(candidate) if candidate else None,status,record.get('latency_s'),json.dumps(error) if error else None))
                episodes+=1; steps+=len(records)
            db.execute('INSERT INTO shards VALUES(?,?,?,?,?)',(row['path'],row['sha256'],episodes,steps,stamp()))
        print(json.dumps(dict(indexed=row['path'],episodes=episodes,steps=steps)),flush=True)
    report=dict(updated_utc=stamp(),source=SOURCE,index=str(out/'index.sqlite3'),
        complete_shards_seen=len(rows),indexed_shards=db.execute('SELECT COUNT(*) FROM shards').fetchone()[0],
        episode_records=db.execute('SELECT COUNT(*) FROM episodes').fetchone()[0],
        distinct_episode_metadata=db.execute('SELECT COUNT(DISTINCT semantic_hash) FROM episodes').fetchone()[0],
        task_count=db.execute('SELECT COUNT(DISTINCT task) FROM episodes').fetchone()[0],
        success_episodes=db.execute('SELECT COUNT(*) FROM episodes WHERE success=1').fetchone()[0],
        action_records=db.execute('SELECT COUNT(*) FROM steps').fetchone()[0],
        compatibility=dict(db.execute('SELECT compatibility,COUNT(*) FROM steps GROUP BY compatibility').fetchall()),
        dimensions=[list(x) for x in db.execute('SELECT width,height,COUNT(*) FROM steps GROUP BY width,height')],
        limitations=['Not official Kaggle trajectories.','Successful and unsuccessful rollouts are retained separately.','See official_action_validation.json for separate schema validation; this is not gameplay or timing validation.','Metadata hashes do not detect all visual or task/seed duplicates.','No source-defined split was relabeled as official train.'])
    atomic_json(STATE/'miniwob_validation.json',report); print(json.dumps(report))
    db.close();source.close()

if __name__=='__main__':main()
