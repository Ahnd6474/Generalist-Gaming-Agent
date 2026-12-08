"""Restartable exhaustive file/content audit. Originals are never rewritten.

Each task is one immutable completed source file. All records/pixels are read;
exclusions and lossless text repairs are written as provenance-linked overlays.
No game/source code or unrestricted pickle is executed.
"""
import argparse
import atexit
import concurrent.futures
from collections import Counter, OrderedDict
import gzip
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sqlite3
import subprocess
import tarfile
import time
import traceback
import zipfile
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image, ImageFile
from collect import ROOT, DATA, STATE, atomic_json, connect, stamp

VERSION=1
AUDIT=DATA/'audit'
ImageFile.LOAD_TRUNCATED_IMAGES=False
ARRAY_SERVER=None

def close_array_server():
    global ARRAY_SERVER
    if ARRAY_SERVER:
        process,log=ARRAY_SERVER
        try:
            process.stdin.close();process.wait(timeout=5)
        except Exception:process.kill()
        log.close();ARRAY_SERVER=None

atexit.register(close_array_server)

def arrayrecord_stats(path):
    if os.environ.get('GGA_PORTABLE_AUDIT') == '1':
        from audit_arrayrecord import audit
        return audit(path, portable=True)
    global ARRAY_SERVER
    if ARRAY_SERVER is None or ARRAY_SERVER[0].poll() is not None:
        close_array_server()
        linux_root='/mnt/'+str(ROOT.drive)[0].lower()+str(ROOT)[2:].replace('\\','/')
        log=(STATE/('arrayrecord-'+str(os.getpid())+'.stderr.log')).open('a',encoding='utf-8')
        process=subprocess.Popen(['wsl','-d','Ubuntu','--',linux_root+'/.venv-audit-linux/bin/python',linux_root+'/scripts/audit_arrayrecord.py','--serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf-8')
        ARRAY_SERVER=(process,log)
    process=ARRAY_SERVER[0]
    linux_path='/mnt/'+str(path.drive)[0].lower()+str(path)[2:].replace('\\','/')
    process.stdin.write(json.dumps(dict(path=linux_path))+'\n');process.stdin.flush()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        try:line=executor.submit(process.stdout.readline).result(timeout=600)
        except concurrent.futures.TimeoutError:process.kill();raise ValueError('ArrayRecord reader timed out')
    if not line:raise ValueError('ArrayRecord reader exited; inspect worker stderr log')
    reply=json.loads(line)
    if not reply['ok']:raise ValueError(reply['error'])
    return reply['stats']

def strict_json(text):
    return json.loads(text,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Nonfinite JSON '+x)))

def repair_json_text(text):
    try:return strict_json(text),None
    except (ValueError,TypeError):pass
    if isinstance(text,str):
        cleaned=text.strip().lstrip('\ufeff')
        if cleaned.startswith('```') and cleaned.endswith('```'):
            cleaned='\n'.join(cleaned.splitlines()[1:-1]).strip()
        try:
            value=strict_json(cleaned)
            return value,json.dumps(value,ensure_ascii=False,separators=(',',':'))
        except (ValueError,TypeError):pass
    raise ValueError('JSON cannot be repaired without guessing content')

def safe_member(name):
    p=PurePosixPath(name.replace('\\','/'))
    return not(p.is_absolute() or '..' in p.parts or any(':' in s for s in p.parts))

class Scan:
    def __init__(self,row):
        self.row=row;self.stats=Counter();self.codes=Counter();self.cache=OrderedDict();self.last=0
        self.issue_path=AUDIT/'overlays'/(row['id']+'.jsonl.gz')
        self.issue_path.parent.mkdir(parents=True,exist_ok=True)
        self.temp=self.issue_path.with_suffix('.gz.part')
        self.output=gzip.open(self.temp,'wt',encoding='utf-8')
    def issue(self,record,code,field=None,replacement=None):
        self.codes[code]+=1
        item=dict(record=record,code=code,operation='replace_field' if replacement is not None else 'exclude',field=field)
        if replacement is not None:item['replacement']=replacement
        self.output.write(json.dumps(item,ensure_ascii=False)+'\n')
    def tick(self,phase):
        if os.environ.get('GGA_PIPELINE_STOP') and Path(os.environ['GGA_PIPELINE_STOP']).exists():
            raise AuditPaused('Stop requested')
        if time.monotonic()-self.last>10:
            atomic_json(AUDIT/'active'/(self.row['id']+'.json'),dict(path=self.row['path'],phase=phase,stats=dict(self.stats),updated_utc=stamp()))
            self.last=time.monotonic()
    def image(self,value,record,field,expected=None):
        raw=value.get('bytes') if isinstance(value,dict) else value
        if not raw:
            self.issue(record,'missing_image_bytes',field);return False
        digest=hashlib.sha256(raw).digest()
        if digest in self.cache:
            dims,error=self.cache[digest];self.cache.move_to_end(digest)
        else:
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load();dims=im.size
                    if im.width<1 or im.height<1:raise ValueError('Empty image')
                error=None;self.stats['image_decode_operations']+=1
            except Exception as e:dims=None;error=type(e).__name__+': '+str(e)[:180]
            self.cache[digest]=(dims,error)
            if len(self.cache)>8192:self.cache.popitem(last=False)
        self.stats['images_checked']+=1
        if error:self.issue(record,'image_decode_failed',field);return False
        if expected and tuple(dims)!=tuple(expected):self.issue(record,'unexpected_image_dimensions',field);return False
        return True
    def finish(self):
        self.output.close();os.replace(self.temp,self.issue_path)

def check_messages(row,s,idx):
    m=row.get('messages')
    if not isinstance(m,list) or not m or any(not isinstance(x,dict) or x.get('role') not in ('system','user','assistant','tool') or not isinstance(x.get('content'),str) for x in m):
        s.issue(idx,'invalid_messages','messages')

def audit_rows(batch,s,start):
    source=s.row['source']
    for offset,row in enumerate(batch.to_pylist()):
        idx=start+offset
        if source=='EpicPinkPenguin/procgen':
            s.image(row.get('observation'),idx,'observation',(64,64))
            a=row.get('action');r=row.get('reward')
            if isinstance(a,bool) or not isinstance(a,int) or not 0<=a<=14:s.issue(idx,'invalid_action','action')
            if not isinstance(r,(int,float)) or not math.isfinite(r):s.issue(idx,'nonfinite_reward','reward')
            for f in ('terminated','truncated'):
                if not isinstance(row.get(f),bool):s.issue(idx,'invalid_terminal_flag',f)
            s.stats['action_steps']+=1
        elif source=='jat-project/jat-dataset':
            actions=row.get('discrete_actions');rewards=row.get('rewards');obs=row.get('image_observations')
            if not isinstance(actions,list) or not actions:s.issue(idx,'empty_actions');continue
            n=len(actions)
            if not isinstance(obs,list) or len(obs)!=n or not isinstance(rewards,list) or len(rewards)!=n:s.issue(idx,'trajectory_length_mismatch')
            if any(not isinstance(a,int) or isinstance(a,bool) or not 0<=a<=17 for a in actions):s.issue(idx,'invalid_action','discrete_actions')
            if not isinstance(rewards,list) or any(r is None or not math.isfinite(r) for r in rewards):s.issue(idx,'nonfinite_reward','rewards')
            for j,img in enumerate(obs or []):s.image(img,idx,'image_observations['+str(j)+']')
            s.stats['action_steps']+=n
        elif source in ('asgaardlab/GameplayCaptions','Bingsu/Gameplay_Images'):
            s.image(row.get('image'),idx,'image')
            if source=='Bingsu/Gameplay_Images' and (not isinstance(row.get('label'),int) or not 0<=row['label']<10):s.issue(idx,'invalid_class_label','label')
        elif source=='taesiri/Gameplay-Walkthrough-QA':
            try:
                _,fixed=repair_json_text(row.get('json_content_str'))
                if fixed is not None:s.issue(idx,'json_wrapper_removed','json_content_str',fixed)
            except ValueError:s.issue(idx,'invalid_nested_json','json_content_str')
        elif source=='saital/browser-agent-phase1-sft-action-only':check_messages(row,s,idx)
        elif source=='yyyyyyjjjjzzz/competitive-game-dataset':
            for field in ('prompt','completion','action'):
                if row.get(field) is None:s.issue(idx,'missing_required_value',field)
        else:raise ValueError('No full row validator for '+source)
        s.stats['records']+=1
        s.tick('content')

def audit_babyai(batch,s,start):
    # Arrow vector operations validate every element without expanding 148-value
    # symbolic observations into billions of Python integers.
    cols={name:batch.column(i) for i,name in enumerate(batch.schema.names)}
    required=['text_observations','discrete_observations','discrete_actions','rewards']
    if not set(required)<=set(cols):raise ValueError('Missing BabyAI columns')
    lengths={name:pc.list_value_length(cols[name]).to_pylist() for name in required}
    for i in range(batch.num_rows):
        n=lengths['discrete_actions'][i]
        if n==0 and all(lengths[f][i]==0 for f in required):s.issue(start+i,'empty_episode')
        elif not n or any(lengths[f][i]!=n for f in required):s.issue(start+i,'trajectory_length_mismatch')
        s.stats['action_steps']+=n or 0
    for name in required:
        values=pc.list_flatten(cols[name])
        if values.null_count or cols[name].null_count:s.issue([start,start+batch.num_rows],'null_values',name)
        if name=='discrete_actions':
            bad=pc.or_(pc.less(values,0),pc.greater(values,6))
            if pc.any(bad).as_py():s.issue([start,start+batch.num_rows],'invalid_action',name)
        if name=='rewards' and not pc.all(pc.is_finite(values)).as_py():s.issue([start,start+batch.num_rows],'nonfinite_reward',name)
        if name=='discrete_observations':
            flat=pc.list_flatten(values)
            if flat.null_count:s.issue([start,start+batch.num_rows],'null_symbolic_observation',name)
    s.stats['records']+=batch.num_rows;s.tick('all_symbolic_values')

def audit_parquet(path,s):
    p=pq.ParquetFile(path);s.stats['expected_records']=p.metadata.num_rows
    baby='/babyai-' in s.row['path'];atari=s.row['source']=='jat-project/jat-dataset' and not baby
    for batch in p.iter_batches(batch_size=8 if baby else 1 if atari else 256,use_threads=False):
        batch.validate(full=True)
        start=s.stats['records']
        if baby:audit_babyai(batch,s,start)
        elif atari:
            # Avoid materializing an entire long episode's encoded images as
            # Python bytes/dicts in addition to the existing Arrow buffers.
            cols={name:batch.column(i) for i,name in enumerate(batch.schema.names)}
            for i in range(batch.num_rows):
                idx=start+i;actions=cols['discrete_actions'][i].as_py();rewards=cols['rewards'][i].as_py();obs=cols['image_observations'][i]
                n=len(actions or [])
                if not n:s.issue(idx,'empty_episode')
                if not obs.is_valid or len(obs)!=n or len(rewards or [])!=n:s.issue(idx,'trajectory_length_mismatch')
                if any(isinstance(a,bool) or not isinstance(a,int) or not 0<=a<=17 for a in (actions or [])):s.issue(idx,'invalid_action','discrete_actions')
                if any(r is None or not math.isfinite(r) for r in (rewards or [])):s.issue(idx,'nonfinite_reward','rewards')
                if obs.is_valid:
                    for j,img in enumerate(obs.values):
                        s.image(img.as_py(),idx,'image_observations['+str(j)+']')
                        if j%1024==0:s.tick('all_episode_images')
                s.stats['action_steps']+=n;s.stats['records']+=1
        else:audit_rows(batch,s,start)
    if s.stats['records']!=p.metadata.num_rows:raise ValueError('Parquet row count mismatch')

def audit_npz(path,s):
    with zipfile.ZipFile(path) as z:
        with z.open('frames.npy') as f:
            version=np.lib.format.read_magic(f)
            if version==(1,0):shape,order,dtype=np.lib.format.read_array_header_1_0(f)
            else:shape,order,dtype=np.lib.format.read_array_header_2_0(f)
            if len(shape)!=4 or shape[1:]!=(128,128,3) or dtype!=np.dtype('uint8'):raise ValueError('Unexpected native frame schema')
            size=0
            for block in iter(lambda:f.read(8*1024*1024),b''):size+=len(block);s.tick('raw_frame_pixels')
            if size!=math.prod(shape)*dtype.itemsize:raise ValueError('Raw frame length mismatch')
            s.stats['frames_checked']=shape[0]
        with np.load(path,allow_pickle=False) as d:
            n=shape[0];fields=['actions','rewards','ep_id','goal','terminal','action_vecs']
            data={k:d[k] for k in d.files if k!='frames'}
            if any(len(data[k])!=n for k in fields):raise ValueError('NPZ timestep lengths differ')
            actions=data['actions'];terminal=data['terminal'];ep=data['ep_id']
            bad=~np.isin(actions,[0,1,2,3,4,5,255]) | ~np.isfinite(data['rewards'])
            bad |= (actions==255)&~terminal
            if data['action_vecs'].shape!=(n,16):raise ValueError('Invalid action_vecs shape')
            bad |= ~np.isfinite(data['action_vecs']).all(axis=1)
            # The last frame and cross-episode transitions are never action targets.
            valid=~bad & (actions!=255) & ~terminal
            valid[:-1] &= ep[:-1]==ep[1:];valid[-1]=False
            for idx in np.flatnonzero(bad):s.issue(int(idx),'invalid_native_transition')
            out=AUDIT/'masks'/(s.row['id']+'.npz');out.parent.mkdir(parents=True,exist_ok=True)
            with out.with_suffix('.npz.part').open('wb') as f:np.savez_compressed(f,valid_transition=valid)
            os.replace(out.with_suffix('.npz.part'),out)
            s.stats.update(records=n,action_steps=int(valid.sum()),terminal_or_boundary_context=int((~valid&~bad).sum()))

def audit_tar(path,s):
    episodes=[];names=set()
    with tarfile.open(path,'r:') as t:
        for member in t:
            if not safe_member(member.name):s.issue(member.name,'unsafe_archive_path');continue
            if not member.isfile():
                if member.issym() or member.islnk():s.issue(member.name,'archive_link')
                continue
            if member.name in names:s.issue(member.name,'duplicate_archive_member')
            names.add(member.name)
            with t.extractfile(member) as f:
                if member.name.endswith('.png'):s.image(f.read(),member.name,'image')
                elif member.name.endswith('/episode.json'):
                    ep=strict_json(f.read());episodes.append((member.name,ep));s.stats['records']+=1
                else:
                    for _ in iter(lambda:f.read(1024*1024),b''):pass
            s.tick('all_tar_members')
    for name,ep in episodes:
        records=ep.get('steps',[]);screens=ep.get('screenshots',[]);s.stats['action_steps']+=len(records)
        if len(screens)!=len(records)+1:s.issue(name,'unverified_image_alignment')
        for i,screen in enumerate(screens):
            ref=str(PurePosixPath(name).parent/screen)
            if ref not in names:s.issue(name+'#screen='+str(i),'missing_source_screenshot')
        for i,rec in enumerate(records):
            if rec.get('exec_error'):s.issue(name+'#step='+str(i),'source_execution_error')

def audit_zip(path,s):
    with zipfile.ZipFile(path) as z:
        names=set()
        for m in z.infolist():
            if not safe_member(m.filename):s.issue(m.filename,'unsafe_archive_path')
            if m.filename in names:s.issue(m.filename,'duplicate_archive_member')
            names.add(m.filename)
            if m.is_dir():continue
            with z.open(m) as f:
                if Path(m.filename).suffix.lower() in ('.png','.jpg','.jpeg','.webp'):
                    s.image(f.read(),m.filename,'asset_image')
                else:
                    for _ in iter(lambda:f.read(4*1024*1024),b''):pass
            s.stats['archive_members']+=1;s.tick('zip_crc_and_assets')

def audit_jsonl(path,s):
    with path.open(encoding='utf-8-sig') as f:
        for idx,line in enumerate(f):
            if not line.strip():continue
            try:row=strict_json(line)
            except ValueError:s.issue(idx,'invalid_json_line');continue
            if s.row['source']=='playable/playable-05':check_messages(row,s,idx)
            if s.row['source']=='webxos/arachnid_RL':
                for key in ('state','next_state'):
                    try:val=strict_json(row[key]) if isinstance(row[key],str) else row[key];assert isinstance(val,dict)
                    except (ValueError,KeyError,AssertionError):s.issue(idx,'invalid_state',key)
                if not isinstance(row.get('done'),bool):s.issue(idx,'invalid_terminal_flag','done')
                if not isinstance(row.get('reward'),(int,float)) or not math.isfinite(row['reward']):s.issue(idx,'nonfinite_reward')
                if row.get('action') not in ['down','left','none','right','up']:s.issue(idx,'invalid_action')
            s.stats['records']+=1;s.tick('jsonl')

class AuditPaused(Exception):
    pass


def audit_one(row):
    s=Scan(row);path=DATA/row['path'];result=dict(id=row['id'],path=row['path'],source=row['source'],split=row.get('split'),purpose=row.get('purpose'),version=VERSION)
    try:
        before=path.stat();result.update(size=before.st_size,mtime_ns=before.st_mtime_ns);digest=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block);s.stats['bytes_hashed']+=len(block);s.tick('sha256')
        result['sha256']=digest.hexdigest()
        expected=row.get('expected_sha256') or row.get('sha256')
        if expected and expected!=result['sha256']:raise ValueError('SHA256_MISMATCH')
        if before.st_size!=row['bytes']:raise ValueError('SIZE_MISMATCH')
        suffix=path.suffix.lower()
        if suffix=='.parquet':audit_parquet(path,s)
        elif suffix=='.npz':audit_npz(path,s)
        elif suffix=='.tar':audit_tar(path,s)
        elif suffix=='.zip':audit_zip(path,s)
        elif suffix=='.json':strict_json(path.read_text(encoding='utf-8-sig'));s.stats['records']=1
        elif suffix=='.jsonl':audit_jsonl(path,s)
        elif suffix=='.arrow':
            with pa.memory_map(str(path),'r') as f:
                try:reader=pa.ipc.open_stream(f);batches=iter(reader)
                except pa.ArrowInvalid:f.seek(0);reader=pa.ipc.open_file(f);batches=(reader.get_batch(i) for i in range(reader.num_record_batches))
                for b in batches:
                    b.validate(full=True);audit_rows(b,s,s.stats['records'])
        elif suffix=='.array_record':
            s.stats.update(arrayrecord_stats(path))
        elif suffix in ('.md','.txt','.html',''):
            path.read_text(encoding='utf-8-sig')
        else:raise ValueError('UNSUPPORTED_FORMAT '+suffix)
        after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Source changed during audit')
        result.update(status='pass' if not s.codes else 'filtered',size=after.st_size,mtime_ns=after.st_mtime_ns)
    except AuditPaused:
        result.update(status='paused')
    except Exception as exc:
        result.update(status='error',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc()[-4000:])
    finally:s.finish()
    result.update(stats=dict(s.stats),issues=dict(s.codes),overlay=str(s.issue_path.relative_to(DATA)),finished_utc=stamp(),official_compatible=False)
    atomic_json(AUDIT/'results'/(row['id']+'.json'),result)
    gc.collect();pa.default_memory_pool().release_unused()
    active=AUDIT/'active'/(row['id']+'.json')
    if active.exists():active.unlink()
    return result

def snapshot():
    c=connect();rows=[dict(r) for r in c.execute("SELECT * FROM files WHERE status='complete'")];c.close()
    for path in (DATA/'official').glob('*.zip'):
        rel=path.relative_to(DATA).as_posix();rows.append(dict(id=hashlib.sha256(rel.encode()).hexdigest(),path=rel,source='kaggle-official',bytes=path.stat().st_size,split='public',purpose='official_game_environment'))
    return rows

def current_result(row):
    """A checkpoint is reusable only for the exact local file/version audited."""
    p=AUDIT/'results'/(row['id']+'.json')
    if not p.exists():return None
    result=json.loads(p.read_text(encoding='utf-8'))
    if result.get('status')=='paused':return None
    try:st=(DATA/row['path']).stat()
    except FileNotFoundError:return None
    if result.get('version')!=VERSION or result.get('size')!=st.st_size or result.get('mtime_ns')!=st.st_mtime_ns:return None
    return result

def build_report(rows,running=False):
    results=[];pending=[];counts=Counter();stats=Counter();issues=Counter()
    for row in rows:
        r=current_result(row)
        if r is None:pending.append(row['path']);continue
        results.append(r);counts[r['status']]+=1
        normalized=dict(r['stats'])
        if 'unique_images_decoded' in normalized:normalized['image_decode_operations']=normalized.pop('unique_images_decoded')
        stats.update(normalized);issues.update(r['issues'])
    report=dict(updated_utc=stamp(),running=running,snapshot_files=len(rows),snapshot_bytes=sum(r['bytes'] for r in rows),
        finished_files=len(results),pending_files=len(pending),status_counts=dict(counts),stats=dict(stats),issue_counts=dict(issues),
        errors=[dict(path=r['path'],error=r.get('error')) for r in results if r['status']=='error'],
        scope='Every source byte and structured training record; every training image fully decoded; ZIP CRC and PNG/JPEG/WebP environment assets checked. Other environment media receive container integrity checks only. No game execution or universal GGA semantics.',
        pending_paths=pending,results_directory=str(AUDIT/'results'))
    atomic_json(AUDIT/'report.json',report)
    return report

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);parser.add_argument('--refresh',action='store_true');parser.add_argument('--retry-errors',action='store_true');parser.add_argument('--force',action='store_true');args=parser.parse_args()
    AUDIT.mkdir(parents=True,exist_ok=True);snap=AUDIT/'snapshot.json'
    if not snap.exists() or args.refresh:atomic_json(snap,dict(created_utc=stamp(),files=snapshot()))
    rows=json.loads(snap.read_text(encoding='utf-8'))['files'];todo=[]
    # Old activity files are only progress hints, never completion markers.
    for active in (AUDIT/'active').glob('*.json'):active.unlink()
    for r in rows:
        previous=current_result(r)
        if previous and not args.force and not(args.retry_errors and previous['status']=='error'):continue
        todo.append(r)
    # Fast files first; large files remain individually resumable.
    todo.sort(key=lambda r:(r['bytes']>100_000_000,r['bytes']))
    print(json.dumps(dict(snapshot=len(rows),remaining=len(todo))),flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        remaining=iter(todo);futures={};last=time.monotonic();exhausted=False
        while True:
            stopping=os.environ.get('GGA_PIPELINE_STOP') and Path(os.environ['GGA_PIPELINE_STOP']).exists()
            while not stopping and not exhausted and len(futures)<args.workers:
                try:row=next(remaining)
                except StopIteration:exhausted=True;break
                futures[pool.submit(audit_one,row)]=row
            if not futures:break
            done,_=concurrent.futures.wait(futures,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                row=futures.pop(f)
                try:r=f.result();print(json.dumps(dict(path=r['path'],status=r['status'],issues=r['issues'])),flush=True)
                except Exception as e:print(json.dumps(dict(worker_error=str(e),path=row['path'])),flush=True)
            if time.monotonic()-last>=10:build_report(rows,True);last=time.monotonic()
    report=build_report(rows,False);print(json.dumps({k:v for k,v in report.items() if k not in ['pending_paths','errors']}),flush=True)
    if report['pending_files']:raise SystemExit(2)
    if report['errors']:raise SystemExit(1)

if __name__=='__main__':main()
