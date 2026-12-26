"""Server-free local play recording and lossless raw -> draft SFT conversion.

This module does not score, review, filter for success, or run dataset audits.
Raw events and frames remain available for a later batch audit.
"""
from __future__ import annotations
import asyncio
import base64
from contextlib import suppress
from datetime import datetime,timezone
import hashlib
import io
import json
import mimetypes
import os
from pathlib import Path
import queue
import shutil
import time
from urllib.parse import quote,unquote,urlsplit
import uuid
import zipfile

from human_play.paths import configure_runtime
from human_play.pause import PlayClock,DETECT_SCRIPT,patch_pause_source
configure_runtime()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(path)


EVENT_SCRIPT=r'''(() => {
 const keys=new Map();let pointer=null,buttons=0,seq=-1,raf=0,lastMove=0;
 let recorderPaused=false,pauseVersion=0,inputSeq=0,lastInput=null,lastInfo=null;
 const controlKeys=new Set();
 let sceneAt=-Infinity,scene=null;
 const publicScene=()=>{
   if(performance.now()-sceneAt<500)return scene;
   sceneAt=performance.now();const texts=[];
   for(const e of document.querySelectorAll('h1,h2,h3,button,[role="button"],output,.stat>*,.hud')){
     if(texts.length>=80)break;
     const r=e.getBoundingClientRect(),s=getComputedStyle(e);
     if(!r.width||!r.height||r.bottom<0||r.right<0||r.top>innerHeight||r.left>innerWidth
        ||s.visibility==='hidden'||s.display==='none')continue;
     const text=(e.innerText||e.getAttribute('aria-label')||'').trim().slice(0,160);
     if(text)texts.push({text,score:1,box:[r.left*devicePixelRatio,r.top*devicePixelRatio,
       r.right*devicePixelRatio,r.bottom*devicePixelRatio]});
   }
   return scene={performance_ms:performance.now(),texts};
 };
 const tick=()=>{raf++;requestAnimationFrame(tick)};requestAnimationFrame(tick);
 const held=()=>({keys:[...keys.values()],buttons:[...(buttons&1?['left']:[]),...(buttons&2?['right']:[]),...(buttons&4?['middle']:[])],pointer,
   viewport:{width:innerWidth,height:innerHeight},device_pixel_ratio:devicePixelRatio,scroll:{x:scrollX,y:scrollY}});
 window.__humanPublish=(s)=>{seq=s};
 const pauseControl=e=>(e.composedPath?.()||[]).some(n=>n?.id&&/^(pause|pausebtn|pausebutton|pause-button|btnpause|resumebtn)$/i.test(n.id));
 const reportPause=()=>{
   const info=window.__humanDetectPause();
   if(lastInfo===null||recorderPaused!==info.paused){
     recorderPaused=info.paused;pauseVersion++;
     const trigger=lastInput&&performance.now()-lastInput.at<1000?lastInput:null;
     if(trigger?.code)controlKeys.add(trigger.code);
     window.__humanInput({kind:'pause_state',view_seq:seq,raf,performance_ms:performance.now(),
       paused:recorderPaused,pause_version:pauseVersion,supported:info.supported,reasons:info.reasons,
       trigger_input_seq:trigger?.id,...held()}).catch(()=>{});
   }
   lastInfo=info;return info;
 };
 window.__humanState=()=>({published_seq:seq,raf,performance_ms:performance.now(),
   ...held(),game_paused:recorderPaused,pause_version:pauseVersion,pause_supported:lastInfo?.supported||false,
   public_scene:publicScene()});
 const emit=(kind,e,extra={})=>{
   const id=++inputSeq;
   if(['keydown','pointerdown','pointerup','blur'].includes(kind))lastInput={id,code:extra.code,at:performance.now()};
   reportPause();
   const control=pauseControl(e)||controlKeys.has(extra.code);
   const target=(e.composedPath?.()||[]).find(n=>n?.tagName==='BUTTON'||n?.getAttribute?.('role')==='button');
   if(!recorderPaused||control)window.__humanInput({kind,input_seq:id,view_seq:seq,raf,
      performance_ms:performance.now(),trusted:e.isTrusted,recorder_control:control,
      during_pause:recorderPaused,target_ui:target?{text:(target.innerText||target.getAttribute('aria-label')||'').trim().slice(0,120),id:target.id,disabled:!!target.disabled}:null,
      ...held(),...extra}).catch(()=>{});
   if(kind==='keyup')controlKeys.delete(extra.code);
   queueMicrotask(reportPause);
 };
 addEventListener('keydown',e=>{
   if(e.code==='F8'){e.preventDefault();e.stopImmediatePropagation();window.__humanStop();return}
   const key=e.key===' '?'Space':e.key;if(!keys.has(e.code))keys.set(e.code,key);
   emit('keydown',e,{key,code:e.code,repeat:e.repeat});
 },true);
 addEventListener('keyup',e=>{if(e.code==='F8')return;const key=keys.get(e.code)||(e.key===' '?'Space':e.key);keys.delete(e.code);emit('keyup',e,{key,code:e.code})},true);
 const pointed=(kind,e)=>{pointer=[Math.round(e.clientX),Math.round(e.clientY)];buttons=e.buttons;emit(kind,e,{button:e.button})};
 addEventListener('pointerdown',e=>pointed('pointerdown',e),true);
 addEventListener('pointerup',e=>pointed('pointerup',e),true);
 addEventListener('pointermove',e=>{pointer=[Math.round(e.clientX),Math.round(e.clientY)];buttons=e.buttons;
   if(performance.now()-lastMove>=33){lastMove=performance.now();emit('pointermove',e)}},true);
 addEventListener('wheel',e=>emit('wheel',e,{dx:e.deltaX,dy:e.deltaY,delta_mode:e.deltaMode}),{capture:true,passive:true});
 addEventListener('blur',e=>{keys.clear();buttons=0;emit('blur',e)},true);
 addEventListener('resize',e=>emit('resize',e),true);
 addEventListener('click',e=>{
   if((e.composedPath?.()||[]).some(n=>n?.tagName==='BUTTON'||n?.getAttribute?.('role')==='button'))emit('ui_action',e);
   queueMicrotask(reportPause);
 },true);
 reportPause();setInterval(reportPause,25);
})();'''


class FrameStream:
    """Passively receive compositor frames; never issue screenshot/resize calls."""
    def __init__(self,cdp):
        self.cdp=cdp;self.frames=asyncio.Queue(maxsize=1);self.closed=False
        self.listener=self.receive

    async def receive(self,event):
        try:
            if not self.closed:
                if self.frames.full():self.frames.get_nowait()
                self.frames.put_nowait(event)
        finally:
            # Ack every delivered frame, including ones not selected for disk.
            # Disk/metadata work therefore cannot stall the browser's stream.
            with suppress(Exception):await self.cdp.send('Page.screencastFrameAck',{'sessionId':event['sessionId']})

    async def start(self):
        self.cdp.on('Page.screencastFrame',self.listener)
        await self.cdp.send('Page.startScreencast',{'format':'jpeg','quality':85,'everyNthFrame':1})

    def discard(self):
        while not self.frames.empty():self.frames.get_nowait()

    async def next(self,timeout=.25):
        from PIL import Image
        frame=await asyncio.wait_for(self.frames.get(),timeout)
        jpeg=base64.b64decode(frame['data'])
        with Image.open(io.BytesIO(jpeg)) as image:size=list(image.size)
        return jpeg,size,frame.get('metadata',{})

    async def close(self):
        self.closed=True
        self.cdp.remove_listener('Page.screencastFrame',self.listener)
        with suppress(Exception):await self.cdp.send('Page.stopScreencast')


async def record_play(game,folder,*,seed,seconds,fps,stop,notes,update=lambda value:None,
                      headless=False,on_ready=None,source='human-native-window'):
    """Use Playwright request interception for local files: no HTTP server.

    Normal game RAF/time is preserved. Only this isolated game window is saved;
    the user's other apps, browser profiles, microphone and desktop are untouched.
    """
    from playwright.async_api import async_playwright
    from gga.browser import _seed_script,chromium_args,chromium_env
    folder=Path(folder);(folder/'images').mkdir(parents=True,exist_ok=False)
    meta={'schema':'gga-human-play-raw-v1','id':folder.name,'game':game.spec.id,'seed':seed,
          'created_at':datetime.now(timezone.utc).isoformat(),'status':'recording','source':source,
          'viewport':list(game.spec.viewport),'description':game.spec.description,'controls':game.spec.controls,
          'nominal_game_viewport':list(game.spec.viewport),'viewport_mode':'fixed-test' if headless else 'native-resizable',
          'capture_coordinates':'DOM inputs in CSS pixels; each frame stores viewport and captured pixel dimensions',
          'capture_method':'passive-cdp-screencast; no repeated screenshot commands',
          'game_provenance':game.provenance,'seconds_limit':seconds,'capture_fps':fps,
          'clock':'native real-time RAF; no simulated model-call delay','network_server':False,
          'data_audit_performed':False,'goal':''}
    meta['pause_sync']='native pause signals + public pause UI; paused time excluded from limit'
    if hasattr(notes,'initial_goal'):meta['goal']=notes.initial_goal[:300]
    write_json(folder/'session.json',meta)
    event_count=0;frame_count=0;latest=-1;errors=[];failure=None;clock=None;stream=None;pause_version=0
    events=(folder/'events.jsonl').open('a',encoding='utf-8')
    frames=(folder/'frames.jsonl').open('a',encoding='utf-8')
    def event(value):
        nonlocal event_count,pause_version
        now=time.monotonic()
        if value.get('kind')=='pause_state' and clock is not None:
            meta['pause_detection_supported']=bool(value.get('supported'))
            changed=clock.set_paused(bool(value['paused']),now)
            if changed:
                pause_version+=1
                if stream is not None:stream.discard()
                meta.update(status='paused' if clock.paused else 'recording',active_elapsed_s=clock.elapsed(now),
                    paused_seconds=clock.paused_seconds(now))
                write_json(folder/'session.json',meta)
        row={**value,'event_id':event_count,'wall_ns':time.time_ns(),
             'active_elapsed_s':clock.elapsed(now) if clock else 0.,
             'active_segment':clock.segment if clock else 0,
             'recorder_paused':clock.paused if clock else False}
        events.write(json.dumps(row,ensure_ascii=False)+'\n');events.flush();event_count+=1
    def progress():
        active=clock.elapsed()
        update({'status':'paused' if clock.paused else 'recording','folder':str(folder),'frames':frame_count,
            'events':event_count,'seq':latest,'elapsed_s':active,'remaining_s':max(0,seconds-active),
            'paused_s':clock.paused_seconds()})
    asset_root=game.spec.asset_root.resolve()
    try:
        async with async_playwright() as pw:
            args=chromium_args(headless)
            if not headless:args=[*args,'--start-maximized']
            launch={'headless':headless,'args':args,'env':chromium_env(args)}
            if not headless and not Path(pw.chromium.executable_path).is_file():
                candidates=[('msedge',Path(os.environ.get('PROGRAMFILES(X86)','C:/Program Files (x86)'))/'Microsoft/Edge/Application/msedge.exe'),
                    ('chrome',Path(os.environ.get('PROGRAMFILES','C:/Program Files'))/'Google/Chrome/Application/chrome.exe')]
                channel=next((name for name,path in candidates if path.is_file()),None)
                if channel:launch['channel']=channel
            browser=await pw.chromium.launch(**launch)
            context_options={'locale':'en-US','timezone_id':'UTC','service_workers':'block'}
            if headless:
                context_options.update(viewport={'width':game.spec.viewport[0],'height':game.spec.viewport[1]},device_scale_factor=1)
            else:context_options['no_viewport']=True
            context=await browser.new_context(**context_options)
            async def local_asset(route):
                url=urlsplit(route.request.url)
                if url.hostname!='gga.local':await route.abort();return
                path=(asset_root/unquote(url.path).lstrip('/')).resolve()
                if not path.is_relative_to(asset_root) or not path.is_file():await route.abort();return
                mime=mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
                if path.suffix in {'.js','.mjs'}:mime='text/javascript'
                if path==game.spec.entry_path.resolve():
                    original=path.read_text(encoding='utf-8')
                    await route.fulfill(body=patch_pause_source(game.spec.id,original),content_type=mime)
                else:await route.fulfill(path=str(path),content_type=mime)
            await context.route('**/*',local_asset)
            await context.add_init_script(_seed_script(seed))
            page=await context.new_page()
            page.on('pageerror',lambda error:errors.append(str(error)[:500]))
            await page.goto('https://gga.local/'+quote(game.spec.entry,safe='/'),wait_until='load',timeout=60000)
            # No native reward is read. Imported viewport fixes can still run.
            if game.init_script:
                try:
                    await page.evaluate(game.init_script)
                    await page.evaluate("() => { if(typeof __trainingFixViewport==='function')__trainingFixViewport(); }")
                except Exception as error:errors.append('initialization: '+str(error)[:300])
            # Human play uses the original responsive page CSS, including its
            # scrollbars. Training's fixed viewport/overflow rules do not apply.
            await page.expose_binding('__humanInput',lambda binding,value:event(value))
            await page.expose_binding('__humanStop',lambda binding:stop.set())
            await page.evaluate(DETECT_SCRIPT,game.spec.id)
            clock=PlayClock()
            await page.evaluate(EVENT_SCRIPT)
            actual=await page.evaluate('({width:innerWidth,height:innerHeight,device_pixel_ratio:devicePixelRatio})')
            meta.update(viewport=[actual['width'],actual['height']],initial_device_pixel_ratio=actual['device_pixel_ratio'])
            write_json(folder/'session.json',meta)
            cdp=await context.new_cdp_session(page)
            stream=FrameStream(cdp);await stream.start()
            await page.bring_to_front()
            start=time.monotonic();next_frame=start
            progress()
            # on_ready is used only by the isolated automated plumbing test.
            task=asyncio.create_task(on_ready(page)) if on_ready else None
            while not stop.is_set() and not page.is_closed() and clock.elapsed()<seconds:
                try:
                    while True:
                        note=notes.get_nowait();event({'kind':'note','text':str(note['text'])[:300],
                            'view_seq':note.get('view_seq',latest),'created_wall_ns':note.get('wall_ns',time.time_ns())})
                except queue.Empty:pass
                if clock.paused:
                    stream.discard();progress();await asyncio.sleep(.05);next_frame=time.monotonic();continue
                version=pause_version
                before=await page.evaluate('window.__humanState()')
                try:jpeg,image_size,frame_metadata=await stream.next()
                except asyncio.TimeoutError:
                    progress()
                    continue
                after=await page.evaluate('window.__humanState()')
                if clock.paused or version!=pause_version:continue
                relative=f'images/{frame_count:07d}.jpg';(folder/relative).write_bytes(jpeg)
                row={'seq':frame_count,'image':relative,'capture_before':before,'capture_after':after,
                     'image_size':image_size,
                     'compositor_metadata':frame_metadata,
                     'active_elapsed_s':clock.elapsed(),'active_segment':clock.segment,
                     'elapsed_wall_s':time.monotonic()-start,'wall_ns':time.time_ns()}
                frames.write(json.dumps(row,ensure_ascii=False)+'\n');frames.flush()
                latest=frame_count;await page.evaluate('(seq)=>window.__humanPublish(seq)',latest);frame_count+=1
                progress()
                next_frame=max(next_frame+1/fps,time.monotonic())
                await asyncio.sleep(max(0,next_frame-time.monotonic()))
            clock.stop()
            if task:await task
            # Notes already submitted before stop are preserved too.
            try:
                while True:
                    note=notes.get_nowait();event({'kind':'note','text':str(note['text'])[:300],
                        'view_seq':note.get('view_seq',latest),'created_wall_ns':note.get('wall_ns',time.time_ns())})
            except queue.Empty:pass
            await stream.close()
            await browser.close()
    except Exception as error:
        # Closing the game window is a normal way for a human to stop.
        if not frame_count:failure=type(error).__name__+': '+str(error)[:600]
        else:errors.append(type(error).__name__+': '+str(error)[:300])
    finally:
        if clock and clock.ended is None:clock.stop()
        events.close();frames.close()
        meta.update(status='error' if failure else 'complete',frames=frame_count,events=event_count,
            error=failure,runtime_messages=errors,finished_at=datetime.now(timezone.utc).isoformat())
        if clock:
            meta.update(active_elapsed_s=clock.elapsed(),paused_seconds=clock.paused_seconds(),
                        wall_elapsed_s=clock.ended-clock.started,stopped_while_paused=clock.paused)
        write_json(folder/'session.json',meta)
        update({'status':meta['status'],'folder':str(folder),'frames':frame_count,'events':event_count,'error':failure})
    return meta


def convert_plays(sessions,destination,*,make_zip=True,annotations=None):
    """Map every representable input to draft rows, with no quality screening."""
    from gga.protocol import normalize_key
    from human_play.episodes import load_index,locate,trajectory_chunks
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=False)
    rows=[];unmapped=[];sources=[];controls=[];episodes=[];situations=[];episode_boundaries=[]
    for raw in sessions:
        folder=Path(raw).resolve();meta=json.loads((folder/'session.json').read_text(encoding='utf-8'))
        frame_rows=[json.loads(s) for s in (folder/'frames.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
        by_seq={r['seq']:r for r in frame_rows}
        event_rows=[json.loads(s) for s in (folder/'events.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
        index_data=load_index(folder,meta,frame_rows,event_rows,annotations)
        def copy_frame(frame):
            relative=f'images/{meta["id"]}/{Path(frame["image"]).name}'
            source=(folder/frame['image']).resolve()
            if not source.is_relative_to(folder):raise ValueError('raw image path escapes its session')
            target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copyfile(source,target)
            return relative
        for situation in index_data['situations']:
            situation['observation_image']=copy_frame(by_seq[situation['observation_frame']])
            situation['outcome_image']=copy_frame(by_seq[situation['outcome_frame']])
        for episode in index_data['episodes']:
            if 'outcome_evidence_frame' in episode:
                episode['outcome_image']=copy_frame(by_seq[episode['outcome_evidence_frame']])
        episodes.extend(index_data['episodes']);situations.extend(index_data['situations'])
        episode_boundaries.extend({'source_recording':meta['id'],**b} for b in index_data['boundaries'])
        positions={f['seq']:locate(index_data,f['seq']) for f in frame_rows}
        boundary_ids={e['trigger_input_seq'] for e in event_rows if e.get('kind')=='pause_state' and e.get('trigger_input_seq') is not None}
        def recorder_control(e):
            return (e.get('kind')=='pause_state' or e.get('recorder_control') is True
                or (e.get('input_seq') is not None and e['input_seq'] in boundary_ids)
                or (e.get('recorder_paused') is True and e.get('kind')!='note'))
        sources.append({'id':meta['id'],'path':str(folder),'game':meta['game'],'source':meta['source']})
        for index,e in enumerate(event_rows):
            if recorder_control(e):
                controls.append({'source_episode':meta['id'],'raw_event':e});continue
            f=by_seq.get(e.get('view_seq'))
            if not f or e['kind'] not in {'keydown','keyup','pointerdown','pointerup','pointermove','wheel','note','blur'}:
                unmapped.append({'source_episode':meta['id'],'raw_event':e,'conversion_note':'no preceding captured frame or no action mapping'});continue
            episode,situation=positions[f['seq']]
            uncertain=any(b['confidence']=='provisional' and b['uncertainty_frames'][0]<=f['seq']<=b['uncertainty_frames'][1]
                for b in index_data['boundaries'])
            relative=copy_frame(f)
            size=f.get('image_size',meta['viewport'])
            css=f['capture_after'].get('viewport',{'width':meta['viewport'][0],'height':meta['viewport'][1]})
            sx,sy=size[0]/css['width'],size[1]/css['height']
            if e['kind']=='note':
                target={'op':'tool','name':'notes','args':{'key':'human_note','value':e['text'][:300]}}
            elif e['kind']=='wheel':
                target={'op':'tool','name':'scroll','args':{'dx':round(e.get('dx',0)),'dy':round(e.get('dy',0))}}
            else:
                step={'keys':[normalize_key(k) for k in e.get('keys',[])],'buttons':e.get('buttons',[])}
                if e.get('pointer') is not None:step.update(x=round(e['pointer'][0]*sx),y=round(e['pointer'][1]*sy))
                if 'active_elapsed_s' in e:
                    future=next((n for n in event_rows[index+1:] if n.get('active_segment')==e.get('active_segment')
                        and 'active_elapsed_s' in n and ('performance_ms' in n or n.get('kind')=='pause_state')),None)
                    delta=(future['active_elapsed_s']-e['active_elapsed_s'])*1000 if future else 100
                else:
                    future=next((n for n in event_rows[index+1:] if 'performance_ms' in n and not recorder_control(n)),None)
                    delta=future['performance_ms']-e.get('performance_ms',0) if future else 100
                # Use only this episode's next event for timing. At an inferred
                # reset keep the normal short fallback instead of a new run's
                # timing; the raw interval remains available for later audit.
                if future and future.get('view_seq') in positions:
                    future_episode,_=positions[future['view_seq']]
                    if future_episode['id']!=episode['id']:delta=100
                duration=max(50,min(1000,round(delta)))
                step['duration_ms']=duration
                steps=[step]
                if step['keys'] or step['buttons']:steps.append({'keys':[],'buttons':[],'duration_ms':0})
                target={'op':'tool','name':'sequence','args':{'steps':steps}}
            held={k:f['capture_after'].get(k,[]) for k in ['keys','buttons','pointer']}
            if held.get('pointer'):held['pointer']=[round(held['pointer'][0]*sx),round(held['pointer'][1]*sy)]
            state={'game':{'description':meta['description'],'controls':meta['controls'],
                           'width':size[0],'height':size[1]},
                   'frame':f['capture_after']['raf'],'elapsed_s':f.get('active_elapsed_s',f['elapsed_wall_s']),
                   'held':held,'memory':meta.get('goal','')}
            identity=hashlib.sha256((meta['id']+':'+str(e['event_id'])).encode()).hexdigest()
            rows.append({'id':identity,'game':meta['game'],'seed':meta['seed'],'role':'main','split':'train',
                'kind':'human_written_note' if e['kind']=='note' else 'human_native_input','messages':[{'role':'user','content':[
                    {'type':'text','text':json.dumps(state,ensure_ascii=False)},{'type':'image','path':relative}]}],
                'target':target,'native_event_verified':False,'ppo_eligible':False,
                'source_recording':meta['id'],'source_episode':episode['id'],'split_group':meta['id'],'situation_id':situation['id'],
                'episode_boundary_uncertain':uncertain,
                'situation_phase':situation['phase'],'active_segment':e.get('active_segment',f.get('active_segment',0)),
                'active_elapsed_s':e.get('active_elapsed_s',f.get('active_elapsed_s',f['elapsed_wall_s'])),
                'source_event':e['event_id'],'source_view_seq':e['view_seq'],
                'source_actor':meta['source'],'sft_weight':1.,'audit_status':'deferred',
                'supervision':{'kind':'human-play-draft','raw_event_kind':e['kind'],
                    'input_observed_in_browser':e.get('trusted'),'native_game_effect_verified':False,
                    'mapped_note_not_an_executed_agent_tool':e['kind']=='note'}})
    # Situation views reference original actions and before/after screens. The
    # future result is metadata only; trajectory prompts contain past/current
    # observations and the actual human action targets, never future labels.
    rows_by_situation={}
    for row in rows:rows_by_situation.setdefault(row['situation_id'],[]).append(row)
    for situation in situations:
        selected=rows_by_situation.get(situation['id'],[])
        situation['source_rows']=[r['id'] for r in selected]
        situation['source_events']=[r['source_event'] for r in selected]
        situation['action_kinds']=sorted({r['supervision']['raw_event_kind'] for r in selected})
        kinds=set(situation['action_kinds'])
        if situation['phase'] in {'menu','result_success','result_failure','result_end'}:
            situation['interaction_type']=situation['phase']+'_interaction' if selected else situation['phase']+'_observation'
        elif {'keydown','keyup'}&kinds and {'pointerdown','pointerup','pointermove'}&kinds:situation['interaction_type']='mixed_control'
        elif {'keydown','keyup'}&kinds:situation['interaction_type']='keyboard_control'
        elif {'pointerdown','pointerup'}&kinds:situation['interaction_type']='pointer_interaction'
        elif selected:situation['interaction_type']='other_observed_input'
        else:situation['interaction_type']='observation_only'
    for name,values in [('train.jsonl',rows),('unmapped-events.jsonl',unmapped),('recording-controls.jsonl',controls),
                        ('episodes.jsonl',episodes),('situations.jsonl',situations),('episode-boundaries.jsonl',episode_boundaries),
                        ('trajectory-chunks.jsonl',trajectory_chunks(rows))]:
        (destination/name).write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values),encoding='utf-8')
    files={p.relative_to(destination).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(destination.rglob('*')) if p.is_file()}
    manifest={'schema':'gga-rendered-sft-v2','rows':len(rows),'files_sha256':files,'source_recordings':sources,
        'source_episodes':episodes,'episode_count':len(episodes),'situation_count':len(situations),
        'segmentation':'public-screen-evidence; unknown when unavailable; boundary uncertainty preserved',
        'audit_status':'deferred','data_audit_performed':False,'success_filter_applied':False,
        'pause_controls_separated':True,'pause_control_events':len(controls),
        'official_kaggle_score':False,'recordings_modified':False,
        'note':'Draft format for later batch audit. Existing verified-only SFT ingestion must not be bypassed.'}
    write_json(destination/'manifest.json',manifest)
    if make_zip:
        archive=destination.with_suffix('.zip')
        if archive.exists():raise FileExistsError(archive)
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
            for p in sorted(destination.rglob('*')):
                if p.is_file():z.write(p,'data/'+p.relative_to(destination).as_posix())
    return manifest
