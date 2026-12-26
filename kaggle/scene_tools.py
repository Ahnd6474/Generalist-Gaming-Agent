"""Public-pixel UI grounding, approximate tracks and explicit visual predicates."""
from __future__ import annotations
import copy,hashlib,io,math,re
from collections import OrderedDict
import numpy as np
from PIL import Image


def normalized(text):return re.sub(r'[^\w]+','',str(text).casefold())
def center(box):return [(box[0]+box[2])/2,(box[1]+box[3])/2]
def text_matches(query,text):
    wanted=re.findall(r'\w+',str(query).casefold());tokens=re.findall(r'\w+',str(text).casefold())
    return bool(wanted) and any(tokens[i:i+len(wanted)]==wanted for i in range(len(tokens)-len(wanted)+1))


class SceneTools:
    def __init__(self,ocr=None):
        self.ocr=ocr;self.obs=None;self.tracks={};self.serial=0;self.snapshots=OrderedDict();self.text_cache=OrderedDict()
    def stamp(self):
        return {'observed_frame':self.obs.frame,'observed_elapsed_s':self.obs.elapsed_s,
            'image_sha256':hashlib.sha256(self.obs.image).hexdigest(),'source':'ordinary public screenshot'}
    def observe(self,obs,objects=(),detector=None):
        if self.obs is not None and obs.elapsed_s<self.obs.elapsed_s:
            self.tracks.clear();self.snapshots.clear();self.text_cache.clear();self.obs=None
        if detector is not None:
            # Use only intermediate frames already handed out by the public
            # protocol. Never capture additional/hidden pictures for tracking.
            frames=list(getattr(obs,'history',[]) or [])+list(getattr(obs,'frames',[]) or [])
            for elapsed,image in sorted(frames,key=lambda item:item[0])[-16:]:
                if (self.obs is None or self.obs.elapsed_s<elapsed) and elapsed<obs.elapsed_s:
                    item=copy.copy(obs);item.image=image;item.elapsed_s=elapsed
                    item.frame=int(round(elapsed*obs.info.get('fps',20)));item.frames=[]
                    detected=detector(item)
                    self.observe(item,[{'kind':kind,'box':box} for kind,box in detected])
        if self.obs is not None and obs.elapsed_s<self.obs.elapsed_s:
            self.tracks.clear();self.snapshots.clear();self.text_cache.clear()
        if self.obs is not None and (obs.frame,obs.elapsed_s)==(self.obs.frame,self.obs.elapsed_s):return
        detections=[]
        for item in objects:
            box=item.get('box',[])
            if (len(box)!=4 or not all(type(v) in {int,float} and math.isfinite(v) for v in box)
                or not 0<=box[0]<box[2]<=obs.info['width']
                or not 0<=box[1]<box[3]<=obs.info['height']):continue
            detections.append(copy.deepcopy(item))
            if len(detections)>=32:break
        if self.obs is not None and 0<obs.elapsed_s-self.obs.elapsed_s<=1:
            previous=Image.open(io.BytesIO(self.obs.image)).convert('RGB').resize((100,100))
            current=Image.open(io.BytesIO(obs.image)).convert('RGB').resize((100,100))
            mask=np.abs(np.asarray(previous,dtype=float)-np.asarray(current,dtype=float)).mean(-1)>30
            if .0005<float(mask.mean())<.2:
                from submission.visual_motor import components
                w,h=obs.info['width'],obs.info['height']
                for b in components(mask,1,minimum=3)[:12]:
                    box=[b[0]*w/100,b[1]*h/100,b[2]*w/100,b[3]*h/100]
                    if not any(math.dist(center(box),center(o['box']))<15 for o in detections):
                        detections.append({'kind':'moving_region','box':box,'semantic_identity':'unknown'})
        now=obs.elapsed_s;used=set();updates={}
        candidates=[]
        for tid,old in self.tracks.items():
            dt=now-old['last_seen_s']
            if not 0<dt<=.8:continue
            predicted=[old['center'][i]+old['velocity_px_s'][i]*dt for i in (0,1)]
            for i,detection in enumerate(detections):
                if detection.get('kind')!=old['kind']:continue
                distance=math.dist(predicted,center(detection['box']))
                if distance<=max(35,math.dist(detection['box'][:2],detection['box'][2:])*.8):
                    candidates.append((distance,tid,i))
        # Ambiguous associations deliberately lose identity rather than guessing.
        for distance,tid,i in sorted(candidates):
            if tid in updates or i in used:continue
            alternatives=[d for d,t,j in candidates if (t==tid and j!=i) or (j==i and t!=tid)]
            if alternatives and min(alternatives)-distance<8:continue
            old=self.tracks[tid];detection=detections[i];point=center(detection['box']);dt=now-old['last_seen_s']
            updates[tid]={**old,**detection,'center':point,
                'velocity_px_s':[(point[k]-old['center'][k])/dt for k in (0,1)],
                'last_seen_s':now,'observed_frame':obs.frame,'samples':old['samples']+1,'visible':True}
            used.add(i)
        for i,detection in enumerate(detections):
            if i in used:continue
            self.serial+=1;tid='track_'+hashlib.sha256(f'{self.serial}:{obs.frame}:{now}'.encode()).hexdigest()[:10]
            updates[tid]={**detection,'kind':detection.get('kind','unknown'),'center':center(detection['box']),
                'velocity_px_s':[0.,0.],'last_seen_s':now,'observed_frame':obs.frame,'samples':1,'visible':True}
        for tid,old in self.tracks.items():
            if tid not in updates and now-old['last_seen_s']<=.8:updates[tid]={**old,'visible':False}
        self.tracks=updates;self.obs=obs
    def track_objects(self,horizon_s=.2):
        if not 0<=horizon_s<=.5:raise ValueError('prediction horizon must be0..0.5seconds')
        values=[]
        for tid,t in self.tracks.items():
            age=self.obs.elapsed_s-t['last_seen_s'];visible=t['visible'] and t['observed_frame']==self.obs.frame
            values.append({'track_id':tid,**{k:t[k] for k in ('kind','box','center','observed_frame','velocity_px_s','samples')},
                **{k:t[k] for k in ('selectable','state','face_group') if k in t},
                'object_id':t.get('id'),
                'age_s':age,'visible':visible,'actionable':visible,
                'predicted_center':[t['center'][i]+t['velocity_px_s'][i]*horizon_s for i in (0,1)] if t['samples']>=2 else None,
                'identity':'approximate association, not semantic certainty'})
        return {'tracks':values[:32],**self.stamp()}
    def texts(self):
        if self.ocr is None:return {'status':'unavailable','texts':[],'reason':'local OCR bundle/backend not configured'}
        key=hashlib.sha256(self.obs.image).hexdigest()
        if key not in self.text_cache:
            readings=self.ocr(self.obs.image);valid=[]
            for item in readings[:128]:
                box=item.get('box',[]);score=item.get('score')
                if (len(box)!=4 or not all(type(v) in {int,float} and math.isfinite(v) for v in box)
                    or type(score) not in {int,float} or not math.isfinite(score) or not 0<=score<=1
                    or not isinstance(item.get('text'),str)
                    or not 0<=box[0]<box[2]<=self.obs.info['width']
                    or not 0<=box[1]<box[3]<=self.obs.info['height']):continue
                valid.append({'text':item['text'][:256],'score':score,'box':list(box)})
            self.text_cache[key]=valid
            while len(self.text_cache)>8:self.text_cache.popitem(last=False)
        return {'status':'ok','texts':copy.deepcopy(self.text_cache[key])}
    def find_ui(self,query):
        if not normalized(query):raise ValueError('nonempty UI text query required')
        reading=self.texts()
        if reading['status']!='ok':return {**reading,**self.stamp()}
        from ui_grounding import rectangles
        rectangles_found=rectangles(self.obs.image);candidates=[]
        for item in reading['texts']:
            if item['score']<.7 or not text_matches(query,item['text']):continue
            x0,y0,x1,y1=item['box'];point=center(item['box'])
            enclosing=[r for r in rectangles_found if r['box'][0]<=x0+4 and r['box'][1]<=y0+4
                and r['box'][2]>=x1-4 and r['box'][3]>=y1-4
                and math.dist(r['center'],point)<max(10,math.dist(r['box'][:2],r['box'][2:])*.3)]
            rectangle=min(enclosing,key=lambda r:(r['box'][2]-r['box'][0])*(r['box'][3]-r['box'][1])) if enclosing else None
            candidates.append({'text':item['text'],'ocr_score':item['score'],'box':rectangle['box'] if rectangle else item['box'],
                'center':rectangle['center'] if rectangle else point,'bordered_region':rectangle is not None,
                'interactive':'not established by OCR/rectangle alone','exact_text':normalized(query)==normalized(item['text'])})
        # A flat/rounded/text-only button need not have a detectable rectangle.
        # Prefer a unique literal label, but never resolve duplicate labels by
        # arbitrarily choosing the one that happens to have a border.
        exact=[c for c in candidates if c['exact_text']]
        bordered=[c for c in candidates if c['bordered_region']]
        chosen=None
        if len(exact)==1 and exact[0]['ocr_score']>=.85:
            chosen=exact[0]
        elif not exact and len(candidates)==1 and len(bordered)==1:
            chosen=bordered[0]
        if chosen:
            chosen['selection_basis']='exact_ocr_text' if chosen['exact_text'] else 'unique_bordered_text'
            chosen['requires_transition_verification']=True
        return {'status':'unique' if chosen else 'ambiguous' if candidates else 'not_found',
            'target':chosen,'candidates':candidates[:8],**self.stamp()}
    def snapshot(self,name,include_texts=False):
        if not name or len(name)>64:raise ValueError('snapshot name must be1..64characters')
        self.snapshots[name]={'image':self.obs.image,'frame':self.obs.frame,'elapsed_s':self.obs.elapsed_s,
            'texts':self.texts() if include_texts else {'status':'not_requested','texts':[]},
            'objects':[{'track_id':tid,**copy.deepcopy(t)} for tid,t in self.tracks.items() if t['visible']]}
        self.snapshots.move_to_end(name)
        while len(self.snapshots)>8:self.snapshots.popitem(last=False)
        return {'snapshot_id':name,'status':'stored',**self.stamp()}
    def effect(self,snapshot_id):
        before=self.snapshots.get(snapshot_id)
        if before is None:raise ValueError('unknown/expired scene snapshot')
        movements=[];dt=self.obs.elapsed_s-before['elapsed_s']
        for old in before['objects']:
            current=self.tracks.get(old['track_id'])
            if current is None or not current['visible']:continue
            delta=[current['center'][i]-old['center'][i] for i in (0,1)]
            expected=[old['velocity_px_s'][i]*dt for i in (0,1)]
            movements.append({'track_id':old['track_id'],'displacement_px':delta,
                'prior_velocity_prediction_px':expected,
                'prediction_residual_px':[delta[i]-expected[i] for i in (0,1)]})
        return {'snapshot_id':snapshot_id,'elapsed_s':dt,'movements':movements,
            'causality':'association only; autonomous motion can confound action effects',**self.stamp()}

    def verify(self,snapshot_id,kind,query=None,axis='distance',minimum=3):
        before=self.snapshots.get(snapshot_id)
        if before is None:raise ValueError('unknown/expired scene snapshot')
        facts={'snapshot_id':snapshot_id,'predicate':kind,'query':query,**self.stamp()}
        if self.obs.frame<=before['frame'] or self.obs.elapsed_s<=before['elapsed_s']:
            return {**facts,'status':'uncertain','reason':'no newer public observation'}
        if self.obs.elapsed_s-before['elapsed_s']>10:
            return {**facts,'status':'uncertain','reason':'snapshot older than10seconds'}
        a=np.asarray(Image.open(io.BytesIO(before['image'])).convert('RGB').resize((100,100)),dtype=float)
        b=np.asarray(Image.open(io.BytesIO(self.obs.image)).convert('RGB').resize((100,100)),dtype=float)
        facts['mean_pixel_change']=float(np.abs(a-b).mean()/255)
        if kind=='image_change':return {**facts,'status':'uncertain','reason':'pixel change alone does not verify a task goal'}
        if kind=='object_displaced':
            if axis not in {'x','y','distance'} or type(minimum) not in {int,float} or not math.isfinite(minimum):
                raise ValueError('finite displacement threshold and x/y/distance axis required')
            old=next((t for t in before['objects'] if t['track_id']==query),None)
            now=self.tracks.get(query)
            if old is None or now is None or not now['visible']:
                return {**facts,'status':'uncertain','reason':'associated target lost or ambiguous'}
            delta=[now['center'][i]-old['center'][i] for i in (0,1)]
            measured=math.hypot(*delta) if axis=='distance' else delta[0 if axis=='x' else 1]
            reached=measured>=minimum if minimum>=0 else measured<=minimum
            return {**facts,'status':'succeeded' if reached else 'not_observed','displacement_px':delta,
                'goal_scope':'associated visible displacement; not proof of input causality or game progress'}
        if kind=='object_state_changed':
            old=next((t for t in before['objects'] if t['track_id']==query),None);now=self.tracks.get(query)
            if old is None or now is None or not now['visible']:
                return {**facts,'status':'uncertain','reason':'associated target lost or ambiguous'}
            # Remembering a face is knowledge acquisition, not necessarily a
            # change in THIS visible frame. Compare current public state only.
            keys=[k for k in ('state','selectable') if k in old and k in now]
            if not keys:return {**facts,'status':'uncertain','reason':'detector has no comparable public state fields'}
            a={k:old[k] for k in keys};b={k:now[k] for k in keys}
            return {**facts,'status':'succeeded' if a!=b else 'not_observed','before_state':a,'after_state':b,
                'goal_scope':'perceived state transition only; not native success or causal proof'}
        if kind in {'text_appeared','text_disappeared'}:
            if not query:raise ValueError('text predicate requires a query')
            now=self.texts();old=before['texts']
            if now['status']!='ok' or old['status']!='ok' or not now['texts']:
                return {**facts,'status':'uncertain','reason':'OCR unavailable or empty; absence cannot be verified'}
            seen=lambda texts:any(text_matches(query,t['text']) and t['score']>=.7 for t in texts)
            was,is_now=seen(old['texts']),seen(now['texts']);facts.update(seen_before=was,seen_now=is_now)
            reached=(not was and is_now) if kind=='text_appeared' else (was and not is_now and facts['mean_pixel_change']>.02)
            return {**facts,'status':'succeeded' if reached else 'not_observed',
                'goal_scope':'only the named visible text transition; not native score/game success'}
        if kind=='object_count_increased':
            if not query:raise ValueError('object predicate requires a kind')
            old=sum(t['kind']==query for t in before['objects']);new=sum(t['kind']==query and t['visible'] for t in self.tracks.values())
            return {**facts,'status':'succeeded' if new>old else 'not_observed','before_count':old,'after_count':new,
                'goal_scope':'heuristic visible-object count, not semantic task success'}
        raise ValueError('unknown public predicate')
