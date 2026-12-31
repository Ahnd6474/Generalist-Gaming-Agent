"""Training-only target truth. Never attach this browser to an evaluated policy."""
import hashlib
import json
import math


TARGET_EXPORT = '''(()=>{
  const bank=window.__ggaLabelIds||(window.__ggaLabelIds={ids:new WeakMap(),next:1});
  const rect=arena.getBoundingClientRect();
  return {running,score:Number(score||0),hits:Number(hits||0),misses:Number(misses||0),
    native_elapsed_s:elapsed,width:innerWidth,height:innerHeight,
    targets:targets.map(t=>{if(!bank.ids.has(t))bank.ids.set(t,bank.next++);return {
      id:bank.ids.get(t),x:rect.left+t.x,y:rect.top+t.y,r:t.r,vx:t.vx,vy:t.vy,
      born:t.born,life:t.life,dead:!!t.dead,points:t.points};})};})()'''


def labelled_browser(base):
    class NativeLabelBrowser(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.native_frames={};self.native_dispatches=[]
            original=self.inputs.apply
            async def apply(step):
                if 'left' in step.get('buttons',[]) and 'left' not in self.inputs.buttons:
                    truth=await self.read_label()
                    if truth is not None:
                        self.native_dispatches.append({'absolute_frame':self.frame,'pointer':
                            [step.get('x',self.inputs.pointer[0] if self.inputs.pointer else None),
                             step.get('y',self.inputs.pointer[1] if self.inputs.pointer else None)],'truth_before_input':truth})
                return await original(step)
            self.inputs.apply=apply

        async def read_label(self):
            return await self.page.evaluate('()=>typeof window.__ggaTeacher==="function"?window.__ggaTeacher():null')

        async def _run_pictured_frame(self):
            await super()._run_pictured_frame()
            truth=await self.read_label()
            if isinstance(truth,dict) and 'targets' in truth:
                self.native_frames[self.frame]=truth

        def label_for_image(self,raw,upto):
            # Screenshots can lag. Match the actual stored image, not merely
            # the nominal observation frame, and refuse ambiguous frame labels.
            matches=[f for f,picture in self._pictures.items() if f<=self._vstart+upto and picture==raw and f in self.native_frames]
            if not matches:return None
            positions=lambda f:json.dumps(self.native_frames[f].get('targets',[]),sort_keys=True)
            if len({positions(f) for f in matches})>1:return None
            frame=max(matches)
            return {'absolute_frame':frame,'episode_frame':frame-self._vstart,
                'image_sha256':hashlib.sha256(raw).hexdigest(),'truth':self.native_frames[frame]}
    return NativeLabelBrowser


def matched_target(box,truth):
    """A public detector chooses the object; native state only labels that choice."""
    x,y=(box[0]+box[2])/2,(box[1]+box[3])/2
    candidates=[t for t in truth['targets'] if not t['dead'] and math.dist((x,y),(t['x'],t['y']))<=max(5,t['r']*.65)]
    if len(candidates)>1:return {'ambiguous':True}
    return candidates[0] if candidates else None


def future_label(target,observed,future):
    if target is None:return {'valid':True,'alive':False,'xy':None,'reason':'public detection has no unique native target'}
    if target.get('ambiguous'):return {'valid':False,'alive':None,'xy':None,'reason':'ambiguous current target identity; censored'}
    found=next((t for t in future['targets'] if t['id']==target['id'] and not t['dead']),None)
    if found:return {'valid':True,'alive':True,'xy':[found['x'],found['y']],'target_id':target['id']}
    # A target may have been removed by another real click. Such missing future
    # coordinates are censored, not guessed and not labelled natural expiry.
    if future['native_elapsed_s']>=target['born']+target['life']:
        return {'valid':True,'alive':False,'xy':None,'target_id':target['id'],'reason':'native lifetime expired'}
    return {'valid':False,'alive':None,'xy':None,'target_id':target['id'],'reason':'removed before natural expiry; censored'}
