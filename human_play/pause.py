"""Game pause signals and an active-play timer; no score or data-quality reads."""
import time


class PlayClock:
    def __init__(self,now=None):
        self.started=time.monotonic() if now is None else now
        self.paused_since=None;self.paused_total=0.;self.segment=0;self.ended=None

    @property
    def paused(self):return self.paused_since is not None

    def set_paused(self,paused,now=None):
        now=time.monotonic() if now is None else now
        if self.ended is not None:return False
        if paused==self.paused:return False
        if paused:self.paused_since=now
        else:
            self.paused_total+=max(0,now-self.paused_since);self.paused_since=None;self.segment+=1
        return True

    def elapsed(self,now=None):
        now=time.monotonic() if now is None else now
        if self.ended is not None:now=min(now,self.ended)
        return max(0,(self.paused_since if self.paused else now)-self.started-self.paused_total)

    def paused_seconds(self,now=None):
        now=time.monotonic() if now is None else now
        if self.ended is not None:now=min(now,self.ended)
        return self.paused_total+(max(0,now-self.paused_since) if self.paused else 0)

    def stop(self,now=None):self.ended=time.monotonic() if now is None else now


def patch_pause_source(game_id,text):
    """Expose only pause state from known lexical scopes, in memory, read-only."""
    adapters={
        'general_tower_v2':('window.__ggaGeneralRead=', 'Boolean(G.paused)'),
        'general_breakout_v1':('window.__ggaGeneralRead=', "state==='paused'"),
        'independent_diegeist_v1':('window.__ggaCandidateRead=',
            "game.state==='pauseMenu'||game.state==='settings'||(game.state==='skillTree'&&game.skillTreeReturnState==='pauseMenu')"),
    }
    entry=adapters.get(game_id)
    if entry is None:return text
    anchor,expression=entry
    if text.count(anchor)!=1:return text
    return text.replace(anchor,'window.__humanPauseSource=()=>('+expression+');\n  '+anchor,1)


DETECT_SCRIPT=r'''(gameId => {
 const visible=e=>!!e&&e.getClientRects().length>0&&getComputedStyle(e).visibility!=='hidden';
 const norm=t=>(t||'').trim().toLowerCase().replace(/\s+/g,' ');
 window.__humanDetectPause=()=>{
   const reasons=[];let supported=false;
   if(typeof window.AAA?.isPaused==='function'){
     supported=true;if(window.AAA.isPaused()===true)reasons.push('common-pause-menu');
   }
   if(typeof window.__humanPauseSource==='function'){
     supported=true;if(window.__humanPauseSource()===true)reasons.push('native-game-pause');
   }
   if(gameId==='independent_hextris_v1'&&typeof window.gameState==='number'){
     supported=true;if(window.gameState===-1)reasons.push('hextris-pause');
   }
   for(const e of document.querySelectorAll('#pauseBtn,#pauseButton,#pause-button,[data-action="pause"]')){
     if(!visible(e))continue;supported=true;
     const label=norm(e.textContent)||norm(e.getAttribute('aria-label'))||norm(e.getAttribute('title'));
     if(/^(resume|resume game|unpause|continue game|재개|계속하기)$/.test(label)
       ||e.getAttribute('aria-pressed')==='true'
       ||/btn_resume\./.test(e.getAttribute('src')||''))reasons.push('pause-control');
   }
   // Exact visible pause titles are evidence; generic Continue/Play buttons
   // and a static/menu screen alone never imply that recording should pause.
   for(const e of document.querySelectorAll('#overlay h1,#overlay h2,.pause-overlay,.pause-screen,#pauseOverlay')){
     if(visible(e)&&/^(paused[.!]?|game paused[.!]?|일시 정지|일시정지)$/.test(norm(e.textContent))){
       supported=true;reasons.push('visible-pause-overlay');
     }
   }
   return {paused:reasons.length>0,supported,reasons};
 };
})'''
