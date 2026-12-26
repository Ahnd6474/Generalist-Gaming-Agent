"""Teachers may read rendered pixels/text/geometry, never native game variables.

DOM fields are restricted to displayed text, computed colors and visible boxes.
Canvas readback contains only the visible bitmap, not JavaScript model state.
These annotations are teacher-side provenance, not actor tools or policy scores.
"""
from __future__ import annotations
import base64
import io
import numpy as np
from PIL import Image

RENDER_JS = """() => {
 const visible=e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);
   if(r.width<2||r.height<2||s.display==='none'||s.visibility==='hidden'||+s.opacity===0)return false;
   if(r.right<=0||r.bottom<=0||r.left>=innerWidth||r.top>=innerHeight)return false;
   for(let p=e.parentElement;p;p=p.parentElement){const t=getComputedStyle(p);if(t.display==='none'||t.visibility==='hidden'||+t.opacity===0)return false;}
   return true;};
 const box=e=>{const r=e.getBoundingClientRect();return [r.left,r.top,r.right,r.bottom]};
 const selectors='button,input,.tile,.cell,.mole,.hole,.disc,.swatch,#playerScore,#dealerScore,#board,#game,#cookie,#bigCookie';
 const elements=[...document.querySelectorAll(selectors)].filter(visible).slice(0,200).map(e=>{
   const s=getComputedStyle(e);return {tag:e.tagName.toLowerCase(),text:(e.innerText||'').slice(0,160),box:box(e),
     color:s.color,background:s.background,transform:s.transform,border:s.borderColor,
     enabled:!e.disabled,opacity:+s.opacity,shape:['tile','cell','mole','hole','disc','swatch'].find(k=>e.matches('.'+k))||'other'};});
 const canvases=[...document.querySelectorAll('canvas')].filter(visible).map(e=>({box:box(e),width:e.width,height:e.height,png:e.toDataURL('image/png')}));
 return {text:document.body.innerText.slice(0,6000),elements,canvases};
}"""


def capture(env):
    return env._runner.run(env.browser.page.evaluate(RENDER_JS))


def canvas(view, index=0):
    values=view.get('canvases',[])
    if not values:raise ValueError('visible canvas missing')
    item=values[index]
    raw=base64.b64decode(item['png'].split(',',1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'),dtype=np.int16),item


def point(item,x,y):
    x0,y0,x1,y1=item['box']
    return round(x0+x/item['width']*(x1-x0)),round(y0+y/item['height']*(y1-y0))


def middle(element):
    a,b,c,d=element['box'];return round((a+c)/2),round((b+d)/2)
