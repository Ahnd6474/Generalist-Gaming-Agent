"""Additional genre teachers using visible UI and rendered pixels only."""
from __future__ import annotations
import math,re
import numpy as np
from missing_teachers import MissingTeacher
from diversity_teacher import UncertainPixels,WaitForPixels,tool
from rendered_teacher import canvas,middle,point


class ExpansionTeacher(MissingTeacher):
    def select(self,state,raw):
        v=self.view;gid=self.game
        if self.stage==0:
            self.stage=1;return 'observe',tool('scene_snapshot',name='initial',include_texts=False),{}
        buttons=[e for e in v['elements'] if e['tag']=='button' and e.get('enabled',True)]
        def button(label):
            e=next((e for e in buttons if e['text'].strip().upper()==label.upper()),None)
            if e is None:raise WaitForPixels('visible enabled '+label+' control not ready')
            x,y=middle(e);return 'visible_ui_input',tool('click',x=x,y=y),{'visible_label':label}
        if 'blackjack' in gid:
            if not getattr(self,'bet_selected',False):self.bet_selected=True;return button('25')
            if any(e['text'].strip().upper()=='DEAL' for e in buttons):return button('DEAL')
            match=re.search(r'\bYOU\s+(\d+)',v['text'])
            if not match:raise WaitForPixels('visible hand total is not ready')
            total=int(match[1]);return button('HIT' if total<17 else 'STAND')
        if 'bowling' in gid:return button('BOWL')
        if 'pixel_painter' in gid:
            swatches=[e for e in v['elements'] if e['shape']=='swatch']
            if len(swatches)<9:raise UncertainPixels('palette not visible')
            color_index=getattr(self,'paint_color',0)
            if not getattr(self,'paint_ready',False):
                self.paint_ready=True;x,y=middle(swatches[[0,5,9][color_index%3]])
                return 'select_color',tool('click',x=x,y=y),{'visible_palette_color':swatches[[0,5,9][color_index%3]]['background']}
            a,c=canvas(v);x,y=point(c,100+color_index*45,100)
            self.paint_color=color_index+1;self.paint_ready=False
            if y>=895:raise UncertainPixels('canvas target outside visible viewport')
            return 'paint_color',tool('click',x=x,y=y),{'visible_cell':[100+color_index*45,100]}
        if 'pixel_hop' in gid:
            self.inputs+=1
            keys=['ArrowRight']+(['Space'] if self.inputs%6 in (1,2) else [])
            return 'platform_progress',tool('sequence',steps=[{'keys':keys,'buttons':[],'duration_ms':100}]),{'controller':'bounded run/jump hypothesis; native progress checked afterwards'}
        if 'mini_golf' in gid:return self.golf(v,state)
        if 'hextris' in gid:
            if not self.started:
                self.started=True;return 'start_input',tool('click',x=400,y=450),{'visible_target':'central hexagon'}
            # Match the nearest incoming block to a visible same-color outer stack.
            a,c=canvas(v);h,w=a.shape[:2];cy,cx=h/2,w/2
            colors=[np.array(x) for x in [(231,76,60),(241,196,15),(52,152,219),(46,204,113)]]
            points=[]
            for color in colors:
                distance=((a-color)**2).sum(axis=2);ys,xs=np.where(distance<1200)
                if not len(xs):continue
                radii=np.hypot(xs-cx,ys-cy);outside=radii>110
                if outside.sum()>12:points.append((float(np.median(radii[outside])),float(np.median(xs[outside])),float(np.median(ys[outside])),color.tolist()))
            self.inputs+=1
            if not points or self.inputs%3:raise WaitForPixels('observe incoming colored blocks')
            _,x,y,color=min(points);key='ArrowLeft' if x<cx else 'ArrowRight'
            return 'align_hexagon',tool('press_key',key=key,hold_ms=1),{'visible_incoming_color':color,'visible_incoming_center':[x,y]}
        raise UncertainPixels('unsupported expansion game')

    def golf(self,v,state):
        elapsed=state.get('elapsed_s',self.step/20)
        if elapsed-getattr(self,'golf_shot_time',-100)<2 or state.get('program_left_s',0)>0 or state.get('held',{}).get('buttons'):
            raise WaitForPixels('finish drag release and observe ball motion')
        a,c=canvas(v);h,w=a.shape[:2];r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
        mask=(r>230)&(g>230)&(b>230)&(np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])<13)
        mask[:25]=False;mask[-25:]=False
        from submission.visual_motor import components
        balls=[box for box in components(mask,scale=1,minimum=5)
               if 5<=box[2]-box[0]<=20 and 5<=box[3]-box[1]<=20
               and .55<(box[2]-box[0])/(box[3]-box[1])<1.8]
        if len(balls)!=1:raise WaitForPixels('golf ball is not uniquely visible')
        bx0,by0,bx1,by1,_=balls[0]
        # The specular patch is slightly offset inside the visible ball.
        x=(bx0+bx1)/2+1.5;y=(by0+by1)/2+1.5;pos=(round(x,1),round(y,1))
        if pos!=getattr(self,'golf_last',None):self.golf_last=pos;self.golf_still=0;raise WaitForPixels('wait for visible ball to stop')
        self.golf_still=getattr(self,'golf_still',0)+1
        if self.golf_still<4:raise WaitForPixels('confirm ball rest')
        shot=getattr(self,'golf_shots',0)
        # Source units are recoverable from the visible canvas bitmap. First
        # route around the visible wall, then approach the visible cup.
        target=(w*.625,h*.14) if shot==0 else (w*.854,h*.5)
        dx,dy=target[0]-x,target[1]-y;length=math.hypot(dx,dy)
        drag=min(220,length*.014/.055)
        sx,sy=point(c,x,y);ex,ey=point(c,x-dx/max(1,length)*drag,y-dy/max(1,length)*drag)
        self.golf_shots=shot+1;self.golf_still=0
        self.golf_shot_time=elapsed
        if shot>=3:raise UncertainPixels('bounded golf approach exhausted')
        return 'putt',tool('drag',x=sx,y=sy,x2=ex,y2=ey,hold_ms=100),{'visible_ball':[x,y],'visible_target':target}
