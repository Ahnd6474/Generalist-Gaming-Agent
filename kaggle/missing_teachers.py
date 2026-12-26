"""Collection-only experts on public rendered observations, with abstention."""
from __future__ import annotations
from collections import deque
import math
import re
import numpy as np
from diversity_teacher import PixelTeacher, UncertainPixels, WaitForPixels, tool
from rendered_teacher import canvas, middle, point


def sliding_plan(values, n):
    board=list(values);locked=set();moves=[]
    neighbors={i:[j for j in (i-n,i+n,i-1,i+1) if 0<=j<n*n and abs(j//n-i//n)+abs(j%n-i%n)==1] for i in range(n*n)}
    def place(targets):
        nonlocal board
        tiles=list(targets);start=tuple([board.index(v) for v in tiles]+[board.index(0)])
        q=deque([start]);parents={start:None};end=None
        while q:
            s=q.popleft()
            if all(s[k]==targets[v] for k,v in enumerate(tiles)):end=s;break
            for nxt in neighbors[s[-1]]:
                if nxt in locked:continue
                t=list(s)
                if nxt in s[:-1]:t[s[:-1].index(nxt)]=s[-1]
                t[-1]=nxt;t=tuple(t)
                if t not in parents:parents[t]=(s,nxt);q.append(t)
        if end is None:raise UncertainPixels('visible puzzle subproblem has no solution')
        path=[]
        while parents[end] is not None:
            prev,nxt=parents[end];path.append(nxt);end=prev
        for pos in reversed(path):
            blank=board.index(0);moves.append(board[pos]);board[blank],board[pos]=board[pos],0
        locked.update(targets.values())
    for y in range(n-2):
        for x in range(n-2):place({y*n+x+1:y*n+x})
        place({y*n+n-1:y*n+n-2,y*n+n:y*n+n-1})
    for x in range(n-2):place({(n-2)*n+x+1:(n-2)*n+x,(n-1)*n+x+1:(n-1)*n+x})
    # Final2x2: complete the actual permutation rather than individual targets.
    last=[i for i in range(n*n) if i not in locked];start=tuple(board[i] for i in last)
    goal=tuple(i+1 if i<n*n-1 else 0 for i in last);q=deque([start]);parent={start:None}
    while q:
        s=q.popleft()
        if s==goal:break
        b=s.index(0)
        for pos in neighbors[last[b]]:
            if pos not in last:continue
            j=last.index(pos);t=list(s);t[b],t[j]=t[j],0;t=tuple(t)
            if t not in parent:parent[t]=(s,s[j]);q.append(t)
    if goal not in parent:raise UncertainPixels('last puzzle parity inconsistent')
    suffix=[];s=goal
    while parent[s] is not None:s,v=parent[s];suffix.append(v)
    return moves+list(reversed(suffix))


def connect_move(grid, depth=7):
    """Alpha-beta over a visible board, no opponent's hidden search state."""
    g=[list(row) for row in grid];order=[3,2,4,1,5,0,6]
    def won(p):
        for y in range(6):
            for x in range(7):
                for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
                    if all(0<=y+k*dy<6 and 0<=x+k*dx<7 and g[y+k*dy][x+k*dx]==p for k in range(4)):return True
        return False
    def heuristic():
        v=0
        for y in range(6):
            v+=4*(g[y][3]==1)-4*(g[y][3]==2)
            for x in range(7):
                for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
                    if not(0<=y+3*dy<6 and 0<=x+3*dx<7):continue
                    a=[g[y+k*dy][x+k*dx] for k in range(4)]
                    if 2 not in a:v += [0,1,9,70,10000][a.count(1)]
                    if 1 not in a:v -= [0,1,12,90,10000][a.count(2)]
        return v
    def search(d,player,alpha,beta):
        if won(1):return 100000+d
        if won(2):return -100000-d
        cols=[x for x in order if not g[0][x]]
        if not cols:return 0
        if not d:return heuristic()
        best=-math.inf if player==1 else math.inf
        for x in cols:
            y=max(y for y in range(6) if not g[y][x]);g[y][x]=player
            v=search(d-1,3-player,alpha,beta);g[y][x]=0
            if player==1:best=max(best,v);alpha=max(alpha,best)
            else:best=min(best,v);beta=min(beta,best)
            if alpha>=beta:break
        return best
    best=(-math.inf,None)
    for x in order:
        if g[0][x]:continue
        y=max(y for y in range(6) if not g[y][x]);g[y][x]=1
        v=search(depth-1,2,-math.inf,math.inf);g[y][x]=0
        if v>best[0]:best=(v,x)
    return best[1]


class MissingTeacher(PixelTeacher):
    def __init__(self,game,seed,ocr,**kwargs):
        super().__init__(game,seed,ocr,**kwargs)
        self.view={};self.plan=deque();self.last_board=None;self.started=False
        self.old_head=None;self.old_bird=None;self.target=None

    def select(self,state,raw):
        gid=self.game;v=self.view
        if self.stage==0:
            self.stage=1
            return 'observe',tool('scene_snapshot',name='initial',include_texts=False),{}
        if not self.started:
            self.started=True
            key=None
            if any(s in gid for s in ['snake','flappy','jg_tetris']):key='Space'
            elif 'piano' in gid:
                boards=[e for e in v['elements'] if e['box'][2]-e['box'][0]>300 and e['box'][3]-e['box'][1]>400]
                if not boards:raise UncertainPixels('start board not visible')
                x,y=middle(boards[0]);return 'start_input',tool('click',x=x,y=y),{'source':'visible piano start board'}
            elif any(s in gid for s in ['whack','catch','lunar']):key='Enter'
            if key:return 'start_input',tool('press_key',key=key,hold_ms=1),{'source':'documented start key'}
        if 'sliding' in gid:return self.sliding(v)
        if 'piano' in gid:return self.piano(v)
        if 'whack' in gid:return self.whack(v,raw)
        if 'connect_four' in gid:return self.connect(v)
        if 'snake' in gid:return self.snake(v)
        if 'flappy' in gid:return self.flappy(v)
        if 'catch' in gid:return self.catch(v)
        if 'tetris' in gid:return self.tetris(v)
        if 'lunar' in gid:return self.lunar(v)
        raise UncertainPixels('no expert for this rendered game')

    def sliding(self,v):
        tiles=[e for e in v['elements'] if e['shape']=='tile' and e['text'].isdigit()]
        n=round(math.sqrt(len(tiles)+1))
        if n*n!=len(tiles)+1:raise UncertainPixels('incomplete visible tile board')
        xs=sorted(set(round(middle(e)[0]/5)*5 for e in tiles));ys=sorted(set(round(middle(e)[1]/5)*5 for e in tiles))
        if len(xs)!=n or len(ys)!=n:raise WaitForPixels('tile animation not settled')
        board=[0]*(n*n);lookup={}
        for e in tiles:
            x,y=middle(e);col=min(range(n),key=lambda i:abs(xs[i]-x));row=min(range(n),key=lambda i:abs(ys[i]-y))
            value=int(e['text']);board[row*n+col]=value;lookup[value]=e
        if not self.plan:
            self.plan=deque(sliding_plan(board,n))
        if not self.plan:raise UncertainPixels('visible puzzle solved')
        value=self.plan[0];element=lookup[value];pos=board.index(value);b=board.index(0)
        if abs(pos//n-b//n)+abs(pos%n-b%n)!=1:raise WaitForPixels('previous tile has not reached its visible cell')
        self.plan.popleft();x,y=middle(element);self.inputs+=1
        return 'solve_sliding',tool('click',x=x,y=y),{'visible_board':board,'tile':value}

    def piano(self,v):
        boards=[e for e in v['elements'] if e['shape']=='other' and e['box'][2]-e['box'][0]>300 and e['box'][3]-e['box'][1]>400]
        if not boards:raise UncertainPixels('visible piano board missing')
        b=boards[0]['box'];tiles=[e for e in v['elements'] if e['shape']=='tile' and e.get('opacity',1)>.8 and e['box'][1]>b[1]+8 and e['box'][1]<b[3]-10]
        if not tiles:raise WaitForPixels('next tile not yet in visible playfield')
        t=max(tiles,key=lambda e:e['box'][3]);x,y=middle(t);y=min(round(b[3]-8),y);self.inputs+=1
        return 'hit_tile',tool('click',x=x,y=y),{'visible_tile_box':t['box']}

    def whack(self,v,raw):
        from PIL import Image
        import io
        image=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'),dtype=np.int16)
        for e in v['elements']:
            if e['shape']!='mole':continue
            a,b,c,d=e['box'];x=round((a+c)/2);y=round(b+30)
            if not(0<=y<image.shape[0] and 0<=x<image.shape[1]):continue
            r,g,bl=np.median(image[max(0,y-6):y+6,x-6:x+6],axis=(0,1))
            if r>g+15 and g>bl+15 and r>100:
                self.inputs+=1;return 'hit_mole',tool('click',x=x,y=y),{'visible_mole_box':e['box'],'brown_pixel_verified':True}
        raise WaitForPixels('no visible non-bomb mole')

    def connect(self,v):
        if self.inputs==0 and not getattr(self,'difficulty_selected',False):
            self.difficulty_selected=True
            e=next((e for e in v['elements'] if e['tag']=='button' and e['text'].strip().upper()=='CASUAL'),None)
            if e:
                x,y=middle(e);return 'choose_difficulty',tool('click',x=x,y=y),{'visible_difficulty':'Casual'}
        if 'Your turn' not in v['text']:raise WaitForPixels('opponent still moving')
        cells=[e for e in v['elements'] if e['shape']=='cell']
        if len(cells)!=42:raise UncertainPixels('incomplete Connect Four board')
        xs=sorted(set(middle(e)[0] for e in cells));ys=sorted(set(middle(e)[1] for e in cells))
        if len(xs)!=7 or len(ys)!=6:raise UncertainPixels('Connect Four geometry differs')
        grid=[[0]*7 for _ in range(6)]
        for e in v['elements']:
            if e['shape']!='disc':continue
            x,y=middle(e);col=min(range(7),key=lambda i:abs(xs[i]-x));row=min(range(6),key=lambda i:abs(ys[i]-y))
            colors=re.findall(r'rgb\((\d+), (\d+), (\d+)\)',e['background'])
            if not colors:raise UncertainPixels('disc color unreadable')
            r,g,b=map(int,colors[-1]);grid[row][col]=1 if g>b+20 else 2
        if sum(c==1 for row in grid for c in row)!=sum(c==2 for row in grid for c in row):raise WaitForPixels('disc animation not settled')
        col=connect_move(grid,5)
        if col is None:raise UncertainPixels('full board')
        self.inputs+=1;return 'connect_move',tool('click',x=xs[col],y=ys[0]),{'visible_grid':grid,'column':col}

    def snake(self,v):
        a,c=canvas(v);h,w=a.shape[:2];n=20;cell=w/n
        board={};food=None;head=None;best=-1
        for y in range(n):
            for x in range(n):
                p=a[round((y+.25)*cell):round((y+.75)*cell),round((x+.25)*cell):round((x+.75)*cell)]
                rgb=np.median(p,axis=(0,1));r,g,b=rgb
                if g>r+35 and g>b+20:
                    board[x,y]=1
                    if g>best:best=g;head=(x,y)
                elif r>g+35 and r>b+25:food=(x,y)
        if head is None or food is None:raise WaitForPixels('snake/apple pixels not uniquely ready')
        if head==self.old_head:raise WaitForPixels('wait for next discrete snake tick')
        self.old_head=head;q=deque([head]);parents={head:None};keyfor={}
        while q:
            p=q.popleft()
            if p==food:break
            for dx,dy,key in [(1,0,'ArrowRight'),(0,1,'ArrowDown'),(-1,0,'ArrowLeft'),(0,-1,'ArrowUp')]:
                z=p[0]+dx,p[1]+dy
                if 0<=z[0]<n and 0<=z[1]<n and z not in board and z not in parents:
                    parents[z]=p;keyfor[z]=key;q.append(z)
        if food not in parents:raise UncertainPixels('no visible safe route to apple')
        p=food
        while parents[p]!=head:p=parents[p]
        key=keyfor[p];self.inputs+=1
        return 'snake_route',tool('press_key',key=key,hold_ms=1),{'visible_head':head,'visible_food':food}

    def flappy(self,v):
        a,c=canvas(v);h,w=a.shape[:2];r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
        bird=(r>210)&(g>140)&(g<235)&(b<120);bird[:,:60]=False;bird[:,120:]=False
        center=300 if self.old_bird is None else self.old_bird
        bird[:max(70,int(center)-45)]=False;bird[min(520,int(center)+46):]=False
        yy,xx=np.where(bird)
        if len(yy)<15:raise UncertainPixels('bird not visible')
        y=float(np.median(yy));self.old_bird=y
        target=270.
        for x in range(70,w-10):
            col=(g[:,x]>r[:,x]+15)&(g[:,x]>b[:,x]+15)&(g[:,x]>60)
            col[540:]=False
            if col[:12].sum()<8 or col[500:519].sum()<10:continue
            runs=np.where(col)[0]
            if len(runs)>100:
                # The pipe's empty vertical gap separates its two solid sections.
                cuts=np.where(np.diff(runs)>60)[0]
                if len(cuts):i=cuts[0];target=(runs[i]+runs[i+1])/2;break
        if y>target+30:
            self.inputs+=1;return 'flap_gap',tool('press_key',key='Space',hold_ms=1),{'visible_bird_y':y,'visible_gap_center':target}
        raise WaitForPixels('coast toward visible gap')

    def catch(self,v):
        a,c=canvas(v);r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
        mask=((r>180)&(r>g+25)&(g>70)&(b<140))|((g>140)&(g>r+35)&(g>b+30))
        mask[:70]=False;mask[545:]=False
        yy,xx=np.where(mask)
        if len(xx)<10:raise WaitForPixels('no visible fruit')
        y=int(np.percentile(yy,95));xs=xx[yy>=y-12]
        x=float(np.median(xs));px,py=point(c,x,580);self.inputs+=1
        return 'catch_fruit',tool('move',x=px,y=py),{'visible_fruit_x':x,'visible_fruit_y':y}

    def tetris(self,v):
        candidates=[(i,c) for i,c in enumerate(v['canvases']) if c['height']>=1.8*c['width']]
        if not candidates:raise UncertainPixels('Tetris court missing')
        i,c=max(candidates,key=lambda pair:pair[1]['height']);a,_=canvas(v,i);h,w=a.shape[:2]
        occupied=np.zeros((20,10),dtype=np.uint8)
        for y in range(20):
            for x in range(10):
                rgb=np.median(a[round((y+.3)*h/20):round((y+.7)*h/20),round((x+.3)*w/10):round((x+.7)*w/10)],axis=(0,1))
                occupied[y,x]=max(rgb)-min(rgb)>70 and max(rgb)>90
        if not hasattr(self,'settled'):self.settled=np.zeros((20,10),dtype=np.uint8);self.tet_target=None;self.last_tet_y=0
        if self.tet_target and self.tet_target.get('dropping'):
            new=occupied.copy();new[self.settled.astype(bool)]=0
            positions=np.argwhere(new)
            top=[(int(y),int(x)) for y,x in positions if y<5]
            if len(top)==4 and self.last_tet_y>5:
                self.settled=self.tet_target['next_board'];self.tet_target=None
        extra=occupied.copy();extra[self.settled.astype(bool)]=0
        coords=[(int(y),int(x)) for y,x in np.argwhere(extra)]
        if len(coords)!=4:raise WaitForPixels('Tetris clearing/spawning animation')
        ymin=min(y for y,x in coords);xmin=min(x for y,x in coords)
        shape=tuple(sorted((y-ymin,x-xmin) for y,x in coords));self.last_tet_y=ymin
        def land(s,left):
            if any(left+x<0 or left+x>=10 for y,x in s):return None
            y=0
            while y<20 and all(y+dy<20 and not self.settled[y+dy,left+dx] for dy,dx in s):y+=1
            y-=1
            if y<0:return None
            board=self.settled.copy()
            for dy,dx in s:board[y+dy,left+dx]=1
            lines=int(np.all(board,axis=1).sum());keep=board[~np.all(board,axis=1)]
            board=np.vstack([np.zeros((lines,10),dtype=np.uint8),keep])
            heights=[];holes=0
            for col in range(10):
                filled=np.flatnonzero(board[:,col]);height=0 if not len(filled) else 20-int(filled[0]);heights.append(height)
                if height:holes+=int((board[20-height:,col]==0).sum())
            score=76*lines-51*sum(heights)-356*holes-18*sum(abs(heights[j]-heights[j+1]) for j in range(9))
            return score,board
        if self.tet_target is None:
            best=None;s=shape
            for rotation in range(4):
                for left in range(11-(max(x for y,x in s)+1)):
                    result=land(s,left)
                    if result and (best is None or result[0]>best[0]):best=(result[0],rotation,left)
                height=max(y for y,x in s)+1;s=tuple(sorted((x,height-1-y) for y,x in s))
            if best is None:raise UncertainPixels('no visible Tetris placement')
            self.tet_target={'rotations':best[1],'left':best[2]}
        target=self.tet_target
        if target['rotations']:
            target['rotations']-=1;key='ArrowUp'
        else:
            # Re-evaluate the actually rendered orientation. A rotation may be
            # rejected near a wall; never chase a column legal only for an
            # imagined narrower orientation.
            signature=shape
            if target.get('visible_shape')!=signature:
                options=[(land(shape,left),left) for left in range(10-max(x for y,x in shape))]
                options=[(r,left) for r,left in options if r is not None]
                if not options:raise UncertainPixels('no placement for actual orientation')
                target['left']=max(options,key=lambda pair:pair[0][0])[1];target['visible_shape']=signature
            if xmin!=target['left']:
                key='ArrowLeft' if xmin>target['left'] else 'ArrowRight'
                self.inputs+=1
                return 'place_tetromino',tool('press_key',key=key,hold_ms=1),{'visible_cells':coords,'planned_left':target['left']}
            result=land(shape,xmin)
            if not result:raise UncertainPixels('Tetris landing inconsistent')
            target['next_board']=result[1]
            if 'jg_tetris' in self.game:target['dropping']=True;key='ArrowDown'
            else:self.settled=result[1];self.tet_target=None;key='Space'
        self.inputs+=1
        return 'place_tetromino',tool('press_key',key=key,hold_ms=1),{'visible_cells':coords,'planned_left':target['left']}

    def lunar(self,v):
        a,c=canvas(v);h,w=a.shape[:2];r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
        pad=(g>r+65)&(g>b+65);pad[:180]=False;py,px=np.where(pad)
        if len(px)<30:raise UncertainPixels('landing pad not visible')
        pad_x=float(np.median(px));pad_y=float(np.percentile(py,90))
        if hasattr(self,'ship'):
            oldx,oldy=self.ship;lo,hi=max(0,int(oldx)-45),min(w,int(oldx)+46);top,bot=max(100,int(oldy)-45),min(h-20,int(oldy)+46)
        else:lo,hi=int(w*.25),int(w*.75);top,bot=int(h*.08),int(h*.18)
        region=a[top:bot,lo:hi];rr,gg,bb=region[:,:,0],region[:,:,1],region[:,:,2]
        cy,cx=np.where((gg>rr+18)&(bb>gg+8)&(bb>180))
        if len(cx)<3:raise UncertainPixels('lander window not visible')
        x=float(np.median(cx))+lo;y=float(np.median(cy))+top+2
        dt=.05
        if hasattr(self,'ship'):
            vx=(x-self.ship[0])/dt;vy=(y-self.ship[1])/dt
            self.ship_v=(.6*self.ship_v[0]+.4*vx,.6*self.ship_v[1]+.4*vy)
        else:self.ship_v=(0.,0.)
        self.ship=(x,y);vx,vy=self.ship_v
        # Visible footpads indicate orientation; use the previous estimate only
        # when the tiny bitmap is temporarily aliased between rotations.
        left,top=max(0,int(x)-19),max(0,int(y)-19);patch=a[top:int(y)+20,left:int(x)+20]
        rr,gg,bb=patch[:,:,0],patch[:,:,1],patch[:,:,2];yy,xx=np.indices(rr.shape)
        radius=(xx+left-x)**2+(yy+top-y)**2
        feet=(rr>=125)&(rr<=150)&(gg>=135)&(gg<=158)&(bb>=165)&(bb<=190)&(radius>100)&(radius<290)
        fy,fx=np.where(feet)
        if len(fx)>2:self.angle=math.atan2(-(float(np.mean(fx))+left-x),float(np.mean(fy))+top-y)
        angle=getattr(self,'angle',0.)
        alt=max(1,pad_y-y-12);desired_v=min(65.,math.sqrt(2*45*alt)*.6)
        ax=max(-32,min(32,(pad_x-x)*.12-vx*1.1))
        target_angle=max(-.5,min(.5,-math.asin(ax/92))) if alt>60 else max(-.18,min(.18,-math.asin(ax/92)))
        keys=[]
        if angle<target_angle-.08:keys.append('ArrowRight')
        elif angle>target_angle+.08:keys.append('ArrowLeft')
        if vy>desired_v or (abs(ax)>6 and vy>12 and alt>140):keys.append('ArrowUp')
        if not keys:raise WaitForPixels('coast toward visible landing pad')
        self.inputs+=1
        return 'lander_control',tool('sequence',steps=[{'keys':keys,'buttons':[],'duration_ms':50}]),{'visible_ship':[x,y],'visible_pad':[pad_x,pad_y],'measured_velocity':[vx,vy]}
