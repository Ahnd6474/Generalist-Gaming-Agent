"""Collection-side controllers using visible pixels/text, not native telemetry."""
from collections import Counter, deque
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from diversity_teacher import UncertainPixels, WaitForPixels, tool
from expansion_teachers import ExpansionTeacher
from rendered_teacher import canvas, middle, point

ROOT = Path(__file__).resolve().parents[1]


class UIExpansionTeacher(ExpansionTeacher):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visits = Counter()
        self.explored_world = set()
        self.camera_origin = (0, 0)
        self.last_move = None
        self.previous_grid = None
        if "diegeist" in self.game:
            folder = ROOT / ".tools/ui-teacher-assets-v1"
            cert = json.loads((folder / "manifest.json").read_text())
            self.templates = {}
            for name, digest in cert["files_sha256"].items():
                raw = (folder / name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError("static teacher sprite changed")
                self.templates[name[:-4]] = np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"))

    def success_ready(self):
        if 'pixel_painter' in self.game:
            return getattr(self,'paint_color',0)>=3
        if 'phaser_platformer' in self.game:
            positions=getattr(self,'platform_positions',[])
            return self.inputs>=5 and positions and max(positions)-min(positions)>=80
        return self.inputs>=3

    def select(self, state, raw):
        if self.stage == 0:
            self.stage = 1
            return "observe", tool("scene_snapshot", name="initial", include_texts="diegeist" in self.game), {}
        if state.get("program_left_s", 0) > 0 or state.get("held", {}).get("buttons"):
            raise WaitForPixels("finish previously scheduled public input")
        if "pixel_painter" in self.game:
            swatches=[e for e in self.view['elements'] if e['shape']=='swatch']
            if len(swatches)<12:raise UncertainPixels('visible palette incomplete')
            if not hasattr(self,'paint_choices'):
                self.paint_choices=self.rng.sample(range(len(swatches)),3)
                self.paint_cells=[(self.rng.randrange(2,30)*16+8,self.rng.randrange(2,30)*16+8) for _ in range(3)]
                self.paint_cells=list(dict.fromkeys(self.paint_cells))
                if len(self.paint_cells)!=3:raise UncertainPixels('duplicate sampled paint cells')
            index=getattr(self,'paint_color',0)
            if index>=3:raise WaitForPixels('observe completion of three distinct colors')
            if not getattr(self,'paint_ready',False):
                self.paint_ready=True;swatch=swatches[self.paint_choices[index]];x,y=middle(swatch)
                self.inputs+=1
                return 'select_color',tool('click',x=x,y=y),{'visible_palette_color':swatch['background']}
            _,c=canvas(self.view);cx,cy=self.paint_cells[index];x,y=point(c,cx,cy)
            if not (0<=x<1280 and 0<=y<720):raise UncertainPixels('paint cell clipped')
            self.paint_color=index+1;self.paint_ready=False;self.inputs+=1
            return 'paint_color',tool('click',x=x,y=y),{'visible_cell':[cx,cy]}
        if "diegeist" in self.game:
            return self.dungeon(state, raw)
        if "phaser_platformer" in self.game:
            return self.platformer(state, raw)
        raise UncertainPixels("unsupported UI expansion game")

    def dungeon(self, state, raw):
        # Menu recognition comes from displayed text/OCR only. The teacher never
        # receives native state, monster coordinates, unexposed tiles or rewards.
        a, c = canvas(self.view)
        if not getattr(self,'find_start_requested',False):
            self.find_start_requested=True
            return 'find_start',tool('find_ui',query='Start Run'),{'goal':'locate the displayed start control before input'}
        if not getattr(self,'find_start_consumed',False):
            self.find_start_consumed=True
            results=state.get('returned_results',[])
            result=next((v.get('result',{}) for v in reversed(results) if v.get('tool')=='find_ui'),{})
            if result.get('status')=='unique':
                x,y=map(round,result['target']['center']);self.inputs+=1
                return 'start_ui_input',tool('click',x=x,y=y),{'literal_label':'Start Run','tool_location_used':True}
        if getattr(self,'dungeon_seen',False):
            def key(name, kind, evidence):
                self.inputs += 1
                return kind, tool('press_key',key=name,hold_ms=1), evidence
            return self.dungeon_grid(a,c,key)
        labels = self.ocr(raw)
        texts = " ".join(t["text"] for t in labels if t["score"] >= .7)
        def key(name, kind, evidence):
            self.inputs += 1
            return kind, tool("press_key", key=name, hold_ms=1), evidence
        if any(t['text'].strip().upper()=='DIEGEIST' for t in labels) or "Pick a class" in texts or "Select class" in texts:
            return key("Enter", "start_class", {"visible_menu": "class selection"})
        if re.search(r'Town\s*Lv',texts) or "Shelter or building" in texts:
            if not getattr(self, "town_stepped", False):
                self.town_stepped = True
                return key("ArrowUp", "approach_shelter", {"visible_scene": "town; shelter directly above starting player"})
            return key("Enter", "enter_shelter", {"visible_instruction": "Enter: Shelter or building"})
        if "Start Run" in texts or "START RUN" in texts.upper():
            return key("Enter", "start_run", {"visible_menu": "Start Run"})
        if not any(t in texts for t in ["Floor", "HP:", "HP "]):
            raise WaitForPixels("dungeon HUD or menu text not ready")
        self.dungeon_seen=True
        return self.dungeon_grid(a, c, key)

    def dungeon_grid(self, a, c, key):
        # The pinned renderer draws 16px artwork at 2x in the documented 960x720
        # viewport. Only the visible dungeon bitmap above its HUD is sampled.
        if a.shape[:2] != (720, 960):
            raise UncertainPixels("uncalibrated dungeon viewport")
        tile = 32; oy = 2; rows = 17; cols = 30
        tiles = a[oy:oy+rows*tile, :cols*tile].reshape(rows,tile,cols,tile,3).transpose(0,2,1,3,4)[:,:,::2,::2].astype(float)
        flat = tiles.reshape(-1,16,16,3)
        player = self.templates["player_fighter"]
        mask = player[:,:,3] > 200
        errors = ((flat[:,mask]-player[:,:,:3][mask])**2).mean(axis=(1,2))
        pidx = int(errors.argmin())
        if errors[pidx] > 120:
            raise WaitForPixels("player sprite moving/occluded; wait for a clean rendered tile")
        py, px = divmod(pidx, cols)
        terrain_names = [n for n in self.templates if n.startswith(("wilds_","cave_","dungeon_","eldritch_"))]
        # Full artwork distinguishes a door from floor: their border pixels can
        # be identical. Entity tiles are recognized separately below.
        terrain_errors = np.stack([((flat-self.templates[n][:,:,:3])**2).mean((1,2,3)) for n in terrain_names],axis=1)
        best = terrain_errors.argmin(1)
        terrain = np.array([terrain_names[i].split("_",1)[1] for i in best],dtype=object).reshape(rows,cols)
        confidence = terrain_errors.min(1).reshape(rows,cols)
        visible = (tiles.mean((2,3,4))>18) & (confidence<350)
        passable = visible & np.isin(terrain,["floor","corridor","door","door_open","stairs_down"])
        passable[py,px] = True
        enemies = []
        for name, sprite in self.templates.items():
            if name not in {'bat','boss_bone_lord','boss_brood_mother','boss_rat_king','boss_tyrant',
                            'cultist','demon','leech','rat','skeleton','skeleton_archer','slime','zombie'}:
                continue
            alpha = sprite[:,:,3]>200
            if alpha.sum()<12 or alpha.all():
                continue
            err = ((flat[:,alpha]-sprite[:,:,:3][alpha])**2).mean((1,2))
            for index in np.flatnonzero(err<60):
                y,x=divmod(int(index),cols)
                if (y,x)!=(py,px):
                    enemies.append((y,x,name))
                    passable[y,x]=True
        enemies = list(dict.fromkeys(enemies))
        # Align a map made only from seen pixels after camera-follow motion.
        if self.previous_grid is not None and self.last_move:
            old, old_py, old_px = self.previous_grid
            dy,dx = self.last_move
            # Camera follows every dungeon step, so a successful step translates
            # the surrounding visible tile pattern in the opposite direction.
            def mismatch(shift_y,shift_x):
                yy0=max(0,shift_y);yy1=min(rows,rows+shift_y)
                xx0=max(0,shift_x);xx1=min(cols,cols+shift_x)
                before=old[yy0-shift_y:yy1-shift_y,xx0-shift_x:xx1-shift_x]
                after=terrain[yy0:yy1,xx0:xx1]
                return float(np.mean(before!=after))
            moved = mismatch(-dy,-dx)+.005 < mismatch(0,0)
            if moved:
                self.camera_origin=(self.camera_origin[0]+dy,self.camera_origin[1]+dx)
        self.previous_grid=(terrain.copy(),py,px);self.last_move=None
        cy,cx=self.camera_origin
        self.visits[(py+cy,px+cx)] += 1
        for y,x in zip(*np.where(visible)):
            self.explored_world.add((int(y)+cy,int(x)+cx))
        adjacent=[e for e in enemies if abs(e[0]-py)+abs(e[1]-px)==1]
        if adjacent:
            y,x,name=adjacent[0];dy,dx=y-py,x-px
            attack={(-1,0):"w",(1,0):"s",(0,-1):"a",(0,1):"d"}[(dy,dx)]
            return key(attack,"directional_combat",{"visible_enemy":[x*32+16,y*32+oy+16],"sprite_match":name,"documented_rule":"WASD attacks; arrows move"})
        # BFS through the currently visible walkable tiles. Seek visible enemies
        # first, then doors/frontiers and unvisited cells; no hidden map search.
        q=deque([(py,px)]);paths={(py,px):[]}
        while q:
            y,x=q.popleft()
            for dy,dx in [(0,1),(1,0),(0,-1),(-1,0)]:
                nxt=(y+dy,x+dx)
                if 0<=nxt[0]<rows and 0<=nxt[1]<cols and passable[nxt] and nxt not in paths:
                    paths[nxt]=paths[(y,x)]+[(dy,dx)];q.append(nxt)
        choices=[]
        for (y,x),path in paths.items():
            if not path:continue
            near_enemy=any(abs(y-ey)+abs(x-ex)<=1 for ey,ex,_ in enemies)
            frontier=any(0<=y+dy<rows and 0<=x+dx<cols and not visible[y+dy,x+dx] for dy,dx in [(0,1),(1,0),(0,-1),(-1,0)])
            door=terrain[y,x]=='door'
            reward=1000*near_enemy+70*door+20*frontier-12*self.visits[(y+cy,x+cx)]-len(path)
            choices.append((reward, -len(path),y,x,path))
        if not choices:raise UncertainPixels("no visible walkable route")
        _,_,y,x,path=max(choices);dy,dx=path[0];self.last_move=(dy,dx)
        move={(-1,0):"ArrowUp",(1,0):"ArrowDown",(0,-1):"ArrowLeft",(0,1):"ArrowRight"}[(dy,dx)]
        return key(move,"visible_route",{"visible_target":[x*32+16,y*32+oy+16],"visible_enemies":len(enemies),"seen_pixel_map_only":True})

    def platformer(self, state, raw):
        from submission.visual_motor import components
        # WebGL toDataURL may return a cleared back buffer; use the actual
        # actor-visible screenshot, not an engine framebuffer readback.
        a=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'),dtype=np.int16)
        r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
        purple=(r>90)&(b>100)&(g<120)&(b>g+25)
        bodies=[v for v in components(purple,scale=1,minimum=8) if 5<v[2]-v[0]<40 and 3<v[3]-v[1]<45]
        if not bodies:raise WaitForPixels("visible player sprite not isolated")
        # Player hat and clothes are adjacent; their robust purple centroid gives
        # a current-screen target without reading Phaser sprites or the camera.
        ys,xs=np.where(purple);px=float(np.median(xs));py=float(np.median(ys))
        if not hasattr(self,'platform_positions'):self.platform_positions=[]
        self.platform_positions.append(px)
        yellow=(r>230)&(g>160)&(g<235)&(b<140)
        stars=[]
        for box in components(yellow,scale=1,minimum=18):
            x0,y0,x1,y1,_=box;x=(x0+x1)/2;y=(y0+y1)/2
            if 8<x1-x0<32 and 8<y1-y0<32 and abs(x-px)+abs(y-py)>35:
                stars.append((x,y))
        if not stars:raise WaitForPixels("no visible star target")
        # Prefer reachable same-level stars; jump toward raised ones when needed.
        x,y=min(stars,key=lambda p:abs(p[0]-px)+1.4*abs(p[1]-py)+(400 if p[1]<py-280 else 0))
        dx=x-px;keys=[]
        if abs(dx)>10:keys.append('ArrowRight' if dx>0 else 'ArrowLeft')
        if y<py-35:keys.append('Space')
        self.inputs+=1
        return 'platform_star',tool('sequence',steps=[{'keys':keys,'buttons':[],'duration_ms':100}]),{
            'visible_player':[round(px),round(py)],'visible_star':[round(x),round(y)],'rule':'approach visible star; jump toward higher platforms'}
