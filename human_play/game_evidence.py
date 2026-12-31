"""Public screenshot evidence for the saved human games; no game-state access.

Numeric templates are fitted to existing, high-confidence public OCR labels.
Missing or ambiguous readings stay unknown. Detectors are scoped to the
reviewed 2880x1530 recordings and never certify optimality or native events.
"""
from collections import deque
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageFilter

from human_play.paths import ROOT, configure_runtime
configure_runtime()
from human_sft_data import sha
from human_play.tower_bursts import dump


def components(mask, minimum=4):
    seen = np.zeros_like(mask); result = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:continue
        seen[y, x] = True; todo = deque([(int(y), int(x))]); xs = []; ys = []
        while todo:
            yy, xx = todo.popleft(); xs.append(xx); ys.append(yy)
            for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                ny, nx = yy+dy, xx+dx
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; todo.append((ny, nx))
        if len(xs) >= minimum:result.append([min(xs), min(ys), max(xs)+1, max(ys)+1, len(xs)])
    return result


FIELDS = {
    'general_target_v1': {'hits': ([215, 50, 313, 111], 'dark'), 'misses': ([380, 50, 490, 111], 'dark'),
        'score': ([20, 50, 190, 112], 'dark')},
    'independent_hextris_v1': {'score': ([1275, 685, 1605, 835], 'white')},
    'independent_phaser_platformer_v1': {'score': ([297, 115, 470, 184], 'white')},
    'independent_pixel_hop_v1': {'score': ([913, 385, 1009, 411], 'gold')},
    'off_line': {'score': ([945, 260, 1140, 370], 'blue')},
    'general_pong_v1': {'own': ([1305, 255, 1395, 335], 'dark'), 'opponent': ([1460, 255, 1550, 335], 'dark')},
}


def mask_crop(image, box, mode):
    a = np.asarray(image.crop(box).convert('RGB'), dtype=np.int16)
    lo, hi = a.min(2), a.max(2)
    if mode == 'dark':return (a.mean(2) < 165) & (hi-lo > 20)
    if mode == 'white':return lo > 205
    if mode == 'blue':return (a[:, :, 2] > 190) & (a[:, :, 2]-a[:, :, 0] > 75)
    if mode == 'gold':return (a[:, :, 0] > 60) & (a[:, :, 0] > a[:, :, 1]*1.2) & (a[:, :, 0] > a[:, :, 2]*1.8)
    return (hi > 175) & ((hi-lo > 45) | (lo > 190))


def glyphs(mask):
    active = mask.sum(0) >= 2; groups = []; start = None
    for i, on in enumerate([*active, False]):
        if on and start is None:start = i
        if not on and start is not None:
            part = mask[:, start:i]; ys = np.flatnonzero(part.any(1))
            if len(ys) >= 5 and i-start >= 2 and int(part.sum()) >= 12:
                part = part[ys[0]:ys[-1]+1]
                if part.shape[0] >= mask.shape[0]*.35:
                    groups.append(part)
            start = None
    return groups


def normalized(glyph):
    return np.asarray(Image.fromarray(glyph.astype('uint8')*255).resize((24, 40), Image.Resampling.NEAREST)) > 128


def field_glyphs(game, field, image):
    box, mode = FIELDS[game][field]; mask = mask_crop(image, box, mode)
    if game == 'independent_pixel_hop_v1':
        # Six fixed-pitch HUD digits have touching glow/scanline pixels.
        # Their public font/layout was checked against the saved screenshots.
        parts = [mask[:, i*16:(i+1)*16] for i in range(6)]
        return parts if all(int(p.sum()) > 12 for p in parts) else []
    return glyphs(mask)


def ocr_label(game, field, obs):
    texts = [t for t in obs.get('texts', []) if t.get('score', 0) >= .95]
    if game == 'general_target_v1':
        if not any(t['text'].strip().upper() == 'HITS' and t['box'][1] < 50 for t in texts):return None
        cx = {'score': 95, 'hits': 263, 'misses': 429}[field]
        choices = [t for t in texts if re.fullmatch(r'\d+', t['text'].strip()) and 45 <= t['box'][1] < 115
            and abs((t['box'][0]+t['box'][2])/2-cx) < 90]
        if choices:return min(choices, key=lambda t: abs((t['box'][0]+t['box'][2])/2-cx))['text'].strip()
    elif game == 'independent_hextris_v1':
        choices = [t for t in texts if re.fullmatch(r'\d+', t['text'].strip()) and 650 < t['box'][1] < 850]
        if len(choices) == 1:return choices[0]['text'].strip()
    elif game == 'independent_phaser_platformer_v1':
        for t in texts:
            m = re.search(r'Score\s*:\s*(\d+)', t['text'], re.I)
            if m and t['box'][1] < 250:return m[1]
    elif game == 'independent_pixel_hop_v1':
        for t in texts:
            m = re.search(r'SCORE\s*(\d+)', t['text'], re.I)
            if m:return m[1]
    return None


class DigitBank:
    def __init__(self, rec, extra_ocr=None):
        self.game = rec.meta['game']; self.examples = {}; self.proofs = []; self.validation = []
        for field, (box, mode) in FIELDS.get(self.game, {}).items():
            bank = {}; items = []
            for obs in rec.ocr:
                text = ocr_label(self.game, field, obs)
                if text is None:continue
                frame = rec.frame_by_id.get(obs['frame_seq'])
                if not frame:continue
                with Image.open(rec.folder/frame['image']) as image:gs = field_glyphs(self.game, field, image)
                if len(gs) != len(text):continue
                items.append((obs['frame_seq'], text, gs))
            # Leave out every third public OCR example to check this reader.
            fitting = [item for i, item in enumerate(items) if i % 3 != 2]
            for seq, text, gs in fitting:
                for digit, glyph in zip(text, gs):
                    bank.setdefault(digit, []).append((normalized(glyph), glyph.shape[1]/glyph.shape[0]))
                self.proofs.append({'field': field, 'frame_seq': seq, 'ocr_value': text})
            self.examples[field] = bank
            for i, (seq, text, gs) in enumerate(items):
                if i % 3 != 2:continue
                value = self.read_glyphs(field, gs)
                self.validation.append({'field': field, 'frame_seq': seq, 'ocr_value': int(text), 'predicted': value})
        self.extra_ocr = extra_ocr

    def add(self, field, text, image):
        gs = field_glyphs(self.game, field, image)
        if len(gs) != len(text) or not text.isdigit():return False
        for digit, glyph in zip(text, gs):
            self.examples.setdefault(field, {}).setdefault(digit, []).append((normalized(glyph), glyph.shape[1]/glyph.shape[0]))
        return True

    def read_glyphs(self, field, gs):
        if not gs:return None
        out = ''
        for g in gs:
            n = normalized(g); ratio = g.shape[1]/g.shape[0]; costs = []
            for digit, examples in self.examples.get(field, {}).items():
                score = min(float((n != template).mean())+.12*abs(ratio-r) for template, r in examples)
                costs.append((score, digit))
            costs.sort()
            if not costs or costs[0][0] > .13 or (len(costs) > 1 and costs[1][0]-costs[0][0] < .025):return None
            out += costs[0][1]
        return int(out)

    def read(self, image):
        return {field: self.read_glyphs(field, field_glyphs(self.game, field, image))
            for field, (box, mode) in FIELDS.get(self.game, {}).items()}

    def summary(self):
        checked = [v for v in self.validation if v['predicted'] is not None]
        return {'fitting_public_ocr_examples': self.proofs, 'leave_out_checks': self.validation,
            'known_digits': {f: sorted(v) for f, v in self.examples.items()},
            'known_readings_checked': len(checked), 'mismatches': sum(v['predicted'] != v['ocr_value'] for v in checked),
            'scope': 'fixed-font screenshot reader, never policy validation; unreadable values remain null'}


def memory_cards(a):
    # Reviewed public grid, 4x4; use the inner card face, not its glowing border.
    matches = []
    for row in range(4):
        for col in range(4):
            x, y = 1115+216*col, 573+216*row
            q = a[y-70:y+70, x-70:x+70]
            r, g, b = q[:, :, 0], q[:, :, 1], q[:, :, 2]
            if float(((g-r > 28) & (g-b > 15) & (g > 150)).mean()) > .5:matches.append(row*4+col)
    return matches


def numeric_tiles(a):
    crop = a[540:1240:2, 1000:1900:2]
    r, g, b = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    mask = ((b-r > 45) & (b-g > 25) & (r < 135) & (b < 205)) | ((g-r > 35) & (g-b > 20) & (g < 190))
    boxes = components(mask, 8)
    centers = [[1000+(x0+x1), 540+(y0+y1)] for x0,y0,x1,y1,n in boxes if 3 <= x1-x0 <= 30 and 5 <= y1-y0 <= 35 and n < 600]
    red = (r-g > 55) & (r-b > 25) & (r > 180)
    big_red = [box for box in components(red, 120) if box[4] > 180 and box[2]-box[0] > 12 and box[3]-box[1] > 12]
    return centers, bool(big_red)


def colored_center(a, kind):
    small = a[::4, ::4]; r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    if kind == 'fighter':
        mask = (r > 120) & (r > g*1.4) & (r > b*1.4); mask[:25] = False; mask[290:] = False
    elif kind == 'phaser':
        mask = (b > 100) & (r > 80) & (b > r*1.15) & (b > g*1.5); mask[:60] = False
    else:
        return None
    found = [q for q in components(mask, 8) if 3 <= q[2]-q[0] <= 28 and 4 <= q[3]-q[1] <= 40]
    if not found:return None
    q = max(found, key=lambda q: q[4]); return [2*(q[0]+q[2]), 2*(q[1]+q[3])]


def target_at(a, point):
    if not point:return False
    x, y = map(round, point); radius = 26
    q = a[max(120, y-radius):min(a.shape[0], y+radius+1), max(0, x-radius):min(a.shape[1], x+radius+1)]
    if not q.size:return False
    r, g, b = q[:, :, 0], q[:, :, 1], q[:, :, 2]
    red = (r > 150) & (r-g > 40) & (r-b > 30)
    purple = (r > 100) & (b > 140) & (b-g > 45) & (r-g > 30)
    return int((red | purple).sum()) >= 55


class Evidence:
    def __init__(self, rec, cache, ocr=None):
        self.rec = rec; self.cache = cache; self.ocr = ocr; self.bank = DigitBank(rec)
        self.code = sha(Path(__file__))
        self.extra = {}

    def numeric_ocr(self, frame, fields):
        key = hashlib.sha256((sha(self.rec.folder/frame['image'])+json.dumps(FIELDS[self.rec.meta['game']],sort_keys=True)+'numeric-ocr-v2').encode()).hexdigest()
        path = self.cache/(key+'.ocr.json')
        if path.exists():return json.loads(path.read_text(encoding='utf-8'))
        if self.ocr is None:return {}
        result = {}
        with Image.open(self.rec.folder/frame['image']) as image:
            for field in fields:
                box, mode = FIELDS[self.rec.meta['game']][field]
                mask = mask_crop(image, box, mode)
                # High-contrast local number crop avoids downscaling thin HUDs.
                q = Image.fromarray((255-mask.astype('uint8')*255)).resize((mask.shape[1]*2, mask.shape[0]*2))
                q = q.filter(ImageFilter.MinFilter(3)).convert('RGB')
                canvas = Image.new('RGB', (q.width+40, q.height+40), 'white'); canvas.paste(q, (20, 20))
                stream = io.BytesIO(); canvas.save(stream, format='PNG'); texts = self.ocr(stream.getvalue())
                numbers = [t['text'].strip().replace('O','0') for t in texts if t.get('score', 0) >= .94]
                numbers = [n for n in numbers if re.fullmatch(r'\d{1,5}', n)]
                if len(numbers) == 1:
                    result[field] = int(numbers[0]); self.bank.add(field, numbers[0], image)
        dump(path, result); return result

    def seed_extra_numbers(self):
        if self.rec.meta['game'] not in {'general_pong_v1', 'off_line'}:return
        # Coarse actual frames teach font shapes; no generated digits or model calls.
        step = 40 if self.rec.meta['game'] == 'off_line' else 150
        for f in self.rec.frames[20::step]:
            values = self.numeric_ocr(f, list(FIELDS[self.rec.meta['game']]))
            if values:
                with Image.open(self.rec.folder/f['image']) as image:
                    for field, value in values.items():self.bank.add(field, str(value), image)

    def frame(self, frame):
        digest = sha(self.rec.folder/frame['image']); key = hashlib.sha256((digest+self.code+self.rec.meta['game']).encode()).hexdigest()
        path = self.cache/(key+'.vision.json')
        if path.exists():
            value = json.loads(path.read_text(encoding='utf-8'))
        else:
            with Image.open(self.rec.folder/frame['image']) as image:
                a = np.asarray(image.convert('RGB'), dtype=np.int16)
                value = {'size': list(image.size)}
                game = self.rec.meta['game']
                if image.size != (2880, 1530):
                    value['unsupported_layout'] = True
                elif game == 'general_memory_v1':value['matched_cards'] = memory_cards(a)
                elif game == 'general_mines_v1':
                    value['number_centers'], value['mine_explosion_color'] = numeric_tiles(a)
                elif game == 'independent_diegeist_v1':value['player'] = colored_center(a, 'fighter')
                elif game == 'independent_phaser_platformer_v1':value['player'] = colored_center(a, 'phaser')
                elif game == 'off_line':
                    q = a[250:1270, 925:1955]; r,g,b = q[:,:,0],q[:,:,1],q[:,:,2]
                    value['live_court'] = float(((r > 225) & (g > 160) & (g < 240) & (b < 180)).mean()) > .5
            dump(path, value)
        # Template bank is separately pinned in the final audit and can grow
        # from real OCR samples, so numbers are intentionally not cached here.
        with Image.open(self.rec.folder/frame['image']) as image:value['numbers'] = self.bank.read(image)
        previous = [o for o in self.rec.ocr if o['frame_seq'] <= frame['seq']]
        value.update(frame_seq=frame['seq'], time_s=frame['t'], image_sha256=digest)
        value['past_ocr'] = previous[-1] if previous else None
        return value

    def paddle(self, frame):
        code = sha(ROOT/'submission/grounded_tools.py')+sha(ROOT/'submission/visual_motor.py')
        digest = sha(self.rec.folder/frame['image']); key = hashlib.sha256((digest+code).encode()).hexdigest()
        old = ROOT/'.tools/curated-followup-sft-v1/pixel-cache'/(key+'.json')
        if old.exists():return json.loads(old.read_text())
        path = self.cache/(key+'.paddle-fast-v1.json')
        if path.exists():return json.loads(path.read_text())
        with Image.open(self.rec.folder/frame['image']) as image:
            if image.size!=(2880,1530):return None
            a=np.asarray(image.convert('RGB').resize((720,383)),dtype=np.int16)
        mask=(a.max(2)-a.min(2)>45)&(a.max(2)>170)
        mask[:94]=False;mask[343:]=False;mask[:,:160]=False;mask[:,560:]=False
        objects=components(mask,3)
        paddles=[q for q in objects if 12<=q[3]-q[1]<=90 and 1<=q[2]-q[0]<=12 and (q[3]-q[1])/max(1,q[2]-q[0])>2.7]
        left=[q for q in paddles if q[0]<250];right=[q for q in paddles if q[0]>490]
        scene=None
        if left and right:
            lp=min(left,key=lambda q:q[0]);rp=max(right,key=lambda q:q[0])
            balls=[q for q in objects if 2<=q[2]-q[0]<=10 and 2<=q[3]-q[1]<=10
                and .5<=(q[2]-q[0])/max(1,q[3]-q[1])<=1.8 and q[0]>lp[2] and q[2]<rp[0]]
            if balls:
                ball=min(balls,key=lambda q:math.dist(((q[0]+q[2])/2,(q[1]+q[3])/2),(360,220)))
                scene={'axis':'vertical','paddle_box':[4*v for v in lp[:4]],'opponent_box':[4*v for v in rp[:4]],
                    'ball':[2*(ball[0]+ball[2]),2*(ball[1]+ball[3])],'bounds':[375,1370],
                    'source':'4x-downsampled ordinary screenshot, no native contact event'}
        dump(path, scene); return scene
