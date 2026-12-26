"""Actual Tower button/keyboard pause -> recorder/time freeze -> resume."""
import asyncio
import json
import queue
import threading
import time
import uuid

from human_play.paths import ROOT,RUNTIME,configure_runtime
configure_runtime()
from human_play.recording import record_play,convert_plays,write_json
from training.registry import get_game


async def main():
    root=ROOT/'.tools/human-play-pause'/uuid.uuid4().hex;folder=root/'raw'/'automated-pause-test'
    stop=threading.Event();notes=queue.Queue();updates=[];measurements=[]
    async def status(name):
        until=time.monotonic()+2
        while time.monotonic()<until:
            if updates and updates[-1]['status']==name:return dict(updates[-1])
            await asyncio.sleep(.02)
        raise AssertionError(('status not reached',name,updates[-3:]))
    async def play(page):
        await page.wait_for_function('__humanState().published_seq>=0')
        await page.locator('#startBtn').click()
        await page.locator('#pauseBtn').click()
        first=await status('paused');await asyncio.sleep(.12);first=dict(updates[-1])
        # Wait longer than the entire2s limit: a paused session must survive.
        await page.mouse.move(150,250);await page.keyboard.press('ArrowLeft')
        await asyncio.sleep(2.5)
        second=dict(updates[-1]);assert not page.is_closed()
        assert second['frames']==first['frames'],(first,second)
        assert abs(second['elapsed_s']-first['elapsed_s'])<.001,(first,second)
        assert abs(second['remaining_s']-first['remaining_s'])<.001,(first,second)
        measurements.append({'mode':'pause-button','before':first,'after':second})
        await page.locator('#pauseBtn').click();await status('recording')
        await asyncio.sleep(.15)
        box=await page.locator('#game').bounding_box()
        await page.mouse.click(box['x']+20,box['y']+20)
        await page.keyboard.press('Space');first=await status('paused')
        await asyncio.sleep(.2);second=dict(updates[-1])
        assert abs(first['remaining_s']-second['remaining_s'])<.001,(first,second)
        measurements.append({'mode':'pause-keyboard','before':first,'after':second})
        await page.keyboard.press('Space');await status('recording')
        before=updates[-1]['frames'];await asyncio.sleep(.2)
        assert updates[-1]['frames']>before
        # Let the remaining ACTIVE time expire naturally after resuming.
    game=get_game('general_tower_v2',store=RUNTIME/'data/games')
    meta=await record_play(game,folder,seed=39110,seconds=2,fps=10,stop=stop,notes=notes,
        update=lambda v:updates.append(dict(v)),headless=True,on_ready=play,source='automated-pause-regression')
    assert meta['status']=='complete',meta
    assert meta['paused_seconds']>=2.7 and 2<=meta['active_elapsed_s']<2.4,meta
    assert meta['wall_elapsed_s']>2,meta
    result=convert_plays([folder],root/'converted')
    control=[json.loads(s) for s in (root/'converted/recording-controls.jsonl').read_text(encoding='utf-8').splitlines()]
    transitions=[e['raw_event']['paused'] for e in control if e['raw_event']['kind']=='pause_state']
    assert transitions==[False,True,False,True,False],transitions
    frames=[json.loads(s) for s in (folder/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
    assert not any(f['capture_after'].get('game_paused') for f in frames)
    proof={'scope':'automated actual-game regression; not user-data screening','active_elapsed_s':meta['active_elapsed_s'],
        'paused_seconds':meta['paused_seconds'],'wall_elapsed_s':meta['wall_elapsed_s'],
        'transitions':transitions,'measurements':measurements,'rows':result['rows'],
        'pause_control_events':result['pause_control_events'],'recording':str(folder)}
    write_json(root/'result.json',proof);write_json(ROOT/'.tools/human-play-pause/latest.json',proof)
    print(json.dumps(proof,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':asyncio.run(main())
