"""Isolated automated recording/conversion plumbing test, not human training data."""
import asyncio
import json
import queue
import threading
import uuid
from unittest.mock import patch

from human_play.record import ROOT,RUNTIME
from training.registry import get_game
from human_play.recording import record_play,convert_plays,write_json


async def main():
    root=ROOT/'.tools/human-play-smoke'/uuid.uuid4().hex;folder=root/'raw'/'automated-test'
    stop=threading.Event();notes=queue.Queue();notes.initial_goal='Automated recorder plumbing test, not a human demonstration.'
    async def play(page):
        await page.wait_for_function('window.__humanState().published_seq>=0')
        await page.keyboard.down('Enter');await asyncio.sleep(.15);await page.keyboard.up('Enter')
        await page.mouse.move(100,150);await page.mouse.down();await asyncio.sleep(.1);await page.mouse.up()
        notes.put({'text':'Automated note saved through recorder queue.','view_seq':0})
        await asyncio.sleep(.3);await page.keyboard.press('F8')
    game=get_game('general_target_v1',store=RUNTIME/'data/games')
    # Any attempt to start the existing HTTP asset server fails this test.
    with patch('gga.browser.ThreadingHTTPServer',side_effect=AssertionError('no server allowed')):
        meta=await record_play(game,folder,seed=381234,seconds=8,fps=10,stop=stop,notes=notes,
            headless=True,on_ready=play,source='automated-integration-test')
    result=convert_plays([folder],root/'converted')
    events=[json.loads(s) for s in (folder/'events.jsonl').read_text(encoding='utf-8').splitlines()]
    kinds={e['kind'] for e in events}
    assert meta['status']=='complete' and meta['frames']>0,meta
    assert {'keydown','keyup','pointerdown','pointerup','note'}<=kinds,kinds
    assert result['rows']>=5 and result['audit_status']=='deferred',result
    proof={'scope':'automated actual local game input/recording/conversion test; not human demonstrations',
        'server_created':False,'frames':meta['frames'],'events':len(events),'event_kinds':sorted(kinds),
        'converted_rows':result['rows'],'recording':str(folder),'source':'automated-integration-test',
        'user_data_audit_performed':False}
    write_json(root/'result.json',proof);write_json(ROOT/'.tools/human-play-smoke/latest.json',proof)
    print(json.dumps(proof,indent=2),flush=True)


if __name__=='__main__':asyncio.run(main())
