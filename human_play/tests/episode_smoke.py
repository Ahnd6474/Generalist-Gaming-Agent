"""Actual public Memory Restart -> two episodes, with original files intact."""
import asyncio
import json
import queue
import threading
import uuid

from human_play.paths import ROOT,RUNTIME,configure_runtime
configure_runtime()
from human_play.recording import record_play,convert_plays,write_json
from human_play.episodes import source_signature,read_lines
from training.registry import get_game


async def main():
    root=ROOT/'.tools/human-play-episode-smoke'/uuid.uuid4().hex
    raw=root/'raw'/'automated-memory-restart';stop=threading.Event();notes=queue.Queue()
    async def play(page):
        await page.wait_for_function('__humanState().published_seq>=0')
        await page.locator('.card').nth(0).click();await asyncio.sleep(.2)
        await page.locator('.card').nth(1).click();await asyncio.sleep(.2)
        await page.locator('#restartBtn').click();await asyncio.sleep(.6)
        await page.locator('.card').nth(0).click();await asyncio.sleep(.2)
        await page.keyboard.press('F8')
    game=get_game('general_memory_v1',store=RUNTIME/'data/games')
    meta=await record_play(game,raw,seed=31233,seconds=10,fps=10,stop=stop,notes=notes,
        headless=True,on_ready=play,source='automated-episode-regression')
    assert meta['status']=='complete',meta
    before=source_signature(raw)
    result=convert_plays([raw],root/'converted',make_zip=False,annotations=root/'none')
    assert source_signature(raw)==before
    assert result['episode_count']==2,result
    episodes=read_lines(root/'converted/episodes.jsonl')
    chunks=read_lines(root/'converted/trajectory-chunks.jsonl')
    assert episodes[1]['boundary']['method']=='recorded-public-ui-click',episodes
    assert len({r['source_episode'] for r in chunks})==2
    assert all('outcome_evidence_frame' not in json.dumps(c['messages']) for c in chunks)
    proof={'scope':'automated native game restart regression, not user data screening',
        'episodes':episodes,'chunks':len(chunks),'frames':meta['frames'],'raw_unchanged':True,'folder':str(root)}
    write_json(ROOT/'.tools/human-play-episode-smoke/latest.json',proof)
    print(json.dumps(proof,ensure_ascii=False,indent=2))


if __name__=='__main__':asyncio.run(main())
