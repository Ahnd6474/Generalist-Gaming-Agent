"""Actual Tower input/resize and HiDPI capture regression; automated test only."""
import asyncio
import json
import queue
import threading
import uuid

from human_play.paths import ROOT,RUNTIME,configure_runtime
configure_runtime()
from human_play.recording import FrameStream,record_play,convert_plays,write_json
from training.registry import get_game


async def main():
    from playwright.async_api import async_playwright
    from gga.browser import chromium_args,chromium_env
    root=ROOT/'.tools/human-play-layout'/uuid.uuid4().hex;root.mkdir(parents=True)
    # DPR2 output is in CSS coordinates and capture does not alter the viewport.
    async with async_playwright() as pw:
        args=chromium_args(True);browser=await pw.chromium.launch(headless=True,args=args,env=chromium_env(args))
        context=await browser.new_context(viewport={'width':420,'height':300},device_scale_factor=2)
        page=await context.new_page();await page.set_content('<style>body{margin:0;background:#123456}</style><button>test</button>')
        cdp=await context.new_cdp_session(page)
        stream=FrameStream(cdp);await stream.start()
        before=await page.evaluate('({w:innerWidth,h:innerHeight,dpr:devicePixelRatio,ow:outerWidth,oh:outerHeight})')
        sizes=[]
        for index in range(6):
            await page.evaluate('(i)=>document.body.style.background=`rgb(${40+i*20},50,90)`',index)
            jpeg,size,_=await stream.next(timeout=2);sizes.append(size)
        after=await page.evaluate('({w:innerWidth,h:innerHeight,dpr:devicePixelRatio,ow:outerWidth,oh:outerHeight})')
        assert before==after,(before,after)
        assert all(size[0]/size[1]==420/300 for size in sizes),sizes
        await stream.close()
        await browser.close()
    stop=threading.Event();notes=queue.Queue();stages=[]
    async def play(page):
        await page.wait_for_function('__humanState().published_seq>=0')
        await page.locator('#startBtn').click()
        await page.keyboard.press('1')
        box=await page.locator('#game').bounding_box()
        await page.mouse.click(box['x']+box['width']*.85,box['y']+box['height']*.10)
        await page.wait_for_function('document.querySelector("#gold").textContent.trim()==="130"')
        await page.locator('#waveBtn').click()
        # Only this test changes the viewport. Recorder code never does.
        for width,height in [(1040,780),(820,660)]:
            await page.set_viewport_size({'width':width,'height':height})
            await asyncio.sleep(.3)
            layout=await page.evaluate('''() => ({width:innerWidth,height:innerHeight,
                overflow:getComputedStyle(document.body).overflow,
                bar:(()=>{const r=document.querySelector('.bar').getBoundingClientRect();return {x:r.x,y:r.y,right:r.right,bottom:r.bottom}})()})''')
            assert layout['bar']['bottom']<=height+1,layout
            assert layout['bar']['right']<=width+1,layout
            await page.locator('.card[data-type="frost"]').click()
            stages.append(layout)
            await page.keyboard.press('Escape')
        await page.keyboard.press('F8')
    game=get_game('general_tower_v2',store=RUNTIME/'data/games')
    folder=root/'raw'/'automated-layout-test'
    meta=await record_play(game,folder,seed=39001,seconds=12,fps=10,stop=stop,notes=notes,
        headless=True,on_ready=play,source='automated-layout-regression')
    assert meta['status']=='complete',meta
    converted=convert_plays([folder],root/'converted')
    frames=[json.loads(s) for s in (folder/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
    proof={'scope':'automated code regression, not human data audit','hidpi_before':before,'hidpi_after':after,
        'hidpi_saved_sizes':sizes,'tower_layouts':stages,'tower_placed_gold':130,
        'frame_sizes':sorted({tuple(f['image_size']) for f in frames}),
        'converted_rows':converted['rows'],'recording':str(folder),'data_audit_performed':False}
    write_json(root/'result.json',proof);write_json(ROOT/'.tools/human-play-layout/latest.json',proof)
    print(json.dumps(proof,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':asyncio.run(main())
