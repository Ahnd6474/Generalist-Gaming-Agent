"""Short isolated headed-window regression for the recorder, not user data."""
import asyncio
import json
import queue
import threading
import uuid

from human_play.paths import ROOT,RUNTIME,configure_runtime
configure_runtime()
from human_play.recording import record_play,write_json
from training.registry import get_game


async def main():
    root=ROOT/'.tools/human-play-native'/uuid.uuid4().hex;stop=threading.Event();notes=queue.Queue()
    samples=[];layout={}
    async def play(page):
        await page.wait_for_function('__humanState().published_seq>=0')
        await asyncio.sleep(.4)
        cdp=await page.context.new_cdp_session(page)
        browser_cdp=await page.context.browser.new_browser_cdp_session()
        info=await cdp.send('Target.getTargetInfo')
        window=await browser_cdp.send('Browser.getWindowForTarget',{'targetId':info['targetInfo']['targetId']})
        for _ in range(6):
            bounds=await browser_cdp.send('Browser.getWindowBounds',{'windowId':window['windowId']})
            metrics=await page.evaluate('({w:innerWidth,h:innerHeight,dpr:devicePixelRatio})')
            samples.append({'bounds':bounds['bounds'],'viewport':metrics})
            await asyncio.sleep(.2)
        assert all(s==samples[0] for s in samples),samples
        await page.locator('#startBtn').click()
        await page.keyboard.press('1')
        box=await page.locator('#game').bounding_box()
        await page.mouse.click(box['x']+box['width']*.85,box['y']+box['height']*.10)
        await page.wait_for_function('document.querySelector("#gold").textContent.trim()==="130"')
        await page.locator('#waveBtn').click()
        layout.update(await page.evaluate('''() => {
            const r=document.querySelector('.bar').getBoundingClientRect();
            return {viewport:[innerWidth,innerHeight],bar_bottom:r.bottom,bar_right:r.right,
                    overflow:getComputedStyle(document.body).overflow};}'''))
        assert layout['bar_bottom']<=layout['viewport'][1]+1,layout
        await page.keyboard.press('F8')
    game=get_game('general_tower_v2',store=RUNTIME/'data/games')
    meta=await record_play(game,root/'raw'/'automated-native-window',seed=39002,seconds=12,fps=10,
        stop=stop,notes=notes,headless=False,on_ready=play,source='automated-native-window-regression')
    assert meta['status']=='complete',meta
    result={'scope':'isolated automated headed-window test, not human data audit','samples':samples,
        'window_stable':True,'layout':layout,'tower_placed_gold':130,'capture_method':meta['capture_method'],
        'recording':str(root/'raw'/'automated-native-window')}
    write_json(root/'result.json',result);write_json(ROOT/'.tools/human-play-native/latest.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':asyncio.run(main())
