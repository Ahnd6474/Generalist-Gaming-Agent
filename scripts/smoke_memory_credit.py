"""Native Memory audit correctness only; never output training demonstrations."""
import asyncio,json,sys
from human_play.paths import ROOT,configure_runtime,RUNTIME
configure_runtime();sys.path.insert(0,str(RUNTIME))
from training.registry import get_game
from training.delta_telemetry import DeltaTrainingBrowser,instrument_delta
from tower_environment import compose_hooks
from memory_credit_environment import instrument


async def main():
    game=get_game('general_memory_v1',store=ROOT/'.tools/ui-expansion-training-v1/game-runtime/data/games')
    game=compose_hooks(instrument_delta(instrument(game)));browser=DeltaTrainingBrowser(game,9935001)
    try:
        await browser.start();r=await browser.read();assert r['state']=='playing',r
        initial=r['details']['memory_audit'];assert initial['contract']=='memory-input-outcome-v1'
        await browser.page.eval_on_selector('.card','el=>el.click()')
        r=await browser.read();assert r['details']['memory_audit']['events'][-1]['kind']=='first_reveal'
        await browser.page.eval_on_selector('.card','el=>el.click()')
        r=await browser.read();assert r['details']['memory_audit']['events'][-1]['kind']=='ignored_faceup'
        # Private DOM labels are used solely by this tiny functional test to
        # exercise both native branches, never by actor/tool/data collection.
        await browser.page.evaluate("""()=>{const c=[...document.querySelectorAll('.card')];
          c.find(x=>x!==c[0]&&x.dataset.icon!==c[0].dataset.icon).click();}""")
        r=await browser.read();assert r['details']['moves']==1 and r['details']['pairs']==0
        assert r['details']['memory_audit']['events'][-1]['kind']=='mismatch'
        await browser.run_frames(60)
        await browser.page.evaluate("""()=>{const c=[...document.querySelectorAll('.card')];
          c[0].click();c.find(x=>x!==c[0]&&x.dataset.icon===c[0].dataset.icon).click();}""")
        r=await browser.read();assert r['details']['pairs']==1
        events=r['details']['memory_audit']['events']
        assert events[-1]['kind']=='match'
        await browser.page.eval_on_selector('.card','el=>el.click()')
        r=await browser.read();assert r['details']['memory_audit']['events'][-1]['kind']=='ignored_matched'
        assert all(set(e)=={'serial','generation','kind','cards','moves','pairs'} for e in events)
        report={'passed':True,'branches':['first_reveal','ignored_faceup','mismatch','match','ignored_matched'],
            'hidden_symbols_in_audit':False,'training_records_generated':0,'scope':'functional browser test only'}
        out=ROOT/'.tools/verified-credit-ppo-v1';out.mkdir(parents=True,exist_ok=True)
        (out/'memory-browser-check.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report))
    finally:await browser.close()


if __name__=='__main__':asyncio.run(main())
