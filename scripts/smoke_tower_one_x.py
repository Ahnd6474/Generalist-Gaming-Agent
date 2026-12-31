"""Actual local browser control-contract check; no model performance claim."""
import json
from human_play.paths import ROOT,configure_runtime
configure_runtime()


def main():
    from training.env import BrowserEnv
    from training.registry import get_game
    from gga.protocol import Action
    from tower_environment import constrain,check_reading
    game=get_game('general_tower_v2',store=ROOT/'.tools/ui-expansion-training-v1/game-runtime/data/games')
    game=constrain(game);proof=[]
    with BrowserEnv(game,seed=1,max_seconds=30) as env:
        r=env.reset();check_reading(r.info['reading'])
        env.step(Action('click',{'x':400,'y':530}))
        for i in range(3):
            box=env._runner.run(env.browser.page.locator('#speedBtn').bounding_box())
            r=env.step(Action('click',{'x':round(box['x']+box['width']/2),'y':round(box['y']+box['height']/2)}))
            proof.append(check_reading(r.info['reading'])['speed'])
        r=env.step(Action('press_key',{'key':'1','hold_ms':50}));selected=check_reading(r.info['reading'])['build_type']
        r=env.step(Action('press_key',{'key':'1','hold_ms':50}));unselected=check_reading(r.info['reading'])['build_type']
        r=env.reset();reset_speed=check_reading(r.info['reading'])['speed']
    result={'passed':proof==[1,1,1] and selected=='arrow' and unselected is None and reset_speed==1,
        'speed_after_button_clicks':proof,'selection_toggle':[selected,unselected],'speed_after_reset':reset_speed,
        'scope':'scripted contract test only; no model actions/labels or autoplay controller'}
    out=ROOT/'.tools/tower-wave-v1';out.mkdir(exist_ok=True)
    (out/'browser-check.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
    if not result['passed']:raise ValueError('Tower1x environment test failed')


if __name__=='__main__':main()
