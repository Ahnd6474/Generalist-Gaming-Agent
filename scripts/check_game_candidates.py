"""Bounded local-browser feasibility checks; does not register or label training.

Candidate HTTP requests are confined to their own local server. No hidden game
state, network models, original audio modules or policy inference is used.
"""
from __future__ import annotations
import argparse,functools,hashlib,json,os,sys,threading
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'.tools/official-relay-check/site'),str(ROOT)]


class Handler(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass


def run_case(browser,spec,out):
    root=ROOT/spec['root'];server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(root)))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();port=server.server_port
    context=browser.new_context(viewport={'width':1280,'height':720},service_workers='block')
    page=context.new_page();errors=[];blocked=[];failed=[]
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.on('requestfailed',lambda request:failed.append({'url':request.url,'failure':request.failure}))
    allowed=f'http://127.0.0.1:{port}/'
    def route_request(route):
        if route.request.url.startswith(allowed) or route.request.url.startswith(('data:','blob:')):route.continue_()
        else:blocked.append(route.request.url);route.abort()
    page.route('**/*',route_request)
    try:
        page.goto(allowed+spec['entry'],wait_until='load',timeout=20000);page.wait_for_timeout(800)
        shots=[]
        def capture(label):
            name=spec['id']+'-'+label+'.png';page.screenshot(path=str(out/name))
            canvases=page.evaluate("() => [...document.querySelectorAll('canvas')].map(c=>({width:c.width,height:c.height,box:[c.getBoundingClientRect().x,c.getBoundingClientRect().y,c.getBoundingClientRect().width,c.getBoundingClientRect().height]}))")
            shots.append({'name':name,'sha256':hashlib.sha256((out/name).read_bytes()).hexdigest(),'canvases':canvases})
        capture('initial')
        for key in spec['keys']:
            page.keyboard.press(key);page.wait_for_timeout(250)
        if spec.get('hold'):
            page.keyboard.down(spec['hold']);page.wait_for_timeout(500);page.keyboard.up(spec['hold']);page.wait_for_timeout(150)
        capture('after-input')
        return {'id':spec['id'],'repo':spec['repo'],'keys_tested':spec['keys'],'held_key_tested':spec.get('hold'),
                'screens':shots,'page_errors':errors,'blocked_external_requests':blocked,'failed_requests':failed,
                'rendered_without_external_requests':bool(shots[0]['canvases']) and not errors and not blocked and not failed,
                'rendered_image_changed':shots[0]['sha256']!=shots[1]['sha256'],
                'scope':'raster/input feasibility only; no verified score reader, success labels or policy evaluation'}
    finally:context.close();server.shutdown();server.server_close()


def main():
    from playwright.sync_api import sync_playwright
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'.tools/diversity-ui-audit-v2/candidate-play')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(Path(os.environ['LOCALAPPDATA'])/'ms-playwright'))
    specs=[{'id':'diegeist','repo':'spskelly/diegeist','root':'external_games/candidate-review-v1/diegeist/silent-browser-check','entry':'index.html','keys':['Enter','Enter'],'hold':'ArrowRight'},
           {'id':'phaser-platformer','repo':'butadpj/platformer-game-PhaserJS','root':'external_games/candidate-review-v1/platformer-game-PhaserJS/upstream/public','entry':'index.html','keys':['Space'],'hold':'ArrowRight'}]
    rows=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        try:
            for spec in specs:
                try:row=run_case(browser,spec,a.out)
                except Exception as error:row={'id':spec['id'],'error':repr(error),'rendered_without_external_requests':False}
                rows.append(row);print('CANDIDATE_BROWSER',json.dumps(row),flush=True)
        finally:browser.close()
    (a.out/'report.json').write_text(json.dumps({'cases':rows,'training_registered':False,'official_score':False},indent=2)+'\n')


if __name__=='__main__':main()
