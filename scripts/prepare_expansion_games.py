"""Prepare genre expansion plus independent pixel-art and Hextris implementations.

Uses fixed local source manifests. Original files remain unchanged. No model,
audio, remote services or dependencies are downloaded by this preparation step.
"""
from __future__ import annotations
import hashlib,json,re,shutil,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.registry import import_game,get_game
    from scripts.prepare_diverse_games import prepare
    store=ROOT/'external_games/diversity-v2/games';store.mkdir(parents=True,exist_ok=True)
    original=json.loads((ROOT/'config/diversity_games.json').read_text())
    specs=[
      {'slug':'30-blackjack','ability':'cards-probability','description':'Win a simulated Blackjack hand without busting. Only completed winning hands count, not betting or chip balance.',
       'controls':'Click Deal to start a hand. Click Hit for another card or Stand to finish. Read visible hand totals. Do not treat the dealer hidden card as visible information.',
       'state':"state==='done'?'terminal':(state==='bet'?'menu':'playing')",'reference':21},
      {'slug':'49-mini-golf','ability':'sports-physics','description':'Sink the golf ball into each cup using a small number of strokes. Skipping a hole does not count.',
       'controls':'Drag back from the visible ball and release to putt. Drag direction and length set aim and power. Wait for the ball to stop before another shot; use the visible next-hole button after sinking.',
       'state':"state==='done'?'terminal':'playing'",'reference':8},
      {'slug':'50-bowling','ability':'sports-aiming','description':'Play ten frames of bowling. The final score includes strikes and spare bonuses.',
       'controls':'Read the visible aiming and power instructions. Move to aim and click to release the ball; wait for each roll and the next setup. Do not reset during a game.',
       'state':"gameOver?'terminal':'playing'",'reference':175},
      {'slug':'68-pixel-painter','ability':'creative-ui','description':'Paint a multicolor design using at least three distinct palette colors. Repainting with the same color does not increase the distinct-color task metric.',
       'controls':'Click a visible palette swatch to select a color, then click or drag on canvas cells to paint. Preserve the existing drawing; do not use Clear to manufacture progress.',
       'state':"'playing'",'reference':10}]
    for s in specs:
        s['version']=2;s['offline_only']=True
        s['value']='window.__arcadeMissionSource.read()';s['details']='{objective:window.__arcadeMissionSource.label}'
    cfg={**original,'games':specs,'limitations':'Additional genre assets from the same pinned collection; independent styles are registered separately.'}
    config=ROOT/'config/genre_expansion_games.json';config.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
    arcade=prepare(ROOT/'.tools/game-pipeline-v1/arcade.zip',store,config)
    catalog=list(arcade['games'])
    for repo,gid,entry,description,controls,license_name in [
      ('retro-platformer','independent_pixel_hop_v1','index.html','Explore a pixel-art platform level, collect gems, avoid enemies and reach the exit.','Hold ArrowLeft/Right or A/D to move. Press Space, ArrowUp or W to jump; release for a shorter jump. Enter continues after death or a completed level.','MIT; original assets CC0 as documented upstream'),
      ('hextris','independent_hextris_v1','index.html','Rotate a hexagon so at least three same-colored blocks touch and clear. Avoid overflow.','Click the central visible start area to begin. Press ArrowLeft/ArrowRight to rotate. ArrowDown speeds the blocks. Space pauses; avoid pausing during a run.','GPL-3.0-or-later')]:
        upstream=ROOT/'external_games/independent-v2'/repo/'upstream'
        manifest=json.loads((upstream.parent/'source-manifest.json').read_text())
        for name,digest in manifest['files_sha256'].items():
            if hashlib.sha256((upstream/name).read_bytes()).hexdigest()!=digest:raise ValueError('upstream changed: '+name)
        dst=store/gid
        if dst.exists():get_game(gid,store)
        else:
            with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as td:
                temp=Path(td);assets=temp/'assets';shutil.copytree(upstream,assets)
                changes=[]
                if repo=='retro-platformer':
                    exports=set()
                    for p in assets.glob('src/*.js'):
                        for match in re.finditer(r"import\s*\{([^}]+)\}\s*from\s*['\"]\./audio\.js",p.read_text()):exports.update(x.strip() for x in match[1].split(','))
                    (assets/'src/audio.js').write_text('// Silent collection build. Original audio module is omitted.\n'+''.join('export function '+n+'(){'+('return true;' if n=='isMuted' else '')+'}\n' for n in sorted(exports)))
                    main=assets/'src/main.js';text=main.read_text();anchor='const game = new Game(ctx);'
                    assert text.count(anchor)==1
                    body="window.__ggaIndependentRead=()=>({state:game._state==='loading'?'loading':(['dead','gameOver','levelComplete'].includes(game._state)?'terminal':'playing'),value:game._score,details:{phase:game._state,lives:game._lives,level:game._levelIndex}});"
                    main.write_text(text.replace(anchor,anchor+'\n'+body),encoding='utf-8');changes=['silent audio stub; no audio downloaded','read-only private score/state export']
                else:
                    p=assets/'index.html';text=p.read_text(encoding='utf-8')
                    text=re.sub(r'<script\b[^>]*src=[\'"](?:https?:)?//[^>]*>\s*</script>','',text,flags=re.I)
                    text=re.sub(r'<link\b[^>]*href=[\'"](?:https?:)?//[^>]*>','',text,flags=re.I)
                    text=re.sub(r'<script[^>]*>[^<]*GoogleAnalyticsObject[\s\S]*?</script>','',text,flags=re.I)
                    csp='<meta http-equiv="Content-Security-Policy" content="default-src \'self\' data: blob:; script-src \'self\' \'unsafe-inline\' \'unsafe-eval\'; style-src \'self\' \'unsafe-inline\'; connect-src \'self\'">'
                    p.write_text(text.replace('<head>','<head>'+csp),encoding='utf-8')
                    for p in assets.rglob('*.css'):
                        text=p.read_text(encoding='utf-8');text=re.sub(r'@font-face\s*\{[^}]*\}','',text,flags=re.I);p.write_text(text,encoding='utf-8')
                    body="return typeof gameState==='undefined'?{state:'loading',value:0}:{state:gameState===0?'menu':(gameState===2?'terminal':'playing'),value:Number(score)||0,details:{phase:gameState}};"
                    (assets/'collection-reader.js').write_text('window.__ggaIndependentRead=()=>{'+body+'};')
                    p=assets/'index.html';text=p.read_text();p.write_text(text.replace('</body>','<script src="collection-reader.js"></script></body>'))
                    changes=['remote ads/analytics/font links omitted; same-origin CSP','local font faces omitted; system fallback','private read-only score reader']
                reader=temp/'reader.js';reader.write_text("return typeof window.__ggaIndependentRead==='function'?window.__ggaIndependentRead():{state:'loading',value:0};")
                import_game(assets,game_id=gid,entry=entry,reader_file=reader,description=description,controls=controls,license_name=license_name,
                            source_url=f"https://github.com/{manifest['repo']}/tree/{manifest['commit']}",viewport=(800,900),reference=100 if repo=='hextris' else 1000,
                            split='train',family='independent_'+repo.replace('-','_'),store=store)
                (dst/'import-proof.json').write_text(json.dumps({'upstream':manifest,'changes':changes,'native_values_not_in_actor_prompt':True},indent=2))
        catalog.append({'id':gid,'source':manifest['repo'],'family':'independent_'+repo.replace('-','_'),'path':str(dst.relative_to(ROOT)),'ability':'pixel-platformer' if repo=='retro-platformer' else 'hexagonal-color-puzzle'})
    (store.parent/'expansion-curriculum.json').write_text(json.dumps({'schema':'gga-genre-expansion-v1','games':catalog,'gameplay_demonstrations':0},indent=2))
    print(json.dumps({'registered_new_games':len(catalog),'store':str(store)}))


if __name__=='__main__':main()
