"""Independent evaluation-only readers for the four distributed games.

These are the project's existing local readers, not the withheld host readers.
They expose existing game counters without changing them. Assets stay immutable;
hook pins are checked before any model evaluation. No native values reach agents.
"""
def install_public_readers(harness,reader_source,wasm_source,out):
    import hashlib,importlib,json,sys,types
    from pathlib import Path
    from gga.state import instrument
    from gga.spec import load_games
    from gga.readers import READERS
    harness=Path(harness);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    package='public_comparison_readers'
    parent=types.ModuleType(package);parent.__path__=[];sys.modules[package]=parent
    for name,source in [('wasm',wasm_source),('readers',reader_source)]:
        module=types.ModuleType(package+'.'+name);sys.modules[module.__name__]=module
        exec(compile(source,'<pinned-public-'+name+'>','exec'),module.__dict__)
    readers=sys.modules[package+'.readers'].READERS
    games=load_games(harness/'games.json')
    expected={'asteroid_capitalist','blarglike','cavebots','off_line'}
    assert set(readers)==set(games)==expected,'only the four distributed public games'
    proof={'reader_kind':'independent-local-v1; not private host readers',
        'reader_source_sha256':hashlib.sha256(reader_source.encode()).hexdigest(),
        'wasm_source_sha256':hashlib.sha256(wasm_source.encode()).hexdigest(),
        'registry_sha256':hashlib.sha256((harness/'games.json').read_bytes()).hexdigest(),'games':{}}
    for game,reader in readers.items():
        patched=instrument(reader,harness/'assets')
        proof['games'][game]={'scoring':games[game].scoring,
            'original_pins':{h.path:h.sha256 for h in reader.hooks},
            'instrumented_sha256':{name:hashlib.sha256(data).hexdigest() for name,data in patched.items()}}
    READERS.update(readers)
    # The public kit also withholds its host pause module. Preserve ordinary
    # public-game behavior with an explicitly local passthrough adapter. This
    # does not claim to reproduce the host's pause suppression. Metrics below
    # are existing native counters, never wall-time substituted for progress.
    try:
        importlib.import_module('gga.readers.pause')
        proof['pause_handling']='provided by installed kit'
    except ModuleNotFoundError as error:
        if error.name!='gga.readers.pause':raise
        module=types.ModuleType('gga.readers.pause')
        def without_pause(reader):
            if reader.game not in expected:raise ValueError('only four public readers supported')
            return reader
        def pause_input_script(game_id):
            if game_id not in expected:raise ValueError('only four public games supported')
            return ''
        module.without_pause=without_pause;module.pause_input_script=pause_input_script
        sys.modules[module.__name__]=module
        proof['pause_handling']='local public-build passthrough; withheld host suppression not reproduced'
    from gga import game as game_module
    game_module.READERS.update(readers)
    (out/'reader-proof.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
    print('PUBLIC_READERS_INSTALLED',json_safe_summary(proof),flush=True)
    return proof


def json_safe_summary(proof):
    import json
    return json.dumps({'kind':proof['reader_kind'],'games':list(proof['games']),
        'reader_source_sha256':proof['reader_source_sha256']})


def preflight_public_readers(out):
    import hashlib,json,math,os,time,zlib
    from pathlib import Path
    from gga.game import Game
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for game_id in ['asteroid_capitalist','blarglike','cavebots','off_line']:
        os.environ['GGA_SEED']=str(zlib.crc32(('public-reader-health:'+game_id).encode())&0xffffffff)
        game=Game(game_id);row={'game':game_id,'passed':False,'model':'none; idle reader health only'}
        rows.append(row)
        try:
            assert game.reader is not None,'unregistered evaluator reader'
            game.initialize({'minutes':.5,'wall_s':60})
            deadline=time.monotonic()+12;obs=None
            while time.monotonic()<deadline and not game.is_terminal():
                obs=game.get_observation();value=game.get_score();reading=game.reading or {}
                if value is not None and math.isfinite(value) and reading.get('state') in {'menu','setup','playing','terminal'}:
                    row.update(passed=True,score=value,state=reading['state'],raw_value=reading.get('value'),
                        screenshot_sha256=hashlib.sha256(obs.image).hexdigest())
                    (out/(game_id+'-reader-health.jpg')).write_bytes(obs.image)
                    break
                game.handle_tool('wait',{'duration_ms':250,'release_inputs':True})
            if not row['passed']:
                row.update(last_reading=game.reading)
                raise ValueError('public reader produced no trustworthy state: '+game_id)
        finally:
            game.stop()
            (out/'reader-health.json').write_text(json.dumps({'completed':len(rows)==4 and all(r['passed'] for r in rows),
                'cases':rows},ensure_ascii=False,indent=2)+'\n')
        print('PUBLIC_READER_HEALTH',json.dumps(row),flush=True)
    return rows
