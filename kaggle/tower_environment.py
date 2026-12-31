"""Explicit Tower benchmark constraint and private supervision telemetry.

No targets, placements or waves are chosen here. Inputs remain model-owned.
Only the user-requested simulation speed is fixed. Bundled files stay intact;
the pinned server instrument supplies a fresh versioned environment contract.
"""
from dataclasses import replace

GAME='general_tower_v2'
CONTRACT='tower-one-x-wave-v1'
ENTRY='71-tower-defense/index.html'
SHA='1f6e8487710796dc122d0b8aeab547beb8da3bdb02aeb9eb50e2fb8f5f098e45'


def compose_hooks(game):
    """The pinned instrumenter keeps only the last Hook for a given path.

    Combine textual edits into one pinned hook before serving, so private delta
    telemetry cannot overwrite the 1x constraint and its audit declaration.
    """
    if not game.reader:return game
    groups={}
    for hook in game.reader.hooks:groups.setdefault(hook.path,[]).append(hook)
    if all(len(v)==1 for v in groups.values()):return game
    from gga.state import Hook
    merged=[]
    for path,hooks in groups.items():
        if len(hooks)==1:merged.append(hooks[0]);continue
        if len({h.sha256 for h in hooks})!=1 or any(h.transform is not None for h in hooks):
            raise ValueError('cannot compose binary/differently pinned hooks: '+path)
        edits=tuple(e for h in hooks for e in h.replace)
        if len({a for a,b in edits})!=len(edits):raise ValueError('conflicting hook anchors: '+path)
        merged.append(Hook(path,hooks[0].sha256,replace=edits,append='\n'.join(h.append for h in hooks)))
    return replace(game,reader=replace(game.reader,hooks=tuple(merged)))


def constrain(game):
    if game.spec.id!=GAME:return game
    if game.provenance.get('tower_environment_contract')==CONTRACT:return game
    if game.provenance.get('assets_sha256',{}).get(ENTRY)!=SHA:
        raise ValueError('Tower speed constraint requires the pinned public bundle')
    if any(h.path==ENTRY for h in game.reader.hooks):
        raise ValueError('Tower entry already instrumented with another contract')
    from gga.state import Hook
    audit="""globalThis.__ggaTowerWaveAudit=()=>({
        contract:'tower-one-x-wave-v1',speed:G.speed,paused:G.paused,
        reset_serial:globalThis.__ggaTowerResetSerial,build_type:buildType,
        tower_units:G.towers.map(t=>({cx:t.cx,cy:t.cy,type:t.type,level:t.level,invested:t.invested})),
        queue:G.queue.length,enemies:G.enemies.length});"""
    hook=Hook(ENTRY,SHA,replace=(
        ('function newState() {',"function newState() { globalThis.__ggaTowerResetSerial=(globalThis.__ggaTowerResetSerial||0)+1;"),
        ('speed: 1, paused: false,',
         "get speed(){return 1;},set speed(v){if(v!==1)globalThis.__ggaTowerSpeedBlocked=(globalThis.__ggaTowerSpeedBlocked||0)+1;}, paused: false,"),
        ('let G = newState();','let G = newState();\n'+audit),
    ))
    # Do not wrap the observer property's getter: that getter is a dispatcher
    # whose target changes on assignment and would recursively call itself.
    init="""globalThis.__ggaGroundTruthRead=()=>{
        if(typeof window.__ggaGeneralRead!=='function')return {state:'loading',value:0};
        const r=window.__ggaGeneralRead();const audit=globalThis.__ggaTowerWaveAudit();
        return {...r,details:{...r.details,tower_audit:audit}};
    };"""
    return replace(game,reader=replace(game.reader,hooks=(*game.reader.hooks,hook)),init_script=init,
        spec=replace(game.spec,controls=game.spec.controls+' Environment constraint: simulation speed is fixed at 1x.'),
        provenance={**game.provenance,'tower_environment_contract':CONTRACT})


def check_reading(reading):
    audit=reading.get('details',{}).get('tower_audit',{})
    if audit.get('contract')!=CONTRACT or audit.get('speed')!=1:
        raise ValueError('Tower lacks verified 1x environment contract')
    return audit
