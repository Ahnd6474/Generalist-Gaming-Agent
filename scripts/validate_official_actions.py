"""Run reviewed, hash-pinned official schema code only (Python 3.10+).

No games, browser inputs, server, or dependencies from the archive are run.
This verifies tool schemas, not temporal alignment or gameplay semantics.
"""
import dataclasses
import argparse
import gzip
import hashlib
import json
import contextlib
import os
from pathlib import Path
import sqlite3
import sys
import types
import zipfile
from collect import DATA, STATE, atomic_json, stamp

REVIEWED = {
    'lockstep': '070cd06303fc877f56c85b0a55d26cb6f3b56a390286b3a9aa216664e08640c2',
    'protocol': '73cb5a7adfc55544d8d6a1e328858a3adc4719aa09b0631ee1a27f59f40d93a6',
}

def load_protocol(archive, static=False):
    package=types.ModuleType('_gga_reviewed'); package.__path__=[]
    sys.modules[package.__name__]=package
    folder=Path(archive).is_dir()
    with (contextlib.nullcontext() if folder else zipfile.ZipFile(archive)) as z:
        reviewed=dict(REVIEWED)
        if static:reviewed['inputs']='dbb7b98e59107dab2b88866ba908f5c2c373f569f868af665c114da1ada85db2'
        for name,digest in reviewed.items():
            raw=(Path(archive)/(name+'.py')).read_bytes().replace(b'\r\n',b'\n') if folder else z.read('gga/'+name+'.py')
            if hashlib.sha256(raw).hexdigest()!=digest:
                raise ValueError('Official source changed; review it before execution: '+name)
            module=types.ModuleType(package.__name__+'.'+name)
            module.__package__=package.__name__
            sys.modules[module.__name__]=module
            setattr(package,name,module)
            exec(compile(raw,'<reviewed-official-'+name+'>','exec'),module.__dict__)
    return package.protocol

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--incremental',action='store_true');args=parser.parse_args()
    archive=DATA/'official/generalist-gaming-agent.zip'
    if not archive.exists() and os.environ.get('GGA_SCHEMA_DIR'):
        archive=Path(os.environ['GGA_SCHEMA_DIR'])
    protocol=load_protocol(archive,static=True)
    digest=hashlib.sha256()
    if archive.is_dir():
        provenance=json.loads((archive/'dataset_provenance.json').read_text(encoding='utf-8'))
        games=json.loads((archive/'games.json').read_text(encoding='utf-8'))
        archive_info=dict(archive_sha256=None,archive_bytes=None,archive_crc='not_applicable',schema_source='bundled_hash_pinned_reviewed_code')
    else:
        with zipfile.ZipFile(archive) as z:
            bad=z.testzip()
            if bad:raise ValueError('Archive CRC failed: '+bad)
            provenance=json.loads(z.read('dataset_provenance.json'))
            games=json.loads(z.read('games.json'))
        with archive.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
        archive_info=dict(archive_sha256=digest.hexdigest(),archive_bytes=archive.stat().st_size,archive_crc='passed',schema_source='official_archive')
    atomic_json(STATE/'official_tools_schema.json',dict(api_version=protocol.API_VERSION,
        viewport_example=[480,630],tools=[dataclasses.asdict(t) for t in protocol.tools(480,630)],
        source_sha256=REVIEWED['protocol']))
    # Boundary cases exercise the original validator, not a duplicate implementation.
    bad_cases=[('click',{'x':480,'y':0}),('click',{'x':True,'y':0}),
        ('press_key',{'key':'w','duration_ms':100}),('sequence',{'steps':[]}),
        ('hold_keys',{'keys':['w']}),('skip',{'duration_ms':100}),
        ('sequence',{'steps':[{'keys':['w']}]}),
        ('sequence',{'steps':[{'duration_ms':1,'duration_frames':1}]}),
        ('press_key',{'key':'INVALID_KEY_NAME'}),('scroll',{'x':0,'y':0,'dy':0})]
    for tool,params in bad_cases:
        try:protocol.validate(tool,params,480,630)
        except ValueError:pass
        else:raise AssertionError((tool,params))
    db=sqlite3.connect(DATA/'processed/miniwob/index.sqlite3')
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    cursor=db.execute('SELECT episode_id,step,width,height,gga_candidate FROM steps WHERE gga_candidate IS NOT NULL'+(" AND compatibility!='official_static_valid'" if args.incremental else ''))
    checked=rejected=0
    while True:
        rows=cursor.fetchmany(5000)
        if not rows:break
        updates=[]
        for eid,step,width,height,raw in rows:
            action=json.loads(raw)
            try:
                protocol.validate(action['tool'],action['params'],width,height)
                status='official_static_valid'
            except ValueError:
                status='official_schema_rejected';rejected+=1
            updates.append((status,eid,step));checked+=1
        with db:db.executemany('UPDATE steps SET compatibility=? WHERE episode_id=? AND step=?',updates)
    db.execute('DROP VIEW IF EXISTS successful_schema_candidates')
    db.execute('''CREATE VIEW successful_schema_candidates AS
        SELECT s.*, e.shard, e.member AS episode_member, e.task, e.goal,
               e.semantic_hash, h.sha256 AS source_shard_sha256
        FROM steps s JOIN episodes e ON e.id=s.episode_id JOIN shards h ON h.path=e.shard
        WHERE e.success=1 AND s.compatibility='official_static_valid' ''')
    db.commit()
    export=DATA/'processed/miniwob/successful_schema_candidates.jsonl.gz'
    temporary=export.with_suffix(export.suffix+'.part')
    export_count=0
    with gzip.open(temporary,'wt',encoding='utf-8') as f:
        for row in db.execute('''SELECT episode_id,step,image_member,width,height,source_action,
                gga_candidate,shard,episode_member,task,goal,semantic_hash,source_shard_sha256
                FROM successful_schema_candidates ORDER BY shard,episode_id,step'''):
            eid,step,image,w,h,source_action,candidate,shard,member,task,goal,semantic,sha=row
            item=dict(episode_id=eid,step=step,task=task,goal=goal,
                image=dict(archive=shard,member=image,width=w,height=h,format='PNG'),
                action=json.loads(candidate),source_action=json.loads(source_action),
                provenance=dict(episode_member=member,shard_sha256=sha,episode_metadata_sha256=semantic,
                    split='source_defined',success='provider_reported',api_version=protocol.API_VERSION),
                validation='tool_schema_and_static_checks')
            f.write(json.dumps(item,ensure_ascii=False)+'\n');export_count+=1
    temporary.replace(export)
    report=dict(updated_utc=stamp(),api_version=protocol.API_VERSION,
        **archive_info,
        reviewed_source_hashes={**REVIEWED,'inputs':'dbb7b98e59107dab2b88866ba908f5c2c373f569f868af665c114da1ada85db2'},provenance=provenance,
        public_games=list(games['games']),default_viewport=games['default_viewport'],
        game_viewports={k:v.get('viewport',games['default_viewport']) for k,v in games['games'].items()},
        tools=len(protocol.tools(480,630)),actions_checked_this_run=checked,
        candidate_actions_checked=db.execute('SELECT COUNT(*) FROM steps WHERE gga_candidate IS NOT NULL').fetchone()[0],
        rejected=db.execute("SELECT COUNT(*) FROM steps WHERE compatibility='official_schema_rejected'").fetchone()[0],
        successful_episode_candidates=db.execute('SELECT COUNT(*) FROM successful_schema_candidates').fetchone()[0],
        candidate_export=str(export),exported_records=export_count,export_bytes=export.stat().st_size,
        invalid_boundary_cases_rejected=len(bad_cases),
        compatibility=dict(db.execute('SELECT compatibility,COUNT(*) FROM steps GROUP BY compatibility')),
        scope='Original protocol.validate: schema and Inputs.check_static; no browser/game execution or held-state runtime validation.',
        limitations=['This candidate index references source PNG; JPEG conversion is published separately under data/curated/miniwob.',
            'Mapped actions do not establish compatibility with GGA timing or held state.',
            'Success labels are provider-reported; candidate view is not a deduplicated training split.',
            'Missing images and unmapped actions remain recorded but excluded from candidate view.'])
    atomic_json(STATE/'official_action_validation.json',report)
    print(json.dumps(report,indent=2));db.close()

if __name__=='__main__':main()
