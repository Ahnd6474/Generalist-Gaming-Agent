"""Index episodes/situations from existing public screenshots, never replay/filter.

Optional OCR runs in the already installed isolated CPU worker. Originals are
read-only; evidence and uncertainty live under human_play/annotations/.
"""
from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
import time

from human_play.paths import HOME,ROOT,configure_runtime
from human_play.episodes import read_lines,source_signature,describe_screen,build_index,merge_visual_labels


def dump_lines(path,rows):
    Path(path).write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')


def sample_frames(frames,interval):
    selected=[];next_s=-1
    for f in frames:
        t=f.get('active_elapsed_s',f['elapsed_wall_s'])
        if t>=next_s:selected.append(f);next_s=t+interval
    if frames and (not selected or selected[-1]['seq']!=frames[-1]['seq']):selected.append(frames[-1])
    return selected


def segment_recording(folder,out,*,ocr=None,interval=5,extra_frames=None):
    folder=Path(folder).resolve();meta=json.loads((folder/'session.json').read_text(encoding='utf-8'))
    if meta.get('status') not in {'complete','error'}:raise ValueError('save/close recording before segmentation')
    out=Path(out).resolve()/meta['id'];out.mkdir(parents=True,exist_ok=True)
    signature=source_signature(folder);manifest=out/'segmentation.json'
    if manifest.is_file() and json.loads(manifest.read_text(encoding='utf-8'))['source_signature']!=signature:
        raise ValueError('annotation source changed; use a new output directory')
    frames=read_lines(folder/'frames.jsonl');events=read_lines(folder/'events.jsonl')
    cache_path=out/'observations.jsonl';cache={x['frame_seq']:x for x in read_lines(cache_path)} if cache_path.is_file() else {}
    started=time.monotonic();samples=sample_frames(frames,interval)
    if extra_frames:samples=sorted({f['seq']:f for f in samples+extra_frames}.values(),key=lambda f:f['seq'])
    with cache_path.open('a',encoding='utf-8') as stream:
        for i,f in enumerate(samples):
            if f['seq'] in cache:continue
            public=f['capture_after'].get('public_scene')
            texts=public.get('texts',[]) if public else []
            method='captured-public-dom'
            preliminary=describe_screen(meta['game'],texts)
            if ocr is not None and (not texts or preliminary['phase']=='unknown'):
                from PIL import Image
                path=(folder/f['image']).resolve()
                if not path.is_relative_to(folder):raise ValueError('image outside source recording')
                with Image.open(path) as image:
                    image.thumbnail((960,960));data=io.BytesIO();image.convert('RGB').save(data,format='JPEG',quality=90)
                    scale=[f.get('image_size',meta['viewport'])[0]/image.width,f.get('image_size',meta['viewport'])[1]/image.height]
                texts=ocr(data.getvalue())
                texts=[{**x,'box':[x['box'][0]*scale[0],x['box'][1]*scale[1],x['box'][2]*scale[0],x['box'][3]*scale[1]]} for x in texts]
                method='local-offline-ocr'
            row={'frame_seq':f['seq'],'active_s':f.get('active_elapsed_s',f['elapsed_wall_s']),
                'image':f['image'],'method':method,'texts':texts,**describe_screen(meta['game'],texts)}
            cache[f['seq']]=row;stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush()
            if i%10==0:print(json.dumps({'recording':meta['id'],'sample':i+1,'total':len(samples),'elapsed_s':round(time.monotonic()-started,1)}),flush=True)
    # Interpret cached OCR again so classifier fixes never require a re-run of
    # the expensive image model. Evidence itself stays available unchanged.
    observations=[{**row,**describe_screen(meta['game'],row['texts'])} for row in cache.values()]
    dump_lines(cache_path,sorted(observations,key=lambda x:x['frame_seq']))
    index=build_index(meta,frames,events,merge_visual_labels(out,observations))
    for name in ['episodes','situations','boundaries']:dump_lines(out/(name+'.jsonl'),index[name])
    summary={'schema':'gga-human-episode-index-v1','source_recording':meta['id'],'source_signature':signature,
        'game':meta['game'],'episode_count':len(index['episodes']),'situation_count':len(index['situations']),
        'observations':len(cache),'sample_interval_s':interval,
        'ocr_enabled':any(o.get('method')=='local-offline-ocr' for o in observations),'ocr_invoked_this_run':ocr is not None,
        'visual_annotation_frames':sum('visual_annotation' in o for o in merge_visual_labels(out,observations)),
        'provisional_boundaries':sum(b['confidence']=='provisional' for b in index['boundaries']),
        'unknown_phase_samples':sum(o['phase']=='unknown' for o in cache.values()),
        'originals_modified':False,'success_filter_applied':False,'data_audit_performed':False,
        'audit_status':'deferred','note':'Sampled boundaries retain uncertainty intervals; sparse evidence can miss short episodes.'}
    manifest.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('SEGMENTED '+json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def refinement_frames(folder,out):
    """Spend OCR on actual restart uncertainty intervals, not every input."""
    folder=Path(folder);meta=json.loads((folder/'session.json').read_text(encoding='utf-8'))
    target=Path(out)/meta['id'];cache=read_lines(target/'observations.jsonl')
    observations=[{**row,**describe_screen(meta['game'],row['texts'])} for row in cache]
    frames=read_lines(folder/'frames.jsonl');events=read_lines(folder/'events.jsonl')
    index=build_index(meta,frames,events,merge_visual_labels(target,observations));selected={};by_seq={f['seq']:f for f in frames}
    for boundary in index['boundaries']:
        if boundary['confidence']!='provisional':continue
        lo,hi=boundary['uncertainty_frames']
        nearby=[f for f in frames if lo<=f['seq']<=hi]
        candidates=sample_frames(nearby,1)
        candidates += [by_seq[e['view_seq']] for e in events if lo<=e.get('view_seq',-1)<=hi
            and e['kind'] in {'pointerdown','keydown'} and not e.get('repeat') and e['view_seq'] in by_seq]
        candidates=sorted({f['seq']:f for f in candidates}.values(),key=lambda f:f['seq'])
        if len(candidates)>12:candidates=[candidates[round(i*(len(candidates)-1)/11)] for i in range(12)]
        selected.update({f['seq']:f for f in candidates})
    # These public controls start/continue attempts, rather than move/jump.
    # Inspect their real before/after images to catch menus shorter than the
    # coarse sampling interval; key presses themselves do not prove a reset.
    keys={'off_line':['Space'],'independent_pixel_hop_v1':['Enter'],
          'independent_diegeist_v1':['Enter'],'independent_hextris_v1':['Enter']}.get(meta['game'],[])
    for event in events:
        if event['kind']!='keydown' or event.get('repeat') or event.get('key') not in keys:continue
        seq=event.get('view_seq',-1)
        if seq not in by_seq:continue
        t=event.get('active_elapsed_s',by_seq[seq].get('active_elapsed_s',by_seq[seq]['elapsed_wall_s']))
        for offset in [-.3,0,.2,.6]:
            frame=min(frames,key=lambda f:abs(f.get('active_elapsed_s',f['elapsed_wall_s'])-(t+offset)))
            selected[frame['seq']]=frame
    return list(selected.values())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path,nargs='*')
    parser.add_argument('--out',type=Path,default=HOME/'annotations');parser.add_argument('--interval',type=float,default=5)
    parser.add_argument('--ocr',action='store_true',help='Use existing local CPU OCR installation; no downloads')
    parser.add_argument('--refine',action='store_true',help='Inspect restart uncertainty intervals at denser spacing')
    parser.add_argument('--ocr-python',type=Path,default=ROOT/'.tools/perception/venv/Scripts/python.exe')
    parser.add_argument('--ocr-bundle',type=Path,default=ROOT/'.tools/perception/bundle')
    args=parser.parse_args()
    if args.interval<=0:raise ValueError('positive interval required')
    if not args.out.resolve().is_relative_to(ROOT):raise ValueError('project output required')
    sessions=[]
    for source in args.source or [HOME/'recordings']:
        if (source/'session.json').is_file():sessions.append(source)
        else:sessions.extend(sorted(p.parent for p in source.glob('*/session.json')))
    if not sessions:raise ValueError('no recordings found')
    if args.ocr:
        configure_runtime()
        from kaggle.offline_ocr import OCRProcess
        with OCRProcess(args.ocr_python,args.ocr_bundle,timeout_s=30) as ocr:
            for folder in sessions:
                segment_recording(folder,args.out,ocr=ocr,interval=args.interval)
                if args.refine:
                    extra=refinement_frames(folder,args.out)
                    if extra:segment_recording(folder,args.out,ocr=ocr,interval=args.interval,extra_frames=extra)
    else:
        for folder in sessions:segment_recording(folder,args.out,interval=args.interval)


if __name__=='__main__':main()
