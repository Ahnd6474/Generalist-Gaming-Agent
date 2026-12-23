"""Copy the pinned Apache-2.0 RapidOCR wheel's bundled ONNX models for offline use."""
import hashlib,json,shutil,sys
from importlib.metadata import distribution,version
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    import rapidocr,yaml,onnxruntime as ort
    package=Path(rapidocr.__file__).parent
    if version('rapidocr')!='3.10.1':raise ValueError('expected rapidocr3.10.1')
    target=ROOT/'.tools/perception/bundle';models=target/'models';models.mkdir(parents=True,exist_ok=True)
    registry=yaml.safe_load((package/'default_models.yaml').read_text(encoding='utf-8'))
    entries=[]
    def walk(value):
        if isinstance(value,dict):
            if 'model_dir' in value and 'SHA256' in value:entries.append(value)
            for child in value.values():walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    walk(registry)
    names={'det':'PP-OCRv6_det_small.onnx','rec':'PP-OCRv6_rec_small.onnx','cls':'ch_ppocr_mobile_v2.0_cls_mobile.onnx'}
    sources={}
    for role,name in names.items():
        path=package/'models'/name;digest=hashlib.sha256(path.read_bytes()).hexdigest()
        entry=next(e for e in entries if Path(e['model_dir']).name==name and e['SHA256']==digest)
        shutil.copyfile(path,models/name);sources[name]={'sha256':digest,'url':entry['model_dir'],'license':'Apache-2.0'}
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(models/names['rec']),sess_options=options,providers=['CPUExecutionProvider'])
    (models/'characters.txt').write_text(session.get_modelmeta().custom_metadata_map['character'],encoding='utf-8')
    licenses=target/'licenses';licenses.mkdir(exist_ok=True)
    for item in distribution('rapidocr').files:
        if item.name in {'LICENSE','MODEL_LICENSES.md'}:
            shutil.copyfile(distribution('rapidocr').locate_file(item),licenses/item.name)
    manifest={'schema':'gga-ocr-bundle-v1','models':{**{k:'models/'+v for k,v in names.items()},'dict':'models/characters.txt'},
        'runtime_versions':{k:version(k) for k in ('rapidocr','onnxruntime')},'provider':'CPUExecutionProvider',
        'upstream':'https://github.com/RapidAI/RapidOCR','sources':sources,
        'files_sha256':{p.relative_to(target).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for sub in (models,licenses) for p in sub.rglob('*') if p.is_file()}}
    (target/'ocr-bundle.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (ROOT/'config/perception_models.lock.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'bundle':str(target),'model_bytes':sum(p.stat().st_size for p in models.iterdir()),
        'runtime_versions':manifest['runtime_versions'],'weights_verified_against_package_registry':True}))


if __name__=='__main__':main()
