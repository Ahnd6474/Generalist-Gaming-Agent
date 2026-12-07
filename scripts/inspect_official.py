"""Inspect a user-downloaded Kaggle archive without extracting or executing it."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile
from collect import ROOT, STATE, atomic_json, stamp

TARGETS = ('gga/protocol.py', 'gga/game.py', 'kaggle_evaluation/gga/gga_inference_server.py')

def describe_python(text):
    tree = ast.parse(text)
    classes, constants = {}, {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            fields = {}
            for child in node.body:
                if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
                    fields[child.target.id] = dict(annotation=ast.unparse(child.annotation),
                        default=ast.unparse(child.value) if child.value is not None else None)
            classes[node.name] = dict(doc=ast.get_docstring(node), fields=fields)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            names = [x.id for x in node.targets if isinstance(x, ast.Name)] if isinstance(node, ast.Assign) else [node.target.id] if isinstance(node.target, ast.Name) else []
            for name in names:
                if name.isupper() and node.value is not None:
                    try:
                        value = ast.literal_eval(node.value)
                        constants[name] = sorted(value) if isinstance(value, set) else value
                    except (ValueError, TypeError):
                        constants[name] = dict(expression=ast.unparse(node.value))
    return dict(classes=classes, constants=constants)

def main():
    official = ROOT / 'data/official'
    official.mkdir(parents=True, exist_ok=True)
    inventory, sources = [], []
    for archive in sorted(official.glob('*.zip')):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                inventory.append(dict(archive=archive.name,path=info.filename,size=info.file_size,compressed_size=info.compress_size))
                normalized = info.filename.replace('\\','/')
                if any(normalized==p or normalized.endswith('/'+p) for p in TARGETS):
                    if info.file_size > 5_000_000:
                        raise ValueError('Unexpectedly large Python interface source')
                    raw=z.read(info); sources.append(dict(origin=str(archive),member=info.filename,raw=raw))
    for path in official.rglob('*.py'):
        if any(path.as_posix().endswith('/'+p) for p in TARGETS):
            sources.append(dict(origin=str(path),member=str(path.relative_to(official)),raw=path.read_bytes()))
    analysis=[]
    for i, source in enumerate(sources):
        raw=source.pop('raw'); text=raw.decode('utf-8-sig')
        destination=STATE/'official_inspection'/('%03d_'%i + Path(source['member']).name + '.txt')
        destination.parent.mkdir(parents=True,exist_ok=True); destination.write_text(text,encoding='utf-8')
        analysis.append(dict(**source,sha256=hashlib.sha256(raw).hexdigest(),saved_source=str(destination),**describe_python(text)))
    report=dict(updated_utc=stamp(),status='inspected' if analysis else 'awaiting_official_files',
                scope='Static AST inspection only; downloaded code was not executed. Original Kaggle provenance requires the user-downloaded archive.',
                total_archive_members=len(inventory),archive_inventory=inventory,python_sources=analysis)
    atomic_json(STATE/'official_format_inspection.json',report)
    print(json.dumps(dict(status=report['status'],archive_members=len(inventory),python_sources=len(analysis))))

if __name__=='__main__':main()
