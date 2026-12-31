"""Lossless notebook source packing below Kaggle's one-megabyte source limit."""
import ast
import base64
import json
import zlib


def embedded_sources(notebook):
    text=next(''.join(c.get('source',[])) for c in notebook['cells']
        if ''.join(c.get('source',[])).startswith('SOURCES = '))
    lines=text.splitlines()
    sources=ast.literal_eval(lines[0].split(' = ',1)[1])
    if len(lines)>1 and lines[1].startswith('SOURCE_ARCHIVE = '):
        encoded=ast.literal_eval(lines[1].split(' = ',1)[1])
        decoder=zlib.decompressobj();raw=decoder.decompress(base64.b64decode(encoded,validate=True),16*1024**2+1)
        if len(raw)>16*1024**2 or not decoder.eof:raise ValueError('invalid or oversized embedded source archive')
        sources.update(json.loads(raw))
    if not isinstance(sources,dict) or not all(isinstance(k,str) and isinstance(v,str) for k,v in sources.items()):
        raise ValueError('invalid embedded Python sources')
    return sources


def pack(notebook):
    sources=embedded_sources(notebook)
    cell=next(c for c in notebook['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    text=''.join(cell['source']);tail=text[text.index('for name,content in SOURCES.items():'):]
    archive=base64.b64encode(zlib.compress(json.dumps(sources,ensure_ascii=False,separators=(',',':')).encode(),9)).decode()
    cell['source']=('SOURCES = {}\nSOURCE_ARCHIVE = '+repr(archive)+
        '\nimport base64,zlib,json\nSOURCES.update(json.loads(zlib.decompress(base64.b64decode(SOURCE_ARCHIVE))))\n'+tail).splitlines(keepends=True)
    if embedded_sources(notebook)!=sources:raise ValueError('source packing changed content')
    return notebook
