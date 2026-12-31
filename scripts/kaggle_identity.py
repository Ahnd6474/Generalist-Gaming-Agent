"""Isolate optional Kaggle account credentials from the default identity.

Windows DPAPI protects the supplied legacy key at rest. Keys are only decrypted
in the local API process, never embedded in notebooks, datasets or metadata.
"""
import ctypes
from ctypes import wintypes
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


class Blob(ctypes.Structure):
    _fields_=[('size',wintypes.DWORD),('data',ctypes.POINTER(ctypes.c_ubyte))]


def protected(raw, decrypt=False):
    if os.name!='nt':raise RuntimeError('This local credential store requires Windows DPAPI')
    buffer=ctypes.create_string_buffer(raw)
    source=Blob(len(raw),ctypes.cast(buffer,ctypes.POINTER(ctypes.c_ubyte)));target=Blob()
    function=ctypes.windll.crypt32.CryptUnprotectData if decrypt else ctypes.windll.crypt32.CryptProtectData
    ok=function(ctypes.byref(source),None,None,None,None,0,ctypes.byref(target))
    if not ok:raise ctypes.WinError()
    try:return ctypes.string_at(target.data,target.size)
    finally:
        free=ctypes.windll.kernel32.LocalFree;free.argtypes=[ctypes.c_void_p];free.restype=ctypes.c_void_p
        free(ctypes.cast(target.data,ctypes.c_void_p))


def save(username,key):
    if not username.replace('-','').replace('_','').isalnum():raise ValueError('invalid Kaggle username')
    folder=ROOT/'.tools'/('kaggle-'+username+'-identity');folder.mkdir(parents=True,exist_ok=True)
    (folder/'key.dpapi').write_bytes(protected(key.encode('utf-8')))
    return folder


def api_for(username=None):
    if username:
        folder=ROOT/'.tools'/('kaggle-'+username+'-identity')
        key=protected((folder/'key.dpapi').read_bytes(),decrypt=True).decode('utf-8')
        config=folder/'config';config.mkdir(exist_ok=True)
        os.environ['KAGGLE_CONFIG_DIR']=str(config)
        # The SDK supports KAGGLE_API_TOKEN as a file path. An explicitly empty
        # per-profile file selects legacy auth without falling back to another
        # account's ~/.kaggle/access_token. Leave that original file intact.
        empty_token=config/'empty-access-token'
        if not empty_token.exists():empty_token.write_text('',encoding='utf-8')
        os.environ.pop('KAGGLE_TOKEN',None)
        if key.startswith('KGAT_'):
            os.environ['KAGGLE_API_TOKEN']=key
            os.environ.pop('KAGGLE_USERNAME',None);os.environ.pop('KAGGLE_KEY',None)
        else:
            os.environ['KAGGLE_API_TOKEN']=str(empty_token)
            os.environ['KAGGLE_USERNAME']=username;os.environ['KAGGLE_KEY']=key
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    return api
