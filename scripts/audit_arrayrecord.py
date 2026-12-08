"""Linux ArrayRecord reader. Restricted pickle accepts plain data only."""
import io
import json
import math
import pickle
import sys
import numpy as np

class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        # Only NumPy's data constructors used by the provider; no arbitrary
        # import/getattr, application functions, or object-dtype payloads.
        allowed={('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,
            ('numpy._core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
            ('numpy.core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
            ('numpy._core.multiarray','scalar'):np._core.multiarray.scalar,
            ('numpy.core.multiarray','scalar'):np._core.multiarray.scalar}
        if (module,name) in allowed:return allowed[(module,name)]
        raise pickle.UnpicklingError('GLOBAL forbidden: '+module+'.'+name)

def audit(path, portable=False):
    if portable:
        from arrayrecord_portable import records
        values=records(path);reader=None
    else:
        from array_record.python.array_record_module import ArrayRecordReader
        reader=ArrayRecordReader(path,'max_parallelism:1')
        values=(reader.read([i])[0] for i in range(reader.num_records()))
    total=steps=0
    for record in values:
        ep=DataOnlyUnpickler(io.BytesIO(record)).load()
        if not isinstance(ep,dict):raise ValueError('Episode is not an object')
        n=ep['sequence_length'];video=ep['raw_video'];actions=ep.get('actions')
        if not isinstance(n,int) or n<1:raise ValueError('Invalid sequence length')
        if not isinstance(video,bytes) or len(video)!=n*64*64*3:raise ValueError('Raw RGB byte length mismatch')
        if not isinstance(actions,(list,tuple,np.ndarray)) or len(actions)!=n:raise ValueError('Action/video length mismatch')
        actions=np.asarray(actions)
        if actions.shape!=(n,) or actions.dtype.kind not in 'iu' or not np.all((actions>=0)&(actions<=14)):raise ValueError('Invalid action')
        steps+=n
        total+=1
    if reader:reader.close()
    return dict(records=total,frames_checked=steps,action_steps=steps)

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--serve':
        for line in sys.stdin:
            try:reply=dict(ok=True,stats=audit(json.loads(line)['path']))
            except Exception as exc:reply=dict(ok=False,error=type(exc).__name__+': '+str(exc))
            print(json.dumps(reply),flush=True)
    else:print(json.dumps(audit(sys.argv[1])))

if __name__=='__main__':main()
