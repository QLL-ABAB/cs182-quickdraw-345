"""Sync completed CPU experiments, with a local digest check for each file."""
from audit32 import O,REMOTE,put,read,digest,interval,np
import json,sys,hashlib
from pathlib import Path
def collect(l,name):
    D=O/name;remote=REMOTE+'/runs/'+name
    raw=l.run_remote('cd '+remote+" && sha256sum *.json *.pt *.npz *.log",timeout=50)
    hashes={}
    for row in raw.splitlines():
        if not row.strip():continue
        h,fn=row.split()
        assert len(h)==64 and Path(fn).name==fn
        dest=D/fn;dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists() or digest(dest)!=h:
            tmp=dest.with_suffix(dest.suffix+'.partial')
            l.download_file(remote+'/'+fn,tmp,timeout=180)
            assert digest(tmp)==h
            tmp.replace(dest)
        hashes[fn]=h
    assert 'results.json' in hashes
    put(D/'manifest.json',json.dumps(hashes,indent=2))
def verified(name):
    D=O/name;f=read(D/'frozen.json');res=read(D/'results.json')
    for fn,h in read(D/'manifest.json').items():assert digest(D/fn)==h
    for fn,h in res['files'].items():assert digest(D/fn)==h
    assert digest(D/'model.pt')==f['sha']
    return f,res
if __name__=='__main__':
    sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
    for name in sys.argv[2:]:
        assert name in ('option39','marks39','budget39')
        collect(l40s_exec,name);verified(name);print('downloaded',name)
