from progress36_sync import *
def fetch(l,source,dest,files):
    remote=REMOTE+'/runs/'+source
    response=l.run_remote('cd '+remote+' && sha256sum '+' '.join(files),timeout=60)
    for row in response.splitlines():
        h,k=row.split();assert k in files and len(h)==64
        target=dest/k;dest.mkdir(exist_ok=True,parents=True)
        if target.exists() and digest(target)==h:continue
        tmp=target.with_suffix(target.suffix+'.partial')
        l.download_file(remote+'/'+k,tmp,timeout=220)
        assert digest(tmp)==h
        tmp.replace(target)
if __name__=='__main__':
    sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec as l
    fetch(l,'length45',O/'length45',['length.npz','verified.json','train.log'])
    fetch(l,'cons32/focus',O/'path45/iid',['val.npz','test.npz'])
    print('verified both')
