"""Low-priority cache for the enhanced coordinate + image experiment, after weight33.
No training or selection on the evaluation split. Leave existing jobs untouched."""
from pathlib import Path
import time,json,hashlib,subprocess,shutil
import numpy as np
D=Path('runs/blend34');D.mkdir(exist_ok=True,parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wait():
    until=time.monotonic()+7*3600
    low=0
    while time.monotonic()<until:
        parent=Path('runs/weight33/coverage/verified.json').is_file()
        gpu,mb=map(int,subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(','))
        low=low+1 if parent and gpu<35 and mb<14000 and shutil.disk_usage('.').free>15*2**30 else 0
        print(time.ctime(),'parent',parent,'util',gpu,'MB',mb,'low',low,flush=True)
        if low>=3:return True
        time.sleep(20 if low else 90)
    return False
def main():
    if (D/'ready.json').is_file():return
    if not wait():raise TimeoutError('pending weight33 or other project workload, resume later')
    import torch
    from study import aug29_report as replay,check31,unseen32,stress29
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.095)
    torch.set_float32_matmul_precision('high')
    for name,source,fun in [('val','stroke29/stress_val',lambda s:stress29.samples('val')),('third','recover32/new',lambda s:unseen32.samples(s,8)),('second','check31/8',lambda s:check31.samples(s,8))]:
        replay.samples=fun
        data=replay.examples()
        with np.load('runs/'+source+'/replay.npz') as z:
            ids,n,y,top,p=(z[f] for f in ('ids','n','y','top','prob'))
        assert all(np.array_equal(a,b) for a,b in zip(data[:3],(ids,y,n)))
        for kind in ['focus','js','clean']:
            out=D/(name+'_'+kind+'.npz')
            if out.exists():continue
            parent=Path('runs/cons32')/kind
            assert sha(parent/'model.pt')==json.loads((parent/'frozen.json').read_text())['sha256']
            top[:,0],p[:,0]=replay.run(data,parent,True)
            tmp=out.with_suffix('.part.npz')
            np.savez(tmp,ids=ids,n=n,y=y,top=top,prob=p);tmp.replace(out)
            print(time.ctime(),name,kind,len(ids),len(top),flush=True)
        del data
    outputs={p.name:sha(p) for p in D.glob('*.npz')};assert len(outputs)==9
    (D/'ready.json').write_text(json.dumps(outputs))
if __name__=='__main__':main()
