"""Course-only nearest neighbors. 16 neighbors, soft votes with temperature 0.02.
Uses exactly the frozen training ID bank, never any test-test similarity.
"""
import torch,numpy as np,time,hashlib,json
from study.neighbors30 import table,embedding,D,R,J,write

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10)
    tr,x=table('train')
    N=len(tr['ids']);assert N==483000
    assert np.array_equal(tr['rows'][:N],np.arange(N)) and np.array_equal(tr['n'],tr['t'][:N])
    y=torch.as_tensor(tr['y'],device='cuda')
    mean=torch.as_tensor(x[:N:10],device='cuda').float().mean(0)
    pool=torch.empty((N,896),device='cuda',dtype=torch.half)
    for i in range(0,N,4096):
        sl=slice(i,min(i+4096,N))
        pool[sl]=embedding(torch.as_tensor(x[sl],device='cuda'),mean)
    write(dict(bank='joint30/train.npy',training_drawings=N,k=16,temperature=.02,
        mean_stride=10,source_sha=hashlib.sha256((J/'train.json').read_bytes()).hexdigest()),D/'frozen.json')
    for split in ['val','test']:
        if (D/(split+'.npz')).exists():continue
        v,z=table(split)
        assert not np.intersect1d(v['ids'],tr['ids']).size
        rows=v['rows']
        assert np.array_equal(rows,np.repeat(np.arange(len(v['ids'])),v['n']))
        top=np.empty((len(z),5),np.int16);prob=np.empty((len(z),5),'f')
        tick=time.time()
        for i in range(0,len(z),512):
            ix=slice(i,i+512)
            q=embedding(torch.as_tensor(z[ix],device='cuda'),mean)
            sim,ni=(q@pool.T).topk(16)
            w=(sim.float()/.02).softmax(1)
            r=torch.zeros((len(q),345),device='cuda').scatter_add_(1,y[ni],w)
            sc,c=r.topk(5)
            top[ix]=c.cpu().numpy();prob[ix]=sc.clamp(0,1).cpu().numpy()
            if i%102400==0:print(split,i,len(z),round(time.time()-tick,3),flush=True)
        temp=D/(split+'.tmp.npz')
        np.savez(temp,ids=v['ids'],n=v['n'],y=v['y'],top=top,prob=prob)
        temp.replace(D/(split+'.npz'))
        print(split,len(z),round(time.time()-tick,3),flush=True)
    write(dict(done=True),D/'complete.json')
if __name__=='__main__':main()