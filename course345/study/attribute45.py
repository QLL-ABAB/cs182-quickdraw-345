"""Paired swaps of the two expert streams. Non-deployable analysis only."""
from study.rough45 import prior,origin,order44,h,subset,read,sha,write,np,torch,Path,score,time
D=Path("runs/attribute45")
@torch.inference_mode()
def main():
    D.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    start=time.time()
    cfg=read(origin.D/'frozen.json');nets=prior()
    f=order44.D/'both.npz'
    assert sha(f)==read(order44.D/'ready.json')['sha']
    with np.load(f) as z:full=tuple(z[k] for k in ('ids','n','y','top','prob'))
    def choose(j):
        return subset(full,(17*np.arange(10350)[:,None]+np.r_[0,np.arange(j,j+8)]).ravel())
    raw=[choose(1),choose(9)]
    assert all(np.array_equal(*a) for a in zip(raw[0][:3],raw[1][:3]))
    out=dict(zip(('ids','n','y'),raw[0][:3]))
    for u in range(2):
        for v in range(2):
            name=str(u)+str(v)
            data=raw[0][:3]+tuple(np.stack([raw[u][a][:,0],raw[v][a][:,1]],1) for a in (3,4))
            r,x,l,ids=h.build(data)
            out[name]=l.astype('int16')
            for k in (2,3,5):
                base=score(nets[origin.CORE[k]],x)
                p=np.mean([torch.cat([m(c).sigmoid() for c in x.split(8192)]).numpy() for m in nets[f'risk{k}']],0)[:,1]
                key=f'{k}_paired'
                j=h.replay(r,(base-p)/2,cfg['params'][key])
                out[name+str(k)]=(j-r.start+1).astype('int16')
            if u==v:
                out['coord'+str(u)]=data[3][:,0,0].astype('int16')
                out['raster'+str(u)]=data[3][:,1,0].astype('int16')
                with np.load(order44.D/('iid.npz' if u==0 else 'cluster.npz')) as z:
                    assert np.array_equal(z['latest'],l)
                    for k in (2,3,5):assert np.array_equal(z[f'{k}_paired_t'],out[name+str(k)])
            print('checked',name,time.time()-start,flush=True)
    np.savez_compressed(D/'data.npz',**out)
    write(dict(seconds=time.time()-start,sha=sha(D/'data.npz'),script=sha(Path(__file__)),source=sha(f)),D/'verified.json')
if __name__=='__main__':main()