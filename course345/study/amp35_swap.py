"""Cross answer and stopping strategies at the exact same stroke. CPU-only descriptive ablation."""
from study.amp35 import *
def go():
    start=time.time();cfg=read(D/'frozen.json')
    evidence={}
    for k in ('4','12','clean'):
        src=cache(k) if k!='clean' else clean('test')
        r,x,p,ids=make(src)
        with np.load(D/(k+'_decisions.npz')) as raw:
            assert np.array_equal(ids,raw['ids'])
            out={q:raw[q] for q in ('ids','y','n')}
            for s in ['point','quarter','persist']:
                t=raw[s+'_risk_t'];j=r.start+t-1
                out[s+'_t']=t
                for a in ARMS:
                    out[s+'_'+a]=p[a][j].astype('int16')
                assert np.array_equal(out[s+'_'+s],raw[s+'_risk_p'])
                prev=np.maximum(j-1,r.start)
                c=src[3]
                same=(j>r.start)&(c[j,1,0]==c[prev,1,0])
                assert np.array_equal(out[s+'_persist'],np.where(same,out[s+'_half'],out[s+'_quarter']))
                out[s+'_same']=same
                out[s+'_image']=c[j,1,0].astype('int16')
        dest=D/(k+'_swap.npz')
        np.savez_compressed(dest,**out)
        evidence[k]=sha(dest)
        print(time.ctime(),'swap',k,flush=True)
    write(dict(elapsed=time.time()-start,hashes=evidence),D/'swap.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'swap.json').exists():go()
