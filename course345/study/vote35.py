"""Compare history of three input families against shuffled families at a fixed answer.
Only the waiting heads are fitted. No test access before the validation file is written."""
from study.vote35_data import *
from study.look30 import network
import sys
ARMS=('blank','random','family','random_history','family_history','family_two')
K=(2,3,5,7)
def cached(tag):
    with np.load(D/(tag+'.npz')) as z:
        r=Replay(z['n'],z['y'],z['top'],np.repeat(z['prob'][:,None],5,axis=1))
        return z['ids'],r,torch.from_numpy(z['x']),z['group'],z['random']
def design(data,arm):
    ids,r,x,g,u=data
    z=u if arm.startswith('random') else g
    if arm=='blank':z=np.zeros_like(z)
    prev=np.maximum(r.idx-1,np.repeat(r.start,r.n))
    hist=z[prev] if arm.endswith(('history','two')) else np.zeros_like(z)
    return torch.cat([x,torch.from_numpy(z),torch.from_numpy(hist)],1)
def train():
    t0=time.time()
    tr,cal=cached('train'),cached('cal')
    r=tr[1];c=cal[1];target=np.repeat(r.y,r.n)
    h=(r.top[:,0]==target).astype('f')
    end=np.repeat(r.end,r.n);idx=np.flatnonzero(r.idx<end)
    label=np.zeros(len(h),'f');label[idx]=h[idx+1]-h[idx]
    two=label.copy()
    j=np.minimum(idx+2,end[idx])
    two[idx]=(h[j]-h[idx])/(j-idx)
    states={};configs={};select={}
    for arm in ARMS:
        x=design(tr,arm);z=design(cal,arm)
        states[arm]={};configs[arm]={}
        for seed in SEEDS:
            net=fit(x,idx,two if arm=='family_two' else label,seed)
            states[arm][seed]=net.state_dict()
            pred=-value(net,z)
            par={}
            for k in K:
                q=s.calibrate(c,pred,k);stop=s.stop(c,pred,q)
                par[k]=dict(q=float(q),acc=float((c.top[stop,0]==c.y).mean()),mean=float((stop-c.start+1).mean()))
            configs[arm][seed]=par
        print(time.ctime(),arm,[(k,round(float(np.mean([x[k]['acc'] for x in configs[arm].values()])),6)) for k in K],flush=True)
    for k in K:select[k]=max(ARMS,key=lambda a:np.mean([x[k]['acc'] for x in configs[a].values()]))
    torch.save(states,D/'model.pt')
    write(dict(primary='family_history vs random_history at three strokes; same prediction, network shape, optimizer, order and training budget.',settings=configs,selected=select,sha256=sha(D/'model.pt'),cache={f:sha(D/(f+'.npz')) for f in ('train','cal')},secs=time.time()-t0),D/'frozen.json')
    print('locked',select,flush=True)
def test():
    now=time.time();cfg=read(D/'frozen.json')
    assert cfg['sha256']==sha(D/'model.pt')
    models=torch.load(D/'model.pt',map_location='cpu',weights_only=True)
    test=data('test');ids,r,x,g,u=test
    for tag in ('train','cal'):
        assert not np.intersect1d(cached(tag)[0],ids).size
    out=dict(ids=ids,n=r.n,y=r.y)
    for name,j in [('full',r.end),('fixed',r.fixed(3))]:out[name]=r.top[j,0]
    with np.load('runs/trials30/mgroup32/decisions.npz') as d:
        assert np.array_equal(ids,d['ids'])
        for seed in SEEDS:
            for k in K:
                for arm in ('single','roll'):
                    p=f'{arm}_{seed}_{k}'
                    t=d[f'{seed}_{k}_{arm}'];idx=t+r.start-1
                    out[p+'_t']=t;out[p+'_p']=r.top[idx,0]
    metrics={}
    for arm in ARMS:
        z=design(test,arm)
        for seed in SEEDS:
            net=network(z.size(1));net.load_state_dict(models[arm][seed]);net.eval()
            pred=-value(net,z)
            for k in K:
                q=cfg['settings'][arm][str(seed)][str(k)]['q']
                idx=s.stop(r,pred,q);t=idx-r.start+1
                assert ((t>=1)&(t<=r.n)).all()
                p=f'{arm}_{seed}_{k}';out[p+'_t']=t.astype('int16');out[p+'_p']=r.top[idx,0]
                metrics[p]=[int((out[p+'_p']==r.y).sum()),int(t.sum())]
        print(arm,np.mean([metrics[f'{arm}_{seed}_3'] for seed in SEEDS],axis=0)/len(ids),flush=True)
    # Save the full prefix answer table for an independent, local stop-index reconstruction.
    out['top1']=r.top[:,0];out['disagree']=g[:,14].astype('bool')
    np.savez_compressed(D/'pred.npz',**out)
    write(dict(metrics=metrics,sha256=sha(D/'pred.npz'),seconds=time.time()-now),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
