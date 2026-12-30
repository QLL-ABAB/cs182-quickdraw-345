"""Does the prefix-dependent mixture justify any additional experts?
Controls: re-use old three streams; use new three; blend both. No stopping-time changes.
"""
from study.stream40 import Path,np,torch,sys,time,read,sha,write,inputs,hashes
D=Path('runs/step40');D.mkdir(exist_ok=True,parents=True)
GRID=(0.,.1,.2,.3,.4,.5,.65,.8,1.,1.25,1.6,2.,3.,5.)
MODES=('repeat','schedule','half')
def predictions(z):
    out={k:[] for k in MODES}
    for j in range(0,len(z['top']),2048):
        sl=slice(j,j+2048);u=np.arange(len(z['top'][sl]))[:,None]
        b=np.zeros((len(u),345),'f');b[u,z['top'][sl]]=z['prob'][sl]
        v=np.zeros((len(u),6,345),'f');take=[0,1,2,3,6,9]
        v[u[:,:,None],np.arange(6)[None,:,None],z['c'][sl][:,take]]=z['p'][sl][:,take]
        old=v[:,:3].mean(1);sched=v[:,3:].mean(1)
        for k,x in zip(MODES,(old,sched,(old+sched)*.5)):
            choices=[z['top'][sl,0]]
            for w in GRID[1:]:
                y=b+w*x;idx=y.argmax(1)
                same=y[u[:,0],z['top'][sl,0]]==y[u[:,0],idx]
                choices.append(np.where(same,z['top'][sl,0],idx))
            out[k].append(np.stack(choices,1).astype('int16'))
    return {k:np.concatenate(v) for k,v in out.items()}
def data(tag):
    z=inputs(tag);out=predictions(z)
    ids,n,y=z['ids'],z['n'],z['y']
    with np.load(Path('runs/stream40')/(tag+'.npz')) as q:
        for k in ('repeat','schedule'):
            assert np.array_equal(out[k][:,4],q[k][:,-1])
    np.savez_compressed(D/(tag+'.npz'),ids=ids,n=n,y=y,**out)
    return ids,n,y,out
def run():
    torch.set_num_threads(2);start=time.time()
    if not (D/'frozen.json').exists():
        ids,n,y,out=data('cal');row=np.repeat(np.arange(len(n)),n);step=np.arange(len(row))-np.repeat(n.cumsum()-n,n)+1
        assert np.array_equal(y,np.repeat(np.arange(345),70))
        train=(row%70<35);test=~train
        groups=np.searchsorted([1,2,3,4,7],step)
        w=1/n[row]
        cfg={}
        for k,choices in out.items():
            good=choices==y[row,None]
            for label,g in [('flat',groups*0),('step',groups)]:
                best=[];q=np.zeros(len(row),int)
                for b in range(g.max()+1):
                    ii=(g==b)&train
                    idx=int(np.argmax(good[ii].T@w[ii]))
                    best.append(idx);q[g==b]=idx
                score=(good[np.arange(len(row)),q][test]@w[test])/w[test].sum()
                cfg[k+'_'+label]=dict(weights=best,score=float(score))
        # Retain the locked prior from the first experiment as an eligible control.
        prior=out['schedule'][:,4]==y[row]
        cfg['prior']=dict(weights=[4],score=float((prior[test]@w[test])/w[test].sum()))
        best=max(cfg,key=lambda k:cfg[k]['score'])
        write(dict(seconds=time.time()-start,cfg=cfg,choice=best,grid=GRID,hashes=hashes(),
                   primary='selected vs prior and selected vs repeat_flat on same family_history stops, 3 stroke target. Compare schedule at fixed .4 with repeat. Used same calibration set as earlier experiments, exploratory.'),D/'frozen.json')
        print('locked',best,cfg,flush=True)
    if '--val' not in sys.argv and not (D/'results.json').exists():
        cfg=read(D/'frozen.json');assert cfg['hashes']==hashes()
        ids,*_=data('test')
        with np.load(D/'cal.npz') as z:assert not np.intersect1d(ids,z['ids']).size
        write(dict(seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
        print('done',flush=True)
if __name__=='__main__':run()
