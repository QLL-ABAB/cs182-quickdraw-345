"""Can disagreement with newly trained models improve an online prediction without delaying it?
All waiting decisions kept fixed. Select using a per-drawing mean of visible-prefix accuracy.
"""
from study import memory38 as m
from study.increment40 import Path,np,torch,sys,time,read,sha,write,EXTRA,ROOT,hashes,GRID
D=Path('runs/stream40');D.mkdir(exist_ok=True,parents=True)
ARMS=('repeat','schedule','all','residual','spread','agree','unanimous','split')
def inputs(tag):
    raw,top,p=m.dat(tag)
    ids,n,y=raw[:3];c=raw[3][:,:3].copy();w=raw[4][:,:3].copy();del raw
    data0=read(m.v.BASE/'frozen.json')
    assert data0['models'][:3]==['runs/aug29/geometry','long50/runs/resnet18','long50/runs/vit']
    split='val' if tag=='cal' else 'test'
    cls=[c];pr=[w]
    for extra in EXTRA:
        with np.load(Path(ROOT+extra)/(split+'.npz')) as z:
            src=tuple(z[f] for f in ('ids','n','y','top','prob'))
            if tag=='cal':
                j=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
                src=m.v.s.subset(src,j[:,230:].ravel())
            assert all(np.array_equal(a,b) for a,b in zip(src,rawmeta(ids,n,y)))
            cls.append(src[3][:,None].astype('int16'));pr.append(src[4][:,None].astype('f'))
    return dict(ids=ids,n=n,y=y,c=np.concatenate(cls,1),p=np.concatenate(pr,1),top=top,prob=p)
def rawmeta(ids,n,y):return ids,n,y
def scores(z):
    out={k:[] for k in ARMS}
    for j in range(0,len(z['top']),1536):
        sl=slice(j,j+1536);u=np.arange(len(z['top'][sl]))[:,None]
        b=np.zeros((len(u),345),'f');b[u,z['top'][sl]]=z['prob'][sl]
        v=np.zeros((len(u),11,345),'f')
        v[u[:,:,None],np.arange(11)[None,:,None],z['c'][sl]]=z['p'][sl]
        old=v[:,:3].mean(1);sched=(v[:,3]+v[:,6]+v[:,9])/3
        fam=np.stack([v[:,3:6].mean(1),v[:,6:9].mean(1),v[:,9:11].mean(1)],1);new=fam.mean(1)
        agree=(fam.argmax(2)==new.argmax(1)[:,None]).sum(1)[:,None]
        inc=new-.5*old
        effects=dict(repeat=old,schedule=sched,all=new,residual=new-old,spread=inc,agree=inc*(agree>=2),unanimous=inc*(agree==3),split=inc*(agree<2))
        for k,x in effects.items():
            # Preserve the source tie break for zero adjustment and closed gates.
            answers=[z['top'][sl,0]]
            for w in GRID[1:]:
                a=b+w*x;h=a.argmax(1)
                stay=a[u[:,0],z['top'][sl,0]]==a[u[:,0],h]
                answers.append(np.where(stay,z['top'][sl,0],h))
            out[k].append(np.stack(answers,1).astype('int16'))
    return {k:np.concatenate(v) for k,v in out.items()}
def run(tag):
    z=inputs(tag);out=scores(z)
    ids,n,y=z['ids'],z['n'],z['y'];start=n.cumsum()-n
    np.savez_compressed(D/(tag+'.npz'),ids=ids,n=n,y=y,**out)
    target=np.repeat(y,n);weight=1/np.repeat(n,n)
    return {k:((a==target[:,None]).T@weight/len(y)).tolist() for k,a in out.items()}
def main():
    start=time.time();torch.set_num_threads(2)
    if not (D/'frozen.json').exists():
        digest=hashes();stat=run('cal')
        best={k:int(np.argmax(p)) for k,p in stat.items()}
        chosen=max(ARMS,key=lambda k:stat[k][best[k]])
        write(dict(grid=GRID,hashes=digest,stats=stat,best=best,chosen=chosen,seconds=time.time()-start,
              primary='selected vs unchanged at family_history k3, average of three stopping heads. Fixed weight 0.10 agree vs spread and all vs repeat. Also full and fixed3.'),D/'frozen.json')
        print('locked',chosen,best,flush=True)
    if '--val' not in sys.argv and not (D/'results.json').exists():
        cfg=read(D/'frozen.json');assert cfg['hashes']==hashes()
        stat=run('test')
        write(dict(stats=stat,files={p.name:sha(p) for p in D.glob('*.npz')},seconds=time.time()-start),D/'results.json')
        print('done',flush=True)
if __name__=='__main__':main()
