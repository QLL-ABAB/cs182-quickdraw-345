"""Correct only the top-two order of an already trained complete-drawing model.
Controlled comparison: global, shuffled width-matched stroke buckets and real buckets."""
from study.rival36_data import *
import sys
from torch.nn.functional import normalize
ROOT=R/'joint30'
TAGS=('cosine','shared','shuffle','length','deviation')
WEIGHTS=(0.,.025,.05,.1,.2,.4,.8)
def readbank(split):
    with np.load(ROOT/(split+'.meta.npz')) as z:meta=dict(z)
    return meta,np.load(ROOT/(split+'.npy'),mmap_mode='r')
def norm(v,mean):
    a,b=(v-mean).split([384,512],1)
    return torch.cat([normalize(a),normalize(b)],1)*.7071067812
def binning(n):
    return np.searchsorted([1,2,3,4,6,9],n)
def build():
    d,x=readbank('train');N=483000
    assert len(np.unique(d['ids']))==N and (d['rows'][:N]==np.arange(N)).all() and (d['n']==d['t'][:N]).all()
    assert (np.bincount(d['y'])==1400).all()
    mu=sum(torch.from_numpy(x[i:i+4096 if i+4096<N else N].astype('f')).sum(0) for i in range(0,N,4096))/N
    sums=torch.zeros(345,896);outer=torch.zeros(896,896)
    y=torch.from_numpy(d['y']).long()
    ids=binning(d['n']);random=ids.copy()
    rng=np.random.default_rng(3636)
    for k in range(345):
        ix=np.flatnonzero(d['y']==k)
        random[ix]=rng.permutation(ids[ix])
    indexes={k:torch.from_numpy(v).long()*345+y for k,v in [('shuffle',random),('length',ids)]}
    bins={k:torch.zeros(7*345,896) for k in indexes}
    assert torch.equal(*[v.bincount(minlength=7*345) for v in indexes.values()])
    for i in range(0,N,4096):
        j=slice(i,min(i+4096,N))
        z=norm(torch.from_numpy(x[j].astype('f')),mu)
        sums.index_add_(0,y[j],z);outer+=z.T@z
        for k,index in indexes.items():bins[k].index_add_(0,index[j],z)
    means=sums/1400
    cov=(outer-sums.T@means)/N
    reg=cov.diagonal().mean()*.25
    precision=torch.linalg.inv(cov+reg*torch.eye(896))
    v=dict(mu=mu,cosine=normalize(means),shared=means,precision=precision)
    counts=indexes['length'].bincount(minlength=7*345).reshape(7,345,1)
    for k in indexes:v[k]=(bins[k].view(7,345,896)+50*means)/(counts+50)
    torch.save(v,D/'bank.pt')
    print('bank',time.ctime(),int(counts.sum()),float(reg),flush=True)
def inputs(split):
    d,x=readbank(split)
    if split=='val':
        with np.load(D/'held.npz') as z:
            ids,n,y,c,p=(z[k] for k in ('ids','n','y','top','p'))
        _,j=parts();j=j.numpy()
    else:
        ids,y,n,data,models=pack('test')
        j=np.arange(len(n));v=predict(data,models,torch.arange(len(n)))
        c=v.argsort(1)[:,::-1][:,:12].astype('int16');p=np.take_along_axis(v,c,axis=1)
        with np.load(P/'decisions.npz') as z:
            assert np.array_equal(ids,z['ids']) and np.array_equal(y,z['y'])
            source=z['blend_specialist']
            print('cpu baseline mismatches',int((c[:,0]!=source).sum()),flush=True)
            assert (c[:,0]!=source).sum()<15
        del data,v
    assert all(np.array_equal(d[k][j],v) for k,v in [('ids',ids),('n',n),('y',y)])
    assert not np.intersect1d(ids,readbank('train')[0]['ids']).size
    if split=='test':assert not np.intersect1d(ids,readbank('val')[0]['ids']).size
    return ids,n,y,c,p,x,d['n'].cumsum()[j]-1
def compute(split,bank):
    ids,n,y,c,p,x,i=inputs(split);diffs={k:[] for k in TAGS}
    bins=torch.from_numpy(binning(n)).long()
    for off in range(0,len(y),2048):
        j=slice(off,off+2048);h=norm(torch.from_numpy(x[i[j]].astype('f')),bank['mu'])
        candidates=torch.from_numpy(c[j,:2].copy()).long()
        centered=h@bank['precision']
        vals={}
        for tag in TAGS[:-1]:
            means=bank[tag][candidates] if tag in ('cosine','shared') else bank[tag][bins[j,None],candidates]
            if tag=='cosine':score=(h[:,None]*means).sum(2)
            else:
                if off==0:
                    bank[tag+'_bias']=.5*((bank[tag]@bank['precision'])*bank[tag]).sum(-1)
                bias=bank[tag+'_bias']
                score=(centered[:,None]*means).sum(2)-(bias[candidates] if tag=='shared' else bias[bins[j,None],candidates])
            vals[tag]=score[:,1]-score[:,0]
        vals['deviation']=vals['length']-vals['shared']
        for tag in TAGS:diffs[tag].append(vals[tag].numpy())
    diffs={k:np.concatenate(v) for k,v in diffs.items()}
    assert all(np.isfinite(z).all() for z in diffs.values())
    out=dict(ids=ids,y=y,n=n,first=c[:,0],second=c[:,1],p=p[:,:2],**diffs)
    np.savez_compressed(D/(split+'_features.npz'),**out)
    return out
def pred(d,k,scale,w):
    delta=np.log(d['p'][:,0].clip(1e-10))-np.log(d['p'][:,1].clip(1e-10))
    choose=(w*np.clip(d[k]/scale,-3,3)>delta)&(d['p'][:,1]>0)
    return np.where(choose,d['second'],d['first'])
def run():
    torch.set_num_threads(2);start=time.time()
    if not (D/'bank.pt').exists():build()
    bank=torch.load(D/'bank.pt',map_location='cpu',weights_only=True)
    if not (D/'frozen.json').exists():
        d=compute('val',bank);r={}
        for k in TAGS:
            scale=float(np.sqrt(np.mean(d[k]**2)))
            correct=[int((pred(d,k,scale,w)==d['y']).sum()) for w in WEIGHTS]
            r[k]=dict(scale=scale,counts=correct,best=WEIGHTS[int(np.argmax(correct))])
        choice=max(TAGS,key=lambda k:max(r[k]['counts']))
        write(dict(choice=choice,weights=WEIGHTS,settings=r,hash=sha(D/'bank.pt'),base=sha(P/'model.pt'),seconds=time.time()-start,primary='length vs shuffled at fixed 0.10; validation selection allows unchanged.'),D/'frozen.json')
        print('locked',choice,r,flush=True)
    if '--val' in sys.argv:return
    cfg=read(D/'frozen.json')
    assert cfg['hash']==sha(D/'bank.pt') and cfg['base']==sha(P/'model.pt')
    d=compute('test',bank);m={}
    for key,v in cfg['settings'].items():
        for tag,w in [('fixed',.1),('best',v['best'])]:
            new=pred(d,key,v['scale'],w)
            m[key+'_'+tag]=int((new==d['y']).sum())
    print('done',m,flush=True)
    write(dict(counts=m,seconds=time.time()-start),D/'results.json')
if __name__=='__main__':run()
