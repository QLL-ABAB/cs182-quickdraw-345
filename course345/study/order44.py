"""Freeze first, then replay two spatial arrangements of identical displacement vectors.
Fourth group of course-test drawings disjoint from the three earlier stress groups."""
from study import stress29 as sr,aug29_report as aug,proxy44 as proxy
from study.price44 import h,read,write,sha,Path,torch,np,time,sys,subset,decode
from study.progress36_queue import gate
import subprocess as sp
D=Path('runs/order44');D.mkdir(exist_ok=True,parents=True)
NETS=[Path('runs/cons32/focus'),Path('long50/runs/resnet18')]
RULES=['plain','clean','paired','fake','mass','prior','cleanrate','editrate']
def excluded():
    ids=[]
    for fn in ['runs/risk31/decisions.npz','runs/check31/8/decisions.npz','runs/recover32/new/replay.npz']:
        with np.load(fn) as z:ids.append(np.unique(z['ids']))
    out=np.unique(np.concatenate(ids))
    assert len(out)==31050
    return out
def sample_ids():
    exclude=excluded()
    order=[]
    for y in range(345):
        with np.load(f'fastdata/test/{y:03}.npz') as z:
            pool=np.flatnonzero(~np.isin(z['ids'],exclude))
            assert len(pool)==210
            ix=np.random.default_rng([44001,y]).choice(pool,30,replace=False)
            order.extend(z['ids'][ix])
    assert len(set(order))==10350 and not np.intersect1d(order,exclude).size
    return np.asarray(order)
def offsets(uid,n,j):
    rng=np.random.default_rng([44002,int(uid),j])
    m=min(8,n);i=int(rng.integers(0,n-m+1))
    v=rng.integers(0,4,m);rotate=int(rng.integers(4))
    order=np.argsort((v+rotate)%4,kind='stable')
    table=np.array([[8,8],[-8,8],[-8,-8],[8,-8]],dtype=np.int16)
    shift=table[v];other=shift[order]
    assert np.array_equal(np.sort(v),np.sort(v[order])) and np.array_equal(shift.sum(0),other.sum(0))
    assert np.all(abs(shift)==8) and m+i<=n
    return i,shift,other
def stream(split='test',record=None):
    assert split=='test'
    selected=np.load(D/'chosen.npy',allow_pickle=False)
    for y in range(345):
        with np.load(f'fastdata/test/{y:03}.npz') as d:
            ids=d['ids'];n=d['n'];xy=d['xy'].astype('f');sizes=d['sizes']
        loc={int(v):i for i,v in enumerate(ids)}
        first=np.r_[0,n.cumsum()];p=np.r_[0,sizes.cumsum()]
        for uid in selected[y*30:(y+1)*30]:
            i=loc[int(uid)];a,b=first[i:i+2]
            size=sizes[a:b];orig=xy[p[a]:p[b]]
            yield uid,y,orig,size,min(8,int(size[0]))
            mods=[offsets(uid,int(size[0]),j) for j in range(8)]
            if record is not None:
                for pos,v,w in mods:
                    record.append([int(size[0]),pos,len(v),int((np.diff(v,axis=0)!=0).any(1).sum()),int((np.diff(w,axis=0)!=0).any(1).sum()),int(np.array_equal(v,w))])
            for group in (1,2):
                for row in mods:
                    at,change=row[0],row[group]
                    x=orig.copy();x[at:at+len(change)]+=change
                    yield uid,y,x,size,len(change)
def lock():
    cfg=read(proxy.D/'frozen.json');assert sha(proxy.D/'model.pt')==cfg['sha']
    for z in NETS:assert sha(z/'model.pt')==read(z/'frozen.json')['sha256']
    if not (D/'chosen.npy').exists():np.save(D/'chosen.npy',sample_ids())
    assert np.array_equal(np.load(D/'chosen.npy'),sample_ids())
    plan=dict(ids=sha(D/'chosen.npy'),proxy=sha(proxy.D/'frozen.json'),sources=[sha(z/'model.pt') for z in NETS],
        primary='5_paired minus 5_clean for each of iid and clustered. Original-level any earlier incorrect conditional on common original correctness; all nine correct, actual cost, compare paired vs fake. Within-candidate change in errors. No selection.',rules=RULES,script=sha(Path(__file__)))
    if not (D/'plan.json').exists():write(plan,D/'plan.json')
    assert read(D/'plan.json')==plan
    for n in (1,3,8,24):offsets(350,int(n),0)
    print(time.ctime(),'precommitted',plan['ids'],flush=True)
@torch.inference_mode()
def gpu():
    lock()
    torch.set_num_threads(2);sr.cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.14)
    torch.set_float32_matmul_precision('high')
    start=time.time()
    aug.samples=stream
    if not (D/'point.npz').exists():
        data=aug.examples();ids,y,n=data[:3]
        assert np.array_equal(ids,np.repeat(np.load(D/'chosen.npy'),17))
        a,p=aug.run(data,NETS[0],True)
        tmp=D/'point.tmp.npz';np.savez(tmp,ids=ids,n=n,y=y,top=a,prob=p);tmp.replace(D/'point.npz')
        del data
        print('coordinates',len(a),time.time()-start,flush=True)
    with np.load(D/'point.npz') as z:ids,n,y,a,p=(z[k] for k in ('ids','n','y','top','prob'))
    net=sr.model('resnet18',128);net.load_state_dict(torch.load(NETS[1]/'model.pt',map_location='cpu',weights_only=True));net.eval()
    b=np.empty_like(a);q=np.empty_like(p);buf=[];record=[];idx=0
    def flush():
        nonlocal idx
        if not buf:return
        image=torch.as_tensor(np.stack(buf),device='cuda').float().div_(255)
        grid=image[:,None].expand(-1,2,-1,-1).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.bfloat16):out=net(grid)
        v,c=out.float().softmax(1).topk(5)
        b[idx:idx+len(buf)]=c.cpu().numpy();q[idx:idx+len(buf)]=v.cpu().numpy()
        idx+=len(buf);buf.clear()
    for row,(uid,cls,x,size,m) in enumerate(stream(record=record)):
        assert ids[row]==uid and y[row]==cls and n[row]==len(size)
        end=size.cumsum()
        for t,l in enumerate(end):
            buf.append(sr.draw(x[:l],end[:t+1]))
            if len(buf)==192:flush()
        if row%20000==0:print('raster',row,time.time()-start,flush=True)
    flush();assert idx==len(a) and len(record)==82800
    tmp=D/'both.tmp.npz';np.savez(tmp,ids=ids,n=n,y=y,top=np.stack([a,b],1),prob=np.stack([p,q],1));tmp.replace(D/'both.npz')
    np.save(D/'changes.npy',np.asarray(record,dtype='i'))
    write(dict(seconds=time.time()-start,peak_MB=torch.cuda.max_memory_allocated()//2**20,sha=sha(D/'both.npz'),geometry=sha(D/'changes.npy')),D/'ready.json')
def cpu():
    lock();torch.set_num_threads(2)
    start=time.time();cfg=read(proxy.D/'frozen.json')
    assert sha(D/'both.npz')==read(D/'ready.json')['sha']
    with np.load(D/'both.npz') as z:allrows=tuple(z[k] for k in ('ids','n','y','top','prob'))
    nets=decode(torch.load(proxy.D/'model.pt',map_location='cpu',weights_only=True),read(proxy.P/'frozen.json')['meta']['width'])
    stats={}
    for tag,beg in [('iid',1),('cluster',9)]:
        j=np.r_[0,np.arange(beg,beg+8)]
        dat=subset(allrows,(17*np.arange(10350)[:,None]+j).ravel())
        r,x,l,ids=h.build(dat)
        out=dict(ids=ids,n=r.n,y=r.y,latest=l.astype('int16'))
        stats[tag]={}
        with torch.inference_mode():
            def head(k):
                return np.mean([torch.cat([v(c).sigmoid() for c in x.split(8192)]).numpy() for v in nets[k]],0)
            hist=cfg['meta'];pos=r.idx-np.repeat(r.start,r.n)+1
            prior=head('risk3')
            for k in (2,3,5):
                base=proxy.score(nets[proxy.CORE[k]],x)
                clean=head(f'clean{k}');paired=head(f'risk{k}')
                rate=np.asarray(hist[str(k)]['rate']+[0],'f')
                g=rate[np.minimum(pos,len(rate)-1)]
                groups=dict(clean=clean[:,1],paired=paired[:,1],fake=head(f'fake{k}')[:,1],prior=prior[:,1],plain=0,
                    mass=prior[:,1]*float(hist[str(k)]['paired']/hist['3']['paired']),cleanrate=clean[:,0]*g,editrate=prior[:,0]*g)
                for name in RULES:
                    v=base if name=='plain' else (base-groups[name])/2
                    for suffix in ('','_pace'):
                        key=f'{k}_{name}'+suffix
                        i=h.replay(r,v,cfg['params'][key]);t=i-r.start+1
                        out[key+'_t']=t.astype('int16')
                        ok=(l[i]==r.y).reshape(-1,9)
                        stats[tag][key]=[int(ok.sum()),int(t.sum()),int(ok.all(1).sum())]
        np.savez_compressed(D/(tag+'.npz'),**out)
    write(dict(stats=stats,seconds=time.time()-start,hashes={name:sha(D/name) for name in ['iid.npz','cluster.npz','chosen.npy','changes.npy']}),D/'results.json')
def main():
    lock()
    until=time.time()+4*3600
    while not all((Path('runs/contrast44')/k/'results.json').exists() for k in ('six','three','raw','agree','placebo')):
        if time.time()>until:raise TimeoutError('contrast44')
        print(time.ctime(),'await contrast44',flush=True);time.sleep(30)
    for tag in ('gpu','cpu'):
        if (D/('ready.json' if tag=='gpu' else 'results.json')).exists():continue
        if tag=='gpu':gate()
        print(time.ctime(),tag,flush=True)
        sp.run([sys.executable,'-u','-m','study.order44',tag],check=True)
    print(time.ctime(),'all done',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:{'gpu':gpu,'cpu':cpu,'check':lock}[sys.argv[1]]()
