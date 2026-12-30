"""An end-only readout without adding any visual expert. Never called on
a voluntary stop. Reuse archived probabilities from the original 25 models."""
from study import vote48 as q
from study.vote48 import Path,np,torch,read,sha,sys,write,time
from study.stack30 import load
from study.wait29 import subset
D=Path('runs/end25_48');D.mkdir(exist_ok=True,parents=True)
B=Path('runs/eof47');M=['current','change','prior']
def fetch(tag):
    paths=list(map(Path,q.sources()[:25]))
    raw=load('test' if tag=='test' else 'val',paths)
    if tag!='test':raw=subset(raw,q.sel(tag))
    ids,n,y,c,p=raw
    end=n.cumsum()-1;last=np.maximum(end-1,end-n+1)
    # Pool proposed labels at the last observable drawing. Retrieve only the
    # same labels from the preceding stroke, when there was one.
    r=[];a=[];b=[]
    for low in range(0,len(y),2048):
        sl=slice(low,low+2048);v=end[sl]
        t=torch.from_numpy(c[v]).long();w=torch.from_numpy(p[v]).float()
        k=torch.zeros((len(v),345)).scatter_add_(1,t.flatten(1),w.flatten(1)).topk(10).indices
        r.append(k.short())
        for dest,j in [(a,v),(b,last[sl])]:
            z=torch.zeros((len(v),25,345)).scatter_(2,torch.from_numpy(c[j]).long(),torch.from_numpy(p[j]).float())
            dest.append(z.gather(2,k[:,None].expand(-1,25,-1)).transpose(1,2))
    return ids,n,y,(torch.cat(r),torch.cat(a),torch.cat(b),torch.from_numpy(np.log1p(n).astype('f'))[:,None])
def prepare(feat,name):
    k,a,b,t=feat;h=a.mean(2);v=a.sqrt();w=b.sqrt()
    last={'current':torch.zeros_like(a),'change':v-w,'prior':w}[name]
    x=torch.cat([a,v,torch.log1p(100*a),last,t[:,:,None].expand(-1,10,-1),h[:,:,None],h.log1p()[:,:,None],(a>0).float().mean(2,keepdim=True)],2)
    return x,h>0
def train():
    ids,n,y,f=fetch('train');r=f[0];state={}
    for name in M:
        x,valid=prepare(f,name)
        hit=(r.long()==torch.from_numpy(y)[:,None])&valid
        label=torch.where(hit.any(1),hit.long().argmax(1),-1)
        state[name]=[q.train(x,valid,label,k).state_dict() for k in (42,73,91)]
        print('trained',name,len(ids),int(hit.sum()),flush=True)
    torch.save(state,D/'model.pt')
def evaluate(tag):
    ids,n,y,feat=fetch(tag)
    z=dict(ids=ids,n=n,y=y);stats={}
    with np.load(B/(tag+'.npz')) as a:
        for key in z:assert np.array_equal(a[key],z[key])
        ask=np.stack([a[f'future_{s}_3'] for s in (42,73,91)],1)
    for name,group in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
        x,valid=prepare(feat,name);nets=[]
        for sd in group:
            m=q.model(x.size(-1));m.load_state_dict(sd);nets.append(m.eval())
        top,p=q.predict(x,valid,feat[0],nets)
        z[name]=top;z[name+'_p']=p
        hit=top[:,0]==y
        stats[name]=[int(hit.sum()),int((hit[:,None]&ask).sum())]
    path=D/(tag+'.npz');np.savez_compressed(path,**z)
    print(tag,stats,flush=True)
    return dict(stats=stats,digest=sha(path))
def main():
    start=time.time();torch.set_num_threads(2)
    sig=dict(code=sha(Path(__file__)),sources=q.sources()[:25],parent=sha(Path('study/vote48.py')))
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        train();rec=evaluate('cal')
        pick=max(M,key=lambda name:rec['stats'][name][1])
        write(dict(**sig,**rec,selected=pick,model=sha(D/'model.pt'),seconds=time.time()-start,
            primary='3_future, frozen calls, only at failed reads. Compare original, chosen end readout using 25 cached streams, and top1_qd47 plus.'),D/'frozen.json')
        print('locked',pick)
    else:
        f=read(D/'frozen.json');assert all(f[k]==v for k,v in sig.items()) and sha(D/'model.pt')==f['model'] and not (D/'results.json').exists()
        rec=evaluate('test');write(dict(**rec,seconds=time.time()-start),D/'results.json')
if __name__=='__main__':main()
