"""Only after the pen is put down. A class prior on how the drawing ended.
Two controls: first vs last stroke, and last stroke shuffled within (stroke count, size bin).
Use no labels of the evaluation set to compute the vote."""
from audit32 import O,np,digest,read,put
from pathlib import Path
import json,sys,time
D=O/'finish46';B=O/'increment40';R=O/'round46'
ARMS=['stroke','endrate','points','first','last','last_shuffle','brief','full','full_first','full_shuffle']
GRID=[0,.01,.025,.05,.1,.2,.4,.8]
def read_features(tag):
    c=read(D/(tag+'.json'))
    assert digest(D/(tag+'.npz'))==c['sha'] and c['script']==digest(Path(__file__).with_name('finish46_extract.py'))
    with np.load(D/(tag+'.npz')) as z:ids,y,x=[z[k] for k in ['ids','y','x']]
    assert len(np.unique(ids))==len(ids)==c['rows']
    assert np.all(np.bincount(y)==(1400 if tag=='train' else 300))
    return ids,y.astype(int),x.astype(int)
def data(tag):
    assert digest(B/(tag+'.npz'))==read(B/'results.json')['files'][tag+'.npz']
    d=dict(np.load(B/(tag+'.npz')))
    f=read(B/'frozen.json')
    assert f['winner']=='residual' and f['choice']['residual']==.4
    ids,y,x=read_features(tag)
    order=ids.argsort();j=order[np.searchsorted(ids[order],d['ids'])]
    assert np.array_equal(ids[j],d['ids']) and np.array_equal(y[j],d['y']) and np.array_equal(x[j,0],d['n'])
    ranks=[];scores=[]
    for i in range(0,len(j),1024):
        s=slice(i,i+1024);r=np.arange(len(j[s]))[:,None]
        a=np.zeros((len(r),345),'f');a[r,d['rank'][s]]=d['scores'][s]
        v=np.zeros((len(r),11,345),'f');v[r[:,:,None],np.arange(11)[None,:,None],d['top'][s]]=d['prob'][s]
        u=(v[:,3:6].mean(1)+v[:,6:9].mean(1)+v[:,9:11].mean(1))/3
        p=a+.4*(u-v[:,:3].mean(1))
        idx=np.argsort(-p,axis=1,kind='stable')[:,:2];ranks.append(idx);scores.append(p[r,idx])
    ranks=np.vstack(ranks);p=np.vstack(scores)
    assert int((ranks[:,0]==d['y']).sum())==read(B/('frozen.json' if tag=='val' else 'results.json'))['counts']['residual']['0.4']
    return ids[j],y[j],x[j],ranks,np.log(p[:,0].clip(1e-8)/p[:,1].clip(1e-8))
def bins(x):
    n,pts,first,last,largest,brief=x.T
    a=np.minimum(n,16)-1
    b=np.searchsorted([1,2,3,5,8,12],n)
    c=np.searchsorted([12,20,30,45,65,95],pts)
    def fraction(u):return np.searchsorted([.25,.50,.80,1.2,2,3],u*n/pts)
    return a,b,c,fraction(first),fraction(last),np.searchsorted([0,1,2,4],brief)
def evidence(x,y,q,candidate):
    a,b,c,first,last,brief=bins(np.vstack([x,q]))
    N=len(y);cls=candidate
    def ratio(A):
        return np.log(A[:,0])-np.log(A[:,1])
    def table(t,w):
        return np.bincount(y*w+t[:N],minlength=345*w).reshape(345,w)
    def cond(u,v,w,H):
        # Back off to the across-class conditional distribution with mass 20.
        counts=table(u*w+v,H*w).reshape(345,H,w)
        g=(counts.sum(0)+1)/(counts.sum((0,2))[:,None]+w)
        t=(counts+20*g[None])/(counts.sum(2,keepdims=True)+20)
        return ratio(t[cls,u[N:,None],v[N:,None]])
    hist=table(a,16)+1
    end=hist/np.cumsum(hist[:,::-1],axis=1)[:,::-1]
    z=ratio(hist[cls,a[N:,None]]);e=ratio(end[cls,a[N:,None]])
    v=b*7+c
    perm=last.copy()
    rng=np.random.default_rng(4601)
    for k in np.unique(v[:N]):
        j=np.flatnonzero(v[:N]==k);perm[j]=last[rng.permutation(j)]
    pc=cond(b,c,7,7);f=cond(v,first,7,49);l=cond(v,last,7,49);s=cond(v,perm,7,49)
    short=cond(v,brief,5,49)
    return dict(stroke=z,endrate=e,points=pc,first=f,last=l,last_shuffle=s,brief=short,full=z+pc+l,full_first=z+pc+f,full_shuffle=z+pc+s)
def main(tag):
    start=time.time()
    if tag=='test':
        lock=read(D/'frozen.json')
        assert digest(Path(__file__))==lock['code'] and digest(D/'train.npz')==lock['source']
    ids,y,x,r,d=data(tag)
    train,truth,h=read_features('train')
    assert not np.intersect1d(train,ids).size
    if tag=='test':assert not np.intersect1d(ids,read_features('val')[0]).size
    s=evidence(h,truth,x,r)
    out=dict(ids=ids,y=y,pair=r.astype('int16'),margin=d,n=x[:,0],base=r[:,0].astype('int16'))
    pos=r[:,0]==y;alt=r[:,1]==y
    sign=np.where(pos,1,-1)
    fit=pos|alt
    rows={};metrics={}
    for arm in ARMS:
        ev=s[arm]
        out['z_'+arm]=ev
        if tag=='val':
            rows[arm]=[float(np.logaddexp(0,-sign[fit]*(d[fit]+w*ev[fit])).mean()) for w in GRID]
            w=GRID[np.argmin(rows[arm])]
        else:w=lock['weights'][arm]
        pred=np.where(d+w*ev<0,r[:,1],r[:,0]);out[arm]=pred.astype('int16')
        hit=pred==y;gain=hit.astype(float)-pos
        metrics[arm]=dict(w=w,right=int(hit.sum()),fixed=int((hit&~pos).sum()),lost=int((~hit&pos).sum()),se=float(gain.std(ddof=1)/np.sqrt(len(y))))
    if tag=='val':
        assert not (D/'frozen.json').exists()
        winner=min(ARMS,key=lambda k:min(rows[k]))
        record=dict(code=digest(Path(__file__)),source=digest(D/'train.npz'),winner=winner,grid=GRID,loss=rows,weights={k:v['w'] for k,v in metrics.items()})
    else:
        winner=lock['winner'];record=dict(winner=winner,frozen=digest(D/'frozen.json'))
    target=D/(tag+'_out.npz')
    np.savez_compressed(target,**out)
    record.update(metrics=metrics,base=int(pos.sum()),alt=int(alt.sum()),n=len(y),seconds=time.time()-start,sha=digest(target))
    put(D/('frozen.json' if tag=='val' else 'results.json'),json.dumps(record,indent=2))
    print(tag,winner,record['base'],metrics[winner],{k:[v['w'],v['right']] for k,v in metrics.items()})
if __name__=='__main__':main(sys.argv[1])
