"""Predict net benefit of calling a heavier classifier, conditional on exhaustion.
Pure NumPy. Training uses only half of clean calibration, no test tuning.
The classifier stack itself is frozen and not trained by this script."""
from audit32 import O,read,put,digest,np
from pathlib import Path
import time,sys,json
D=O/'benefit49';D.mkdir(exist_ok=True,parents=True)
A=O/'end25_48';B=O/'eof47'
K=(2,3,5);RATES=(10,25,50)
SEEDS=(42,73,91)
NAMES=('margin','uncertain','gapnet','win','net','shuffled','history','disagree')
def data(tag):
    f=read(A/('frozen.json' if tag=='cal' else 'results.json'))
    assert digest(A/(tag+'.npz'))==f['digest']
    z=dict(np.load(A/(tag+'.npz')))
    with np.load(B/(tag+'_audit.npz')) as b:
        for key in ['ids','n','y']:assert np.array_equal(z[key],b[key])
        z['heavy']=b['expert']
        for k in K:
            for name in ('ask','base','out','t'):
                z[f'{k}_{name}']=b[f'future_{k}_{name}']
            mask=z[f'{k}_ask']
            assert np.array_equal(np.where(mask,z['heavy'][:,None],z[f'{k}_base']),z[f'{k}_out'])
            assert np.all(z[f'{k}_t'][mask]==np.broadcast_to(z['n'][:,None],mask.shape)[mask])
    with np.load(O/'roll43'/(tag+'.npz')) as w:
        assert np.array_equal(w['ids'],z['ids'])
        last=z['n'].cumsum()-1
        z['end25']=w['new'][last]
        z['prev25']=w['new'][last-(z['n']>1)]
    with np.load(O/'external47'/('replay_'+('val' if tag=='cal' else 'test')+'.npz')) as b:
        j=b['ids'].argsort();q=j[np.searchsorted(b['ids'][j],z['ids'])]
        assert np.array_equal(b['ids'][q],z['ids']) and np.array_equal(b['plus'][q,0],z['heavy'])
    return z
def design(z):
    # Input restricted to the light readouts, length after confirmed end, and online guesses.
    c,p=z['prior'],z['prior_p'];w=c[:,0]
    g=p[:,0]-p[:,1]
    simple=np.column_stack([g,p,p.sum(1),np.log1p(z['n']),z['end25']==w,z['prev25']==w,z['prev25']==z['end25']])
    extra=[]
    for k in ('current','change'):
        u,v=z[k],z[k+'_p']
        extra.extend([v[:,0],v[:,0]-v[:,1],u[:,0]==w,u[:,0]==c[:,1],(v*(u==w[:,None])).sum(1),
                       (p*(c==u[:,:1])).sum(1),z['end25']==u[:,0]])
    ext=np.column_stack([simple]+extra)
    return g,simple,ext
def split(y):
    tr=np.zeros(len(y),bool)
    for k in range(345):
        i=np.flatnonzero(y==k);assert len(i)==70
        tr[np.random.default_rng([4901,k]).permutation(i)[:35]]=True
    return tr
def outcome(z):
    a=z['prior'][:,0]==z['y'];b=z['heavy']==z['y']
    return (~a&b).astype(int)+2*(a&~b).astype(int)
def forward(x,w):
    a=np.tanh(x@w[0]+w[1]);s=a@w[2]+w[3]
    p=np.exp(s-s.max(1,keepdims=True));return a,p/p.sum(1,keepdims=True)
def learn(x,y,seed):
    rng=np.random.default_rng(seed);d=x.shape[1]
    w=[rng.normal(0,d**-.5,(d,24)),np.zeros(24),rng.normal(0,24**-.5,(24,3)),np.zeros(3)]
    m=[np.zeros_like(z) for z in w];v=[np.zeros_like(z) for z in w];t=0
    for ep in range(18):
        for ix in np.array_split(rng.permutation(len(x)),24):
            t+=1;u=x[ix];a,p=forward(u,w)
            p[np.arange(len(ix)),y[ix]]-=1;p/=len(ix)
            h=(p@w[2].T)*(1-a*a)
            for j,g in enumerate([u.T@h,h.sum(0),a.T@p,p.sum(0)]):
                m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                w[j]-=.004*(m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)+.005*w[j])
    return w
def features(z,kind):
    g,s,x=design(z)
    if kind=='gapnet':x[:,1:]=0
    elif kind in ('net','shuffled'):x[:,s.shape[1]:]=0
    return x
def train(z,tr):
    y=outcome(z)[tr];g=design(z)[0][tr];m={}
    counts=np.bincount(y)
    for key in ('gapnet','net','history','shuffled'):
        x=features(z,key)[tr];mu=x.mean(0);sd=x.std(0).clip(.03)
        m[key+'_mu']=mu;m[key+'_sd']=sd
        for seed in SEEDS:
            label=y.copy()
            if key=='shuffled':
                rng=np.random.default_rng(seed+9000)
                # Preserve the correction and damage count in each margin decile.
                for j in np.array_split(g.argsort(kind='stable'),10):label[j]=y[rng.permutation(j)]
                assert np.array_equal(counts,np.bincount(label))
            for j,a in enumerate(learn((x-mu)/sd,label,seed)):m[f'{key}_{seed}_{j}']=a
    np.savez_compressed(D/'weights.npz',**m)
    return counts
def route(z,m):
    g=design(z)[0]
    scores=dict(margin=-g,uncertain=-z['prior_p'][:,0])
    for key in ('gapnet','net','history','shuffled'):
        x=(features(z,key)-m[key+'_mu'])/m[key+'_sd']
        p=np.mean([forward(x,[m[f'{key}_{seed}_{j}'] for j in range(4)])[1] for seed in SEEDS],0)
        scores[key]=p[:,1]-p[:,2]
        if key=='net':scores['win']=p[:,1]
        if key=='history':scores['disagree']=p[:,1]+p[:,2]
    return scores
def items(z,scores,ix,settings=None):
    out={};params={};picks={}
    for k in K:
        ask=z[f'{k}_ask'][ix]
        total=ask.sum()
        gain=(z['heavy'][ix]==z['y'][ix]).astype(int)-(z['prior'][ix,0]==z['y'][ix])
        for b in RATES:
            key=f'{k}_{b}';params[key]={};out[key]={}
            for name in NAMES:
                s=scores[name][ix]
                q=float(np.quantile(np.repeat(s,ask.sum(1)),1-b/100)) if settings is None else settings[key][name]
                params[key][name]=q;flag=s>=q
                n=ask.sum(1)*flag
                out[key][name]=dict(net=int(n@gain),calls=int(n.sum()),total=int(total))
            if settings is None:
                ok=[name for name in NAMES if abs(out[key][name]['calls']/total-b/100)<.005]
                picks[key]=max(ok,key=lambda name:out[key][name]['net'])
    return out,params,picks
def main():
    start=time.time();val='--val' in sys.argv;script=digest(Path(__file__))
    if val:
        assert not (D/'frozen.json').exists()
        z=data('cal');tr=split(z['y']);counts=train(z,tr)
        print('training',counts)
    else:
        f=read(D/'frozen.json')
        assert f['code']==script and digest(D/'weights.npz')==f['weights'] and not (D/'results.json').exists()
        z=data('test');tr=np.zeros(len(z['ids']),bool)
        assert not np.intersect1d(np.load(D/'cal.npz')['ids'],z['ids']).size
    m=dict(np.load(D/'weights.npz'));s=route(z,m)
    restricted={k:z[k] for k in ('n','prior','prior_p','current','current_p','change','change_p','end25','prev25')}
    assert all(np.array_equal(w,s[k]) for k,w in route(restricted,m).items())
    stats,params,picks=items(z,s,~tr,None if val else f['params'])
    path=D/('cal.npz' if val else 'test.npz');np.savez_compressed(path,ids=z['ids'],train=tr,**s)
    rec=dict(code=script,stats=stats,seconds=time.time()-start,digest=digest(path))
    if val:
        rec.update(params=params,picks=picks,counts=counts.tolist(),weights=digest(D/'weights.npz'),primary='3_25: heldout win minus damage vs margin, matched quota sensitivity, shuffled within margin decile. Conditional on failed request only. All test rates from calibration.')
        print('locked',picks)
    else:assert params==f['params']
    put(D/('frozen.json' if val else 'results.json'),json.dumps(rec,indent=2))
    print('3_25',stats['3_25'])
if __name__=='__main__':main()