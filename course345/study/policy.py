"""Replay uses only the current or earlier steps. All thresholds selected on validation."""
import numpy as np
from study.prepare import root,meta
BUDGETS=[2,3,4,5,7]
METHODS=['fixed','confidence','stable','margin','entropy','value','hard']
TAGS=['gray','order','aug','ensemble']

class Stream:
    def __init__(self,s,tag,reg=None):
        self.ids,self.n,self.y,b=meta(s)
        self.start=b[:-1]
        self.last=b[1:]-1
        self.index=np.arange(b[-1],dtype=np.int32)
        self.t=self.index-np.repeat(self.start,self.n)+1
        if tag in ['geo','hog']:
            self.top=np.load(root/f'{s}_{tag}.npy')
        else:
            with np.load(root/f'{s}_{tag}.npz') as z:
                for name in z.files: setattr(self,name,z[name])
        self.pred=self.top[:,0]
        if len(self.pred)!=b[-1]: raise ValueError('alignment')
        self.same=(self.pred==np.roll(self.pred,1)) & (self.t>1)
        if reg is not None:
            self.value=reg.predict(self.features())

    def features(self):
        def prev(v):
            return np.where(self.t==1,0,np.roll(v,1))
        run=self.index-np.maximum.accumulate(np.where(self.same,-1,self.index))+1
        return np.column_stack([self.t,self.conf,self.margin,self.entropy,self.same,run,
            self.conf-prev(self.conf),self.margin-prev(self.margin),self.entropy-prev(self.entropy)]).astype('f')

    def fixed(self,k):
        return self.last if k=='full' else np.minimum(self.last,self.start+k-1)

    def stop(self,method,k,q=None):
        if method=='fixed': return self.fixed(k)
        if method in ('confidence','stable','hard'):
            hit=self.conf>=q
            if method=='stable': hit &= self.same
        elif method=='margin': hit=self.margin>=q
        elif method=='entropy': hit=self.entropy<=q
        elif method=='value': hit=self.value<=q
        else: raise KeyError(method)
        if method=='hard': hit|=self.t>=k
        hit[self.last]=True
        return np.minimum.reduceat(np.where(hit,self.index,len(hit)),self.start)

    def match(self,method,k):
        if method=='fixed': return None
        if method=='hard': method='confidence'
        target=self.t[self.fixed(k)].sum()
        lo,hi={'entropy':(0.,6.),'value':(-1.,1.)}.get(method,(0.,1.))
        best=(np.inf,0.)
        for i in range(23):
            q=(lo+hi)/2
            cost=self.t[self.stop(method,k,q)].sum()
            best=min(best,(abs(cost-target),q))
            if (cost<target) != (method in ('entropy','value')): lo=q
            else: hi=q
        return best[1]

    def measure(self,idx):
        hit=self.pred[idx]==self.y
        early=idx<self.last
        return dict(acc=float(hit.mean()),mean=float(self.t[idx].mean()),
            top5=float((self.top[idx]==self.y[:,None]).any(1).mean()),
            saving=float(1-self.t[idx].sum()/self.n.sum()),
            earlyAcc=float(hit[early].mean()) if early.any() else None,
            unfinished=int(early.sum()),correct=int(hit.sum()))

def train_value():
    from sklearn.ensemble import HistGradientBoostingRegressor
    o=Stream('train','oof')
    correct=(o.pred==np.repeat(o.y,o.n)).astype('f')
    mask=np.ones(len(correct),bool)
    mask[o.last]=False
    target=(np.roll(correct,-1)-correct)[mask]
    print('value labels',np.unique(target,return_counts=True))
    reg=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=24,learning_rate=.09,
        l2_regularization=10,min_samples_leaf=200,random_state=42,early_stopping=False)
    reg.fit(o.features()[mask],target)
    return reg

def cal(logit,y,temp):
    from scipy.special import softmax
    p=softmax(logit/temp,axis=1)
    conf=p.max(1)
    correct=(p.argmax(1)==y)
    score=p[np.arange(len(y)),y]
    bins=np.minimum((conf*15).astype(int),14)
    return dict(ece=float(np.abs(np.bincount(bins,weights=conf-correct)).sum()/len(y)),
        nll=float(-np.log(score.clip(1e-35)).mean()),
        brier=float((1+(p*p).sum(1)-2*score).mean()))

def temperature():
    from scipy.optimize import minimize_scalar
    x=np.load(root/'val_k3.npy',mmap_mode='r')
    y=meta('val')[2]
    # Convex negative log likelihood in inverse temperature.
    def loss(beta):
        from scipy.special import logsumexp
        return (logsumexp(x.astype('d')*beta,axis=1)-beta*x[np.arange(len(y)),y]).mean()
    return float(1/minimize_scalar(loss,bounds=(.2,2.),method='bounded').x)

