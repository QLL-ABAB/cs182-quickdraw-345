"""Full-drawing specialist diagnostics. Use held-out validation only until frozen."""
from study.expert31 import Path,read,write,sha,torch,np,time,s,R,Specialist,lasttwo,scores
D=R/'rival36'
P=R/'expert31/addall30'
D.mkdir(exist_ok=True,parents=True)
def setup():
    cfg=read(P/'frozen.json');assert cfg['sha256']==sha(P/'model.pt')
    paths=list(map(Path,cfg['paths']))
    assert cfg['selected']=='blend_specialist'
    states=torch.load(P/'model.pt',map_location='cpu',weights_only=True)
    models={}
    for k in ['baseline','specialist42','specialist73','specialist91']:
        model=s.Rank(len(paths)*2) if k=='baseline' else Specialist(len(paths)*2,True)
        model.load_state_dict(states[k]);models[k]=model.eval()
    return paths,models
def pack(split):
    paths,models=setup()
    if split=='test':assert (D/'frozen.json').exists()
    ids,y,n,c,p=lasttwo(paths,split)
    return ids,y,n,[torch.as_tensor(z) for z in (c.astype('int64'),p,n,y)],models
def parts():
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    return torch.from_numpy(order[:,:200].ravel()),torch.from_numpy(order[:,200:].ravel())
def predict(pack,models,j):
    v=scores(models['baseline'],pack,j)
    w=sum(scores(m,pack,j) for k,m in models.items() if k!='baseline')/3
    return .5*(v+w)
def run():
    ids,y,n,data,models=pack('val');tr,j=parts()
    z=predict(data,models,j)
    target=y[j.numpy()]
    rank=np.argsort(-z,axis=1)
    pred=rank[:,0]
    gap=z.max(1)-z[np.arange(len(j)),rank[:,1]]
    pos=z[np.arange(len(j)),target]
    order=np.where(pos>0,1+(z>pos[:,None]).sum(1),999)
    assert abs(np.mean(pred==target)-read(P/'frozen.json')['validation']['blend_specialist'])<.0001
    groups=[(0,.05),(.05,.15),(.15,.4),(.4,1.1)]
    print('validation',len(j),'correct',sum(pred==target),'second',sum(order==2),'3-5',sum((order>=3)&(order<=5)),'missing',sum(order==999),flush=True)
    for lo,hi in groups:
        use=(gap>=lo)&(gap<hi)
        print(lo,hi,use.sum(),sum((order==1)&use),sum((order==2)&use),flush=True)
    np.savez_compressed(D/'held.npz',ids=ids[j],y=target,n=n[j],top=rank[:,:12].astype('int16'),p=np.take_along_axis(z,rank[:,:12],axis=1),order=order.astype('int16'))
if __name__=='__main__':
    torch.set_num_threads(2)
    run()
