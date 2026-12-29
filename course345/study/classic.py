"""Geometry logistic regression and HOG ridge on the same full training drawings."""
import sys, gzip, json
from zipfile import ZipFile
from multiprocessing import Pool
import numpy as np
import cv2
from src.models.geometry_lr import geometry_features
from study.prepare import root, archive, meta, read_categories,verify_archive
from study.render import raster

def part(args):
    s,i,name=args
    folder=root/'classic'/s
    out=folder/f'{i:03}.npz'
    if out.exists():return
    with ZipFile(archive) as z:
        rows=[json.loads(line) for line in gzip.decompress(z.read(name+'.ndjson.gz')).splitlines()]
    ds={int(r['key_id']):r['drawing'] for r in rows}
    hog=cv2.HOGDescriptor((32,32),(16,16),(8,8),(8,8),9)
    g,h=[],[]
    with np.load(root/s/f'{i:03}.npz') as f:
        for k in f['ids']:
            d=tuple(np.array(v,np.float32).T for v in ds[k])
            for t in ([len(d)] if s=='train' else range(1,len(d)+1)):
                p=d[:t]
                g.append(geometry_features(p))
                h.append(hog.compute(raster(p)[0]).ravel())
    np.savez(out,geo=np.array(g,np.float32),hog=np.array(h,np.float32))

def get(s,tag,i):
    with np.load(root/'classic'/s/f'{i:03}.npz') as f:
        return f[tag]

def fit():
    x=np.concatenate([get('train','geo',i) for i in range(345)])
    y=np.repeat(np.arange(345),1400)
    mu=x.mean(0,dtype=np.float64)
    sd=x.std(0,dtype=np.float64).clip(1e-6)
    # Stochastic minibatch optimizer for the multinomial logistic loss.
    import torch
    torch.set_num_threads(3)
    torch.manual_seed(42)
    net=torch.nn.Linear(x.shape[1],345)
    opt=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.01)
    X=torch.from_numpy(((x-mu)/sd).astype('f'))
    Y=torch.from_numpy(y)
    for ep in range(24):
        if ep in (16,21): opt.param_groups[0]['lr']*=.2
        total=0
        for idx in torch.randperm(len(y)).split(4096):
            loss=torch.nn.functional.cross_entropy(net(X[idx]),Y[idx])
            total+=loss.item()*len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(ep,total/len(y))
    np.savez(root/'geo.npz',mu=mu,sd=sd,w=net.weight.detach().numpy().T,b=net.bias.detach().numpy())
    gram=np.zeros((325,325))
    rhs=np.zeros((325,345))
    for i in range(345):
        x=np.c_[get('train','hog',i),np.ones(1400)]
        gram+=x.T@x
        rhs[:,i]=x.sum(0)
    w=np.linalg.solve(gram+np.diag([5.]*324+[0.]),rhs)
    np.savez(root/'hog.npz',mu=0.,sd=1.,w=w[:-1],b=w[-1])

def predict(s):
    for tag in ['geo','hog']:
        with np.load(root/(tag+'.npz')) as z:
            mu,sd,w,b=[z[k] for k in ['mu','sd','w','b']]
        parts=[]
        for i in range(345):
            a=(get(s,tag,i)-mu)/sd@w+b
            parts.append(np.argsort(-a,axis=1,kind='stable')[:,:5].astype(np.int16))
        pred=np.concatenate(parts)
        ids,n,y,offset=meta(s)
        assert len(pred)==n.sum()
        print(tag,s,(pred[offset[1:]-1,0]==y).mean())
        np.save(root/f'{s}_{tag}.npy',pred)

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('fit','test')
    if mode=='test':
        if '--frozen' not in sys.argv: raise RuntimeError('Test requires --frozen')
        from study.freeze import verify
        verify()
    verify_archive(archive)
    for s in (['train','val'] if mode=='fit' else ['test']):
        (root/'classic'/s).mkdir(parents=True,exist_ok=True)
        with Pool(6) as pool:
            for j,_ in enumerate(pool.imap_unordered(part,[(s,i,name) for i,name in enumerate(read_categories(archive))])):
                if j%50==0: print(s,j)
    if mode=='fit': fit()
    predict('val' if mode=='fit' else 'test')
    print('DONE')

