"""Secondary controlled k=3 comparison. All hyperparameters fixed in advance."""
import sys, gzip, json
from zipfile import ZipFile
from multiprocessing import Pool
import numpy as np
import cv2
from src.models.geometry_lr import geometry_features
from study.prepare import root, archive, meta, read_categories,verify_archive
from study.render import raster
from study.classic import get
from study.freeze import verify,sha

folder=root/'match'
sizes=[140,420,1400]
def part(args):
    i,name=args
    out=folder/f'{i:03}.npz'
    if out.exists():return
    with ZipFile(archive) as z:
        rows=[json.loads(line) for line in gzip.decompress(z.read(name+'.ndjson.gz')).splitlines()]
    ds={int(r['key_id']):r['drawing'] for r in rows}
    hog=cv2.HOGDescriptor((32,32),(16,16),(8,8),(8,8),9)
    g,h=[],[]
    with np.load(root/'train'/f'{i:03}.npz') as f:
        for k in np.random.default_rng(i+42).permutation(f['ids']):
            p=tuple(np.array(v,np.float32).T for v in ds[k][:3])
            g.append(geometry_features(p))
            h.append(hog.compute(raster(p)[0]).ravel())
    np.savez(out,geo=np.array(g,np.float32),hog=np.array(h,np.float32))

def rbf(x,z):
    return np.exp(-np.maximum(0,(x*x).sum(1)[:,None]+(z*z).sum(1)-2*x@z.T)/(2*x.shape[1]))

def project(x,mu,sd,z,P):
    u=((x-mu)/sd).astype('f')
    return [np.column_stack([v,np.ones(len(u),'f')]) for v in (u,rbf(u,z)@P)]

def fit(tag,size):
    def block(i):
        with np.load(folder/f'{i:03}.npz') as f:
            return f[tag][:size].astype('d')
    d=block(0).shape[1]
    mu,ss=np.zeros(d),np.zeros(d)
    picks=np.random.default_rng(42).choice(345*size,512,False)
    z=np.empty((512,d))
    for i in range(345):
        x=block(i)
        mu+=x.sum(0)
        ss+=(x*x).sum(0)
        mask=picks//size==i
        z[mask]=x[picks[mask]%size]
    mu/=345*size
    sd=np.sqrt(np.maximum(ss/(345*size)-mu**2,1e-10))
    z=((z-mu)/sd).astype('f')
    lam,V=np.linalg.eigh(rbf(z,z).astype('d'))
    P=(V/np.sqrt(lam.clip(.0001))).astype('f')
    gram=[np.zeros((d,d)) for d in [len(mu)+1,len(z)+1]]
    rhs=[np.zeros((len(g),345)) for g in gram]
    for i in range(345):
        for j,u in enumerate(project(block(i),mu,sd,z,P)):
            gram[j]+=u.T@u
            rhs[j][:,i]=u.sum(0)
    w=[np.linalg.solve(g+np.diag([1.]*(len(g)-1)+[0.]),r).astype('f') for g,r in zip(gram,rhs)]
    np.savez(folder/f'{tag}{size}.npz',mu=mu,sd=sd,z=z,P=P,w0=w[0],w1=w[1])
    print('fit',tag,size)

def run(s):
    n=meta(s)[1].reshape(345,-1)
    result=[]
    for tag in ['geo','hog']:
        x=[]
        for i in range(345):
            a=n[i]
            x.append(get(s,tag,i)[a.cumsum()-a+np.minimum(a,3)-1])
        x=np.concatenate(x)
        for size in sizes:
            with np.load(folder/f'{tag}{size}.npz') as d:
                p=dict(d)
            for j,mode in enumerate(['ridge','nystrom']):
                pred=[]
                for i in range(0,len(x),4096):
                    u=project(x[i:i+4096],p['mu'],p['sd'],p['z'],p['P'])[j]
                    pred.append((u@p['w'+str(j)]).argmax(1))
                acc=float((np.concatenate(pred)==np.repeat(np.arange(345),300)).mean())
                result.append(dict(feature=tag,mode=mode,perClass=size,acc=acc))
                print(result[-1])
    (root/f'{s}_matched.json').write_text(json.dumps(result,indent=1))

if __name__=='__main__':
    folder.mkdir(exist_ok=True)
    verify_archive(archive)
    if sys.argv[1]=='fit':
        with Pool(5) as pool:
            list(pool.imap_unordered(part,enumerate(read_categories(archive))))
        for t in ['geo','hog']:
            for size in sizes:fit(t,size)
        run('val')
        (root/'matched_frozen.json').write_text(json.dumps({f.name:sha(f) for f in folder.glob('[gh]*.npz')}))
        print('FROZEN matched')
    elif sys.argv[1]=='test' and '--frozen' in sys.argv:
        verify()
        for f,k in json.loads((root/'matched_frozen.json').read_text()).items():
            if sha(folder/f)!=k: raise ValueError(f)
        run('test')
        print('DONE matched')
    else: raise ValueError('fit or test --frozen')

