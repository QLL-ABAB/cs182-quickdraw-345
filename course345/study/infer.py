"""Stream each class in contiguous drawing order; no future features."""
import sys, json, time, gzip
from zipfile import ZipFile
from pathlib import Path
import torch
import numpy as np
from study.prepare import root,meta,archive,read_categories
from study.train import setup,model,batch,B
from study.render import raster

main=['gray','order','aug']
runs=main+['repeat','order73','aug73','gray91','order91','aug91']
def load(tag):
    if not (root/(tag+'.done')).is_file():raise RuntimeError(tag+' incomplete')
    net=model()
    net.load_state_dict(torch.load(root/(tag+'.pt'),weights_only=True,map_location='cpu'))
    return net.eval()

def summarize(p,truth):
    # stable sort handles ties in category order.
    top=torch.argsort(p,dim=1,descending=True,stable=True)[:,:5]
    best=p.gather(1,top)
    lp=p.clamp(min=1e-35).log()
    return dict(top=top.short().cpu().numpy(),conf=best[:,0].cpu().numpy(),
                margin=(best[:,0]-best[:,1]).cpu().numpy(),entropy=(-(p*lp).sum(1)).cpu().numpy(),
                nll=(-lp[:,truth]).cpu().numpy(),brier=(1+(p*p).sum(1)-2*p[:,truth]).cpu().numpy())

def combine(pack):
    return {k:np.concatenate([a[k] for a in pack]) for k in pack[0]}

def reverse(i,names,ids):
    with ZipFile(archive) as z:
        rows=[json.loads(l) for l in gzip.decompress(z.read(names[i]+'.ndjson.gz')).splitlines()]
    data={int(r['key_id']):r for r in rows}
    out=[]
    for k in ids:
        d=[]
        for s in data[k]['drawing']:
            d.append(np.array(s,np.float32).T)
            out.append(raster(d[::-1])[1])
    return np.stack(out)

@torch.inference_mode()
def run(s,tags):
    start=time.time()
    ids,n,y,b=meta(s)
    names=read_categories(archive)
    oof=s=='train'
    if oof:
        folds=np.load(root/'fold.npy')
        tags=['fold'+str(i) for i in range(3)]
    nets={t:load(t) for t in tags}
    if not oof: tags=tags+['duplicate','reverse','ensemble']
    chunks={tag:[] for tag in (['oof'] if oof else tags)}
    k3log=[]
    for i,name in enumerate(names):
        a=i*(len(n)//345)
        end=a+len(n)//345
        with np.load(root/s/f'{i:03}.npz') as f: assert np.array_equal(f['ids'],ids[a:end])
        x=torch.from_numpy(np.load(root/s/f'{i:03}.npy')).cuda()
        if oof:
            which=np.repeat(folds[a:end],n[a:end])
            pred=torch.empty((len(x),345),device='cuda')
            for j,tag in enumerate(tags):
                m=np.flatnonzero(which==j)
                pred[m]=torch.cat([nets[tag](batch(u,True)) for u in x[m].split(B)])
            chunks['oof'].append(summarize(pred.softmax(1),i))
        else:
            mixed=0
            for tag in tags:
                if tag=='ensemble':
                    p=mixed/3
                else:
                    if tag=='reverse': x[:,1]=torch.from_numpy(reverse(i,names,ids[a:end])).cuda()
                    net=nets['order' if tag in ['reverse','duplicate'] else tag]
                    logit=torch.cat([net(batch(u,not(tag.startswith('order') or tag=='reverse'))) for u in x.split(B)])
                    p=logit.softmax(1)
                    if tag in main: mixed=mixed+p
                    if tag=='gray':
                        k3log.append(logit[b[a:end]-b[a]+np.minimum(n[a:end],3)-1].cpu().numpy())
                chunks[tag].append(summarize(p,i))
        if i%50==0: print(s,i,round(time.time()-start,1))
    for tag,v in chunks.items():
        vals=combine(v)
        assert len(vals['top'])==b[-1]
        np.savez(root/f'{s}_{tag}.npz',**vals)
        print(tag,'full',np.mean(vals['top'][b[1:]-1,0]==y))
    if k3log: np.save(root/f'{s}_k3.npy',np.concatenate(k3log))

if __name__=='__main__':
    s=sys.argv[1]
    assert s in ('train','val','test')
    if s=='test':
        from study.freeze import verify
        if '--frozen' not in sys.argv: raise RuntimeError('Test requires --frozen')
        verify()
    setup()
    run(s,runs)
    print('DONE',s)

