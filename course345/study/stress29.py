"""Offline C+ transfer study: identical first-stroke edits for two frozen views.
One clean copy and eight matched +/-8 candidates per drawing. No training.
"""
from pathlib import Path
import cv2,torch,numpy as np,time,sys
from study.fast_train import model
from study.fast_eval import write

ROOT=Path('runs/stroke29/stress')
NETS=('transformer','resnet18')
def samples(split='test'):
    # Independent of labels, predictions, stroke count and candidate scores.
    rng=np.random.default_rng(2901)
    calibration=np.random.default_rng(42).random((345,300)).argsort(1)[:,200:]
    for y in range(345):
        with np.load(f'fastdata/{split}/{y:03}.npz') as d:
            n=d['n']; size=d['sizes']; xy=d['xy'].astype(np.float32); ids=d['ids']
        a=np.r_[0,n.cumsum()]; b=np.r_[0,size.cumsum()]
        pool=calibration[y] if split=='val' else len(n)
        for i in rng.choice(pool,30,replace=False):
            k=a[i]; stop=a[i+1]
            original=xy[b[k]:b[stop]]
            lengths=size[k:stop]
            m=min(8,int(size[k]))
            for j in range(9):
                x=original.copy()
                if j:
                    gen=np.random.default_rng([29,int(ids[i]),j])
                    left=int(gen.integers(0,size[k]-m+1))
                    x[left:left+m]+=8*(2*gen.integers(0,2,(m,2))-1)
                    assert (np.abs(x-original).max(1)==8).sum()==m
                yield ids[i],y,x,lengths,m

def draw(x,ends):
    lo=x.min(0);hi=x.max(0)
    points=np.rint(((x-(lo+hi)*.5)*(112/max(1.,float(max(hi-lo))))+63.5)*16).astype(np.int32)
    result=np.zeros((128,128),np.uint8)
    paths=[];left=0
    for end in ends:
        part=points[left:end]
        paths.append(np.repeat(part,2,0) if len(part)==1 else part)
        left=end
    cv2.polylines(result,paths,False,255,4,cv2.LINE_AA,4)
    return result

@torch.inference_mode()
def replay(split='test'):
    torch.cuda.set_per_process_memory_fraction(.11)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('high')
    root=ROOT if split=='test' else ROOT.parent/'stress_val'
    root.mkdir(parents=True,exist_ok=True)
    models=[]
    for name in NETS:
        net=model(name,128)
        net.load_state_dict(torch.load(Path('long50/runs')/name/'model.pt',map_location='cpu',weights_only=True))
        models.append(net.eval())
    records=[];buf=[];scores=[];cats=[]
    def flush():
        n=len(buf)
        if not n:return
        lengths=np.array([len(z[0]) for z in buf])
        pts=np.zeros((n,lengths.max(),3),np.float32)
        raster=np.empty((n,128,128),np.uint8)
        for i,(x,end) in enumerate(buf):
            pts[i,:len(x),:2]=x;pts[i,end-1,2]=1
            raster[i]=draw(x,end)
        grid=torch.as_tensor(raster,device='cuda').float().div_(255)
        grid=grid[:,None].expand(-1,2,-1,-1).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=models[0](torch.as_tensor(pts,device='cuda'),torch.as_tensor(lengths,device='cuda'))
            b=models[1](grid)
        v,c=torch.stack((a,b),1).float().softmax(-1).topk(5)
        scores.append(v.cpu().numpy());cats.append(c.cpu().numpy().astype('int16'))
        buf.clear()
    start=time.time()
    for id_,y,x,s,m in samples(split):
        records.append((id_,y,len(s),m))
        end=s.cumsum()
        for j,h in enumerate(end):
            buf.append((x[:h],end[:j+1]))
            if len(buf)==192:flush()
        if len(records)%9000==0:print(len(records),round(time.time()-start,2),flush=True)
    flush()
    ids,y,n,m=np.asarray(records,dtype=np.int64).T
    assert len(ids)==10350*9 and len(np.unique(ids))==10350
    assert (ids.reshape(-1,9)==ids[::9,None]).all()
    np.savez(root/'replay.npz',ids=ids,y=y,n=n,m=m,top=np.concatenate(cats),prob=np.concatenate(scores))
    write(dict(count=int(len(ids)),orig=10350,prefixes=int(n.sum()),elapsed=time.time()-start),root/'replay.json')
if __name__=='__main__':
    split=sys.argv[1] if sys.argv[1:] else 'test'
    assert split in ('val','test')
    replay(split)
