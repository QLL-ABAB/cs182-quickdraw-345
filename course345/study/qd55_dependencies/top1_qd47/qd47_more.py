"""Train-only stroke statistics and non-mirrored dense class evidence, matched routing capacity."""
from qd47_rank import *
Q=Path("runs/top1_qd42")
S=Path("runs/top1_qd46")
sys.path.insert(0,str(Q.resolve()))
import top1_set42 as geom
TRIALS=("control","count","shape","logits","all")
def prior(split,d):
    cats=d["cats"].numpy()
    with np.load(S/"train_index.npz") as z:
        assert len(z["y"])==483000 and set(z["ids"].tolist())==set(map(int,read(Path("data/processed/split_ids.json"))["train"]))
        table=np.bincount(25*z["y"].astype(int)+(z["n"].astype(int)-1).clip(0,24),minlength=345*25).reshape(345,25)
    prior=table.sum(0,keepdims=True)/table.sum()
    p=(table+prior*35+0.25)/(table.sum(1,keepdims=True)+41.25)
    survival=p[:,::-1].cumsum(1)[:,::-1]
    scale=lambda x:np.log(x/x.mean(0,keepdims=True)).clip(-4,4)
    j=(d["n"].numpy()-1).clip(0,24)[:,None]
    vals=np.stack([scale(t)[cats,j] for t in (p,survival,p/survival)],2)
    ids,x=geom.describe(split)
    assert np.array_equal(ids,d["ids"]) and np.array_equal(x[:,0],d["n"])
    with np.load(Q/"geometry.npz") as z:
        shape=np.stack([t[cats,np.searchsorted(e,x[:,i])[:,None]]
                 for i,(e,t) in enumerate(zip(z["edges"],z["tables"])) if i>0],2)
    return torch.tensor(vals,dtype=torch.float32),torch.tensor(shape,dtype=torch.float32)
def detail(split,d):
    out=[]
    for key in ("r50","stroke"):
        with np.load(Path("runs/top1_qd45")/f"{key}_{split}.npz") as z:
            assert np.array_equal(z["ids"],d["ids"])
            out.append(dense(z["logits"][:,:2],d["cats"]))
    with np.load(S/f"{split}_index.npz") as z:
        assert np.array_equal(z["ids"],d["ids"])
        loc=z["loc"][:,:2]
        assert np.array_equal(z["steps"][loc[:,0]],d["n"])
        assert np.array_equal(z["steps"][loc[:,1]],np.maximum(1,d["n"].numpy()-1))
    for key in ("transformer","resnet18","vit"):
        raw=np.load(S/f"{split}_{key}.npy",mmap_mode="r")
        out.append(dense(raw[loc],d["cats"]))
    return torch.cat(out,2)
def main(split):
    init(split)
    d,rows=data("clean",split)
    features=router(d,split)
    count,shape=prior(split,d)
    logits=detail(split,d)
    print("shape",count.size(),shape.size(),logits.size(),flush=True)
    for name in TRIALS:
        add=[count*(name in ("count","all")),shape*(name in ("shape","all")),logits*(name in ("logits","all"))]
        x=(features[0],torch.cat([features[1]]+add,2),features[2])
        assert torch.isfinite(x[1]).all()
        result=run(name,d,x,split,rows)
        save(name,result,d,rows,split)
        torch.cuda.empty_cache()
if __name__=="__main__":main(sys.argv[1])
