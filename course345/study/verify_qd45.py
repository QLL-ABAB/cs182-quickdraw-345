"""Independent offline replay. Requires the QD45 ZIP, local data split and NumPy."""
from pathlib import Path
import hashlib,io,json,zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"outputs"/"top1_qd45"
def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def paired(a,b,y):
    d=(a==y).astype(float)-(b==y)
    r=196*d.std(ddof=1)/np.sqrt(len(y))
    return dict(gained=int((d>0).sum()),lost=int((d<0).sum()),delta_pp=100*d.mean(),
                ci95_pp=[100*d.mean()-r,100*d.mean()+r])

def check_top(t,y,stats):
    assert t.shape==(len(y),5) and t.min()>=0 and t.max()<345
    assert (np.diff(np.sort(t,axis=1),axis=1)>0).all()
    good=t==y[:,None]
    assert int(good[:,0].sum())==stats["top1"] and int(good.sum())==stats["top5"]
    assert abs(good[:,:3].mean(0)@np.array([1.,.5,1/3])-stats["map3"])<1e-10

def verify():
    archive=D.parent/"qd45.zip"
    assert sha(archive.read_bytes())==(D/"sha256.txt").read_text().split()[0]
    splits=json.loads((ROOT/"data"/"processed"/"split_ids.json").read_text())
    with zipfile.ZipFile(archive) as z:
        def read(name):
            return json.loads(z.read(name))
        for name in ("val_report.json","test_report.json","stress.json","lock.json"):
            assert read(name)==json.loads((D/name).read_text())
        cfg=read("lock.json")
        for name,h in cfg["sha"].items():
            assert sha(z.read(name))==h
            if name.endswith(".py"):
                assert sha((ROOT/"study"/name).read_bytes().replace(b"\r\n",b"\n"))==h
        for name in read("stress.json"):
            meta=read(name+".json")
            assert meta["records"]==read("rotation.json")["records"]
            assert meta["source"]==read("rotation.json")["source"]
            assert sha(z.read(name+".pt"))==meta["weights"]
            if name not in ("rotation","control"):
                assert read(name+"_batch.json")==read("smooth_batch.json")
        for split in ("val","test"):
            res=read(split+"_report.json")
            with np.load(io.BytesIO(z.read("replay_"+split+".npz"))) as a:
                y,ids,rows=a["y"],a["ids"],a["rows"]
                assert len(ids)==len(np.unique(ids))==103500
                assert set(map(int,ids))==set(map(int,splits[split]))
                assert np.array_equal(y,np.repeat(np.arange(345),300))
                order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
                assert np.array_equal(rows,order[:,200:].ravel() if split=="val" else np.arange(len(y)))
                for k,v in res["single"].items():
                    check_top(a["coord_"+k],y,v)
                for k,v in res["arms"].items():
                    check_top(a["rank_"+k],y[rows],v)
                for k in ("reference","selected"):
                    check_top(a[k],y[rows],res[k])
                pr=paired(a["selected"][:,0],a["reference"][:,0],y[rows])
                assert all(np.allclose(v,res["paired"][k]) for k,v in pr.items())
                if split=="val":
                    grid=res["grid"]
                    best=max(grid,key=lambda g:g["correct"])
                    assert cfg["selected"]==(best if best["correct"]>=grid[0]["correct"]+20 else grid[0])
                    assert res["selected"]["top1"]==cfg["selected"]["correct"]
                    with np.load(io.BytesIO(z.read("stress.npz"))) as stress:
                        assert np.array_equal(stress["ids"],ids[rows]) and np.array_equal(stress["y"],y[rows])
                        for k,counts in read("stress.json").items():
                            clean=int((a["coord_"+k][rows,0]==y[rows]).sum())
                            assert [clean]+(stress[k]==y[rows,None]).sum(0).tolist()==counts
                print(split,res["selected"],pr)
        print("Verified",len(cfg["sha"]),"locked files",cfg["selected"])
if __name__=="__main__":
    verify()
