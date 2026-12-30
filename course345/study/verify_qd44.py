"""Recount every locked prediction in the QD44 archive, using NumPy only."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"/"top1_qd44"

def verify():
    archive=OUT.parent/"qd44.zip"
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest==(OUT/"sha256.txt").read_text().split()[0]
    splits=json.loads((ROOT/"data"/"processed"/"split_ids.json").read_text())
    with zipfile.ZipFile(archive) as z:
        for name in ("audit.json","lock.json","val_report.json","test_report.json"):
            assert json.loads(z.read(name))==json.loads((OUT/name).read_text())
        cfg=json.loads(z.read("lock.json"))
        for name,value in {**cfg["scripts"],**cfg["weights"]}.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==value
            if name.endswith(".py"):
                assert hashlib.sha256((ROOT/"study"/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==value
        for split in ("val","test"):
            report=json.loads(z.read(split+"_report.json"))
            with np.load(io.BytesIO(z.read("replay_"+split+".npz"))) as pred:
                ids,y=pred["ids"],pred["y"]
                expected=set(map(int,splits[split]))
                actual=set(map(int,ids))
                assert len(actual)==len(ids)==report["n"] and actual<=expected
                assert (pred["n"]>0).all()
                assert np.all(np.bincount(y,minlength=345)==(100 if split=="val" else 300))
                if split=="test":
                    assert actual==expected
                for regime in ("course","transfer"):
                    group=report[regime]
                    arms={"ref":group["reference"],**group["arms"],"":group["selected"]}
                    for arm,stats in arms.items():
                        t=pred[regime+("_"+arm if arm else "")]
                        assert t.shape==(len(y),5) and t.min()>=0 and t.max()<345
                        assert (np.diff(np.sort(t,axis=1),axis=1)>0).all()
                        hit=t==y[:,None]
                        assert hit[:,0].sum()==stats["top1"] and hit.sum()==stats["top5"]
                        assert abs(hit[:,:3].mean(0)@np.array([1.,.5,1/3])-stats["map3"])<1e-10
                    diff=(pred[regime][:,0]==y).astype(int)-(pred[regime+"_ref"][:,0]==y)
                    assert (diff>0).sum()==group["paired"]["gained"]
                    assert (diff<0).sum()==group["paired"]["lost"]
                    if split=="val":
                        assert cfg[regime]["correct"]==group["selected"]["top1"]
                    print(split,regime,group["selected"],"delta",diff.sum())
    print("Verified",digest)

if __name__=="__main__":
    verify()
