"""Replay previous locks on the same validation holdout. Read old experiment folders only."""
import json, sys
from pathlib import Path
import torch
import numpy as np
from qd43_transition import D, Q, read, parts, sha
sys.path.insert(0,str(Q.resolve()))
import top1_set42 as rank
from study import expert31 as prior

P = Path("runs/expert31/mprior32")


@torch.no_grad()
def old_course(data, rows):
    result = .5*rank.original(data,rows)
    ids,x = rank.describe("val")
    assert np.array_equal(ids,data["ids"].numpy())
    with np.load(Q/"geometry.npz") as z:
        cats=data["cats"].numpy()
        geometry = torch.tensor(np.stack([t[cats,np.searchsorted(e,x[:,i])[:,None]]
                    for i,(e,t) in enumerate(zip(z["edges"],z["tables"]))],axis=2),dtype=torch.float32)
    for arm in rank.ARMS:
        x,ctx = rank.inputs(data,geometry if arm=="geometry" else None)
        net=rank.SetRank(x.size(-1),ctx.size(-1)).eval()
        votes=[]
        for seed in rank.SEEDS:
            net.load_state_dict(torch.load(Q/f"set42_{arm}_{seed}.pt",weights_only=True))
            votes.append(torch.cat([net(x[j],ctx[j],data["valid"][j],data["cats"][j]).softmax(1)
                                    for j in rows.split(1024)]))
        result += .25*torch.stack(votes).mean(0)
        del x,ctx
    count=(data["cats"][rows,result.argmax(1)]==data["y"][rows]).sum()
    assert int(count)==29317
    return result.numpy()


def build(split):
    if split=="test":
        assert (D/"lock.json").exists()
    d=read(split)
    rows=parts()[1] if split=="val" else torch.arange(len(d["ids"]))
    if split=="val":
        pure=old_course(d,rows)
    else:
        z=np.load(Q/"set_predictions.npz")
        assert np.array_equal(d["ids"],z["ids"]) and np.array_equal(d["cats"],z["cats"])
        pure=z["scores"]
    config=prior.read(P/"frozen.json")
    assert config["selected"]=="blend_specialist" and sha(P/"model.pt")==config["sha256"]
    paths=list(map(Path,config["paths"]))
    ids,y,n,c,p=prior.lasttwo(paths,split)
    assert np.array_equal(ids,d["ids"]) and np.array_equal(y,d["y"])
    pack=list(map(torch.as_tensor,(c.astype("int64"),p,n,y)))
    state=torch.load(P/"model.pt",map_location="cpu",weights_only=True)
    result=0
    for key in ["baseline","specialist42","specialist73","specialist91"]:
        net=prior.s.Rank(2*len(paths)) if key=="baseline" else prior.Specialist(2*len(paths),True)
        net.load_state_dict(state[key])
        result=result+prior.scores(net.eval(),pack,rows)*(.5 if key=="baseline" else 1/6)
    if split=="val":
        assert abs((result.argmax(1)==y[rows]).mean()-config["validation"]["blend_specialist"])<1e-4
    else:
        pred=np.load(P/"decisions.npz")
        assert np.array_equal(pred["ids"],ids)
        assert (pred["blend_specialist"]!=result.argmax(1)).sum()<10
    np.savez(D/f"reference_{split}.npz",ids=ids[rows],course=pure,transfer=result)
    print(split,"reference",int((result.argmax(1)==y[rows]).sum()),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    assert sys.argv[1] in ("val","test")
    build(sys.argv[1])
