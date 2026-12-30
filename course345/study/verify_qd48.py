"""Verify family masks, historical comparisons and the QD48 validation/test replays."""
import io
import zipfile
from qd48_ablate import *
from qd44_route import Route
import qd43_transition as tr

ROOT = Path(__file__).resolve().parents[1] / "outputs"

def verify_replay(arms):
    folder=ROOT/"top1_qd48"
    lock=read(folder/"lock.json")
    cfg=lock["config"]
    assert cfg==read(folder/"plan.json") and cfg["arms"]==arms
    assert len(lock["weights"])==65
    assert cfg["script"]==hashlib.sha256(Path(__file__).with_name("qd48_ablate.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert cfg["source"]==sha(ROOT/"top1_qd47/lock.json")
    seen=set()
    for split,size in (("val",34500),("test",103500)):
        report_data=read(folder/f"{split}_report.json")
        assert report_data["lock_sha"]==sha(folder/"lock.json")
        assert report_data["n"]==size
        with zipfile.ZipFile(ROOT/"qd47.zip") as archive, np.load(
                io.BytesIO(archive.read(f"replay_{split}.npz"))) as old, np.load(
                folder/f"replay_{split}.npz") as z:
            for k in ("ids","n","y","plus","clean_base","all"):
                assert np.array_equal(z[k],old[k]),k
            ids=set(z["ids"].tolist())
            assert len(ids)==size and not seen.intersection(ids)
            seen.update(ids)
            y=z["y"]
            assert np.array_equal(y,np.repeat(np.arange(345),size//345))
            for name,stats in report_data["metrics"].items():
                top=z[name]
                assert top.shape==(size,5) and top.min()>=0 and top.max()<345
                assert (np.diff(np.sort(top,axis=1),axis=1)>0).all()
                hit=top==y[:,None]
                assert hit[:,0].sum()==stats["top1"] and hit.sum()==stats["top5"],name
                assert abs(hit[:,:3].mean(0) @ [1,.5,1/3]-stats["map3"])<1e-12
            for key,stats in report_data["paired"].items():
                a,b=key.split("_vs_")
                if b=="mean":b=a+"_mean"
                actual=compare(z[a][:,0],z[b][:,0],y)
                assert all(np.allclose(actual[k],v) for k,v in stats.items()),key
        print(split,size,len(report_data["metrics"]),"metrics and",
              len(report_data["paired"]),"paired comparisons verified")

def historical():
    def replay(i):
        with zipfile.ZipFile(ROOT/f"qd{i}.zip") as z:
            with np.load(io.BytesIO(z.read('replay_test.npz'))) as a:
                return dict(a)
    a,b=replay(44),replay(47)
    assert all(np.array_equal(a[k],b[k]) for k in ("n","ids","y"))
    assert np.array_equal(a["transfer"],b["old"])
    y=a["y"]
    assert len(set(a["ids"].tolist()))==len(y)==103500
    results={}
    for x,z,u,v in [(a,a,"transfer_"+k,"course_"+k) for k in ("static","router","dense","both")]+[
            (b,b,"plus","clean_base"),(b,b,"all","control"),(b,b,"clean_base","reduced_base")]:
        results[u+" vs "+v]=dict(first=int((x[u][:,0]==y).sum()),second=int((z[v][:,0]==y).sum()),
                                    **compare(x[u][:,0],z[v][:,0],y))
    return results

def smoke():
    torch.set_num_threads(2)
    paths=read(ROOT/"top1_qd44/lock.json")["paths"]
    clean=read(ROOT/"top1_qd47/lock.json")["paths"]["clean"]
    experts=[paths[k] for k in [*range(18),36,35,40,38,37]]
    arms=plan(paths,clean,experts)
    rng=np.random.default_rng(48)
    n=np.array([1,2,3,6,8,1,4,5])
    def sources(keep,change):
        for m in range(49):
            a=(np.arange(5)[None,:]+m*5+np.arange(n.sum())[:,None])%345
            if change and m not in keep:a=(a+55)%345
            yield m,a,np.tile(np.array([.46,.19,.14,.07,.04],"f"),(n.sum(),1))
    for (key,cfg),size in zip(arms.items(),(25,14,33,34,38)):
        keep=cfg["keep"]
        assert len(keep)==size and all(paths.index(p) in keep for p in cfg["experts"])
        one,avg=collect(n,sources(keep,False),cfg)
        two,alt=collect(n,sources(keep,True),cfg)
        assert np.array_equal(avg,alt) and all(np.array_equal(one[k],two[k]) for k in one)
        assert np.allclose(avg.sum(1),.9)
        d={k:torch.as_tensor(v) for k,v in one.items()}
        off=sorted(set(range(49))-set(keep))
        for k in ("conf","margin","evidence"):assert not d[k][...,off].any()
        x,ctx=tr.inputs(d)
        z=tr.Transition(x.shape[-1],ctx.shape[-1])(x,ctx,d["cats"],d["valid"])
        assert torch.isfinite(z).all()
        f=torch.ones(len(n),10,17)
        g=torch.ones(len(n),10,30)
        f,g=mask_dense(cfg,f,g)
        assert bool(f[:,:,5:].any())==(key!="transfer")
        assert bool(g[:,:,:6].any())==(key!="course")
        assert bool(g[:,:,6:12].any())==(key in ("transfer","no_hybrid"))
        assert bool(g[:,:,12:].any())==(key!="transfer")
        assert cfg["delta"]==(key!="transfer")
        net=Route(49,197)
        net.enc=torch.nn.Linear(314,32)
        v=torch.rand(len(n),10,5,49)
        aux=torch.cat([f,g,torch.randn(len(n),10,22)],-1)
        out=net(v,aux,torch.rand(len(n),197),d["cats"],d["valid"],True)
        (z.sum()+out.sum()).backward()
        assert torch.isfinite(net.enc.weight.grad).all()
        print(key,size,"candidate pool",len(cfg["candidates"]),"experts",len(cfg["experts"]),"OK")
    return arms

if __name__=="__main__":
    arms=smoke()
    historical_results=historical()
    folder=ROOT/"top1_qd48"
    folder.mkdir(exist_ok=True)
    assert read(folder/"mask_check.json")==arms
    archived=read(folder/"historical_pairs.json")
    for key,pair in historical_results.items():
        assert all(np.allclose(archived[key][k],v) for k,v in pair.items())
    verify_replay(arms)
    for key,x in historical_results.items():
        print(key,x["first"],x["second"],round(x["delta_pp"],4),np.round(x["ci95_pp"],4))
