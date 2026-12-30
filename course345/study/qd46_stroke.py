"""Single forward pass. Matched two-epoch adaptation with and without within-stroke pooling."""
import hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
try:
    from .seq_fast import PointClassifier,point_features
except ImportError:
    from study.seq_fast import PointClassifier,point_features

class StrokeReadout(PointClassifier):
    def __init__(self,enabled=True):
        super().__init__("transformer")
        self.enabled=enabled
        self.keys=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,32),nn.SiLU(),nn.Linear(32,4))
        self.out=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,345,bias=False))
        nn.init.zeros_(self.out[-1].weight)

    def forward(self,x,length):
        if not self.enabled:
            return super().forward(x,length)
        f,keep=point_features(x,length)
        h=self.embed(f)
        phase=torch.arange(h.size(1),device=x.device)[:,None]*self.inv
        h=h+torch.cat((phase.sin(),phase.cos()),1).to(h.dtype)
        for block in self.blocks:
            h=block(h,keep)
        h=self.norm(h)
        m=keep[...,None]
        mean=h.masked_fill(~m,0).sum(1,dtype=torch.float32)/length[:,None]
        last=h[torch.arange(len(x),device=x.device),length-1]
        peak=h.masked_fill(~m,-torch.inf).amax(1)
        raw=self.head(torch.cat((last,mean.to(h.dtype),peak),1))
        # End points belong to the stroke they finish. Padding does not contribute.
        sid=(f[:,:,9].long().cumsum(1)-1).clamp_min(0)
        count=torch.zeros_like(f[:,:,:1]).scatter_add_(1,sid[...,None],m.float())
        pooled=torch.zeros_like(h,dtype=torch.float32).scatter_add_(
            1,sid[...,None].expand_as(h),h.float()*m)/count.clamp_min(1)
        w=self.keys(pooled).float().masked_fill(count==0,-torch.inf).softmax(1)
        att=(pooled.reshape(len(x),-1,4,32)*w[...,None]).sum(1).flatten(1)
        recent=pooled[torch.arange(len(x),device=x.device),sid.amax(1)]
        return raw+self.out(torch.cat([att,recent-mean],1))

def run():
    from qd46_cache import D,SRC,sha,read,device,pause,Data,check
    from qd46_fit import stats,diff,official
    device()
    root=D/"single"
    root.mkdir(exist_ok=True)
    assert not (root/"lock.json").exists()
    src=check()["transformer"]
    tr=Data("train",True)
    assert len(tr.n)==483000
    index=read(Path("data/processed/split_ids.json"))
    assert set(map(int,tr.ids))==set(map(int,index["train"]))
    arms=("continue","stroke")
    def network(arm):
        net=StrokeReadout(arm=="stroke")
        missing,extra=net.load_state_dict(torch.load(SRC/"transformer"/"model.pt",weights_only=True,map_location="cpu"),strict=False)
        assert not extra and all(k.startswith(("keys.","out.")) for k in missing)
        return net.cuda()
    @torch.inference_mode()
    def evaluate(net,d):
        net.eval()
        rows=np.arange(len(d.n))
        out=np.empty((2,len(rows),5),dtype=np.int16)
        for k,t in enumerate((d.n,np.minimum(d.n,3))):
            for i,j in enumerate(d.batches(rows,t,384)):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=net(*d.make(rows[j],t[j],False))
                out[k,j]=z.float().topk(5,dim=1).indices.cpu().numpy()
                pause(i,.004)
        return out.reshape(-1,5)
    cfg=dict(source=src,script=sha(Path(__file__)),orders={},weights={},params={})
    for arm in arms:
        torch.manual_seed(460)
        net=network(arm)
        body=[p for k,p in net.named_parameters() if not k.startswith(("keys.","out."))]
        added=list(net.keys.parameters())+list(net.out.parameters()) if net.enabled else []
        cfg["params"][arm]=sum(p.numel() for p in body+added)
        opt=torch.optim.AdamW([dict(params=body),dict(params=added)],weight_decay=.02,fused=True)
        cfg["orders"][arm]=[]
        tick=time.monotonic()
        for ep in range(2):
            net.train()
            torch.manual_seed(4600+ep)
            rng=np.random.default_rng(4600+ep)
            rows=rng.permutation(len(tr.n))
            t=np.where(rng.random(len(rows))<.6,tr.n[rows],np.minimum(tr.n[rows],3))
            batches=list(tr.batches(rows,t,384,rng))
            order=np.concatenate(batches)
            cfg["orders"][arm].append(hashlib.sha256(rows[order].tobytes()+t[order].tobytes()).hexdigest())
            for i,j in enumerate(batches):
                lr=8e-6+5e-5*(1+math.cos(math.pi*(ep+(i+1)/len(batches))/2))/2
                for g,mul in zip(opt.param_groups,(1.,7.)):
                    g["lr"]=lr*mul
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    pred=net(*tr.make(rows[j],t[j],False))
                    loss=nn.functional.cross_entropy(pred,torch.as_tensor(tr.y[rows[j]],device="cuda"),label_smoothing=.015)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2)
                opt.step()
                pause(i,.007)
                if i%500==0:
                    print(arm,ep,i,len(batches),round(time.monotonic()-tick,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
        assert cfg["orders"][arm]==cfg["orders"]["continue"]
        p=root/(arm+".pt")
        torch.save(net.state_dict(),p)
        cfg["weights"][arm]=sha(p)
        del net,opt
    for split in ("val","test"):
        if split=="test":
            assert read(root/"lock.json")==cfg
        d=Data(split,True)
        assert len(d.n)==103500 and set(map(int,d.ids))==set(map(int,index[split]))
        raw=dict(ids=d.ids,n=d.n,y=d.y)
        preds={"original":official(raw,split,True)}
        for arm in arms:
            net=network(arm)
            p=root/(arm+".pt")
            assert cfg["weights"][arm]==sha(p)
            net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
            preds[arm]=evaluate(net,d)
        scores={k:stats(t,d.y) for k,t in preds.items()}
        if split=="val":
            cfg["choice"]=max(scores,key=lambda k:(scores[k]["full"]["top1"],scores[k]["k3"]["top1"]))
            (root/"lock.json").write_text(json.dumps(cfg,indent=2))
        report=dict(models=scores,choice=cfg["choice"],pairs={})
        for a,b in (("stroke","continue"),("continue","original"),("stroke","original")):
            report["pairs"][a+"_vs_"+b]=diff(preds[a],preds[b],d.y)
        (root/f"{split}.json").write_text(json.dumps(report,indent=2))
        np.savez_compressed(root/f"{split}.npz",**raw,**preds)
        print(split,scores,cfg["choice"],flush=True)

if __name__=="__main__":
    run()
