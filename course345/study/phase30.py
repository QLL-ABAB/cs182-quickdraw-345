"""Full-sketch specialization then prefix recovery versus the 16-epoch matched mixed control."""
from study.aug29 import BASE,BATCH,model,Data,checksum,save,write,view,evaluate,validate,log
from pathlib import Path
import torch,numpy as np,math,time,hashlib,json
from torch.nn import functional as F
ROOT=Path("runs/phase30")

def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.085)
    torch.manual_seed(42)
    ROOT.mkdir(exist_ok=True,parents=True)
    ck=ROOT/'state.pt'
    meta=dict(parent_sha256=checksum(BASE/'model.pt'),seed=42,first=51,full_until=58,
              end=66,batch=BATCH,control="runs/aug29/geometry",schedule="aug29 geometry")
    assert meta['parent_sha256']==json.loads((BASE/'frozen.json').read_text())['sha256']
    write(meta,ROOT/'config.json')
    m=model('transformer',64)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.025,fused=True)
    st=torch.load(ck if ck.exists() else BASE/'state.pt',map_location='cpu',weights_only=True)
    if ck.exists():assert st['meta']==meta
    else:assert st['epoch']==50
    m.load_state_dict(st['net']);opt.load_state_dict(st['opt'])
    tr=Data('train',True);va=Data('val',True)
    assert len(tr.n)==483000 and len(va.n)==103500 and not np.intersect1d(tr.ids,va.ids).size
    ctrl={x['epoch']:x for x in map(json.loads,Path("runs/aug29/geometry/history.jsonl").read_text().splitlines())}
    history=st.get('history',[])
    if st['epoch']==58 and not (ROOT/'e58/model.pt').exists():
        d=ROOT/'e58';d.mkdir(exist_ok=True);save(m.state_dict(),d/'model.pt')
    for ep in range(st['epoch']+1,67):
        tick=time.monotonic()
        torch.manual_seed(42+ep)
        rng=np.random.default_rng(42+ep)
        gen=torch.Generator(device='cuda')
        rows=rng.permutation(len(tr.y));n=tr.n[rows]
        mixed=np.where(rng.random(len(rows))<.4,n,1+(rng.random(len(rows))*n).astype('int64'))
        t=n if ep<=58 else mixed
        sig=hashlib.sha256(rows.tobytes()+t.tobytes()).hexdigest()
        if ep>58:assert sig==ctrl[ep]['prefix_signature']
        steps=list(tr.batches(rows,t,BATCH,rng))
        m.train();s=0.;seen=0
        for i,j in enumerate(steps):
            progress=ep-51+(i+1)/len(steps)
            lr=.00003+.00022*progress if progress<1 else .00002+.000115*(1+math.cos(math.pi*(progress-1)/15))
            opt.param_groups[0]['lr']=lr
            x,length=tr.make(rows[j],t[j],True)
            gen.manual_seed(ep*100000+i)
            x,length=view(x,length,'geometry',gen)
            y=torch.as_tensor(tr.y[rows[j]],device='cuda')
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=F.cross_entropy(m(x,length),y,label_smoothing=.03)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
            s+=loss.detach()*len(j);seen+=len(j)
            if i in (0,49) or (i+1)%400==0:
                log(epoch=ep,step=i+1,steps=len(steps),seen=seen,loss=float(s)/seen,sec=round(time.monotonic()-tick,1),
                    peakMB=torch.cuda.max_memory_allocated()//2**20)
                assert torch.isfinite(s)
        assert seen==483000
        rec=dict(epoch=ep,train_n=seen,full_views=int((t==n).sum()),prefix_signature=sig,lr=lr,loss=float(s)/seen,
                 val_n=10350,**validate(m,va,BATCH,30,False),seconds=time.monotonic()-tick)
        log(**rec);history.append(rec)
        save(dict(meta=meta,epoch=ep,net=m.state_dict(),opt=opt.state_dict(),history=history),ck)
        write(history,ROOT/'history.json')
        if ep==58:
            d=ROOT/'e58';d.mkdir(exist_ok=True);save(m.state_dict(),d/'model.pt')
            evaluate(d)
    for ep in (58,66):
        d=ROOT/f'e{ep}';d.mkdir(exist_ok=True)
        if not (d/'model.pt').exists():
            assert ep==66
            save(m.state_dict(),d/'model.pt')
        if not (d/'results.json').exists():evaluate(d)
    log(done=True)
if __name__=='__main__':main()