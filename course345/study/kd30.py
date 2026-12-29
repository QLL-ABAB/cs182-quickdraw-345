"""Paired full-drawing -> prefix distillation, continuing the 50-epoch coordinate net.
First run study.kd30_teacher. Reference is study.aug29 base; only the target differs.
"""
import os,math,json,hashlib,time
import numpy as np
import torch
from torch.nn import functional as F
from study.kd30_teacher import ROOT, LONG, checksum, write, log, model, Data
from study.aug29 import save, validate, evaluate, BATCH, END, ROOT as PREVIOUS, paired, Replay

OUT=ROOT/'student'
REF=PREVIOUS/'base'
ALPHA=.45
SOURCE=LONG/'transformer'/'state.pt'

def train():
    teacher=json.loads((ROOT/'teacher.json').read_text())
    assert checksum(ROOT/'train.npy')==teacher['cache_hash']
    assert checksum(ROOT/'train_rows.npz')==teacher['row_hash']
    label=torch.as_tensor(np.load(ROOT/'train.npy'),device='cuda')
    assert label.shape==(483000,345)
    torch.manual_seed(42)
    net=model('transformer',64)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025,fused=True)
    cfg=json.loads((REF/'config.json').read_text())
    assert checksum(SOURCE)==cfg['optimizer_start_sha256']
    assert (cfg['from_epoch'],cfg['until'],cfg['batch'],cfg['seed'])==(50,66,384,42)
    cfg.update(kind='kd',alpha=ALPHA,temperature=1.,teacher=teacher['cache_hash'],
               rule='All sampled views receive (1-alpha)*smoothed one-hot + alpha*teacher(full input)')
    hist={r['epoch']:r for r in map(json.loads,(REF/'history.jsonl').read_text().splitlines())}
    ck=OUT/'state.pt'
    state=torch.load(ck if ck.exists() else SOURCE,map_location='cpu',weights_only=True)
    if ck.exists():assert cfg==state['config']
    write(cfg,OUT/'config.json')
    net.load_state_dict(state['net']);opt.load_state_dict(state['opt'])
    epoch=state['epoch']
    tr=Data('train',True);va=Data('val',True)
    with np.load(ROOT/'train_rows.npz') as metadata:
        assert all(np.array_equal(metadata[key],getattr(tr,key)) for key in ['ids','y','n'])
    log(start=epoch,**cfg)
    for ep in range(epoch+1,END+1):
        start=time.monotonic()
        torch.manual_seed(42+ep)
        rng=np.random.default_rng(42+ep)
        rows=rng.permutation(len(tr.y))
        n=tr.n[rows]
        t=np.where(rng.random(len(rows))<.4,n,1+(rng.random(len(rows))*n).astype('int64'))
        steps=list(tr.batches(rows,t,BATCH,rng))
        sig=hashlib.sha256(rows.tobytes()+t.tobytes()).hexdigest()
        assert hist[ep]['prefix_signature']==sig
        net.train();seen=0;losses=0.
        for i,j in enumerate(steps):
            progress=ep-51+(i+1)/len(steps)
            lr=.00003+.00022*progress if progress<1 else .00002+.000115*(1+math.cos(math.pi*(progress-1)/15))
            opt.param_groups[0]['lr']=lr
            batch=rows[j]
            x,length=tr.make(batch,t[j],True)
            y=torch.as_tensor(tr.y[batch],device='cuda')
            soft=label[torch.as_tensor(batch,device='cuda')]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=net(x,length)
                hard=F.cross_entropy(logits,y,label_smoothing=.03)
                kd=F.cross_entropy(logits,soft)
                loss=(1-ALPHA)*hard+ALPHA*kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            seen+=len(j);losses+=loss.detach()*len(j)
            if i in (0,49) or (i+1)%400==0:
                assert torch.isfinite(losses)
                log(epoch=ep,step=i+1,steps=len(steps),seen=seen,loss=float(losses)/seen,
                    seconds=round(time.monotonic()-start,2),peak_mib=torch.cuda.max_memory_reserved()//1048576)
        assert seen==len(tr.y)==483000 and hist[ep]['lr']==lr
        val=validate(net,va,BATCH)
        record=dict(epoch=ep,train_n=seen,lr=lr,prefix_signature=sig,full_views=int((t==n).sum()),
                    loss=float(losses)/seen,seconds=time.monotonic()-start,val_n=10350,**val,
                    delta_k3=val['k3']-hist[ep]['k3'],delta_full=val['full']-hist[ep]['full'])
        log(**record)
        save(dict(config=cfg,epoch=ep,net=net.state_dict(),opt=opt.state_dict(),record=record),ck)
        with (OUT/'history.jsonl').open('a') as fp:fp.write(json.dumps(record)+'\n')
        if ep in [51,54,58,62,66]:save(net.state_dict(),OUT/f'e{ep}.pt')
    save(net.state_dict(),OUT/'model.pt')

def report():
    pairs={}
    for split in ['val','test']:
        runs=[];meta=None
        for folder in (REF,OUT):
            frozen=json.loads((folder/'frozen.json').read_text())
            assert checksum(folder/'model.pt')==frozen['sha256']
            with np.load(folder/(split+'.npz')) as z:
                if meta is None:meta=[z[k] for k in ('ids','n','y')]
                assert all(np.array_equal(z[k],a) for k,a in zip(('ids','n','y'),meta))
                r=Replay(z['n'],z['y'],z['top'],z['prob'])
                assert len(np.unique(z['ids']))==103500
            if split=='val':val_ids=meta[0]
            else:assert not np.intersect1d(val_ids,meta[0]).size
            decisions={f'fixed{k}':r.fixed(k) for k in [1,2,3,4,5,7,'full']}
            for p in frozen['thresholds']:
                if split=='val':assert r.fit(p['rule'],p['k'])==p['q']
                decisions[p['rule']+str(p['k'])]=r.stop(p['rule'],p['q'])
            runs.append({a:(r.top[j,0]==r.y,float((j-r.start+1).mean())) for a,j in decisions.items()})
        pairs[split]={key:dict(**paired(h,runs[1][key][0]),old_mean=t,new_mean=runs[1][key][1])
                      for key,(h,t) in runs[0].items()}
        log(split=split,**{k:pairs[split][k] for k in ('fixed3','fixedfull','confidence3')})
    write(pairs,OUT/'paired.json')
    write({p:checksum(OUT/p) for p in ['model.pt','val.npz','test.npz']},OUT/'manifest.json')

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.12)
    OUT.mkdir(parents=True,exist_ok=True)
    for i in range(720):
        if (ROOT/'teacher.json').exists():break
        time.sleep(5)
    train()
    torch.cuda.empty_cache()
    evaluate(OUT)
    report()
    print('done',flush=True)
