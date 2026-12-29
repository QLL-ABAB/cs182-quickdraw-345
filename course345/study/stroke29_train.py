"""Train 345-way complete-sketch and prefix models on the frozen course split."""
import argparse,os,math,json,time,hashlib
from study.stroke29 import *
from study.fast_eval import Replay,write,BUDGETS,RULES

ROOT=Path('runs/stroke29')
ARMS={'tiny':'none','no_shape':'shape','no_location':'location','no_order':'order','mixed':'none'}
def log(**row): print(json.dumps(row),flush=True)
def save(data,path):
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp); os.replace(tmp,path)

@torch.inference_mode()
def score(m,d,k,limit=30):
    m.eval()
    rows=np.arange(len(d.n)).reshape(345,-1)[:,:limit].ravel()
    t=np.minimum(d.n[rows],k)
    correct=torch.zeros((),device='cuda')
    for j in d.batches(rows,t,768):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=m(*d.make(rows[j],t[j]))
        correct+=(y.argmax(1)==torch.as_tensor(d.y[rows[j]],device='cuda')).sum()
    return float(correct)/len(rows)

def train(a,work):
    torch.manual_seed(42)
    m=StrokeTiny(ARMS[a.arm]).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.03,fused=True)
    state=work/'state.pt'
    start=0
    if state.exists():
        ck=torch.load(state,map_location='cpu',weights_only=True)
        assert ck['arm']==a.arm and ck['epochs']==a.epochs
        m.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);start=ck['epoch']
        del ck
    log(arm=a.arm,start=start,parameters=sum(p.numel() for p in m.parameters()),args=vars(a))
    tr=Drawings('train'); va=Drawings('val')
    for e in range(start+1,a.epochs+1):
        tick=time.monotonic()
        m.train()
        torch.manual_seed(4200+e)
        rng=np.random.default_rng(4200+e)
        rows=rng.permutation(len(tr.n))
        t=tr.n[rows]
        if a.arm=='mixed':
            t=np.where(rng.random(len(rows))<.4,t,1+(rng.random(len(rows))*t).astype(int))
        steps=tr.batches(rows,t,a.batch,rng)
        losses=torch.zeros((),device='cuda'); seen=0
        for i,idx in enumerate(steps):
            u=e-1+(i+1)/len(steps)
            lr=a.lr*(.1+.9*u/2 if u<2 else .05+.475*(1+math.cos(math.pi*(u-2)/(a.epochs-2))))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            r=rows[idx]
            batch=tr.make(r,t[idx],True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=m(*batch)
                loss=F.cross_entropy(logits,torch.as_tensor(tr.y[r],device='cuda'),label_smoothing=.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            losses+=loss.detach()*len(r)
            seen+=len(r)
            if i in [0,24,99] or (i+1)%200==0:
                log(epoch=e,step=i+1,steps=len(steps),loss=round(float(losses)/seen,5),lr=lr,
                    elapsed=round(time.monotonic()-tick,1),peak_MB=int(torch.cuda.max_memory_allocated()/1e6))
                assert torch.isfinite(losses)
        assert seen==483000
        row=dict(epoch=e,n=seen,loss=float(losses)/seen,full=score(m,va,196),k3=score(m,va,3),
                 val_n=10350,seconds=time.monotonic()-tick,lr=lr)
        assert math.isfinite(row['loss'])
        log(**row)
        save(dict(net=m.state_dict(),opt=opt.state_dict(),epoch=e,arm=a.arm,epochs=a.epochs),state)
        if e in (1,4,8,12,16,a.epochs):save(m.state_dict(),work/f'e{e}.pt')
        with (work/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    save(m.state_dict(),work/'model.pt')

@torch.inference_mode()
def predict(m,d,work,split):
    rows=np.repeat(np.arange(len(d.n)),d.n)
    t=np.arange(len(rows))-d.first[rows]+1
    top=np.empty((len(rows),5),np.int16)
    prob=np.empty((len(rows),5),np.float32)
    for j in d.batches(rows,t,768):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=m(*d.make(rows[j],t[j]))
        v,c=pred.float().softmax(1).topk(5)
        top[j]=c.cpu().numpy();prob[j]=v.cpu().numpy()
    np.savez(work/(split+'.npz'),top=top,prob=prob,n=d.n,y=d.y,ids=d.ids)
    return Replay(d.n,d.y,top,prob)

def evaluate(a,work):
    m=StrokeTiny(ARMS[a.arm]).cuda()
    m.load_state_dict(torch.load(work/'model.pt',map_location='cpu',weights_only=True))
    m.eval()
    v=predict(m,Drawings('val'),work,'val')
    qs=[dict(rule=r,k=k,q=v.fit(r,k)) for r in RULES for k in BUDGETS]
    write(dict(thresholds=qs,sha256=hashlib.sha256((work/'model.pt').read_bytes()).hexdigest()),work/'frozen.json')
    r=predict(m,Drawings('test'),work,'test')
    curves=[dict(k=k,**r.measure(r.fixed(k))) for k in [*range(1,16),'full']]
    policies=[dict(**q,**r.measure(r.stop(q['rule'],q['q']))) for q in qs]
    write(dict(name=a.arm,curves=curves,policies=policies),work/'results.json')
    log(full=curves[-1],k3=curves[2])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=ARMS)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch',type=int,default=768)
    p.add_argument('--lr',type=float,default=.0006)
    p.add_argument('--fraction',type=float,default=.15)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(a.fraction)
    torch.set_float32_matmul_precision('high')
    work=ROOT/a.arm
    work.mkdir(parents=True,exist_ok=True)
    if not (work/'model.pt').exists():train(a,work)
    if not (work/'results.json').exists():evaluate(a,work)
