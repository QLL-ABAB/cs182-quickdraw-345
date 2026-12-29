"""Fixed-k and online confidence/margin policies. Freeze budgets on validation."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import torch
from study.fast_train import Data, model, POINTS, log

BUDGETS=(2,3,4,5,7)
RULES=('confidence','margin')
class Replay:
    def __init__(self,n,y,top,prob):
        self.n=n
        self.y=y
        self.end=n.cumsum()-1
        self.start=self.end-n+1
        self.idx=np.arange(n.sum())
        self.confidence=prob[:,0]
        self.margin=prob[:,0]-prob[:,1]
        self.top=top
        assert len(top)==n.sum() and n.min()>=1 and np.isfinite(prob).all()
    def fixed(self,k):
        return self.end if k=='full' else np.minimum(self.start+k-1,self.end)
    def stop(self,rule,q):
        hit=getattr(self,rule)>=q
        hit[self.end]=True
        return np.minimum.reduceat(np.where(hit,self.idx,len(hit)),self.start)
    def fit(self,rule,k):
        desired=self.fixed(k).sum()
        lo,hi=0.,1.
        best=(np.inf,0.)
        for _ in range(24):
            q=(lo+hi)/2
            actual=self.stop(rule,q).sum()
            best=min(best,(abs(actual-desired),q))
            if actual<desired:lo=q
            else:hi=q
        return best[1]
    def measure(self,idx):
        match=self.top[idx]==self.y[:,None]
        t=idx-self.start+1
        return dict(acc=float(match[:,0].mean()),top5=float(match.any(1).mean()),
                    mean=float(t.mean()),correct=int(match[:,0].sum()),total=len(t))

@torch.inference_mode()
def predict(net,split,seq,order,side,work,batch=384):
    data=Data(split,seq,side)
    rows=np.repeat(np.arange(len(data.n)),data.n)
    t=np.arange(len(rows))-data.first[rows]+1
    top=np.empty((len(t),5),dtype='int16')
    prob=np.empty((len(t),5),dtype='float32')
    for j in data.batches(rows,t,batch):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=net(*data.make(rows[j],t[j],False,order))
        prob_j,index=logits.float().softmax(dim=1).topk(5)
        top[j]=index.cpu().numpy()
        prob[j]=prob_j.cpu().numpy()
    rep=Replay(data.n,data.y,top,prob)
    np.savez(work/(split+'.npz'),ids=data.ids,n=data.n,y=data.y,top=top,prob=prob)
    log(split=split,drawings=len(data.n),prefixes=len(t))
    return rep

def write(d,path):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
    os.replace(tmp,path)

def reverse_strokes(points,length):
    """Reverse only the visible stroke blocks, retaining within-stroke point order."""
    col=torch.arange(points.shape[1],device=points.device)[None,:].expand(len(length),-1)
    valid=col<length[:,None]
    ends=(points[:,:,2]>0)&valid
    starts=torch.nn.functional.pad(ends[:,:-1],(1,0),value=True)
    left=torch.where(starts,col,0).cummax(1).values
    right=torch.where(ends,col+1,points.shape[1]).flip(1).cummin(1).values.flip(1)
    dest=torch.where(valid,length[:,None]-right+col-left,col)
    return torch.zeros_like(points).scatter_(1,dest[:,:,None].expand_as(points),points)

@torch.inference_mode()
def order_check(net):
    """Paired validation diagnostic, not additional training or threshold tuning."""
    data=Data('val',True)
    report={}
    for k in (3,'full'):
        rows=np.flatnonzero(data.n>=2)
        t=data.n[rows] if k=='full' else np.minimum(data.n[rows],k)
        a=np.zeros(len(rows),bool)
        b=np.zeros(len(rows),bool)
        for j in data.batches(rows,t,384):
            points,length=data.make(rows[j],t[j])
            rev=reverse_strokes(points,length)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for arr,x in [(a,points),(b,rev)]:
                    arr[j]=net(x,length).argmax(1).cpu().numpy()==data.y[rows[j]]
        report[str(k)]=dict(n=len(a),normal=float(a.mean()),reversed=float(b.mean()),
                            lost=int((a&~b).sum()),gained=int((b&~a).sum()))
    return report

def evaluate(name,work=None):
    work=Path(work or 'runs/'+name)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.26)
    state=torch.load(work/'state.pt',map_location='cpu',weights_only=True)
    args=state['args']
    assert args['name']==name and state['epoch']==args['epochs'] and not args['limit']
    net=model(name,args['side'])
    net.load_state_dict(torch.load(work/'model.pt',map_location='cpu',weights_only=True))
    net.eval()
    seq=name in POINTS
    val=predict(net,'val',seq,args['order'],args['side'],work)
    frozen=dict(args=args,sha256=hashlib.sha256((work/'model.pt').read_bytes()).hexdigest(),
                thresholds=[dict(rule=r,k=k,q=val.fit(r,k)) for k in BUDGETS for r in RULES])
    for x in frozen['thresholds']:
        x['val_mean']=val.measure(val.stop(x['rule'],x['q']))['mean']
        x['target_mean']=val.measure(val.fixed(x['k']))['mean']
    write(frozen,work/'frozen.json')
    if seq:write(order_check(net),work/'order_val.json')
    test=predict(net,'test',seq,args['order'],args['side'],work)
    curves=[dict(k=k,**test.measure(test.fixed(k))) for k in [*range(1,16),'full']]
    policies=[]
    for x in frozen['thresholds']:
        q=x['q']; k=x['k']
        idx=test.stop(x['rule'],q)
        delta=(test.top[idx,0]==test.y).astype(float)-(test.top[test.fixed(k),0]==test.y)
        err=float(delta.std(ddof=1)*1.96/np.sqrt(len(delta)))
        policies.append(dict(**x,**test.measure(idx),delta=float(delta.mean()),
                             lo=float(delta.mean()-err),hi=float(delta.mean()+err)))
    report=dict(name=name,curves=curves,policies=policies)
    write(report,work/'results.json')
    log(full=curves[-1],k3=curves[2],confidence3=policies[2])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--work')
    args=p.parse_args()
    evaluate(args.name,args.work)

