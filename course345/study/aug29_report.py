"""All paired comparisons on held-out drawings and fixed and re-targeted candidate pools."""
import json,time
from pathlib import Path
import numpy as np
import torch
from study.aug29 import ROOT,BASE,ARMS,model,paired,write,Replay
from study.stress29 import samples

FOLDERS={'original':BASE,**{a:ROOT/a for a in ARMS}}

def readone(folder,split):
    with np.load(folder/(split+'.npz')) as data:
        return data['ids'],Replay(data['n'],data['y'],data['top'],data['prob'])

def compare():
    runs={}
    histories=[]
    for key,path in FOLDERS.items():
        ids,r=readone(path,'test')
        vi,v=readone(path,'val')
        if not runs:
            ids0,n0,y0=ids,r.n,r.y
        assert len(np.unique(ids))==103500 and not np.intersect1d(ids,vi).size
        assert all(np.array_equal(a,b) for a,b in [(ids,ids0),(r.n,n0),(r.y,y0)])
        data=json.loads((path/'results.json').read_text())
        hits={}
        for item in data['curves']+data['policies']:
            k=item['k'];rule=item.get('rule','fixed')
            if rule=='fixed':j=r.fixed(k)
            else:
                assert abs(item['q']-v.fit(rule,k))<1e-6
                j=r.stop(rule,item['q'])
            obs=r.measure(j)
            assert obs['correct']==item['correct'] and abs(obs['mean']-item['mean'])<1e-8
            hits[rule+str(k)]=r.top[j,0]==r.y
        runs[key]=hits
        if key!='original':
            h=[json.loads(s) for s in (path/'history.jsonl').read_text().splitlines()]
            assert [x['epoch'] for x in h]==list(range(51,67)) and sum(q['train_n'] for q in h)==7728000
            histories.append(h)
    for rows in zip(*histories):
        assert len({x['prefix_signature'] for x in rows})==1
        assert rows[1]['deleted']==rows[2]['deleted'] and rows[0]['deleted']==0
    out={}
    for a,b in [('original','base'),('base','geometry'),('base','ink'),('geometry','ink')]:
        out[b+'_vs_'+a]={k:paired(runs[a][k],runs[b][k]) for k in runs[a]}
    write(out,ROOT/'paired.json')
    print('verified all arms, all policies and prefix sampling',flush=True)

def examples():
    # Reconstruct the identical set of eight edits plus a clean drawing used in stress29.
    ids=[];y=[];size=[];n=[];points=[]
    for id_,label,x,s,m in samples('test'):
        ids.append(id_);y.append(label);size.extend(s);n.append(len(s));points.append(x)
    end=np.cumsum(size)
    xy=np.concatenate(points)
    p=np.zeros((len(xy)+1,3),np.float32)
    p[:-1,:2]=xy;p[end-1,2]=1
    starts=np.r_[0,end[:-1]]
    begin=np.repeat(starts[np.cumsum(n)-n],n)
    lengths=end-begin
    return np.asarray(ids),np.asarray(y),np.asarray(n),torch.as_tensor(p,device='cuda'),begin,lengths

@torch.inference_mode()
def run(d,path,return_top5=False):
    ids,y,n,points,start,length=d
    net=model('transformer',64)
    net.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True))
    net.eval()
    top=np.empty((len(length),5),np.int16);prob=np.empty((len(length),5),np.float32)
    groups=np.searchsorted([16,32,48,64,96,128,192,256,384,512],length)
    for g in np.unique(groups):
        take=np.flatnonzero(groups==g)
        batch=min(384,max(1,24576//int(length[take].max())))
        for i in range(0,len(take),batch):
            ix=take[i:i+batch]
            count=torch.as_tensor(length[ix],device='cuda')
            j=torch.arange(int(length[ix].max()),device='cuda')[None,:]
            offset=torch.as_tensor(start[ix],device='cuda')[:,None]
            x=points[torch.where(j<count[:,None],offset+j,len(points)-1)]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a=net(x,count)
            v,c=a.float().softmax(1).topk(5)
            top[ix]=c.cpu().numpy();prob[ix]=v.cpu().numpy()
    if return_top5:
        return top,prob
    return Replay(n,y,top,prob)

def stress():
    d=examples()
    ids,y,n=d[:3]
    assert len(ids)==93150 and (ids.reshape(-1,9)==ids[::9,None]).all()
    ref=np.arange(len(n)//9)*9
    collect={};report={}
    for name,path in FOLDERS.items():
        print('stress',name,flush=True)
        r=run(d,path)
        q=next(x['q'] for x in json.loads((path/'results.json').read_text())['policies'] if x['rule']=='confidence' and x['k']==3)
        fix=r.fixed(3)
        wrong=r.top[fix,0]!=y
        score=np.where(wrong,r.confidence[fix],-r.confidence[fix]).reshape(-1,9)
        own=1+score[:,1:].argmax(1)
        if name=='original':
            common=own
            archive=Path('runs/stroke29/stress/replay.npz')
            if archive.exists():
                with np.load(archive) as a:
                    assert np.array_equal(a['ids'],ids)
                    print('same targets as historic replay',int((r.top[:,0]==a['top'][:,0,0]).sum()),len(r.idx),flush=True)
                    orig=np.where(a['top'][fix,0,0]!=y,a['prob'][fix,0,0],-a['prob'][fix,0,0]).reshape(-1,9)
                    common=1+orig[:,1:].argmax(1)
        collect[name]={};report[name]={}
        for key,which in [('clean',ref),('random',ref+1),('shared',ref+common),('own',ref+own)]:
            collect[name][key]={};report[name][key]={}
            for policy,j in [('k3',fix),('full',r.end),('confidence3',r.stop('confidence',q))]:
                hit=r.top[j,0]==y
                t=j-r.start+1
                harm=hit[ref]&~hit[which]&(t[which]<t[ref])
                collect[name][key][policy]=hit[which]
                report[name][key][policy]=dict(n=len(ref),correct=int(hit[which].sum()),acc=float(hit[which].mean()),
                  mean=float(t[which].mean()),wrong_earlier=int(harm.sum()),clean_correct=int(hit[ref].sum()),
                  wrong_earlier_rate=float(harm.sum()/hit[ref].sum()))
    pairs={}
    for a,b in [('original','base'),('base','geometry'),('base','ink'),('geometry','ink')]:
        pairs[b+'_vs_'+a]={key:{rule:paired(collect[a][key][rule],collect[b][key][rule]) for rule in v}
                          for key,v in collect[a].items()}
    write(dict(models=report,pairs=pairs),ROOT/'stress.json')

if __name__=='__main__':
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.09)
    for _ in range(1080):
        if all((p/'results.json').exists() for p in FOLDERS.values()):break
        time.sleep(10)
    compare()
    stress()
    print('done')
