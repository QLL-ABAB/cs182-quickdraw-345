"""Controlled continuation. JS is a two-view adaptation of AugMix (Hendrycks et al., arXiv:1912.02781);
the time- and error-weighted variant is an experiment on this course dataset."""
from study.aug29 import Path,np,torch,F,Data,model,view,validate,log,write,save,checksum,evaluate,json,time,math,hashlib
import sys
R=Path('runs')
from study.progress36_queue import gate
from study.aug29 import predict,Replay
import subprocess as sp
root=R/'path45';root.mkdir(exist_ok=True,parents=True)
read=lambda p: json.loads(p.read_text())
ARMS=('grouped','mix','short','long')
old=R/'cons32'/'focus'
def alter(x,first,left,m,scale,raw,arm,g):
    # Only the eight visible point offsets in the chosen block are permuted.
    batch,length=m.shape
    k=torch.arange(8,device=x.device)[None,:]
    j=left+k;valid=j<first[:,None];j=j.clamp(max=length-1)
    rows=torch.arange(batch,device=x.device)[:,None]
    v=raw[rows,j];u=v[...,0]<0;w=v[...,1]<0
    code=u.long()+w.long()*(3-2*u.long())
    phase=torch.randint(4,(batch,1),device=x.device,generator=g)
    order=(((code+phase)%4)+4*(~valid).long()).argsort(dim=1,stable=True)
    sort=v[rows,order]
    random=raw*m[...,None]*scale[...,None]
    other=torch.zeros_like(random)
    other.scatter_add_(1,j[...,None].expand(-1,-1,2),sort*valid[...,None]*scale[...,None])
    pos=torch.arange(length,device=x.device)[None,1:]
    def ink(d):
        xy=x[...,:2]+d
        return (torch.linalg.vector_norm(xy[:,1:]-xy[:,:-1],dim=-1)*(pos<first[:,None])).sum(1)
    a=ink(random);b=ink(other)
    toggle=torch.rand(batch,device=x.device,generator=g)<.5
    select={'grouped':torch.ones_like(toggle),'mix':toggle,'short':(b<a)|((a==b)&toggle),'long':(b>a)|((a==b)&toggle)}[arm]
    d=torch.where(select[:,None,None],other,random)
    count=(scale[:,0]>0)
    summary=torch.stack((count.sum(),(count&select).sum(),(a*count).sum(),(b*count).sum(),(torch.where(select,b,a)*count).sum(),(d-random).abs().sum()))
    return d,random,other,summary
def check():
    torch.manual_seed(45)
    for length in [1,4,8,33]:
        x=torch.randn(512,length,3)
        f=torch.randint(1,length+1,(len(x),))
        left=(torch.rand(len(x))*(f-7).clamp_min(1)).long()[:,None]
        pos=torch.arange(length)[None,:]
        m=(pos>=left)&(pos<left+8)&(pos<f[:,None])
        raw=((torch.rand(len(x),length,2)<.5).float()*2-1)
        scale=torch.randint(0,3,(len(x),1))*4.
        vals={}
        for a in ARMS:
            d,u,v,z=alter(x,f,left,m,scale,raw,a,torch.Generator().manual_seed(123))
            assert torch.equal(u.abs(),d.abs()) and torch.equal(u.sum(1),d.sum(1))
            assert torch.equal((u[...,0]*u[...,1]).sum(1),(d[...,0]*d[...,1]).sum(1))
            assert (d[~m]==0).all()
            vals[a]=z
        assert vals['long'][4]>=vals['mix'][4]-.01 and vals['mix'][4]>=vals['short'][4]-.01
    print('matched displacement checks passed',flush=True)
source=R/'aug29/geometry'
B=256
def train(arm):
    dest=root/arm
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'model.pt').is_file():return
    torch.manual_seed(313)
    start=source/'model.pt'
    assert checksum(start)==json.loads((source/'frozen.json').read_text())['sha256']
    net=model('transformer',64)
    net.load_state_dict(torch.load(start,map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.025,fused=True)
    tr=Data('train',True,64);va=Data('val',True,64)
    assert len(tr.n)==483000 and not np.intersect1d(tr.ids,va.ids).size
    config=dict(arm=arm,parent_sha256=checksum(start),epochs=4,batch=B,seed=313,penalty=2.0)
    write(config,dest/'config.json')
    ck=dest/'state.pt';hist=[]
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=True)
        assert z['config']==config
        net.load_state_dict(z['net']);opt.load_state_dict(z['opt']);hist=z['history'];del z
    for epoch in range(len(hist)+1,5):
        net.train();tick=time.time();rng=np.random.default_rng(313+epoch)
        torch.manual_seed(313+epoch)
        rows=rng.permutation(len(tr.n));n=tr.n[rows]
        late=np.where(rng.random(len(rows))<.45,n,1+(rng.random(len(n))*n).astype('int64'))
        batches=list(tr.batches(rows,late,B,rng))
        digest=hashlib.sha256(rows.tobytes()+late.tobytes()).hexdigest()
        seen=0;losses=0.;eligible=0;trigger=0;totals=torch.zeros(6,dtype=torch.float64,device='cuda')
        for i,j in enumerate(batches):
            lr=1e-5+4.5e-5*(1+math.cos(math.pi*(epoch-1+(i+1)/len(batches))/4))
            opt.param_groups[0]['lr']=lr
            x,l=tr.make(rows[j],late[j],True)
            gen=torch.Generator(device='cuda').manual_seed(3100000+epoch*100000+i)
            x,l=view(x,l,'geometry',gen)
            pos=torch.arange(x.size(1),device='cuda')[None,:]
            ends=x[...,2].bool()&(pos<l[:,None])
            t=torch.as_tensor(late[j],device='cuda')
            if i==0:assert torch.equal(ends.sum(1),t)

            # Actual sequence is truncated before model input, including all padded coordinates.
            early=l
            y=torch.as_tensor(tr.y[rows[j]],device='cuda')
            e=x.clone();e[~(pos<early[:,None])]=0
            first=ends.long().argmax(1)+1
            rand=lambda *a:torch.rand(*a,device='cuda',generator=gen)
            left=(rand(len(j))*(first-7).clamp_min(1)).long()[:,None]
            m=(pos>=left)&(pos<left+8)&(pos<first[:,None])
            scale=torch.where(rand(len(j),1)<.5,4.,8.)*(rand(len(j),1)<.5)
            raw=((rand(len(j),x.size(1),2)<.5).float()*2-1)
            d,u,v,summary=alter(x,first,left,m,scale,raw,arm,gen)
            totals+=summary
            e[...,:2]+=d
            if i==0:
                assert torch.equal(u.abs(),d.abs()) and torch.equal(d.sum(1),u.sum(1))
                assert torch.equal((u[...,0]*u[...,1]).sum(1),(d[...,0]*d[...,1]).sum(1))
            if i==0:
                assert (early>=1).all() and (early<=l).all() and (e[~(pos<early[:,None])]==0).all()
                assert torch.equal(e[:,:,2].sum(1).long(),t-(early<l).long())
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a,b=net(torch.cat([x,e]),torch.cat([l,early])).chunk(2,0)
                loss=(F.cross_entropy(a,y,label_smoothing=.03)+F.cross_entropy(b,y,label_smoothing=.03))*.5
            # Identical prefixes in the two views. The clean control consumes the same RNG stream.
            la=a.float().log_softmax(1);lb=b.float().log_softmax(1)
            mid=torch.logaddexp(la,lb)-math.log(2)
            js=.5*((la.exp()*(la-mid)).sum(1)+(lb.exp()*(lb-mid)).sum(1))
            tag=(scale[:,0]>0)&(a.detach().argmax(-1)==y)&(b.detach().argmax(-1)!=y)
            wrong_p=b.detach().float().softmax(1).scatter(1,y[:,None],0.).amax(1)
            # Extra weight only if the clean answer was right and an early edit flips it.
            factor=1.+4.*tag.float()*wrong_p*(t<=3)
            if arm in ARMS:
                # Mean weight is one. No gradient through who receives extra weight.
                js=js*(factor/factor.mean())
            loss=loss+config['penalty']*js.mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            losses+=loss.detach()*len(j);seen+=len(j);eligible+=tag.sum();trigger+=(tag&(wrong_p.detach()>.40)).sum()
            if i in (0,49) or (i+1)%500==0:
                log(arm=arm,epoch=epoch,step=i+1,steps=len(batches),elapsed=round(time.time()-tick,1),loss=float(losses)/seen,peak_MB=torch.cuda.max_memory_allocated()//2**20)
                assert torch.isfinite(losses)
        assert seen==483000
        assert json.loads((R/'prefix31/repeat/history.json').read_text())[epoch-1]['signature']==digest
        rec=dict(geometry=totals.tolist(),epoch=epoch,train_n=seen,views=2*seen,signature=digest,seconds=time.time()-tick,eligible=int(eligible),penalizable=int(trigger),loss=float(losses)/seen,**validate(net,va,B,30,False))
        hist.append(rec);log(**rec)
        save(dict(net=net.state_dict(),opt=opt.state_dict(),history=hist,config=config),ck)
        write(hist,dest/'history.json')
    save(net.state_dict(),dest/'model.pt')

def run_eval(arm,split):
    dest=root/arm;net=model('transformer',64)
    net.load_state_dict(torch.load(dest/'model.pt',map_location='cpu',weights_only=True));net.eval()
    if split=='test':
        conf=read(root/'frozen.json')['arms'][arm];assert checksum(dest/'model.pt')==conf['sha256']
    start=time.time();v=predict(net,split,True,False,64,dest)
    q=v.fit('confidence',3) if split=='val' else conf['q']
    write(dict(sha256=checksum(dest/'model.pt'),q=float(q),full=v.measure(v.fixed('full')),fixed=v.measure(v.fixed(3)),policy=v.measure(v.stop('confidence',q)),seconds=time.time()-start),dest/('frozen.json' if split=='val' else 'results.json'))
def launch(mode,arm):
    end={'train':'model.pt','val':'frozen.json','test':'results.json'}[mode]
    if (root/arm/end).exists():return
    gate()
    print(time.ctime(),'start',mode,arm,flush=True)
    with (root/(arm+'_'+mode+'.log')).open('a') as f:
        sp.run([sys.executable,'-u','-m','study.path45',mode,arm],stdout=f,stderr=sp.STDOUT,check=True)
    print(time.ctime(),'done',mode,arm,flush=True)
def freeze():
    prior=read(old/'history.json');ref=read(root/'grouped'/'history.json')
    cfg={}
    for tag in ARMS:
        dest=root/tag
        hist=read(dest/'history.json')
        assert len(hist)==4 and [z['signature'] for z in hist]==[z['signature'] for z in prior]
        assert read(dest/'config.json')['parent_sha256']==read(old/'config.json')['parent_sha256']
        assert all(np.allclose(np.array(x['geometry'])[[0,2,3]],np.array(y['geometry'])[[0,2,3]],rtol=1e-6) for x,y in zip(ref,hist))
        cfg[tag]=read(dest/'frozen.json');assert checksum(dest/'model.pt')==cfg[tag]['sha256']
    with np.load(old/'val.npz') as z:
        v=Replay(z['n'],z['y'],z['top'],z['prob'])
    q=v.fit('confidence',3)
    cfg['iid']=dict(sha256=checksum(old/'model.pt'),q=float(q),full=v.measure(v.fixed('full')),fixed=v.measure(v.fixed(3)),policy=v.measure(v.stop('confidence',q)))
    choice=max(cfg,key=lambda k:cfg[k]['full']['acc']+cfg[k]['policy']['acc'])
    write(dict(arms=cfg,selected=choice),root/'frozen.json')
def main():
    check()
    plan=dict(arms=list(ARMS),baseline='cons32/focus',script=checksum(Path(__file__)),primary='short vs long and mix. Compare fixed, full, confidence and paired early stress. Select by full+confidence validation before any new test calls.')
    if not (root/'plan.json').exists():write(plan,root/'plan.json')
    assert read(root/'plan.json')==plan
    for a in ARMS:
        launch('train',a);launch('val',a)
    if not (root/'frozen.json').exists():freeze()
    for a in ARMS:launch('test',a)
    print(time.ctime(),'all done',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    if len(sys.argv)==1:main()
    elif sys.argv[1]=='check':check()
    else:
        torch.cuda.set_per_process_memory_fraction(.16)
        mode,arm=sys.argv[1:];assert arm in ARMS and mode in ('train','val','test')
        if mode=='train':train(arm)
        else:run_eval(arm,mode)
