"""Frozen drawing-level reranking. Compare no removal with equal-size random and correlated-pair removal.
Inspired by modality dropout (Neverova et al., arXiv:1501.00102). No additional raw sketches."""
from study.expert31 import Path,time,json,np,torch,nn,s,paired,write,R,read,sha,lasttwo,scores,data,Specialist
D=R/'pairdrop33'
def error_pairs(v,rows,streams):
    y=v[1][rows];pred=v[3][rows,:streams,0]
    wrong=pred!=y[:,None]
    sim=np.zeros((streams,streams))
    for i in range(streams):
        for j in range(i):
            sim[i,j]=sim[j,i]=((pred[:,i]==pred[:,j])&wrong[:,i]).sum()/np.sqrt(wrong[:,i].sum()*wrong[:,j].sum())
    left=set(range(streams));p=np.empty(streams,int)
    while len(left)>3:
        _,i,j=max((sim[i,j],i,j) for i in sorted(left) for j in sorted(left) if j<i)
        p[i]=j;p[j]=i;left-={i,j}
    for i,j in zip(sorted(left),np.roll(sorted(left),1)):p[i]=j
    assert np.all(p!=np.arange(streams)) and len(set(p))==streams
    return p,sim
class Masked(Specialist):
    def __init__(self,size,seed,mode,permutation):
        super().__init__(size,True)
        self.generator=torch.Generator(device='cuda').manual_seed(seed+33000)
        self.mode=mode;self.permutation=torch.as_tensor(permutation,device='cuda')
    def forward(self,c,p,t):
        if not self.training or self.mode=='none':return super().forward(c,p,t)
        n,m=c.shape[:2];half=m//2
        a=torch.randint(half,(n,),device='cuda',generator=self.generator)
        gap=torch.randint(1,half,(n,),device='cuda',generator=self.generator)
        b=self.permutation[a] if self.mode=='correlated' else (a+gap)%half
        apply=torch.rand(n,device='cuda',generator=self.generator)<.5
        ids=torch.arange(half,device='cuda')[None]
        live=(~(apply[:,None]&((ids==a[:,None])|(ids==b[:,None])))).repeat(1,2)
        p=p*live[:,:,None]
        k,x,ctx,total=s.feats(c,p,t)
        # Zero out the top-rank indicator as well as probabilities, margins and confidence.
        x[:,:,4*m:5*m]=x[:,:,4*m:5*m]*live[:,None,:]
        m=c.size(1)
        v=x[:,:,:m];a,b=v.chunk(2,dim=2)
        change=a-b
        prev=torch.cat([change,change.abs(),torch.log1p(100*a)-torch.log1p(100*b),a*b,
           a.mean(-1,keepdim=True),b.mean(-1,keepdim=True),change.amax(-1,keepdim=True),change.amin(-1,keepdim=True)],2)
        logits=self.local(x).squeeze(-1)+self.delta(prev).squeeze(-1)
        if self.personal:
            # Class-specific offsets learn which class each component tends to over-report.
            bias=self.affinity(k)
            logits=logits+bias[:,:,0]+((v-v.mean(-1,keepdim=True))*bias[:,:,1:]).sum(-1)/m**.5
        logits=logits.masked_fill(total<=0,-100.)
        return k,torch.cat((logits,self.misc(ctx)),1),total

def fit(pack,train,val,seed,mode,permutation):
    torch.manual_seed(seed)
    c,p,t,y=pack
    net=Masked(c.size(1),seed,mode,permutation).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03,fused=True)
    best=-1;curve=[]
    for e in range(22):
        if e in (14,19):opt.param_groups[0]['lr']*=.30
        net.train()
        for j in train[torch.randperm(len(train),device='cuda')].split(1024):
            k,z,_=net(c[j],p[j],t[j]);eq=k==y[j,None]
            loss=nn.functional.cross_entropy(z,torch.where(eq.any(1),eq.long().argmax(1),k.size(1)))
            loss=loss+.02*net.affinity.weight.square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if e in (7,13,18,21):
            net.eval()
            result=scores(net,pack,val)
            h=int((result.argmax(1)==y[val].cpu().numpy()).sum())
            curve.append([e+1,h])
            if h>best:
                state={k:v.cpu().clone() for k,v in net.state_dict().items()}
                best=h;epoch=e+1
    print('val',mode,seed,epoch,best/len(val),flush=True)
    net.load_state_dict(state)
    return net.eval(),dict(seed=seed,epoch=epoch,curve=curve)

def blend(pack,idx,baseline,heads):
    main=scores(baseline,pack,idx)
    for tag,nets in heads.items():
        p=sum(scores(net,pack,idx) for net in nets)/len(nets)
        yield tag,p
        yield 'mix_'+tag,(main+p)*.5
def run(name):
    dest=D/name;dest.mkdir(exist_ok=True,parents=True)
    if (dest/'results.json').exists():return
    orig=R/'done30'/name
    cfg=read(orig/'frozen.json')
    assert cfg['sha256']==sha(orig/'model.pt')
    paths=list(map(Path,cfg['paths']))
    order=np.random.default_rng(3042).random((345,300)).argsort(1)+300*np.arange(345)[:,None]
    train,val=[torch.as_tensor(z.ravel(),device='cuda') for z in (order[:,:200],order[:,200:])]
    v=lasttwo(paths,'val');valid=v[0];pack=data(v)
    perm,sim=error_pairs(v,order[:,:200].ravel(),len(paths))
    base=s.Rank(2*len(paths)).cuda()
    base.load_state_dict(torch.load(orig/'model.pt',map_location='cpu',weights_only=True)['history'])
    base.eval();heads={};meta={}
    for mode in ('none','random','correlated'):
        heads[mode]=[];meta[mode]=[]
        for seed in (42,73,91):
            net,record=fit(pack,train,val,seed,mode,perm)
            heads[mode].append(net);meta[mode].append(record)
    acc={k:float((p.argmax(1)==v[1][order[:,200:].ravel()]).mean()) for k,p in blend(pack,val,base,heads)}
    sel=max(acc,key=acc.get)
    s.save({tag:[net.state_dict() for net in nets] for tag,nets in heads.items()},dest/'model.pt')
    write(dict(selected=sel,validation=acc,sources=cfg['paths'],history_sha256=cfg['sha256'],sha256=sha(dest/'model.pt'),partners=perm.tolist(),
       similarities=sim.tolist(),epochs=meta,primary='mix_correlated vs mix_random. Same expected per-stream dropout and number of forwards.'),dest/'frozen.json')
    print(time.ctime(),name,acc,sel,flush=True)
    del v,pack
    test=lasttwo(paths,'test');assert not np.intersect1d(test[0],valid).size
    pack=data(test);y=test[1]
    pred={k:p.argmax(1).astype('int16') for k,p in blend(pack,torch.arange(len(y),device='cuda'),base,heads)}
    with np.load(R/'expert31'/name/'decisions.npz') as z:
        assert np.array_equal(z['ids'],test[0]) and np.array_equal(z['y'],y)
        print('repeatability',float((pred['mix_none']==z['blend_specialist']).mean()),flush=True)
        pred['prior']=z[read(R/'expert31'/name/'frozen.json')['selected']]
    metrics={k:paired(pred['mix_none']==y,p==y) for k,p in pred.items()}
    np.savez_compressed(dest/'decisions.npz',ids=test[0],y=y,**pred)
    write(dict(selected=sel,results=metrics,paired=paired(pred['mix_random']==y,pred['mix_correlated']==y)),dest/'results.json')
    print('done',name,sel,metrics[sel],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.079)
    for arm in ['mgray32','mgroup32']:run(arm)