"""Re-evaluate the value of waiting when the final answer can retain the prior class.
Per-drawing grouped OOF answers. No total-length or lookahead features.
"""
from study import retain38 as b
from study.retain38 import a,h,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys,SEEDS
from torch.nn import functional as F
D=Path('runs/option39');D.mkdir(exist_ok=True,parents=True)
ARMS=('one','adjust','fixed','guide','uncorrected')
CHOICES=ARMS+('ratio','ratio_raw')
def netlist():
    assert read(b.D/'frozen.json')['sha']==sha(b.D/'model.pt')
    nets=[]
    for state in torch.load(b.D/'model.pt',map_location='cpu',weights_only=True)['cross']:
        net=a.net(state['0.weight'].size(1),3);net.load_state_dict(state);nets.append(net.eval())
    return nets
@torch.no_grad()
def apply(info,nets):
    best,i,old,x,*_=info
    output=best.copy()
    score=sum(net(x).softmax(1) for net in nets)
    take=(score[:,2]>score[:,0]).numpy()
    output[i[take]]=old[take]
    return output
def train_crossfit(parts):
    # Keep all siblings of each drawing in the same fold.
    infos=[b.encode(v) for v in parts]
    xy=[b.labels(q,g) for q,g in zip(parts,infos)]
    x,y=[torch.cat(z) for z in zip(*xy)]
    idx=np.concatenate([np.repeat(q[0],q[1])[g[1]] for q,g in zip(parts,infos)])
    ids=np.unique(np.concatenate([p[0] for p in parts]))
    assert len(ids)==75900
    fold=np.random.default_rng(3939).permutation(len(ids))%3
    fid=fold[np.searchsorted(ids,idx)]
    answers=np.empty(len(idx),bool)
    stats=[]
    for k in range(3):
        tr,held=fid!=k,fid==k
        assert not np.intersect1d(idx[tr],idx[held]).size
        nets=[a.train(x[tr],y[tr],3,s) for s in SEEDS]
        with torch.inference_mode():
            q=sum(net(x[held]).softmax(1) for net in nets)
            ans=(q[:,2]>q[:,0]).numpy()
        answers[held]=ans
        stats.append([int(held.sum()),int(ans.sum()),int(((y[held].numpy()==2)&ans).sum()),int(((y[held].numpy()==0)&ans).sum())])
        print('grouped',k,stats[-1],flush=True)
    np.savez_compressed(D/'folds.npz',ids=ids,fold=fold,owners=idx,chosen=answers,label=y.numpy())
    out=[];j=0
    for best,i,old,*_ in infos:
        sel=answers[j:j+len(i)];j+=len(i)
        arr=best.copy();arr[i[sel]]=old[sel]
        out.append(arr)
    assert j==len(idx)
    return out,stats
def training_data(raw,adjusted):
    r,x,l,_=h.build(raw)
    end=np.repeat(r.end,r.n);i=r.idx[r.idx<end]
    y=np.repeat(r.y,r.n)
    before=(l==y).astype('i');after=(adjusted==y).astype('i')
    # Future information is used only in the target, never in policy inputs.
    c,p=raw[3:];conf=np.zeros(len(c),'f')
    for j in (0,1):
        conf+=((c[:,j]==l[:,None])*p[:,j].astype('f')).sum(1)*(.75 if j==0 else .25)
    third=np.minimum(i+3,end[i])
    guide=i+1
    for _ in range(2):guide=guide+((conf[guide]<.45)&(guide<third))
    t={}
    for k,hits,j in [('one',before,i+1),('adjust',after,i+1),('fixed',after,third),('guide',after,guide),('uncorrected',before,guide)]:
        assert ((j>i)&(j<=end[i])).all()
        t[k]=torch.as_tensor((hits[j]-hits[i]+1)+3*(j-i-1),dtype=torch.long)
    return x[i],t
def fit(x,y,seed):
    torch.manual_seed(seed)
    net=a.net(x.shape[1],9);opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for _ in range(12):
        for j in torch.randperm(len(x)).split(2048):
            pred=net(x[j]);loss=F.cross_entropy(pred,y[j])
            opt.zero_grad();loss.backward();opt.step()
    return net.eval()
@torch.inference_mode()
def values(x,heads):
    # score high => submit. Compare E[gain/cost] with E[gain]/E[cost].
    z={}
    n=torch.arange(1,4).float()
    for key,nets in heads.items():
        p=sum(net(x).softmax(1) for net in nets).view(-1,3,3)/len(nets)
        diff=p[:,:,0]-p[:,:,2]
        z[key]=(diff/n).sum(1).numpy()
        if key in ('guide','uncorrected'):
            z['ratio' if key=='guide' else 'ratio_raw']=(diff.sum(1)/(p.sum(2)*n).sum(1)).numpy()
    return z
def bundle(raw,nets):
    r,x,l,ids=h.build(raw)
    info=b.encode(raw);assert np.array_equal(l,info[0])
    return r,values(x,nets),l,apply(info,netlist()),ids
def policies(data):
    r,v=data[:2]
    # Control: identical distribution of stopping times on the clean validation set, up to ties.
    base=stop(r,v['one'],a.calibrate(r,v['one'],3))-r.start+1
    out={}
    for key in CHOICES:
        q=a.calibrate(r,v[key],3)
        out['global_'+key]=dict(tag=key,time=[],default=float(q))
        out['time_'+key]=dict(tag=key,**h.schedules(r,v[key],q,base,np.arange(len(r.n))))
    return out
def run(data,tag,cfg):
    r,v,l,ans,ids=data
    with np.load(b.D/(tag+'.npz')) as ref:
        for k,val in [('ids',ids),('n',r.n),('y',r.y),('cross',ans),('latest',l)]:assert np.array_equal(ref[k],val)
    out=dict(ids=ids)
    # Save continuous scores for independent stopping-time audit.
    for k,z in v.items():out[k]=z
    stat={}
    for k,rule in cfg.items():
        j=h.replay(r,v[rule['tag']],rule)
        out[k+'_t']=(j-r.start+1).astype('int16')
        stat[k]=[int((ans[j]==r.y).sum()),int(out[k+'_t'].sum())]
    np.savez_compressed(D/(tag+'.npz'),**out)
    return stat
def audit(raw,nets):
    d=subset(raw,np.arange(1701));ids,n,y,c,p=d
    new=np.minimum(n,np.arange(len(n))%4+1)
    j=np.flatnonzero(np.arange(len(c))-np.repeat(n.cumsum()-n,n)<np.repeat(new,n))
    short=(ids[::-1],new,(y+11)%345,c[j],p[j])
    _,v,l,a1,_=bundle(d,nets);_,w,k,a2,_=bundle(short,nets)
    assert np.array_equal(l[j],k) and np.array_equal(a1[j],a2)
    err=max(float(np.max(abs(v[s][j]-w[s]))) for s in CHOICES)
    assert err<1e-5
    return [len(j),int((new<n).sum()),err]
def train():
    start=time.time();cl,tr,cal,v=b.parts()
    assert not np.intersect1d(np.r_[cl[0],tr[0]],np.r_[cal[0],v[0]]).size
    adjusted,stats=train_crossfit([cl,tr])
    z=[training_data(d,ans) for d,ans in zip((cl,tr),adjusted)]
    x=torch.cat([j[0] for j in z]);nets={};targets={}
    for key in ARMS:
        y=torch.cat([j[1][key] for j in z])
        targets[key]=torch.bincount(y,minlength=9).tolist()
        nets[key]=[fit(x,y,s) for s in SEEDS]
        print('trained',key,time.time()-start,flush=True)
    torch.save({k:[net.state_dict() for net in g] for k,g in nets.items()},D/'model.pt')
    ck=audit(cal,nets)
    ctrl=bundle(cal,nets);cfg=policies(ctrl)
    stats_cal=run(ctrl,'calibration',cfg);stats_ed=run(bundle(v,nets),'validation',cfg)
    eligible=[k for k in cfg if k.startswith('global_') and abs(stats_cal[k][1]-stats_cal['global_one'][1])<=.005*len(cal[0])]
    winner=max(eligible,key=lambda k:stats_cal[k][0])
    write(dict(seconds=time.time()-start,folds=stats,targets=targets,sha=sha(D/'model.pt'),audit=ck,cal=stats_cal,ed=stats_ed,
           winner=winner,policies=cfg,primary='clean winner vs global_one, same cross answer. Compare adjust minus one, ratio minus guide and guide minus uncorrected. Evaluate third panel, replicate second. Matched schedules secondary.'),D/'frozen.json')
    print('locked',winner,stats_cal,flush=True)
def test():
    start=time.time();f=read(D/'frozen.json');assert f['sha']==sha(D/'model.pt')
    nets={}
    for k,states in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
        nets[k]=[]
        for state in states:
            net=a.net(state['0.weight'].size(1),9);net.load_state_dict(state);nets[k].append(net.eval())
    val=m.views('val')[0];out={}
    for tag in ('clean','third','second'):
        raw=m.clean('test') if tag=='clean' else stress(tag)
        assert not np.intersect1d(val,raw[0]).size
        out[tag]=run(bundle(raw,nets),tag,f['policies'])
        print(tag,out[tag][f['winner']],flush=True)
    write(dict(seconds=time.time()-start,stats=out,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
