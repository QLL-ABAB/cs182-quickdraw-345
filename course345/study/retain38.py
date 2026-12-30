"""Reconsider the previous class at the already committed stopping time.
No post-submission revision; comparisons keep identical bills, even per sketch.
"""
from study import horizon37 as h
from study.horizon37 import a,m,torch,np,Path,read,sha,write,subset,stop,stress,time,sys
D=Path('runs/retain38');D.mkdir(exist_ok=True,parents=True)
SEEDS=(42,73,91)
VARIANTS=('latest','maxconf','mix','current','history','cross')
POLICIES=('global_wait','global_paired','clean_paired')
def encode(raw):
    ids,n,y,c,p=raw
    # Position and two visible snapshots only. No length, y or sample id as inputs.
    start=n.cumsum()-n
    row=np.arange(len(c));pos=row-np.repeat(start,n)
    prev=row-(pos>0)
    best=[];conf=[]
    for i in range(0,len(c),4096):
        cats=c[i:i+4096];pr=p[i:i+4096].astype('f');j=np.arange(len(cats))[:,None]
        z=np.zeros((len(j),345),'f')
        z[j,cats[:,0]]=pr[:,0]*75
        z[j,cats[:,1]]+=pr[:,1]*25
        best.append(z.argmax(1));conf.append(z.max(1)/100)
    best=np.concatenate(best);conf=np.concatenate(conf)
    ii=np.flatnonzero(best!=best[prev]);pp=prev[ii]
    new,old=best[ii],best[pp]
    def support(j,candidate):
        return ((c[j]==candidate[:,None,None])*p[j].astype('f')).sum(-1)
    def local(j,who):
        return np.column_stack((p[j].reshape(len(ii),10),c[j,:,0]==who[:,None],conf[j]))
    before,after=local(pp,old),local(ii,new)
    # Cross votes distinguish a new plausible alternative from a vanishing old answer.
    b=support(pp,new);d=support(ii,old)
    cross=np.column_stack((d,b,d-support(pp,old),support(ii,new)-b))
    x=np.column_stack((np.log1p(pos[ii]),after,before,cross)).astype('f')
    mix=conf[pp]+d@np.array([.75,.25])>conf[ii]+b@np.array([.75,.25])
    return best,ii,old,torch.from_numpy(x),conf[pp]>conf[ii],mix
def labels(raw,info):
    best,i,old,x,*_=info
    yy=np.repeat(raw[2],raw[1])[i]
    return x,torch.as_tensor((old==yy).astype('i')-(best[i]==yy).astype('i')+1,dtype=torch.long)
def mask(x,k):
    z=x.clone()
    if k=='current':z[:,14:]=0
    if k=='history':z[:,-8:]=0
    return z
def parts():
    raw=m.clean('val');e=stress('val')
    j=np.random.default_rng(42).random((345,300)).argsort(1)[:,:200]+300*np.arange(345)[:,None]
    ca=np.flatnonzero(~np.isin(raw[0],np.r_[raw[0][j.ravel()],e[0]]))
    assert len(ca)==24150 and not np.intersect1d(raw[0][j],e[0]).size
    idx=np.arange(10350).reshape(345,30)
    tr=subset(e,(idx[:,:20].reshape(-1,1)*9+np.arange(1,9)).ravel())
    va=subset(e,(idx[:,20:].reshape(-1,1)*9+np.arange(9)).ravel())
    assert not np.intersect1d(tr[0],va[0]).size
    return subset(raw,j.ravel()),tr,subset(raw,ca),va
@torch.inference_mode()
def answers(info,models):
    best,i,old,x,take,mix=info
    out={'latest':best.astype('int16')}
    for k in VARIANTS[1:]:
        if k=='maxconf':sel=take
        elif k=='mix':sel=mix
        else:
            z=mask(x,k);p=sum(net(z).softmax(1) for net in models[k])
            sel=(p[:,2]>p[:,0]).numpy()
        out[k]=out['latest'].copy();out[k][i[sel]]=old[sel]
    return out
def audit(raw,models):
    d=subset(raw,np.arange(1500))
    ids,n,y,c,p=d
    shorter=np.minimum(n,1+np.arange(len(n))%4)
    j=np.flatnonzero(np.arange(len(c))-np.repeat(n.cumsum()-n,n)<np.repeat(shorter,n))
    short=ids[::-1],shorter,(y+10)%345,c[j],p[j]
    left=answers(encode(d),models);right=answers(encode(short),models)
    for k in VARIANTS:assert np.array_equal(left[k][j],right[k])
    return dict(rows=len(j),truncated=int((shorter<n).sum()))
def run(raw,tag,models):
    pred=answers(encode(raw),models)
    ids,n,y=raw[:3];start=n.cumsum()-n
    out=dict(ids=ids,n=n,y=y,**pred)
    with np.load(h.D/(tag+'.npz')) as ref:
        for k in ['ids','n','y']:assert np.array_equal(ref[k],out[k])
        for k in POLICIES:
            t=ref[k+'_t']
            assert np.array_equal(pred['latest'][start+t-1],ref[k+'_p'])
            out[k+'_t']=t
    np.savez_compressed(D/(tag+'.npz'),**out)
    ix=start+out['global_wait_t']-1
    return {k:float((v[ix]==y).reshape(-1,9 if tag in ('third','second','validation') else 1)[:,-(8 if tag in ('third','second','validation') else 1):].mean()) for k,v in pred.items()}
def train():
    begin=time.time();cl,tr,cal,v=parts()
    u,b=labels(cl,encode(cl));s,r=labels(tr,encode(tr))
    x=torch.cat([u,s]);y=torch.cat([b,r]);nets={}
    for k in VARIANTS[3:]:
        z=mask(x,k); nets[k]=[a.train(z,y,3,seed) for seed in SEEDS]
        print(k,len(u),len(s),flush=True)
    torch.save({k:[net.state_dict() for net in group] for k,group in nets.items()},D/'model.pt')
    ck=audit(v,nets)
    base=run(cal,'calibration',nets);edit=run(v,'validation',nets)
    score={k:(base[k]+edit[k])*.5 for k in VARIANTS}
    winner=max(score,key=score.get)
    write(dict(sha=sha(D/'model.pt'),winner=winner,base=base,edit=edit,score=score,train_counts=torch.bincount(y).tolist(),
          clean=len(u),edited=len(s),audit=ck,seconds=time.time()-begin,
          primary='winner vs latest at identical global_wait times on third panel edits, selection by equally weighted clean and edited heldout means. Also cross minus history. Secondary fixed t and paired schedules.'),D/'frozen.json')
    print('locked',winner,base,edit,flush=True)
def test():
    cfg=read(D/'frozen.json');assert sha(D/'model.pt')==cfg['sha']
    begin=time.time();nets={}
    for k,states in torch.load(D/'model.pt',map_location='cpu',weights_only=True).items():
        nets[k]=[]
        for state in states:
            net=a.net(state['0.weight'].size(1),3);net.load_state_dict(state);nets[k].append(net.eval())
    val=m.views('val')[0];res={}
    for tag in ('clean','third','second'):
        raw=m.clean('test') if tag=='clean' else stress(tag)
        assert not np.intersect1d(val,raw[0]).size
        res[tag]=run(raw,tag,nets)
        print(tag,res[tag],flush=True)
    write(dict(files={p.name:sha(p) for p in D.glob('*.npz')},stats=res,seconds=time.time()-begin),D/'results.json')
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (D/'frozen.json').exists():train()
    if '--val' not in sys.argv and not (D/'results.json').exists():test()
