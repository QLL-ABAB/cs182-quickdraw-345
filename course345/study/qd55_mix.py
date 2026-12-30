"""Compare retaining calibrated score magnitudes to ranks alone, and test optional DINO.
No SketchXAI weight, logit or predicted label enters fitting. Comparators kept separate.
"""
from qd55_rank import *
def mixture(split,mode):
    torch.set_num_threads(2)
    path=W/('fusion_'+mode);path.mkdir(exist_ok=True)
    fitting=split=='val';lock=path/'lock.json'
    ids,y,n,old,plus,scores,check=load(split)
    if mode!='base':
        for variant in (['age'] if mode=='age' else ['age','gray']):
            with np.load(W/f'{split}_dino_{variant}.npz') as z:
                assert np.array_equal(ids.numpy(),z['ids']) and np.array_equal(y.numpy(),z['y'])
                check[variant]=str(z['model']);scores.append(torch.tensor(z['s']))
    sig=dict(encoders=check,script=sha(Path(__file__)),parent=sha(W/'qd55_rank.py'),reference=sha(W/'lock.json'))
    if fitting:
        assert not lock.exists()
        models={}
    else:
        meta=json.loads(lock.read_text())
        assert meta['sources']==sig and meta['weights']==sha(path/'heads.pt')
        models=torch.load(path/'heads.pt',map_location='cpu',weights_only=True)
    with np.load(W/'validation.npz') as z:
        if fitting:
            assert np.array_equal(ids.numpy(),z['ids'])
            test=torch.tensor(z['hold']);train=torch.tensor(np.setdiff1d(np.arange(len(ids)),z['hold']))
            assert torch.all(y[train].bincount()==70) and torch.all(y[test].bincount()==30)
        else:
            assert not np.intersect1d(z['ids'],ids.numpy()).size
            test=torch.arange(len(y))
    with np.load(W/f'base_{split}.npz') as z:
        assert np.array_equal(ids.numpy(),z['ids']) and np.array_equal(y.numpy(),z['y'])
        original,route,rich=[torch.from_numpy(z[k]).float() for k in ['s','route','rich']]
    assert torch.equal(original.argmax(1),old[:,0])
    with np.load(W/('validation.npz' if fitting else 'trace.npz')) as z:
        if fitting:
            c,x,_=feats(n,old,scores[:6],'cross')
            ref=predict(x,c,torch.load(W/'heads.pt',map_location='cpu',weights_only=True)['cross_mlp'],False)
        else:
            assert np.array_equal(ids.numpy(),z['ids'])
            ref=torch.from_numpy(z['cross_mlp']).long()
    tops={'base':old,'rank_net':ref,'previous':plus}
    if mode!='base':
        for tag,v in zip(['age','gray'],scores[6:]):tops[tag]=v.topk(5,1).indices
    probs=[v.softmax(1) for v in scores]
    p=original.clamp_min(0);p=p/p.sum(1,keepdim=True).clamp_min(.001)
    img=(probs[1]+probs[2]+probs[3])/3
    coord=probs[0]
    vision=img if mode=='base' else sum(probs[6:])/len(probs[6:])
    for j,weight in enumerate([.2,.4,.6]):
        mix=(1-weight)*p+weight*(.6*vision+.25*img+.15*coord)
        tops[f'average_{j}']=mix.topk(5,1).indices
    c,x,_=feats(n,old,scores,'dino' if mode!='base' else 'cross')
    def get(v):return v.gather(1,c)
    def embed(v):
        a=get(v).clamp_min(0)
        return [a.sqrt(),a,(a+.0001).log()/6]
    base=embed(p)
    cues=embed(route)+embed(rich)
    for e in [img,coord,vision]:
        a,b=get(p),get(e)
        cues.extend([(a*b).sqrt(),a-b,(a-b).abs()])
        # Only enforce a strong consensus bonus if more than one modality backs the candidate.
        cues.append(torch.minimum(a,b))
    for name,var in [('score',base),('score_agreement',base+cues)]:
        inp=torch.cat([x,torch.stack(var,2)],2)
        for linear in [True,False]:
            key=name+('_linear' if linear else '_mlp')
            if fitting:models[key]=fit(inp,c,y,train,linear)
            tops[key]=predict(inp,c,models[key],linear)
    out={}
    for k,u in tops.items():
        a=u[test]==y[test,None]
        r=dict(top1=int(a[:,0].sum()),top5=int(a.any(1).sum()),n=len(test))
        for target in ('base','rank_net','previous'):
            d=a[:,0].double()-(tops[target][test,0]==y[test]).double()
            r[target]=dict(pp=100*float(d.mean()),radius=196*float(d.std())/len(d)**.5,won=int((d>0).sum()),lost=int((d<0).sum()))
        out[k]=r
    if fitting:
        candidates=[k for k in out if k not in ['previous','age','gray']]
        winner=max(candidates,key=lambda k:(out[k]['top1'],out[k]['top5']))
        torch.save(models,path/'heads.pt')
        save(lock,dict(selected=winner,sources=sig,weights=sha(path/'heads.pt'),stats=out))
    else:
        winner=meta['selected']
        assert out['base']['top1']==88016 and out['rank_net']['top1']==88375
        np.savez_compressed(path/'trace.npz',ids=ids.numpy(),y=y.numpy(),**{k:t.numpy().astype('int16') for k,t in tops.items()})
        save(path/'result.json',dict(selected=winner,lock=sha(lock),trace=sha(path/'trace.npz'),stats=out))
    print(mode,split,winner,[(k,v['top1']) for k,v in out.items()],flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        if not (W/('fusion_'+mode)/'lock.json').exists():mixture('val',mode)
        if not (W/('fusion_'+mode)/'result.json').exists():mixture('test',mode)