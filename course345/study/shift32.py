"""Retrospective control when corruption is known on validation. Keep the stopping model fixed."""
from study.recover32 import D,read_models,cases,unpack,readouts,decide,step,calibrate,nn,np,torch,write,json,hashlib
from study import risk31
from pathlib import Path
def load(folder,width):
    m=folder/'model.pt'
    info=json.loads((folder/'frozen.json').read_text())
    assert hashlib.sha256(m.read_bytes()).hexdigest()==info['sha256']
    nets={}
    for k,states in torch.load(m,map_location='cpu',weights_only=True).items():
        nets[k]=[]
        for s in states:
            net=nn.Sequential(nn.Linear(s['0.weight'].size(1),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,width))
            net.load_state_dict(s)
            nets[k].append(net.eval())
    return info,nets
@torch.inference_mode()
def aux(data,nets):
    r,v,x=data
    risk=sum(m(x).sigmoid().numpy()[:,1] for m in nets)/len(nets)
    return r,v,{'prior':risk}
def main():
    torch.set_num_threads(2)
    old,baselines=load(risk31.D,2)
    info,nets=load(D,3)
    models=read_models()
    val=unpack('stress_val')
    ix=np.arange(10350).reshape(345,30)[:,20:].ravel()
    parts,_=cases(val,ix,models)
    locked={}
    for k in nets:
        ref=info['config'][k]['parameters']
        weights={name:p['best']['w'] for name,p in ref.items()}
        weights['prior']=old['runs'][k]['settings']['risk']['best']['w']
        locked[k]={}
        for cond,d in parts.items():
            r,v,g=readouts(d,nets[k]);g.update(aux(d,baselines[k])[2])
            locked[k][cond]={}
            for tag,w in weights.items():
                # The clean threshold stays on the original 70 per class.
                if cond=='clean':
                    q=old['runs'][k]['settings']['risk']['best']['clean_q'] if tag=='prior' else ref[tag]['best']['q']
                else:q=calibrate(r,step(v,g[tag],w),int(k))
                locked[k][cond][tag]=[w,q]
    write(locked,D/'shift_frozen.json')
    for label,folder in [('new','recover32/new'),('first','stroke29/stress'),('second','check31/8')]:
        with np.load(Path('runs')/folder/'replay.npz') as z:d=tuple(z[x] for x in ('ids','n','y','top','prob'))
        assert not np.intersect1d(d[0],val[0]).size
        t,hard=cases(d,np.arange(10350),models)
        with np.load(D/(label+'.npz')) as z:
            assert np.array_equal(z['ids'],d[0][::9]) and np.array_equal(z['hard'],hard)
            cache=dict(ids=z['ids'],y=z['y'],n=z['n'],hard=hard)
            for k in nets:
                for cond,part in t.items():
                    r,v,g=readouts(part,nets[k]);g.update(aux(part,baselines[k])[2])
                    for tag,(w,q) in locked[k][cond].items():
                        h,u=decide((r,v,g),tag,w,q)
                        key=f'{k}_{tag}_{cond}'
                        if cond=='clean' and tag!='prior':
                            assert np.array_equal(z[key+'_t'],u) and np.array_equal(z[key+'_h'],h)
                        cache[key+'_h']=h;cache[key+'_t']=u
                        if k=='3' and cond=='targeted':
                            a=cache['3_wait_clean_h'];ref=cache['3_wait_clean_t']
                            print(label,tag,h.mean(),u.mean(),(a&~h&(u<ref)).sum()/a.sum(),flush=True)
        np.savez_compressed(D/(label+'_shift.npz'),**cache)
    print('done',flush=True)
if __name__=='__main__':main()