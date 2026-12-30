"""True exhausted-stream decisions. If a model would stop now, it cannot
know that the stream has ended. Consult the full expert only upon a failed read."""
from study import roll43 as p
from study.roll43 import Path,read,write,sha,np,torch,SEEDS,K,stop,time,value
D=Path('runs/eof47');D.mkdir(exist_ok=True,parents=True)
A=Path('runs/top1_qd47')
def go(tag):
    start=time.time()
    f=read(p.D/'frozen.json');g=read(A/'lock.json')
    assert sha(p.D/'model.pt')==f['sha'] and g['selected']=='plus'
    if tag=='test':
        plan=read(D/'frozen.json')
        assert plan['code']==sha(Path(__file__)) and plan['source']==sha(A/'lock.json') and plan['wait']==sha(p.D/'frozen.json')
    nets=p.reload_models()
    ids,r,new,_,x=p.load(tag)
    out=dict(ids=ids,n=r.n,y=r.y)
    with np.load(p.D/(tag+'.npz')) as ref:
        for key,v in out.items():assert np.array_equal(v,ref[key])
        assert np.array_equal(new,ref['new'])
        for seed in SEEDS:
            s={a:-value(n[seed],x) for a,n in nets.items() if a in ('future','free','cost','cheap','two')}
            s['ratio']=s['free']/(1+np.maximum(0,-s['cost']))
            for k in K:
                for a in ('future',f['choices'][str(k)]):
                    key=f'{a}_{seed}_{k}'
                    q=f['settings'][key];j=stop(r,s[a],q)
                    assert np.array_equal(j-r.start+1,ref[key])
                    ask=s[a][j]<q
                    assert (j[ask]==r.end[ask]).all()
                    out[key]=ask
    split='val' if tag=='cal' else 'test'
    rep=read(A/(split+'_report.json'))
    assert rep['lock_sha']==sha(A/'lock.json') and rep['primary']=='plus'
    with np.load(A/('replay_'+split+'.npz')) as z:
        a,b=[np.load(A/('score_'+split+'_'+arm+'.npy'),mmap_mode='r') for arm in ('clean_base','all')]
        assert a.shape==b.shape==(len(z['ids']),345)
        for pos in range(0,len(a),2048):
            j=slice(pos,pos+2048)
            ix=np.argsort(-(.5*a[j]+.5*b[j]),axis=1,kind='stable')[:,:5]
            assert np.array_equal(ix,z['plus'][j])
    file=D/(tag+'.npz')
    np.savez_compressed(file,**out)
    record=dict(sha=sha(file),script=sha(Path(__file__)),wait=sha(p.D/'frozen.json'),source=sha(A/'lock.json'),replay=sha(A/('replay_'+split+'.npz')),seconds=time.time()-start)
    if tag=='cal':
        record.update(code=record['script'],primary='Frozen plus at failed next-stroke request only, 3-stroke cost future, 3 seeds. No change at voluntary stops. Control same switch on fixed K if length strictly below K. Secondary explicit EOS. No threshold adjustment.')
    write(record,D/('frozen.json' if tag=='cal' else 'results.json'))
    print('verified',tag,time.time()-start,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for tag,fn in [('cal','frozen.json'),('test','results.json')]:
        if not (D/fn).exists():go(tag)
