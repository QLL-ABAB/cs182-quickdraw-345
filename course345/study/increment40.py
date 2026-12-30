"""Full-only 23-view specialist: do additional views help once duplicated evidence is subtracted?"""
from study.rival36_data import Path,np,torch,time,read,sha,write,pack,parts,predict,P
import sys
D=Path('runs/increment40');D.mkdir(exist_ok=True,parents=True)
ROOT='runs/drift32/'
EXTRA=['tr50_scratch/tr_base','tr50_scratch/tr_static3x','tr50_scratch/tr_online_combo',
        'vision/r18_base','vision/r18_smooth','vision/r18_combo','vit/vit_base','vit/vit_combo']
ARMS=('repeat','schedule','augmented','all','residual','matched','spread')
GRID=(0.,.025,.05,.075,.10,.15,.20,.30,.40)
def sources(split):
    ids,y,n,x,models=pack(split);sel=parts()[1] if split=='val' else torch.arange(len(n))
    teacher=predict(x,models,sel)
    j=sel.numpy()
    with np.load('runs/rival36/'+split+'_features.npz') as z:
        assert np.array_equal(ids[j],z['ids']) and np.array_equal(teacher.argmax(1),z['first'])
    c=x[0][sel,:3].numpy().astype('int16');p=x[1][sel,:3].numpy()
    assert read(P/'frozen.json')['paths'][:3]==['runs/aug29/geometry','long50/runs/resnet18','long50/runs/vit']
    assert len(c)==len(j)
    del x,models
    top=[c];prob=[p];end=n.cumsum()[j]-1
    for key in EXTRA:
        folder=Path(ROOT+key)
        with np.load(folder/(split+'.npz')) as z:
            assert all(np.array_equal(z[k],val) for k,val in [('ids',ids),('n',n),('y',y)])
            top.append(z['top'][end,None,:].astype('int16'));prob.append(z['prob'][end,None,:].astype('f'))
    rank=np.argsort(-teacher,axis=1)[:,:12].astype('int16')
    scores=np.take_along_axis(teacher,rank,axis=1)
    assert (teacher>0).sum(1).max()<=12
    data=dict(ids=ids[j],y=y[j],n=n[j],top=np.concatenate(top,1),prob=np.concatenate(prob,1),rank=rank,scores=scores)
    np.savez_compressed(D/(split+'.npz'),**data)
    return data
def compute(z,chosen=None):
    weights=GRID if chosen is None else None
    res={k:{w:0 for w in (weights or sorted({0.,.1,chosen[k]}))} for k in ARMS}
    for i in range(0,len(z['ids']),2048):
        j=slice(i,i+2048);y=z['y'][j];r=np.arange(len(y))[:,None]
        base=np.zeros((len(y),345),'f')
        base[r,z['rank'][j]]=z['scores'][j]
        v=np.zeros((len(y),11,345),'f')
        v[r[:,:,None],np.arange(11)[None,:,None],z['top'][j]]=z['prob'][j]
        # Old and new evidence averaged within architecture, then across architectures.
        mean=lambda *g:sum(g)/len(g)
        old=v[:,:3].mean(1)
        sched=mean(v[:,3],v[:,6],v[:,9])
        aug=mean(v[:,4:6].mean(1),v[:,7:9].mean(1),v[:,10])
        allnew=mean(v[:,3:6].mean(1),v[:,6:9].mean(1),v[:,9:11].mean(1))
        effects=dict(repeat=old,schedule=sched,augmented=aug,all=allnew,residual=allnew-old,
            matched=aug-sched,spread=allnew-.5*old)
        for k,term in effects.items():
            for w in res[k]:res[k][w]+=int(((base+w*term).argmax(1)==y).sum())
    return res
def hashes():
    ans={'teacher':sha(P/'model.pt')}
    for p in EXTRA:
        root=Path(ROOT+p)
        assert read(root/'frozen.json')['sha256']==sha(root/'model.pt')
        ans[p]=sha(root/'model.pt')
    return ans
def main():
    torch.set_num_threads(2);start=time.time()
    if not (D/'frozen.json').exists():
        weights=hashes()
        v=sources('val');counts=compute(v)
        choice={k:max(rows,key=rows.get) for k,rows in counts.items()}
        winner=max(ARMS,key=lambda k:counts[k][choice[k]])
        write(dict(counts=counts,choice=choice,winner=winner,hashes=weights,seconds=time.time()-start,
                   primary='selected vs unchanged. Fixed .1: all vs repeat and residual vs all, augmented vs new-schedule control. Top1 only.'),D/'frozen.json')
        print('locked',winner,[(k,choice[k],counts[k][choice[k]]) for k in ARMS],flush=True)
    if '--val' in sys.argv or (D/'results.json').exists():return
    f=read(D/'frozen.json');assert f['hashes']==hashes()
    z=sources('test')
    with np.load(D/'val.npz') as v:assert not np.intersect1d(v['ids'],z['ids']).size
    counts=compute(z,f['choice'])
    write(dict(counts=counts,seconds=time.time()-start,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
    print('tested',[(k,counts[k][f['choice'][k]]) for k in ARMS],flush=True)
if __name__=='__main__':main()
