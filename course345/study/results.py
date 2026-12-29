"""Frozen test tables, example trajectories and paired statistics."""
import json,gzip,sys,csv
from zipfile import ZipFile
import joblib
import numpy as np
from study.freeze import verify
from study.prepare import root,meta,archive,read_categories,read_split_ids
from study.policy import Stream,cal,TAGS

def interval(d):
    d=np.asarray(d,dtype='d')
    m=float(d.mean())
    h=float(d.std(ddof=1)*1.959963984540054/np.sqrt(len(d)))
    return dict(delta=m,lo=m-h,hi=m+h)

def write(name,rows):
    with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def examples(v,st,names):
    hit=v.pred[st]==v.y
    fullhit=v.pred[v.last]==v.y
    # Illustrative cases, fixed selection rule. Show an error that later recovers.
    ex=[]
    rng=np.random.default_rng(42)
    for kind in ['early','mistake']:
        good=(hit if kind=='early' else ~hit)&fullhit&(v.t[st]>=2)&(v.n<=9)&(v.n-v.t[st]>=3)
        seen=set()
        for i in rng.permutation(np.flatnonzero(good)):
            name=names[v.y[i]]
            if name in seen: continue
            seen.add(name)
            with ZipFile(archive) as z:
                data=gzip.decompress(z.read(name+'.ndjson.gz')).splitlines()
            r=next(row for row in map(json.loads,data) if int(row['key_id'])==v.ids[i])
            steps=[dict(label=names[v.pred[j]],confidence=float(v.conf[j])) for j in range(v.start[i],v.last[i]+1)]
            ex.append(dict(kind=kind,truth=name,id=str(v.ids[i]),drawing=r['drawing'],steps=steps,stop=int(v.t[st[i]])))
            if len(seen)==5: break
    return ex

def details(v,names,ks):
    matrix={}
    for k in ks:
        a=np.zeros((345,345),np.int32)
        np.add.at(a,(v.y,v.pred[v.fixed(k)]),1)
        matrix[str(k)]=a
    np.savez_compressed(root/'confusion.npz',**matrix)
    wrong=matrix['3'].copy()
    np.fill_diagonal(wrong,0)
    return [dict(name=name,k1=float(matrix['1'][i,i]/300),k3=float(matrix['3'][i,i]/300),
                 full=float(matrix['full'][i,i]/300),wrong=names[wrong[i].argmax()] if wrong[i].max() else None,count=int(wrong[i].max()))
            for i,name in enumerate(names)]

def evaluate():
    f=verify()
    names=read_categories(archive)
    ids,n,y,b=meta('test')
    if set(map(str,ids))!=set(read_split_ids()['test']): raise ValueError('test IDs')
    if len(ids)!=103500 or len(np.unique(ids))!=103500 or not np.all(np.bincount(y)==300): raise ValueError()
    result=dict(names=names,n=len(ids),fullMean=float(n.mean()),prefixes=int(n.sum()),curves={},policies=[],paired=[],policyPairs=[])
    ks=f['fixed']
    tags=['gray','order','aug','ensemble','geo','hog','duplicate','reverse','repeat','order73','aug73','gray91','order91','aug91']
    reg=joblib.load(root/'value.joblib')
    correct={}
    for tag in tags:
        v=Stream('test',tag,reg if tag in TAGS else None)
        result['curves'][tag]=[dict(k=k,**v.measure(v.fixed(k))) for k in ks]
        correct[tag]=np.stack([v.pred[v.fixed(k)]==y for k in ks])
        print(tag,result['curves'][tag][2]['acc'],result['curves'][tag][-1]['acc'])
        if tag=='gray':
            result['classes']=details(v,names,ks)
            logit=np.load(root/'test_k3.npy',mmap_mode='r')
            result['calibration']=dict(raw=cal(logit,y,1.),scaled=cal(logit,y,f['temperature']),temperature=f['temperature'])
            result['examples']=examples(v,v.stop('confidence',3,f['thresholds']['gray']['3']['confidence']),names)
        if tag not in TAGS: continue
        idxs={}
        for row in f['val']:
            if row['tag']!=tag:continue
            m,k,q=row['method'],row['k'],row['threshold']
            idx=v.stop(m,k,q)
            idxs[m,k]=idx
            result['policies'].append(dict(tag=tag,method=m,k=k,threshold=q,valMean=row['mean'],valAcc=row['acc'],**v.measure(idx)))
        for k in [int(x) for x in f['thresholds'][tag]]:
            for a,c in [('value','confidence'),('confidence','fixed'),('stable','confidence'),('value','fixed'),('hard','fixed')]:
                ia,ic=idxs[a,k],idxs[c,k]
                d=(v.pred[ia]==y).astype(int)-(v.pred[ic]==y)
                result['policyPairs'].append(dict(tag=tag,k=k,a=a,b=c,**interval(d),cost=interval(ia-ic)))
        # Compact paired audit file in class / drawing order.
        payload={m+str(k):np.stack((v.t[idx],v.pred[idx])).astype('i2') for (m,k),idx in idxs.items()}
        np.savez_compressed(root/f'decisions_{tag}.npz',ids=ids,y=y,n=n,**payload)
        del idxs,payload,v
    for a in ('order','aug'):
        for i,k in enumerate(ks):
            ds=np.array([correct[aa][i].astype(int)-correct[bb][i] for aa,bb in [(a,'gray'),(a+'73','repeat'),(a+'91','gray91')]])
            result['paired'].append(dict(a=a,b='gray',k=k,bySeed=ds.mean(1).tolist(),**interval(ds.mean(0))))
    write('classes',result['classes'])
    write('curves',[dict(tag=t,**r) for t,rows in result['curves'].items() for r in rows])
    for key in ['policies','paired','policyPairs']: write(key,result[key])
    (root/'results.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print('DONE results')

if __name__=='__main__':
    if '--frozen' not in sys.argv:raise RuntimeError('Require --frozen')
    evaluate()

