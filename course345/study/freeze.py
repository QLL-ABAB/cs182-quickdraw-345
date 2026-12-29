import json,sys,hashlib
from pathlib import Path
import joblib
from study.prepare import root,verify_archive,archive,read_split_ids
from study.policy import TAGS,METHODS,BUDGETS,Stream,train_value,temperature
from src.data.split import ARCHIVE_SHA256,SPLIT_SHA256

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    verify_archive(archive)
    read_split_ids()
    f=json.loads((root/'frozen.json').read_text())
    for tag in ['gray','order','aug','repeat','order73','aug73','gray91','order91','aug91','fold0','fold1','fold2']:
        if tag+'.pt' not in f['weights'] or (root/(tag+'.done')).read_text().strip()!='16':
            raise ValueError('incomplete training: '+tag)
    for name,key in f['weights'].items():
        if sha(root/name)!=key: raise ValueError('weight mismatch: '+name)
    return f

def freeze():
    verify_archive(archive)
    read_split_ids()
    if (root/'frozen.json').exists(): raise FileExistsError('already frozen')
    if not (root/'value.joblib').exists():
        joblib.dump(train_value(),root/'value.joblib')
    reg=joblib.load(root/'value.joblib')
    thresholds={}
    val=[]
    for tag in TAGS:
        v=Stream('val',tag,reg)
        thresholds[tag]={}
        for k in BUDGETS:
            qs={}
            for m in METHODS:
                q=qs['confidence'] if m=='hard' else v.match(m,k)
                qs[m]=q
                row=dict(tag=tag,k=k,method=m,threshold=q,**v.measure(v.stop(m,k,q)))
                if k==3: print(row)
                val.append(row)
            thresholds[tag][str(k)]=qs
    weights={p.name:sha(p) for p in [*root.glob('*.pt'),root/'value.joblib',root/'geo.npz',root/'hog.npz']}
    manifest=dict(weights=weights,thresholds=thresholds,val=val,temperature=temperature(),
        archive=ARCHIVE_SHA256,split=SPLIT_SHA256,seeds=[42,73,91],epochs=16,
        attack=dict(seed=42,per_class=30,candidates=12,eps=[4,8],positions=['first','last','critical'],k=3),
        primary='gray',vote=['gray','order','aug'],fixed=list(range(1,16))+['full'])
    with (root/'frozen.json').open('x') as f: json.dump(manifest,f,indent=1)
    verify()
    print('FROZEN',sha(root/'frozen.json'))

if __name__=='__main__': freeze()

