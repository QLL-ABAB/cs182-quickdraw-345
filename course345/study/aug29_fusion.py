"""Frozen TRV classifier fusion for augmented coordinate Transformers.

Run from the L40S project root. Both inference phases share one advisory lock.
The collect subcommand runs locally and has no torch dependency.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path('runs/aug29_fusion')
ORIGINAL = Path('long50/runs')
JOBS = Path('runs/aug29')
VISION = ('resnet18','vit')
BRANCHES = ('base','geometry','ink')
MIX = (.4,.4,.2)
SPLITS = ('val','test')


def log(*args):
    print(time.strftime('%F %T'),*args,flush=True)


def write(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def locked(wait=False):
    import fcntl
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'job.lock').open('a') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        (ROOT/'worker.pid').write_text(str(os.getpid()))
        yield


def setup():
    sys.path.insert(0,str(Path('long50').resolve()))
    import torch
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.065)


def scratch(name,split):
    return ROOT/f'{name}-{split}.scores.npy'


def prepare():
    import torch
    from study.fuse29_full import forward
    frozen=read(ORIGINAL/'fuse29_full/trv/frozen.json')
    assert frozen['weights']==list(MIX)
    assert frozen['models']==['transformer',*VISION]
    status=ROOT/'vision.json'
    checks=read(status) if status.exists() else {}
    for split in SPLITS:
        for name in VISION:
            path=scratch(name,split)
            key=split+'_'+name
            parent=ORIGINAL/name
            if key in checks and path.exists() and checks[key]['sha256']==sha(parent/'model.pt'):
                if tuple(np.load(path,mmap_mode='r').shape)==(checks[key]['n_prefixes'],345):
                    continue
            torch.cuda.empty_cache()
            tmp=path.with_suffix('.partial.npy')
            data,check=forward(name,parent,split,384,tmp)
            with np.load(ORIGINAL/'transformer'/(split+'.npz')) as target:
                assert all(np.array_equal(target[k],v) for k,v in data.items())
            assert check['top1_changed']==0 and check['max_top5_score_error']<1e-5
            tmp.replace(path)
            checks[key]=check
            write(status,checks)
    torch.cuda.empty_cache()
    log('vision complete')


def as_replay(path,split):
    from study.fast_eval import Replay
    with np.load(path/(split+'.npz')) as z, np.load(ORIGINAL/'transformer'/(split+'.npz')) as ref:
        assert all(np.array_equal(z[k],ref[k]) for k in ('ids','n','y'))
        return Replay(z['n'],z['y'],z['top'],z['prob'])


def score(rep,thresholds):
    table={}
    hits={}
    for k in [*range(1,16),'full']:
        idx=rep.fixed(k)
        table[str(k)] = dict(k=k,**rep.measure(idx))
        hits[str(k)] = rep.top[idx,0]==rep.y
    for r in thresholds:
        if r['rule']!='confidence':
            continue
        key='confidence'+str(r['k'])
        idx=rep.stop('confidence',r['q'])
        table[key]=dict(k=r['k'],rule=r['rule'],q=r['q'],**rep.measure(idx))
        hits[key]=rep.top[idx,0]==rep.y
    assert len(table)==21
    return table,hits


def verify(path,table):
    original=read(path/'results.json')
    for r in original['curves']+original['policies']:
        if r.get('rule','confidence')!='confidence':
            continue
        key=('confidence' if 'rule' in r else '')+str(r['k'])
        assert table[key]['correct']==r['correct']
        assert abs(table[key]['mean']-r['mean'])<1.e-8


def process(branch):
    """Reuse cached vision contributions; recompute only the coordinate probabilities."""
    import torch
    from study.fast_train import Data, model
    from study.fast_eval import BUDGETS
    source=JOBS/branch
    dest=ROOT/branch
    dest.mkdir(exist_ok=True)
    ckpt=source/'model.pt'
    digest=sha(ckpt)
    if (source/'frozen.json').exists():
        assert read(source/'frozen.json')['sha256']==digest
    net=model('transformer',64)
    net.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
    net.eval()
    checks={}
    for split in SPLITS:
        data=Data(split,True,64)
        old=as_replay(source,split)
        with np.load(source/(split+'.npz')) as z:
            assert all(np.array_equal(z[k],getattr(data,k)) for k in ('ids','n','y'))
            old_top=z['top'][:,0]
            old_p=z['prob']
        n=len(old_top)
        rows=np.repeat(np.arange(len(data.n)),data.n)
        t=np.arange(n)-data.first[rows]+1
        top=np.empty((n,5),np.int16)
        prob=np.empty((n,5),np.float32)
        arrays=[np.load(scratch(name,split),mmap_mode='r') for name in VISION]
        assert all(a.shape==(n,345) for a in arrays)
        diff=0
        maxerr=0.
        with torch.inference_mode():
            for step,j in enumerate(data.batches(rows,t,384)):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pr=net(*data.make(rows[j],t[j])).float().softmax(1)
                vals,labs=pr.topk(5)
                diff+=int((old_top[j]!=labs[:,0].cpu().numpy()).sum())
                maxerr=max(maxerr,float(np.abs(old_p[j]-vals.cpu().numpy()).max()))
                # Match the summation order and tie policy of fuse29_full.py.
                mixed=pr.cpu().numpy()*MIX[0]+arrays[0][j]*MIX[1]+arrays[1][j]*MIX[2]
                assert np.allclose(mixed.sum(1),1.,atol=1.e-5)
                ranks=np.argsort(-mixed,axis=1,kind='stable')[:,:5]
                top[j]=ranks
                prob[j]=np.take_along_axis(mixed,ranks,axis=1)
                if step%400==0:
                    log(branch,split,step,'top1 changed',diff,'peak MiB',torch.cuda.max_memory_reserved()//2**20)
        checks[split]=dict(prefixes=n,changed=diff,max_error=maxerr)
        assert diff==0 and maxerr<1.e-5,checks
        tmp=dest/(split+'.tmp.npz')
        np.savez(tmp,ids=data.ids,n=data.n,y=data.y,top=top,prob=prob)
        tmp.replace(dest/(split+'.npz'))
        mixture=as_replay(dest,split)
        if split=='val':
            ids=data.ids
            q=[dict(rule='confidence',k=k,q=mixture.fit('confidence',k)) for k in BUDGETS]
            val,_=score(mixture,q)
            write(dest/'frozen.json',dict(weights=MIX,sha256=digest,thresholds=q,validation=val))
        else:
            assert not np.intersect1d(ids,data.ids).size
            test,_=score(mixture,q)
            report=dict(name=branch,weights=MIX,sha256=digest,checks=checks,
                        caches={s:sha(dest/(s+'.npz')) for s in SPLITS},
                        curves=[r for r in test.values() if 'rule' not in r],
                        policies=[r for r in test.values() if 'rule' in r])
            write(dest/'results.json',report)
            log(branch,'finished',test['3'],test['full'],test['confidence3'])
        del old,arrays,data,mixture


def paired(a,b):
    d=a.astype(float)-b.astype(float)
    error=1.96*d.std(ddof=1)/np.sqrt(len(d))
    return dict(n=len(d),delta=float(d.mean()),lo=float(d.mean()-error),
                hi=float(d.mean()+error),gained=int((a&~b).sum()),lost=int((~a&b).sum()))


def compare(done):
    report={}
    for name in ['original',*done]:
        single=ORIGINAL/'transformer' if name=='original' else JOBS/name
        mix=ORIGINAL/'fuse29_full/trv' if name=='original' else ROOT/name
        if name=='original':
            assert read(mix/'frozen.json')['weights']==list(MIX)
        for kind,path in [('single',single),('fusion',mix)]:
            test=as_replay(path,'test')
            q=read(path/'results.json')['policies']
            table,hits=score(test,q)
            verify(path,table)
            report[(name,kind)]=(table,hits)
    result={}
    for (name,kind),(table,hits) in report.items():
        rows={}
        for key,r in table.items():
            comparisons={}
            for ref,other in report:
                if other==kind and ref!=name:
                    comparisons[ref]=paired(hits[key],report[(ref,other)][1][key])
            if kind=='fusion':
                comparisons['own_single']=paired(hits[key],report[(name,'single')][1][key])
            if 'rule' in r:
                comparisons['own_fixed']=paired(hits[key],hits[str(r['k'])])
            rows[key]=dict(**r,paired=comparisons)
        result.setdefault(name,{})[kind]=rows
    write(ROOT/'compare.json',result)
    summary=['branch,mode,decision,n,correct,acc,mean_strokes,delta_vs_original_pp,delta_vs_base_pp,base_lo_pp,base_hi_pp']
    for name,modes in result.items():
        for kind,table in modes.items():
            for key,r in table.items():
                old=r['paired'].get('original',{})
                control=r['paired'].get('base',{})
                extras=[old.get('delta'),*(control.get(k) for k in ('delta','lo','hi'))]
                summary.append(','.join([name,kind,key,str(r['total']),str(r['correct']),
                    f"{r['acc']:.8f}",f"{r['mean']:.6f}",*['' if v is None else f'{v*100:.5f}' for v in extras]]))
    temp=ROOT/'summary.tmp'
    temp.write_text('\n'.join(summary)+'\n')
    temp.replace(ROOT/'summary.csv')


def ready(name):
    return all((JOBS/name/f).is_file() and (JOBS/name/f).stat().st_size>0
               for f in ('model.pt','test.npz','val.npz','results.json'))


def execute(seconds):
    import torch, traceback
    end=time.monotonic()+seconds
    done=[b for b in BRANCHES if (ROOT/b/'results.json').exists() and ready(b)
          and read(ROOT/b/'results.json')['sha256']==sha(JOBS/b/'model.pt')]
    compare(done)
    retries={name:0 for name in BRANCHES}
    while time.monotonic()<end and len(done)<len(BRANCHES):
        write(ROOT/'status.json',dict(done=done,updated=time.strftime('%F %T'),state='waiting'))
        for name in BRANCHES:
            if name in done or not ready(name) or retries[name]>=3:
                continue
            log('processing',name)
            write(ROOT/'status.json',dict(done=done,updated=time.strftime('%F %T'),state='computing '+name))
            try:
                process(name)
                compare([*done,name])
                done.append(name)
            except Exception:
                traceback.print_exc()
                retries[name]+=1
            torch.cuda.empty_cache()
        if len(done)<len(BRANCHES):
            time.sleep(25)
    state='complete' if len(done)==len(BRANCHES) else 'pending'
    write(ROOT/'status.json',dict(done=done,updated=time.strftime('%F %T'),state=state))
    if state=='complete':
        for name in VISION:
            for split in SPLITS:
                scratch(name,split).unlink(missing_ok=True)
    log(state,done)


def collect(args):
    import base64,gzip
    sys.path.insert(0,str(args.client.resolve().parent))
    import l40s_exec
    local=Path(__file__).resolve().parents[1]/'outputs'/'aug29_fusion'
    local.mkdir(parents=True,exist_ok=True)
    remote='~/cs182_work/runs/aug29_fusion'
    command='cd '+remote+""" && /root/miniconda3/envs/sim311/bin/python - <<'PY'
from pathlib import Path
import gzip,base64,json
out={}
for pat in ('*.json','*.csv','*.log','*/*.json'):
    for p in Path('.').glob(pat):
        out[p.as_posix()]=p.read_text(errors='replace')
print(base64.b64encode(gzip.compress(json.dumps(out).encode())).decode())
PY"""
    end=time.monotonic()+args.seconds
    while True:
        try:
            raw=l40s_exec.run_remote(command,timeout=80)
            files=json.loads(gzip.decompress(base64.b64decode(raw.strip().splitlines()[-1])))
            for key,content in files.items():
                dst=local/key
                if local not in dst.resolve().parents:
                    raise ValueError(key)
                dst.parent.mkdir(exist_ok=True,parents=True)
                tmp=dst.with_suffix(dst.suffix+'.tmp')
                tmp.write_text(content,encoding='utf-8')
                tmp.replace(dst)
            status=json.loads(files.get('status.json','{"state":"preparing","done":[]}'))
            log(status)
            for name in status['done']:
                assert name in BRANCHES
                hashes=read(local/name/'results.json')['caches']
                for split in SPLITS:
                    dst=local/name/(split+'.npz')
                    if dst.is_file() and sha(dst)==hashes[split]:
                        continue
                    tmp=dst.with_suffix('.partial')
                    l40s_exec.download_file(remote+'/'+name+'/'+dst.name,tmp,timeout=240)
                    assert sha(tmp)==hashes[split]
                    tmp.replace(dst)
                    log('verified',name,split)
            if status['state']=='complete':
                assert set(status['done'])==set(BRANCHES)
                log('finished')
                return
        except Exception as exc:
            log(type(exc).__name__)
            if args.seconds<=0:
                raise
        if time.monotonic()>=end:
            return
        time.sleep(55)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','run','collect'])
    parser.add_argument('--seconds',type=int,default=10800)
    parser.add_argument('--client',type=Path)
    args=parser.parse_args()
    if args.mode=='collect':
        collect(args)
        return
    start=time.monotonic()
    if args.mode=='run':
        import fcntl
        ROOT.mkdir(parents=True,exist_ok=True)
        queue=(ROOT/'queue.lock').open('a')
        fcntl.flock(queue.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        (ROOT/'queue.pid').write_text(str(os.getpid()))
        log('queue: waiting for vision preparation')
        if (ROOT/'status.json').exists() and read(ROOT/'status.json')['state']=='complete':
            if all(ready(b) and (ROOT/b/'results.json').exists() and
                   sha(JOBS/b/'model.pt')==read(ROOT/b/'results.json')['sha256'] for b in BRANCHES):
                log('all scores already complete')
                return
    with locked(wait=args.mode=='run'):
        setup()
        prepare()
        if args.mode=='run':
            execute(args.seconds-(time.monotonic()-start))


if __name__=='__main__':
    main()
