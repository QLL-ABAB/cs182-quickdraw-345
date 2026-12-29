"""Exact full-prefix paired perturbation replay for the frozen value policy."""
import os,json,time,joblib,torch,cv2
import numpy as np
from study.prepare import root
from study.online import stream,CNN
from study.freeze import sha
from study.robust import edit,offsets,TRIALS
from study.render import raster
from study.policy import Stream

out=root/'bonus'/os.environ.get('QD_RUN','paired')
def summarize(p,starts,y,reg,q):
    top=p.argmax(1)
    first=np.arange(len(starts)-1)
    s=Stream.__new__(Stream)
    s.start=starts[:-1];s.last=starts[1:]-1
    s.index=np.arange(len(top),dtype=np.int32)
    s.t=s.index-np.repeat(s.start,np.diff(starts))+1
    s.pred=top;s.same=top==np.roll(top,1);s.same[s.start]=False
    best=np.partition(p,-2,axis=1)[:,-2:]
    s.conf=best[:,1];s.margin=s.conf-best[:,0]
    s.entropy=-(p*np.log(p.clip(min=1e-35))).sum(1)
    s.value=reg.predict(s.features())
    ret={}
    for m in ['confidence','value','fixed']:
        j=s.stop(m,3,q.get(m))
        ret[m]=np.column_stack((s.t[j],top[j],s.conf[j],p[j,y[first]])).astype('f')
    return ret

def main():
    device=os.environ.get('QD_DEVICE','cpu')
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(min(.3,1.55*2**30/torch.cuda.get_device_properties(0).total_memory))
        torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(int(os.environ.get('QD_THREADS','4')))
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True)
    ref=np.load(root/'robust_clean.npz')
    y,n=ref['y'],ref['n']
    f=json.loads((root/'frozen.json').read_text())
    q=f['thresholds']['gray']['3']
    assert sha(root/'value.joblib')==f['weights']['value.joblib']
    assert sha(root/'pilot.gz')==json.loads((root/'online.json').read_text())['cohort']
    reg=joblib.load(root/'value.joblib')
    names=json.loads((root/'names.json').read_text())
    D=list(stream())
    assert [names.index(z.category) for z in D]==list(y) and [len(z.strokes) for z in D]==list(n)
    model=CNN('gray',device).net.to(memory_format=torch.channels_last)
    print('start',device,torch.__version__,cv2.__version__,len(D),flush=True)
    (out/'runtime.json').write_text(json.dumps(dict(device=device,torch=torch.__version__,opencv=cv2.__version__,hardware=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',q=q)))
    start=time.time()
    # Never re-infer an untouched prefix in a differently shaped batch.
    cond=[('clean',0)]+[(j,e) for e in (8,4) for j in ('first','critical','last')]
    if os.environ.get('QD_SUFFIX_ONLY'):cond=[v for v in cond if v[0]!='first']
    for key,eps in cond:
        path=out/f'{key}_{eps}.npz'
        if path.exists() and (eps or (out/'clean_0/probs_0.npy').exists()):continue
        trials=TRIALS if eps else 1
        pos=np.zeros(len(y),int) if not eps else ref[key]
        counts=ref['m']
        part=out/f'{key}_{eps}'
        part.mkdir(exist_ok=True)
        files=[]
        for begin in range(0,len(y),450):
            finish=min(begin+450,len(y))
            file=part/f'{begin}.npz';files.append(file)
            if file.exists() and (eps or (out/'clean_0'/f'probs_{begin}.npy').exists()):continue
            a=[];idx=[];prefix_ids=[]
            for i in range(begin,finish):
                d=D[i].strokes
                before=[]
                for t in range(pos[i]):
                    before.append(-1-len(prefix_ids))
                    prefix_ids.append(int(n[begin:i].sum())+t)
                for k in range(trials):
                    z=edit(d,i,pos[i],counts[i],eps,k) if eps else d
                    idx.extend(before)
                    for t in range(pos[i]+1,len(d)+1):
                        idx.append(len(a));a.append(raster(z[:t])[0])
            with torch.inference_mode():
                x=torch.from_numpy(np.stack(a)).to(device).float()/255.
                preds=torch.cat([model(u[:,None].expand(-1,2,-1,-1).contiguous(memory_format=torch.channels_last)).softmax(1).cpu() for u in x.split(256)]).numpy()
            cleanfile=out/'clean_0'/f'probs_{begin}.npy'
            if not eps:np.save(cleanfile,preds)
            if prefix_ids:
                # -1 points to first cached prefix, -2 to second, etc.
                preds=np.concatenate([preds,np.load(cleanfile)[prefix_ids[::-1]]])
            b=offsets(np.repeat(n[begin:finish],trials))
            rows=summarize(preds[idx],b,np.repeat(y[begin:finish],trials),reg,q)
            tmp=file.with_suffix('.tmp.npz')
            np.savez(tmp,**{k:z.reshape(-1,trials,4) for k,z in rows.items()})
            tmp.replace(file)
            if begin%1800==0:print(key,eps,finish,len(a),round(time.time()-start,1),flush=True)
        res={}
        for m in ('confidence','value','fixed'):
            res[m]=np.concatenate([np.load(p)[m] for p in files])
            assert len(res[m])==len(y)
        np.savez_compressed(path,**res)
        print('done',key,eps,round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
