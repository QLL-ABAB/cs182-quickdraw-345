"""Sync and compare paired 23-stream and expanded models. Exclude incomplete arms."""
import time,sys,json
import numpy as np
from pathlib import Path
from audit32 import O,D,REMOTE,read,digest,interval,put
from round30_sync import audit
arms={'mgray32':'灰度续训','mnew32':'突出最新一笔','mprior32':'突出倒数第二笔','mgroup32':'并用三种，多两路'}
def sync(l):
    cmd="""import json,hashlib
from pathlib import Path
texts={'mix32/train.log':Path('mix32/train.log').read_text()[-120000:],
       'mix32/plan.json':Path('mix32/plan.json').read_text()}
blobs={}
for name in NAMES:
    for sub in ('','expert31','done30','trials30'):
        p=Path(sub)/name
        if not (p/'results.json').exists():continue
        for f in p.iterdir():
            if f.suffix=='.json':texts[str(f)]=f.read_text()
            if f.name in ('test.npz','model.pt','decisions.npz'):
                with f.open('rb') as fp:blobs[str(f)]=hashlib.file_digest(fp,'sha256').hexdigest()
print(json.dumps([texts,blobs]))""".replace('NAMES',repr(list(arms)))
    raw=l.run_remote("cd "+REMOTE+"/runs && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=90)
    texts,blobs=json.loads(raw.strip().splitlines()[-1])
    for f,data in texts.items():
        assert O.resolve() in (O/f).resolve().parents
        put(O/f,data)
    conn=None
    try:
        for f,h in blobs.items():
            p=O/f
            assert O.resolve() in p.resolve().parents
            if p.exists() and digest(p)==h:continue
            if conn is None:
                conn=l._connect_direct(timeout=20)
                sf=conn.open_sftp();sf.get_channel().settimeout(45)
            tmp=p.with_suffix('.loading')
            sf.get(REMOTE+'/runs/'+f,str(tmp),max_concurrent_prefetch_requests=24)
            assert digest(tmp)==h
            tmp.replace(p)
    finally:
        if conn is not None:conn.close()
    put(O/'mix32/sha256.json',json.dumps(blobs,indent=2))
def arm(key):
    e=O/'expert31'/key;root=O/key;t=O/'trials30'/key
    fr=read(e/'frozen.json');sel=fr['selected'];scores=fr['validation']
    assert digest(e/'model.pt')==fr['sha256'] and scores[sel]==max(scores.values())
    assert sel==read(e/'results.json')['selected']
    result=read(root/'results.json')
    ids=audit(root,result)
    assert digest(t/'model.pt')==read(t/'frozen.json')['sha256']
    with np.load(root/'test.npz') as z,np.load(e/'decisions.npz') as q,np.load(t/'decisions.npz') as j:
        assert np.array_equal(q['y'],z['y']) and np.array_equal(q['ids'],ids) and np.array_equal(j['ids'],ids)
        n=z['n'];y=z['y'];start=n.cumsum()-n
        full=q[sel]==y
        assert np.isclose(full.mean(),read(e/'results.json')['results'][sel]['new'])
        tt=np.stack([j[str(seed)+'_3_roll'] for seed in (42,73,91)])
        assert np.all((tt>=1)&(tt<=n))
        top=z['top'][:,0];k3=top[start+np.minimum(3,n)-1]==y
        hit=(top[start+tt-1]==y).mean(0)
        prior=read(t/'results.json')['3']['average']['roll']
        assert np.isclose(hit.mean(),prior['acc']) and np.isclose(tt.mean(),prior['mean'])
        conf=next(j for j in result['policies'] if j['k']==3 and j['rule']=='confidence')
        return ids,scores[sel],full*1.,k3*1.,hit,tt.mean(),conf
def report():
    out=['# 替换同一个图像专家，笔序提示能否保留收益？','',
    '使用通用图像预训练。固定 23 路组合中的其他 22 路，三种输入都从相同检查点再训练 4 轮。预设主要比较是突出最新一笔与灰度续训。用倒数第二笔控制突出单笔的操作，未严格匹配墨迹面积。三种并用组额外增加两路。终图在独立的 34,500 张验证子集选择重排方法。早猜用独立的逐笔分类器，等待策略为重训三次的均值。','',
    '|组合|终图验证|终图测试|最多三笔|置信度（笔）|等待（笔）|','|---|---:|---:|---:|---:|---:|']
    hold={}
    for key,title in {'addall30':'原组合，未续训',**arms}.items():
        try:r=arm(key)
        except FileNotFoundError:continue
        hold[key]=r
        out.append(f"|{title}|{r[1]:.3%}|{r[2].mean():.3%}|{r[3].mean():.3%}|{r[6]['acc']:.3%} ({r[6]['mean']:.3f})|{r[4].mean():.3%} ({r[5]:.3f})|")
    out+=['','## 按原画配对，单位为百分点，括号内是 95% 区间','','|对照|终图测试|最多三笔|等待|等待笔数差|','|---|---:|---:|---:|---:|']
    for a,b in [('mnew32','mgray32'),('mnew32','mprior32'),('mprior32','mgray32'),('mgroup32','mgray32')]:
        if not (a in hold and b in hold):continue
        x,y=hold[a],hold[b]
        assert np.array_equal(x[0],y[0])
        out.append('|'+arms[a]+' 减 '+arms[b]+'|'+'|'.join(interval(x[i],y[i]) for i in (2,3,4))+f'|{x[5]-y[5]:+.4f}|')
    put(D/'替换图像专家.md','\n'.join(out)+'\n')
    print(time.ctime(),list(hold),flush=True)
    return set(arms)<=set(hold)
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        for i in range(120):
            try:
                sync(l40s_exec)
                if report():break
            except Exception as exc:print(time.ctime(),repr(exc),flush=True)
            time.sleep(70)
    else:report()