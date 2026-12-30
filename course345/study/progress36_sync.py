"""Sync the progress36 queue and independently replay every frozen decision."""
from audit32 import O,REMOTE,put,read,digest,interval,np
from pathlib import Path
import sys,time,json,hashlib
D=O/'progress36'
def collect(l,folder='progress36'):
    assert folder in ('progress36','protect41','select42','contrast44','path45')
    D=O/folder
    remote=REMOTE+'/runs/'+folder
    cmd="""from pathlib import Path
import json,hashlib
texts={};files={}
for p in Path('.').rglob('*'):
    if p.suffix in ('.log','.json'):texts[str(p)]=p.read_text()
    if (p.name in ('model.pt','val.npz') and (p.parent/'frozen.json').exists()) or (p.name=='test.npz' and (p.parent/'results.json').exists()):
        with p.open('rb') as f:files[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps([texts,files]))"""
    raw=l.run_remote("cd "+remote+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=120)
    texts,files=json.loads(raw.strip().splitlines()[-1])
    for k,v in texts.items():
        assert D.resolve() in (D/k).resolve().parents
        put(D/k,v)
    for f,h in files.items():
        dst=D/f;assert D.resolve() in dst.resolve().parents
        if dst.exists() and digest(dst)==h:continue
        tmp=dst.with_suffix(dst.suffix+'.partial')
        l.download_file(remote+'/'+f,tmp,timeout=300)
        assert digest(tmp)==h;tmp.replace(dst)
def replay(root,split,cfg):
    with np.load(root/(split+'.npz')) as z:ids,n,y,c,p=(z[k] for k in ['ids','n','y','top','prob'])
    assert len(np.unique(ids))==len(y)==103500 and np.all(np.bincount(y)==300)
    start=n.cumsum()-n;end=start+n-1
    rows=np.arange(len(c))
    def stop(q):
        hit=p[:,0]>=q;hit[end]=True
        return np.minimum.reduceat(np.where(hit,rows,len(rows)),start)
    fixed=start+np.minimum(n,3)-1
    q=cfg['q']
    if split=='val':
        lo,hi=0.,1.;best=(np.inf,0.)
        for _ in range(24):
            a=(lo+hi)/2;t=stop(a).sum()
            best=min(best,(abs(t-fixed.sum()),a))
            if t<fixed.sum():lo=a
            else:hi=a
        assert abs(q-best[1])<1e-7
    stats=cfg if split=='val' else read(root/'results.json')
    data={}
    for key,j in [('full',end),('fixed',fixed),('policy',stop(q))]:
        hit=c[j,0]==y
        assert hit.sum()==stats[key]['correct'] and abs((j-start+1).mean()-stats[key]['mean'])<1e-8
        data[key]=hit;data[key+'_cost']=j-start+1
    hit=c[:,0]==np.repeat(y,n);real=n>1
    for k,x in [('loss',hit[:-1]&~hit[1:]),('gain',~hit[:-1]&hit[1:])]:
        mask=np.r_[x,False];mask[end]=False
        data[k]=np.add.reduceat(mask,start)[real]/(n[real]-1)
    return ids,data
def report():
    out=['# 多看一笔，怎样少把正确答案改错？','',
        '三个 ResNet-50 都从已有灰度检查点继续训练，含 ImageNet 预训练。每幅画取相邻两个前缀，几何、翻转与笔宽变化同步，二者都预测原画类别。常规对照只训练分类。第二组惩罚正确类相对最强错类的领先幅度下降。第三组只在上笔已经正确时保护领先幅度，目标最多为 1。上一笔分数不接收这项损失的梯度。','',
        '预先约定全部三组完成三轮后，以验证完整图准确率加校准后置信度策略准确率选择。主比较是限幅保护减整体保护。相邻笔改错和纠错的分母均为每张画可比较的笔画对数，再在至少两笔的原画内等权平均。','',
        '|训练|已完成轮数|完整图|最多三笔|置信度（笔）|相邻改错|相邻纠错|','|---|---:|---:|---:|---:|---:|---:|']
    records={};signatures={};ids=None;vid=None;valrows=[]
    for arm,label in [('ce','常规分类'),('monotone','整体保护'),('capped','限幅保护')]:
        root=D/arm
        hist=read(root/'history.json') if (root/'history.json').exists() else []
        for row in hist:
            assert row['n']==483000 and row['views']==966000
            assert signatures.setdefault(row['epoch'],row['signature'])==row['signature']
        line=f'|{label}|{len(hist)}/3|'
        if not (root/'frozen.json').exists():out.append(line+'—|—|—|—|—|');continue
        f=read(root/'frozen.json');assert f['sha256']==digest(root/'model.pt')
        v,z=replay(root,'val',f)
        if vid is not None:assert np.array_equal(vid,v)
        vid=v
        valrows.append(line+f"{z['full'].mean():.3%}|{z['fixed'].mean():.3%}|{z['policy'].mean():.3%} ({z['policy_cost'].mean():.4f})|{z['loss'].mean():.3%}|{z['gain'].mean():.3%}|")
        if not (root/'results.json').exists():out.append(line+'—|—|—|—|—|');continue
        t,x=replay(root,'test',f)
        assert not np.intersect1d(v,t).size
        if ids is not None:assert np.array_equal(ids,t)
        ids=t;records[arm]=x
        out.append(line+f"{x['full'].mean():.3%}|{x['fixed'].mean():.3%}|{x['policy'].mean():.3%} ({x['policy_cost'].mean():.4f})|{x['loss'].mean():.3%}|{x['gain'].mean():.3%}|")
    if len(records)==3:
        f=read(D/'frozen.json')
        assert f['selected']==max(f['arms'],key=lambda k:f['arms'][k]['full']['acc']+f['arms'][k]['policy']['acc'])
        out+=['','验证选中 '+f['selected']+'。按原画配对，单位为百分点，括号内为近似 95% 区间。']
        for k in ('loss','gain','full','fixed','policy'):
            out.append(f"- {k}，限幅减整体 {interval(records['capped'][k],records['monotone'][k])}，限幅减常规 {interval(records['capped'][k],records['ce'][k])}。")
    out[6:6]=['## 测试集（全部训练完成并冻结后评估）','']
    if valrows:out+=['','## 验证集（用于选型）','',out[8],out[9],*valrows]
    put(O/'round36'/'相邻笔保护.md','\n'.join(out)+'\n')
    print('tested',list(records))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
