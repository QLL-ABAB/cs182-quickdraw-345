"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'rival36'
def collect(l):
    hashes={p.relative_to(D).as_posix():digest(p) for p in D.rglob('*') if p.is_file()}
    cmd="""from pathlib import Path
import json,hashlib,base64
data={}
for p in Path('.').rglob('*'):
    if p.suffix not in ['.npz','.json','.pt','.log'] or '.tmp.' in p.name:continue
    b=p.read_bytes(); h=hashlib.sha256(b).hexdigest()
    if KNOWN.get(str(p))!=h:data[str(p)]=[h,base64.b64encode(b).decode()]
print(json.dumps(data))""".replace('KNOWN',repr(hashes))
    raw=l.run_remote("cd "+REMOTE+"/runs/rival36 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
names=dict(cosine='中心化与单位长度',shared='共享协方差',shuffle='类内打乱笔数',length='真实笔数组',deviation='笔数组相对全类的变化')
def load(tag):
    with np.load(D/(tag+'_features.npz')) as z:d=dict(z)
    assert len(np.unique(d['ids']))==len(d['ids'])==({'val':34500,'test':103500}[tag])
    assert np.all(d['p'][:,0]>=d['p'][:,1])
    return d
def decision(d,k,scale,w):
    delta=np.log(d['p'][:,0].clip(1e-10))-np.log(d['p'][:,1].clip(1e-10))
    choose=(w*np.clip(d[k]/scale,-3,3)>delta)&(d['p'][:,1]>0)
    return np.where(choose,d['second'],d['first'])
def report():
    cfg=read(D/'frozen.json');res=read(D/'results.json')
    assert digest(D/'bank.pt')==cfg['hash']
    assert digest(O/'expert31/addall30/model.pt')==cfg['base']
    v=load('val');d=load('test')
    assert not np.intersect1d(v['ids'],d['ids']).size
    with np.load(O/'expert31/addall30/decisions.npz') as orig:
        assert all(np.array_equal(d[k],orig[k]) for k in ('ids','y'))
        assert np.array_equal(d['first'],orig['blend_specialist'])
    with np.load(D/'held.npz') as z:
        assert np.array_equal(v['ids'],z['ids'])
        pos=z['order']
    err=(v['first']!=v['y']).sum();base=d['first']==d['y']
    best=max(cfg['settings'],key=lambda k:max(cfg['settings'][k]['counts']))
    assert cfg['choice']==best
    out=['# 画完后，利用笔数相近的训练样本，能把第二名改成正确答案吗？','',
        '仅限已知画完的场景。冻结 23 路专家组合，含通用图像预训练权重。此处只重排前两名，不改变逐笔策略。','',
        f'在 34,500 张独立于融合器参数训练、曾用于选型的验证图中，第一名猜错 {err:,} 张。按同一重排程序的非零概率候选计算，正确类有 {(pos==2).sum():,} 张排第二，占错误的 {(pos==2).sum()/err:.2%}。另有 {((pos>=3)&(pos<=5)).sum():,} 张在第三至第五名，{(pos==999).sum()} 张未进入非零概率候选。第二名占比只说明潜在空间。','',
        '从 483,000 张课程训练画取坐标和图像特征，分支各自减均值、归一化，分别比较全类中心、带正则的共享协方差距离、同一类别内按笔数分组的中心。笔数组为 1、2、3、4、5–6、7–9、10 及以上，加入 50 张等效全类样本向总体均值收缩。对照在类内打乱笔数，保留每个桶的样本数。最后一组用按笔数的候选分差，减去按全类中心的分差，提取额外信息。','',
        '候选分差除以验证均方根，截断到 ±3，乘权重后若超过原第一名相对第二名的对数概率优势，则交换两名。允许权重为零。除主比较统一取 0.10 外，均用验证集正确数选择。','',
        '|证据|验证权重|验证答对|测试准确率|改对 / 改错|相对原模型的百分点差及近似 95% 区间|','|---|---:|---:|---:|---:|---:|',
        f"|不调整|0|{len(pos)-err}|{base.mean():.3%}|0 / 0|—|"]
    fixed={}
    for k,label in names.items():
        f=cfg['settings'][k];scale=f['scale']
        counts=[int((decision(v,k,scale,w)==v['y']).sum()) for w in cfg['weights']]
        assert counts==f['counts'] and f['best']==cfg['weights'][np.argmax(counts)]
        fixed[k]=decision(d,k,scale,.1)==d['y']
        now=decision(d,k,scale,f['best'])==d['y']
        assert fixed[k].sum()==res['counts'][k+'_fixed'] and now.sum()==res['counts'][k+'_best']
        out.append(f"|{label}{'（验证选中）' if k==best else ''}|{f['best']}|{max(counts)}|{now.mean():.3%}|{(now&~base).sum()} / {(~now&base).sum()}|{interval(now,base)}|")
    out+=['',f"预设主比较在相同权重 0.10 下，真实笔数组减打乱分组为 {interval(fixed['length'],fixed['shuffle'])} 个百分点。验证选择的方案在测试集净改对 {int(res['counts'][best+'_best'])-int(base.sum())} 张。原模型在 CPU 重算与历史缓存逐画完全一致。训练统计与验证 {cfg['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒，不含原网络及候选诊断时间。"]
    put(O/'round36'/'完整图前两名.md','\n'.join(out)+'\n')
    print('done',best)
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
