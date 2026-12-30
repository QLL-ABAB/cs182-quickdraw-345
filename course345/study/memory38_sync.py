"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'memory38'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/memory38 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))

names=dict(latest='总用当前',history='前后两笔分数',cross='加交叉支持',pooled='再加全体均值',random='再加随机分组',family='再加真实分组')
def report():
    f=read(D/'frozen.json');res=read(D/'results.json')
    for p,h in res['files'].items():assert digest(D/p)==h
    assert digest(D/'model.pt')==f['sha']
    assert f['choice']==max(names,key=lambda k:sum(f['counts'][k]))
    out=['# 多看一笔后保留旧答案，能推广到 25 路在线组合吗？','',
         '冻结 25 路分类器（含通用图像预训练）与原有等待策略。每个类别的验证画按固定顺序分为 150 张训练原融合器，80 张拟合改口网络，70 张选方法。只用前后答案不同的训练时刻。比较前后两笔分数、两个答案在另一时刻的支持，再加各分支对两类在两个时刻的支持。总体均值重复三次，随机分组和按坐标、图像、混合分组的大小相同。','',
         f"共 {f['changes']:,} 个训练改口，每个网络训练三次平均，按完整图与三笔验证正确数之和选择「{names[f['choice']]}」。在线停止时间由旧策略确定，答案只在交卷时可能改回上笔首选。等待策略按三组既有种子平均，每幅画为一个配对单位。区间不含重新训练的波动。",'',
         '方案|验证完整图正确数|验证三笔正确数','---|---|---']
    for tag in ('cal','test'):
        with np.load(D/(tag+'.npz')) as z:d=dict(z)
        ids,n,y=d['ids'],d['n'],d['y'];start=n.cumsum()-n;end=start+n-1
        assert len(np.unique(ids))==len(n) and np.all(np.bincount(y)==(70 if tag=='cal' else 300))
        if tag=='cal':cal=ids
        else:assert not np.intersect1d(cal,ids).size
        prev=np.arange(n.sum())-1;prev[start]=start
        for k,title in names.items():
            assert ((d[k]==d['latest'])|(d[k]==d['latest'][prev])).all()
            counts=[int((d[k][idx]==y).sum()) for idx in (end,start+np.minimum(n,3)-1)]
            assert counts==(f['counts'] if tag=='cal' else res['stats'])[k]
            if tag=='cal':out.append(f'{title}|{counts[0]}|{counts[1]}')
    with np.load(O/'vote35'/'pred.npz') as z:
        for k in ('ids','n','y'):assert np.array_equal(z[k],d[k])
        assert np.array_equal(z['top1'],d['latest'])
        policies={'完整图':n[:,None],'最多三笔':np.minimum(n,3)[:,None]}
        for k,label in [('family_history','分组等待'),('roll','多步等待')]:
            for budget in (3,2,5,7):
                t=np.column_stack([z[f'{k}_{s}_{budget}_t'] for s in (42,73,91)])
                assert ((t>=1)&(t<=n[:,None])).all()
                assert np.array_equal(d['latest'][start[:,None]+t-1],np.column_stack([z[f'{k}_{s}_{budget}_p'] for s in (42,73,91)]))
                policies[label+str(budget)]=t
    out+=['','测试策略|平均笔数|改口依据|准确率 %|平均改对 / 改错|相对总用当前的百分点差 [95%]','---|---|---|---|---|---']
    summary=[]
    for name,t in policies.items():
        j=start[:,None]+t-1
        hits={k:d[k][j]==y[:,None] for k in names}
        orig=hits['latest']
        for k,title in names.items():
            a=hits[k];good=(a&~orig).sum(0).mean();bad=(orig&~a).sum(0).mean()
            out.append(f"{name}|{t.mean():.5f}|{title}|{100*a.mean():.4f}|{good:.1f} / {bad:.1f}|{interval(a.mean(1),orig.mean(1))}")
        summary.append(name+'，'+interval(hits['family'].mean(1),hits['random'].mean(1)))
    out+=['','真实分组减随机分组的百分点差及近似 95% 区间','',*['- '+s for s in summary],'',
        f"训练与验证用时 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒，未计入原模型训练与预测缓存。"]
    put(O/'round38'/'多路改口.md','\n'.join(out)+'\n')
    print('verified',len(n))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
