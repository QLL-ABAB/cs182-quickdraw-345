"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'route34'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/route34 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
tags=dict(point='坐标',image='图像',confpick='选更自信者',avg25='图像权重 25%',avg50='图像权重 50%',avg75='图像权重 75%',plain='学选模型',shuffle='打乱额外权重',paired='按原图停止加权')
def load(name,n,k):
    with np.load(D/(name+'.npz')) as z:
        d={tag:v.reshape(n,k) for tag,v in z.items()}
    for f in ('ids','n','y'):assert (d[f]==d[f][:,:1]).all()
    assert len(np.unique(d['ids']))==n and np.all(np.bincount(d['y'][:,0])==n//345)
    for policy in ['full','fixed','confidence','wait','risk']:
        t=d[policy+'_t'];assert ((t>=1)&(t<=d['n'])).all()
        if policy=='fixed':assert (t==np.minimum(3,d['n'])).all()
        if policy=='full':assert (t==d['n']).all()
        for key in tags:
            v=d[policy+'_'+key]
            assert ((v>=0)&(v<345)).all()
            if key in ('plain','shuffle','paired','confpick'):
                assert ((v==d[policy+'_point'])|(v==d[policy+'_image'])).all()
    return d
def compare(d,method='risk'):
    t=d[method+'_t'];base=(d[method+'_point']==d['y'])[:,0]
    pairs={}
    for k in tags:
        h=d[method+'_'+k]==d['y']
        pairs[k]=dict(clean=h[:,0],edited=h[:,1:].mean(1),all9=h.all(1),early=((~h[:,1:])&(t[:,1:]<t[:,:1])).any(1)[base])
    return pairs
def report():
    cfg=read(D/'frozen.json');res=read(D/'results.json')
    assert sha_ok(cfg)
    val=load('validation',3450,9);v=compare(val)
    u={k:sum(z[m].mean() for m in ('clean','edited','all9'))-z['early'].mean() for k,z in v.items()}
    assert max(u,key=u.get)==cfg['selected']
    assert max(('avg25','avg50','avg75'),key=u.get)==cfg['pool']
    for k,x in u.items():assert abs(x-cfg['val']['risk'][k]['utility'])<1e-8
    out=['# 何时停已确定，坐标与图像意见不同时听谁的？','',
         '只改变交卷答案。坐标 Transformer 和 ResNet-18 均已逐笔算出候选，原等待和加风险等待都仍以坐标分类器为主。对同一停止策略，所有答案方案在每张图的同一笔交卷。两个模型均为课程数据训练。','',
         '6,900 张验证原画及每张 8 个首笔编辑训练选择器，只在两模型恰有一个答对的前缀上学习哪个模型答对。额外加权组将“对应原图最后答对且当时仍在等待”的编辑前缀权重提高到 4 倍，打乱组在相同笔数的编辑样本中置换权重。额外权重只在训练用。24,150 张校准笔数，另 3,450 张选择答案规则。与两模型各自的前五项概率加权求和作对照，未列出的类别概率记为零。','',
         '验证指标为加风险等待下的原图准确率、编辑平均准确率与九版全对率之和减提前错率。额外成本为两层小网络三种子平均或概率相加。验证选择为 **'+tags[cfg['selected']]+'**。',
         '', '## 完整课程测试集，103,500 张','',
         '|答案规则|验证指标|完整图|最多三笔|置信度|原等待|加风险等待|','|---|---:|---:|---:|---:|---:|---:|']
    d=load('clean',103500,1)
    assert not np.intersect1d(val['ids'],d['ids']).size
    methods=['full','fixed','confidence','wait','risk']
    for key,label in tags.items():
        vals=[(d[m+'_'+key]==d['y']).mean() for m in methods]
        assert all(abs(res['metrics']['clean'][m][key]['clean']-a)<1e-9 for m,a in zip(methods,vals))
        out.append(f'|{label}|{u[key]:.4f}|'+''.join(f'{a:.3%}|' for a in vals))
    out.append('|平均笔数|—|'+''.join(f'{d[m+"_t"].mean():.3f}|' for m in methods))
    seen=[]
    for name,prev,title in [('third','new','第三批，主比较'),('second','second','第二批，复查')]:
        z=load(name,10350,9);ids=z['ids'][:,0]
        assert np.isin(ids,d['ids']).all() and not np.intersect1d(ids,seen).size
        seen.extend(ids)
        with np.load(O/f'recover32/{prev}_fixed.npz') as old:
            assert np.array_equal(old['ids'],ids)
            for tag,mode in [('wait','wait'),('prior','risk')]:
                for ix,cond in [(0,'clean'),(1,'random'),(old['hard'],'targeted')]:
                    for a,b in [('h',z[mode+'_point']==z['y']),('t',z[mode+'_t'])]:
                        assert np.array_equal(b[np.arange(len(ids)),ix],old[f'3_{tag}_{cond}_{a}']),(tag,cond,a)
        stats=compare(z);t=z['risk_t'];base=stats['point']['clean']
        out+=['','## '+title,'',f'每批 10,350 张，使用加风险等待。原图平均 {t[:,0].mean():.3f} 笔，编辑平均 {t[:,1:].mean():.3f} 笔。提前错的共同分母是同策略选坐标时原图答对的 {base.sum():,} 张，8 个编辑中至少一次更早答错即计入。','',
              '|答案规则|原图|编辑均值|九版全对|提前错|相对坐标，原图纠错 / 改错|','|---|---:|---:|---:|---:|---:|']
        for k,row in stats.items():
            for met,a in row.items():assert abs(a.mean()-res['metrics'][name]['risk'][k][met])<1e-8
            h=row['clean']
            out.append('|'+tags[k]+'|'+''.join(f'{a.mean():.3%}|' for a in row.values())+f'{(h&~base).sum()} / {(base&~h).sum()}|')
        out+=['','差值用原画配对，括号为近似 95% 区间，单位为百分点。负的提前错差值表示改善。','']
        for i,j in [('paired','shuffle'),('paired','plain'),('paired',cfg['pool']),(cfg['selected'],'point')]:
            out.append('- '+tags[i]+' 减 '+tags[j]+'，'+ '，'.join(label+' '+interval(stats[i][met],stats[j][met]) for label,met in [('九版全对','all9'),('提前错','early')])+'。')
        for kind,ix in [('纠错',stats[cfg['selected']]['clean']&~base),('改错',~stats[cfg['selected']]['clean']&base)]:
            if ix.any():
                i=np.flatnonzero(ix)[0]
                out.append(f"- {kind}样本 {ids[i]}，第 {t[i,0]} 笔，真值编号 {z['y'][i,0]}，坐标答 {z['risk_point'][i,0]}，验证所选答 {z['risk_'+cfg['selected']][i,0]}。")
    put(O/'round34'/'停止后换答案.md','\n'.join(out)+'\n')
    print('verified',cfg['selected'],len(seen))
def sha_ok(cfg):
    return cfg['sha256']==digest(D/'model.pt') and cfg['risksha']==digest(O/'risk31/model.pt')
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
