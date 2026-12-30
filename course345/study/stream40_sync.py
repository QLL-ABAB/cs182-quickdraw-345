"""Local replay for a delayed-free change to the 25-view online system."""
from increment40_sync import collect,read,digest,np,O,Path,sys,put
D=O/'stream40'
names=dict(repeat='重复旧三路',schedule='新训练对照',all='全部新路',residual='全部新路减旧',spread='全部新路减一半旧',agree='至少两架构支持',unanimous='三架构一致',split='不足两架构支持')
def delta(x,y):
    diff=x*1.-y;da=100*diff.mean();err=196*diff.std(ddof=1)/np.sqrt(len(diff))
    return f'{da:+.3f} [{da-err:+.3f}, {da+err:+.3f}]'
def report():
    f=read(D/'frozen.json');r=read(D/'results.json')
    for fn,h in read(D/'manifest.json').items():assert digest(D/fn)==h
    for fn,h in r['files'].items():assert digest(D/fn)==h
    for tag in ('cal','test'):
        with np.load(D/(tag+'.npz')) as z:d=dict(z)
        ids,n,y=d['ids'],d['n'],d['y']
        assert len(np.unique(ids))==len(n) and np.all(np.bincount(y)==(70 if tag=='cal' else 300))
        if tag=='cal':val=ids
        else:assert not np.intersect1d(ids,val).size
        start=n.cumsum()-n;target=np.repeat(y,n)
        for k in names:
            assert np.array_equal(d[k][:,0],d['repeat'][:,0])
            assert (d[k]>=0).all() and (d[k]<345).all()
            frac=np.add.reduceat((d[k]==target[:,None]).astype('i'),start,axis=0)/n[:,None]
            ref=f['stats'][k] if tag=='cal' else r['stats'][k]
            assert np.allclose(frac.mean(0),ref,atol=1e-10,rtol=0)
            if tag=='cal':assert np.argmax(ref)==f['best'][k]
    chosen=f['chosen'];assert max(names,key=lambda k:max(f['stats'][k]))==chosen
    base=d['repeat'][:,0]
    groups={'完整图':n[:,None],'最多三笔':np.minimum(n,3)[:,None]}
    with np.load(O/'vote35'/'pred.npz') as z:
        for field in ('n','ids','y'):assert np.array_equal(d[field],z[field])
        assert np.array_equal(base,z['top1'])
        for method,title in [('family_history','分组等待'),('roll','多步等待')]:
            for k in (3,2,5,7):
                t=np.column_stack([z[f'{method}_{seed}_{k}_t'] for seed in (42,73,91)])
                assert ((t>=1)&(t<=n[:,None])).all()
                assert np.array_equal(base[start[:,None]+t-1],np.column_stack([z[f'{method}_{seed}_{k}_p'] for seed in (42,73,91)]))
                groups[title+str(k)]=t
    out=['# 在相同笔数下，加入新模型能否改善在线答案？','',
         '沿用含预训练的 25 路在线组合，所有方案读取相同的可见前缀，在原来的时间交卷。每次只改变当前候选的分数。额外八组预测均来自课程训练，按坐标 Transformer、ResNet-18、ViT 三种架构等权。新训练对照三种架构各用一个新训练版本。三个一致性开关只在相应条件满足时，加入全部新路减一半旧的分数差。','',
         '在 24,150 张未参与原分类融合器拟合的验证画上，每张画从第一笔算到画完，先平均这张画的正确比例再对原画平均。固定搜索范围 0 到 0.40，允许不改变原来的答案。每组分别选权重，按同一验证指标选中「'+names[chosen]+'」。该指标与完整图或固定三笔正确率不同。','',
         '方法|权重|验证逐画平均 %|测试逐画平均 %','---|---|---|---']
    for k,title in names.items():
        w=f['best'][k];out.append(f"{title}|{f['grid'][w]}|{100*f['stats'][k][w]:.4f}|{100*r['stats'][k][w]:.4f}")
    out+=['','固定笔数与原策略回放，三次等待策略按画取均值，区间按原画配对。与原模型同笔数不代表计算成本相同。','',
          '策略|平均笔数|原组合 %|验证选中 %|每次平均改对 / 改错|选中减原组合（百分点）[95%]','---|---|---|---|---|---']
    ablate=[];fixed=f['grid'].index(.10)
    for title,t in groups.items():
        j=start[:,None]+t-1;orig=base[j]==y[:,None];hit=d[chosen][j,f['best'][chosen]]==y[:,None]
        out.append(f"{title}|{t.mean():.5f}|{orig.mean()*100:.4f}|{hit.mean()*100:.4f}|{(~orig&hit).sum(0).mean():.1f} / {(orig&~hit).sum(0).mean():.1f}|{delta(hit.mean(1),orig.mean(1))}")
        if title in ('完整图','最多三笔','分组等待3'):
            def acc(k):return (d[k][j,fixed]==y[:,None]).mean(1)
            ablate.append(f"{title}|{delta(acc('all'),acc('repeat'))}|{delta(acc('agree'),acc('spread'))}")
    out+=['','另按相同权重 0.10 做配对对照','',
      '策略|新增减重复旧路（百分点）|要求至少两架构支持减不开关（百分点）','---|---|---',*ablate,'',
      f"验证 {f['seconds']:.1f} 秒，测试重放 {r['seconds']:.1f} 秒。不含骨干计算。重复使用原测试画，属于追加分析。"]
    put(O/'round40'/'在线加模型.md','\n'.join(out)+'\n')
    print('verified all visible prefixes',len(base))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'stream40')
    report()
