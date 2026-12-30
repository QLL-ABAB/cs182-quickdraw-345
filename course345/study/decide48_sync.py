"""Audit confidence routing, then condition on observed length for offline diagnosis."""
from vote48_sync import *
def exchange(d,t,k):
    n=d['n'].astype(int);y=d['y'].astype(int)
    start=n.cumsum()-n;step=np.arange(n.sum())-np.repeat(start,n)+1
    hits=[(d[q]==np.repeat(y,n)).astype(float) for q in ('old','other')]
    b=t.shape[1];actual=[a[start[:,None]+t-1].mean(1) for a in hits]
    rows=[]
    def row(what,m,cur):
        rows.append(f"{k}|{what}|{m}|{100*cur[0]:.4f}|{100*cur[1]:.4f}|{100*(cur[1]-cur[0]):+.4f}")
    row('实际交卷',len(n),[x.mean() for x in actual])
    for name,group in [('总笔数相同',n),('总笔数及真类都相同',n*345+y)]:
        _,g=np.unique(group,return_inverse=True)
        count=np.bincount(g);width=int(n.max())+1
        j=g[:,None]*width+t.astype(int)
        table=np.bincount(j.ravel(),minlength=len(count)*width).reshape(-1,width)
        mask=np.repeat(g,n)
        weight=table[mask,step]/(count[mask]*b)
        assert np.allclose(np.add.reduceat(weight,start),1.)
        assert np.allclose(np.bincount(step,weights=weight,minlength=width),np.bincount(t.ravel(),minlength=width)/b)
        row(name,int((count[g]>1).sum()),[np.dot(weight,x)/len(n) for x in hits])
    for name,sel in [('交卷时仍有下一笔',t<n[:,None]),('交卷时恰好画完',t==n[:,None])]:
        row(name,int(sel.sum()),[a[start[:,None]+t-1][sel].mean() for a in hits])
    return rows
def main():
    D,f,res=sync('decide48')
    assert digest(D/'model.pt')==f['model'] and f['route']==digest(Path(__file__).with_name('route48.py'))
    rows=['# 只在模型意见不同时改答案，能挽回多少？','',
      '原 25 路与新 39 路逐笔预测不一致时，用每类另外 80 张画训练一个小网络。三种标签为原答案对、新答案对、都错，样本数分别为 '+str(f['meta']['counts'])+'。按新答案正确概率减原答案正确概率决定是否换答案。三种初始化的输出平均。网络两层隐藏层 48、16，12 轮，批量 512。','',
      'confidence 看当前笔次、两组第一名概率与前两名差。whole 加入两组对两个候选的支持和上一笔变化。prior 还给训练集中同类画到这一笔及在这里结束的频率，shuffled 交换类别与统计表的对应。任何推断均看不到后续笔画或结束标记。','',
      '保留每张画原来的交卷时刻。校准集按三次交卷种子准确率平均选阈值和方法。阈值 1 等于保留原答案。改对、改错次数为三次种子合计，每张图可能出现三次。区间先按原画平均后做配对，未校正多重比较。','',
      '档位|方法|阈值|验证 %|测试 %|平均笔数|改对次数|新增错次数|测试差（点）','---|---|---|---|---|---|---|---|---']
    diag=[];cases=[]
    for split,record in [('cal',f),('test',res)]:
        file=D/(split+'.npz')
        assert digest(file)==record['digest']
        d=dict(np.load(file))
        z=np.load(O/'roll43'/(split+'.npz'))
        with np.load(O/'vote48'/(split+'.npz')) as raw:
            for name in ('ids','n','y','old'):assert np.array_equal(raw[name],d[name])
            assert np.array_equal(d['other'],raw['base39'][:,0])
        assert np.array_equal(np.flatnonzero(d['old']!=d['other']),d['idx'])
        start=d['n'].cumsum()-d['n'];y=d['y'][:,None]
        for k in ('2','3','5'):
            t=np.stack([z[f'future_{s}_{k}'] for s in (42,73,91)],1)
            at=start[:,None]+t-1
            a=d['old'][at]==y;valid={}
            for name,settings in record['stats'][k].items():
                for level,correct in settings.items():
                    p=d['old'].copy()
                    if name!='old':
                        loc=d['idx'][d[name]>float(level)]
                        p[loc]=d['other'][loc]
                    b=p[at]==y
                    assert b.sum()==correct
                threshold=f['weights'][k][name]
                if split=='cal':
                    assert threshold==float(max(settings,key=settings.get))
                    valid[name]=max(settings.values())
                else:
                    assert len(settings)==1 and float(level)==threshold
                    mark='（验证选中）' if name==f['selected'][k] else ''
                    va=max(f['stats'][k][name].values())/72450
                    rows.append(f"{k}|{name}{mark}|{threshold}|{100*va:.4f}|{100*b.mean():.4f}|{t.mean():.5f}|{(~a&b).sum()}|{(a&~b).sum()}|{interval(b.mean(1),a.mean(1))}")
                    if mark and k=='3':
                        for choice in ((~a&b),(a&~b)):
                            for i in np.flatnonzero(choice[:,0])[:3]:
                                j=at[i,0]
                                cases.append(f"{d['ids'][i]}|{d['y'][i]}|{t[i,0]}|{d['old'][j]}|{p[j]}")
            if split=='cal':assert f['selected'][k]==max(valid,key=valid.get)
            if k=='3':diag+=exchange(d,t,split)
        z.close()
    rows+=['','## 为什么新模型分笔看更准，交卷时却更差？','',
      '以下只对比原分类器与直接换成 39 路，未用上面的改答案模型。先按实际分配观察，再把停止时刻在同样长的画之间互换，计算所有随机排列的平均结果。第二种分组还要求同一真实类别。每组总笔数与每个时刻交卷人数严格不变。诊断用到了真实长度与真类，不能作为在线策略。','',
      '实际交卷行是原画数。两种互换行列出组内可交换的原画数，单例保留不变且计入整体准确率。最后两行是三个种子合计交卷次数。','',
      '划分|条件|数量|原模型 %|39 路 %|差（点）','---|---|---|---|---|---']+diag+['',
      '## 三笔档验证选中方案的正反例','',
      '第一个交卷种子，按原文件顺序各取三个。类别从 0 开始编号。','',
      '原画 ID|真类|交卷笔次|原答案|新答案','---|---|---|---|---']+cases+['',
      f"CPU 两线程，训练和验证 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。未计上游推断。"]
    put(R/'发生分歧时的交卷选择.md','\n'.join(rows)+'\n')
    print('\n'.join(r for r in rows if '验证选中）' in r or r.startswith(('test|','cal|'))))
if __name__=='__main__':main()
