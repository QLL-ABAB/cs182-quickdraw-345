"""Reconstruct per-original paired effects from the recorded stopping times."""
from sync39 import *
from clock41b_sync import detail
D=O/'roll43';R=O/'round43'
names=dict(both='一步',future='上轮续看',cheap='低笔价',dear='高笔价',iter='再更新一次',mean='三价平均',unit='每张先除',ratio='分别预测再除',free='只算收益',two='固定再看两笔作标签')
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'roll43')
    f,res=verified('roll43')
    lines=['# 同样多看一笔，哪些画更值得等？','',
    '固定 25 路在线识别结果，包含通用图像预训练。学生课程训练集之外没有加入其他涂鸦。每类 300 张课程验证画按 150、80、70 划分，分别训练融合、拟合等待、标定阈值并选策略。每笔取当前和历史预测，模型隐藏层 96 与 48，训练 10 轮。三次初始化各自独立校准、逐图取结果均值。终笔强制答。','',
    '在等待训练画中按原画分两折。用另一折训练的一步模型，模拟当前至少多看一笔、之后由它决定等多久。记这段内增加的笔数为 T，交卷时答对与否减当前答对与否为 G，取值 −1、0 或 1。G、T 只在制作训练标签时可见。','',
    '- 上轮续看学 G − 0.075 × (T − 1)。低价和高价同时改变模拟停止和监督中的价格到 0.025、0.15。三价平均先平均三个标签。再更新一次用训练半折内改进过的模型为另一半生成目标。固定再看两笔仅用于标签，末笔提前结束时只多看一笔。','- 只算收益学 G。每张先除学 G/T。分别预测再除用两个回归头分别估计平均 G 和平均 T − 1，将后一项下限设为 0 再加 1，最后相除。比如两张画的收益与笔数为 (1,1)、(0,3)，先除再平均是 0.5，先平均再除是 0.25。部署时只使用预测值。','',
    '原始一步和上轮续看已逐时刻核对。固定笔数是观察上限，所有自主策略按干净验证集的实际平均笔数校准，单图可超出。误差超过 0.005 笔的策略档位排除选型。第一次严格校验在两笔档的每张先除、种子 91 失败，恢复已训练权重后保留失败记录，并将该格排除。测试前固定各档验证优胜者。','']
    results={}
    for tag in ['cal','test']:
        with np.load(D/(tag+'.npz')) as z:t=dict(z)
        with np.load(O/'clock41b'/(tag+'.npz')) as z:
            for k in ('ids','n','y','new'):assert np.array_equal(t[k],z[k])
            for k in t:
                if k.startswith(('future_','both_')):assert np.array_equal(t[k],z[k])
        if tag=='cal':val=t['ids']
        else:assert not np.intersect1d(val,t['ids']).size
        n=t['n'];y=t['y'];start=n.cumsum()-n
        dst=f['stats'] if tag=='cal' else res['stats']
        results[tag]={}
        for b in (2,3,5):
            eligible=[]
            for k in names:
                keys=[f'{k}_{s}_{b}' for s in f['seeds']]
                times=np.column_stack([t[key] for key in keys])
                assert ((times>=1)&(times<=n[:,None])).all()
                a=t['new'][start[:,None]+times-1]==y[:,None]
                assert np.array_equal(np.column_stack((a.sum(0),times.sum(0))),[dst[key] for key in keys])
                if abs(times.mean(0)-np.minimum(n,b).mean()).max()<.005:eligible.append(k)
                results[tag][b,k]=(a,times)
            if tag=='cal':
                assert set(eligible)==set(f['eligible'][str(b)])
                assert max(eligible,key=lambda k:results[tag][b,k][0].sum())==f['choices'][str(b)]
    full=t['new'][start+n-1]==y
    lines+=[f"在线分类器看到完整图时准确率 {100*full.mean():.4f}%，平均 {n.mean():.5f} 笔。以下差均相对上轮续看，区间按原画配对近似 95%，不含重新训练的不确定性。相同测试画在历轮使用，属于探索性复核。",'']
    te=results['test'];va=results['cal']
    for b in (3,2,5):
        ref,rt=te[b,'future'];pick=f['choices'][str(b)]
        fix=np.minimum(b,n);h=t['new'][start+fix-1]==y
        lines+=['',f'## 最多 {b} 笔为参照','',f"固定策略 {100*h.mean():.4f}%，实际平均 {fix.mean():.5f} 笔。",'',
              '方案|验证准确率 %|测试准确率 %|平均笔数|准确率差（百分点）|平均笔数差|改变交卷时间 %','---|---|---|---|---|---|---']
        for k,name in names.items():
            hit,tm=te[b,k]
            if k==pick:name+='（验证选中）'
            if k not in f['eligible'][str(b)]:name+='（校准失败）'
            lines.append(f"{name}|{100*va[b,k][0].mean():.4f}|{100*hit.mean():.4f}|{tm.mean():.5f}|{detail(hit.mean(1),ref.mean(1))}|{tm.mean()-rt.mean():+.5f}|{100*(tm!=rt).mean():.3f}")
        lines+=['','选中策略对上轮续看的逐种子差','',
         '种子|早点答净改对|晚点答净改对|总净改对|总笔数差|准确率差（百分点）','---|---|---|---|---|---']
        hit,tm=te[b,pick]
        for j,s in enumerate(f['seeds']):
            gain=hit[:,j].astype(int)-ref[:,j];dt=tm[:,j]-rt[:,j]
            lines.append(f"{s}|{gain[dt<0].sum()}|{gain[dt>0].sum()}|{gain.sum()}|{dt.sum()}|{detail(hit[:,j],ref[:,j])}")
    lines+=['','## 和上一轮各档验证选中的策略直接比较','',
       '原表统一用续看作参照，但上一轮两笔档选中只改标签，五笔档选中预测当前能否答对。以下固定每一笔的类别，分别比较各自预先选中的停止时刻。','',
       '笔数档|上轮策略|上轮验证 %|本轮验证 %|上轮测试 %|本轮测试 %|上轮平均笔数|本轮平均笔数|配对差与区间（百分点）|各次训练净改对','---|---|---|---|---|---|---|---|---|---']
    prev,oldres=verified('clock41b')
    with np.load(O/'clock41b/test.npz') as z:
        for b in (2,3,5):
            k=prev['choices'][str(b)];keys=[f'{k}_{seed}_{b}' for seed in prev['seeds']]
            ot=np.column_stack([z[key] for key in keys])
            hit=t['new'][start[:,None]+ot-1]==y[:,None]
            assert np.array_equal(np.column_stack([hit.sum(0),ot.sum(0)]),np.array([oldres['stats'][key][:2] for key in keys]))
            oldval=sum(prev['stats'][key][0] for key in keys)/(3*len(val))
            pick=f['choices'][str(b)];a,at=te[b,pick]
            lines.append(f"{b}|{k}|{100*oldval:.4f}|{100*va[b,pick][0].mean():.4f}|{100*hit.mean():.4f}|{100*a.mean():.4f}|{ot.mean():.5f}|{at.mean():.5f}|{detail(a.mean(1),hit.mean(1))}|{(a.sum(0)-hit.sum(0)).tolist()}")
    lines+=['','## 三笔档额外对照','']
    for x,y0 in [('iter','future'),('ratio','unit'),('ratio','free'),('mean','future'),('future','both')]:
        a,at=te[3,x];d,dt=te[3,y0]
        lines.append(f"- {names[x]} 减 {names[y0]}，{detail(a.mean(1),d.mean(1))} 个百分点，平均笔数差 {at.mean()-dt.mean():+.5f}。")
    lines+=['',f"复用逐笔缓存，两个 CPU 线程。初次训练开始至首次发现校准失败不到一分钟，未单独记录训练秒数。重新校准 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。"]
    put(R/'等待收益和笔数.md','\n'.join(lines)+'\n')
    print('verified',f['choices'])
if __name__=='__main__':main()
