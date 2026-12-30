"""Independent replay, ID and fold checks, paired comparisons for option39."""
from sync39 import *
D=O/'option39'
names=dict(one='只多一笔',adjust='改口后多一笔',fixed='固定多看三笔',guide='按置信度续看',uncorrected='续看用旧答案',ratio='续看总收益除总成本',ratio_raw='续看旧答案总收益除总成本')
def inputs(tag):
    with np.load(O/'retain38'/(tag+'.npz')) as z:d=dict(z)
    with np.load(D/(tag+'.npz')) as z:v=dict(z)
    assert np.array_equal(v['ids'],d['ids'])
    k=1 if tag in ('clean','calibration') else 9
    assert (d['ids'].reshape(-1,k)==d['ids'][::k,None]).all()
    return d,v,k
def label(key):
    split,name=key.split('_',1)
    return ('分笔 · ' if split=='time' else '统一 · ')+names[name]
def replay(d,v,k,rule):
    n=d['n'];i=n.cumsum()-n;row=np.arange(n.sum())
    score=v[rule['tag']];assert np.isfinite(score).all() and (abs(score)<=1.00001).all()
    q=np.array(rule['time']+[rule['default']],dtype='f')
    hit=score>=q[(row-np.repeat(i,n)).clip(max=len(q)-1)]
    hit[n.cumsum()-1]=True
    return np.minimum.reduceat(np.where(hit,row,len(row)),i)-i+1
def report():
    f,res=verified('option39')
    with np.load(D/'folds.npz') as z:
        ids=z['ids'];owner=z['owners'];chosen=z['chosen'];lab=z['label']
        assert np.unique(ids).size==75900 and np.array_equal(ids[np.searchsorted(ids,owner)],owner)
        assert np.array_equal(z['fold'],np.random.default_rng(3939).permutation(len(ids))%3)
        fold=z['fold'][np.searchsorted(ids,owner)]
        for i,rec in enumerate(f['folds']):
            m=fold==i;u=chosen&m
            assert [m.sum(),u.sum(),(u&(lab==2)).sum(),(u&(lab==0)).sum()]==rec
    assert all(sum(v)==489650 for v in f['targets'].values())
    assert f['audit'][-1]<1e-5
    assert f['winner']==max([k for k in f['cal'] if k.startswith('global_') and abs(f['cal'][k][1]-f['cal']['global_one'][1])<=.005*24150],key=lambda k:f['cal'][k][0])
    out=['# 把保留上笔答案的机会算进等待价值','',
         '最终回答规则不变。每组都允许交卷时改回上笔。训练等待网络时，第一种用原先首选是否正确做标签，第二种先用折外预测模拟改口，再看下一笔会不会纠错。固定多看三笔是训练时的目标跨度，上限受画完约束。续看指训练时先多看一笔，若最高分还不到 0.45 就继续，最多多看三笔。部署时每笔仍重新决定。','',
         '所有等待网络都预测九种可能，即改善、不变、变差和所花一至三笔的组合。默认算每种情况的单位笔数收益再求平均，另比较预期收益除以预期成本。续看旧答案表示只有训练标签按原分类器算，测试仍允许改口。只看可见前缀，未读入未来类别、剩余长度或原图标记。','',
         '用 69,000 张干净画和另 6,900 张的八个编辑版训练。所有同源画在一折，轮流留出一折，折外网络给训练前缀选答案。每个方案三种子平均。另取 24,150 张干净画校准停止阈值，使平均笔数接近最多三笔。统一阈值在与单笔策略相差不超过 0.005 笔的方案中按验证正确数选中「'+label(f['winner'])+'」。分笔对照只用验证集匹配每笔留存数，冻结后测试不一定精确等成本。','',
         f"截短 {f['audit'][1]} 张验证画并改动标签和编号后，{f['audit'][0]} 个前缀的答案相同，等待分数最大差 {f['audit'][2]:.2g}。仅覆盖缓存分数后的模型。区间按原画配对，八个版本先逐画平均。"]
    seen=set()
    for tag,title in [('calibration','干净验证'),('validation','扰动验证'),('clean','干净测试'),('third','第三组扰动'),('second','第二组扰动')]:
        d,v,k=inputs(tag)
        n=d['n'];start=n.cumsum()-n;y=d['y'];j=int(k==9)
        assert not np.intersect1d(ids,d['ids']).size
        if tag in ('second','third'):
            assert seen.isdisjoint(d['ids'].tolist());seen.update(d['ids'].tolist())
        metric=f['cal'] if tag=='calibration' else f['ed'] if tag=='validation' else res['stats'][tag]
        if j:
            with np.load(O/'blend35/clean'/(tag+'.npz')) as z:
                assert np.array_equal(d['ids'],z['ids'])
                mask=(z['point_wait_p']==y)[::k];ref=z['point_wait_t'][::k,None]
        panel=lambda x:x.reshape(-1,k)[:,j:]
        out+=['','## '+title,'','训练目标|平均笔数|原答案 %|可改口 %|九版全对 %|提前错 %','---|---|---|---|---|---']
        scores={};times={}
        for key,rule in f['policies'].items():
            t=replay(d,v,k,rule);assert np.array_equal(t,v[key+'_t'])
            idx=start+t-1;orig=d['latest'][idx]==y;hit=d['cross'][idx]==y
            assert [hit.sum(),t.sum()]==metric[key]
            scores[key]=panel(hit).mean(1);times[key]=panel(t).mean(1)
            more='—|—'
            if j:
                early=((~panel(hit))&(panel(t)<ref)).any(1)[mask]
                more=f'{100*hit.reshape(-1,k).all(1).mean():.3f}|{100*early.mean():.3f}'
            out.append(f'{label(key)}|{times[key].mean():.5f}|{100*panel(orig).mean():.3f}|{100*scores[key].mean():.3f}|{more}')
        out+=['','对照|准确率差（百分点）[95%]|平均笔数差','---|---|---']
        for left,right in [(f['winner'],'global_one'),('global_adjust','global_one'),('global_ratio','global_guide'),('global_guide','global_uncorrected'),('global_ratio','global_ratio_raw'),('time_ratio_raw','time_one')]:
            out.append(f'{label(left)} 减 {label(right)}|{interval(scores[left],scores[right])}|{(times[left]-times[right]).mean():+.5f}')
        if j:out+=['',f'提前错按旧坐标普通等待答对的 {mask.sum():,} 张原画统计。任一版本更早且错即计一张。']
    out+=['',f"训练和校准 {f['seconds']:.1f} 秒，测试回放 {res['seconds']:.1f} 秒。复用缓存和既有测试集，未计入原分类器成本。"]
    put(O/'round39'/'改口与等待.md','\n'.join(out)+'\n')
    print('rollout verified',len(seen))
if __name__=='__main__':report()
