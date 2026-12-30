"""Reconstruct every prefix decision separately from the L40S evaluation."""
from progress36_sync import *
R=O/'round44';C=O/'contrast44'
names=dict(six='六组平均',three='时间组三组平均',raw='直接放大差异',agree='一致方向',placebo='打乱位置',monotone='原整体保护')
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'contrast44')
    plan=read(C/'plan.json')
    lines=['# 相邻两笔的训练信号，能否留在一张网络里？','',
    '所有候选都是 ImageNet 初始化后用课程原画训练的 ResNet-50。每组从同一灰度检查点出发，用相同笔对续训三轮。时间组包括保护领先幅度、只保护上一笔正确且不限幅、分开跟踪竞争类别。对照组按每个模型自己在该批会触发的数量，分别随机选图、选边界附近、选当前最难。','',
    '普通做法是平均六组参数，或只平均时间组三组。后续各组都从时间组均值出发。直接放大差异时，加上时间组与对照组均值之差的一半。一致方向组要求三种时间方法该参数都高于三个对照，或都低于三个对照，才加这一项。打乱位置组在每个张量内重新分配掩码，保留数量和改动的总平方和。三种改动的批归一化运行统计都取时间组均值。推断始终只运行一个网络。','',
    '验证按完整图准确率加置信度停止准确率选型。所有验证完成后才评测新组合。相邻改错与纠错只对两笔及以上的画计分，各画等权。旧整体保护仅作匹配对照。']
    tables={'val':{},'test':{}};ids={}
    if (C/'inputs.json').exists():
        inp=read(C/'inputs.json')
        for k,h in inp.items():
            path=O/('progress36' if k=='monotone' else 'protect41' if k in ('correct','rivals') else 'select42')/k
            if (path/'model.pt').exists():assert digest(path/'model.pt')==h
    seen={}
    for k in names:
        root=(D if k=='monotone' else C)/k
        if not (root/'frozen.json').exists():continue
        cfg=read(root/'frozen.json')
        assert digest(root/'model.pt')==cfg['sha256']
        if k in ('agree','placebo'):seen[k]=cfg['mask']
        for split in ('val','test'):
            if split=='test' and not (root/'results.json').exists():continue
            i,z=replay(root,split,cfg)
            assert np.array_equal(i,ids.setdefault(split,i))
            tables[split][k]=z
    assert not np.intersect1d(ids['test'],ids['val']).size
    if len(seen)==2:
        assert np.allclose(seen['agree'],seen['placebo'],rtol=1e-5)
        n,total,d,base=seen['agree']
        lines+=['',f"约 {100*n/total:.2f}% 的可训练参数满足一致方向。保留的增量平方和占未筛选增量的 {100*d/base:.2f}%。"]
    if (C/'frozen.json').exists():
        best=read(C/'frozen.json')['selected']
        assert best==max(names,key=lambda k:sum(tables['val'][k][a].mean() for a in ('full','policy')))
        lines+=['','验证选中'+names[best]+'。']
    for split,title in [('val','验证'),('test','测试')]:
        lines+=['','## '+title,'','组合|完整图 %|最多三笔 %|固定实际笔数|置信度 %|平均笔数|相邻改错 %|相邻纠错 %','---|---|---|---|---|---|---|---']
        for k,z in tables[split].items():
            lines.append(f"{names[k]}|{100*z['full'].mean():.3f}|{100*z['fixed'].mean():.3f}|{z['fixed_cost'].mean():.5f}|{100*z['policy'].mean():.3f}|{z['policy_cost'].mean():.5f}|{100*z['loss'].mean():.3f}|{100*z['gain'].mean():.3f}")
    lines+=['','## 测试配对差与近似 95% 区间','',
        '比较（百分点）|完整图|最多三笔|置信度停止|相邻改错|相邻纠错','---|---|---|---|---|---']
    te=tables['test']
    for x,y in [('six','monotone'),('three','monotone'),('three','six'),('raw','three'),('agree','three'),('agree','placebo'),('agree','raw')]:
        if x in te and y in te:lines.append(names[x]+' 减 '+names[y]+'|'+'|'.join(interval(te[x][j],te[y][j]) for j in ('full','fixed','policy','loss','gain')))
    put(R/'时间组与对照组.md','\n'.join(lines)+'\n')
    print('validated',list(tables['val']),'tested',list(te))
if __name__=='__main__':main()
