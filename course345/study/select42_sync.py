"""Verify same-prefix provenance and model-specific matched active counts."""
from progress36_sync import *
C=O/'select42';T=O/'round42'
arms=dict(ce='仅分类',monotone='上一笔领先下降',random='随机',near='最接近决策边界',hard='当前最难')
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'select42')
    plan=read(C/'plan.json')
    assert plan['source']==digest(Path(__file__).with_name('progress36.py'))
    out=['# 是前后笔的关系有用，还是多给一部分样本训练信号就行？','',
    'ImageNet 初始化的 ResNet-50 已经在课程训练画上学过。五组从同一个灰度检查点继续训练三轮。每次同一张画给出相邻两笔图像，分类之外，当真类相对最强错误类的领先缩小时，旧方法额外提高当前真类分数、压低错误类分数。','',
    '新实验逐批算出本模型会触发多少次，给同样数量的可比较前缀施加相同强度的梯度。分别随机选、挑正确类和最强错误类最接近的画、挑正确类落后最多的画。各组模型会逐渐不同，实际触发总量也可能不同。附加项的数值没有横向意义。只比较冻结后的预测。','',
    '组别|完成轮数|不含回放的训练秒数|有效笔对|触发数|与本模型原触发重合 %|选中时已答对 %','---|---|---|---|---|---|---']
    base=read(D/'ce'/'config.json');hist=read(D/'ce'/'history.json')
    records={'val':{},'test':{}};ids={}
    for k,label in arms.items():
        root=(D if k in plan['old'] else C)/k
        if not (root/'config.json').exists():continue
        cfg=read(root/'config.json');cfg['tag']='ce';assert cfg==base
        history=read(root/'history.json') if (root/'history.json').exists() else []
        counts=[]
        for j,row in enumerate(history):
            assert row['signature']==hist[j]['signature'] and row['n']==483000
            if k in plan['arms']:
                c=read(root/('count%d.json'%(j+1)))
                assert 0<=c['overlap']<=c['selected']==c['active']<=c['real']<=483000
                counts.append(c)
        line=f"{label}|{len(history)}/3|{sum(x['seconds'] for x in history):.1f}"
        if counts:
            total=lambda key:sum(c[key] for c in counts)
            line+=f"|{total('real')}|{total('active')}|{100*total('overlap')/total('active'):.2f}|{100*total('after_correct')/total('active'):.2f}"
        else:line+='|—|—|—|—'
        out.append(line)
        if not (root/'frozen.json').exists():continue
        conf=read(root/'frozen.json');assert conf['sha256']==digest(root/'model.pt')
        for tag in ('val','test'):
            if tag=='test' and not (root/'results.json').exists():continue
            i,z=replay(root,tag,conf)
            assert np.array_equal(ids.setdefault(tag,i),i)
            records[tag][k]=z
    assert not np.intersect1d(ids['val'],ids['test']).size
    if (C/'frozen.json').exists():
        pick=read(C/'frozen.json')['selected']
        assert pick==max(arms,key=lambda k:sum(records['val'][k][s].mean() for s in ('full','policy')))
        out+=['','按验证完整图与置信度策略准确率之和选中'+arms[pick]+'。']
    for tag,title in [('val','验证'),('test','测试')]:
        out+=['','## '+title,'','组别|完整图 %|最多三笔 %|置信度停止 %|平均笔数|相邻改错 %|相邻纠错 %','---|---|---|---|---|---|---']
        for k,z in records[tag].items():
            out.append(f"{arms[k]}|{100*z['full'].mean():.3f}|{100*z['fixed'].mean():.3f}|{100*z['policy'].mean():.3f}|{z['policy_cost'].mean():.5f}|{100*z['loss'].mean():.3f}|{100*z['gain'].mean():.3f}")
    out+=['','## 配对差与近似 95% 区间','',
    '测试单位是原画。相邻改错与纠错先按画求平均，单笔画不参与。置信度策略在验证集校准到最多三笔的平均开销。','',
    '左减右（百分点）|完整图|最多三笔|置信度停止|改错|纠错','---|---|---|---|---|---']
    te=records['test']
    for k in plan['arms']:
        if k in te:out.append(arms['monotone']+' 减 '+arms[k]+'|'+'|'.join(interval(te['monotone'][a],te[k][a]) for a in ('full','fixed','policy','loss','gain')))
    put(T/'谁需要额外训练.md','\n'.join(out)+'\n')
    print('verified',list(te))
if __name__=='__main__':main()
