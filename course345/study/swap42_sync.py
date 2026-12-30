"""Audit transfer of a validation stopping schedule across risk models."""
from joint42_sync import *
def report():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'swap42')
    d,f,r=audit('swap42')
    assert f['sha']==read(O/'prior42'/'frozen.json')['sha']
    for tag in TAGS:
        with np.load(O/'prior42'/(tag+'.npz')) as ref:
            assert np.array_equal(ref['global_shuffle_t'],d[tag]['ref']['t'].ravel())
    keys=list(f['calibration'])
    lines=['# 同样的交卷节奏，交给谁来判断？','',
    '把第一阶段打乱标签的策略作为参照，记下它在干净校准集每一笔还有多少人没交卷。沿用这个人数给其他策略逐笔定阈值，最多校准到第十笔。测试逐图独立运行，不知道总笔数和其他人的打分。若更换判断依据仍能改善，才有理由把收益归于它能辨别哪些画值得再等。','',
    'ref 是第一阶段打乱监督，same 对同样的分数重新逐笔调阈值，plain 只用下一笔价值，real 保留每张画的提前错标签，weak 和 strong 将该项权重改为一半和一点五倍，mix 等权平均真实与打乱监督的风险。time 用笔次内的风险占比训练，lookup 将预测当前答错的概率乘以该笔次的占比。','',
    '主比较为 real、plain 相对于 ref。补充验证在干净准确率和扰动平均准确率各下降至多 0.1 点、干净校准平均差小于 0.004 笔及扰动验证多看至多 0.03 笔的条件下，优先选择九版全对数最多的方案。验证选中 '+f['choice']+'。该后续实验沿用前两阶段样本，属于探索性复核。','',
    '方法|校准集前七笔各自交卷数量|验证九版全对数|干净测试 %|干净测试平均笔数|相对 ref 的百分点差','---|---|---|---|---|---']
    for k in keys:
        a=d['clean'][k]
        counts=f['calibration'][k]['exit_counts'][1:8]
        lines.append(f"{k}|{' / '.join(map(str,counts))}|{f['validation'][k]['robust']}|{pct(a['hit'])}|{a['steps'].mean():.5f}|{interval(a['hit'],d['clean']['ref']['hit'])}")
    for tag,title in [('third','第三组 ±8'),('second','第二组 ±8'),('4','±4'),('12','±12')]:
        lines+=['','## '+title,'']+describe(d[tag],keys)+['','比较|九版全对差|改图准确率差|共同答对数|提前错差|改图笔数差','---|---|---|---|---|---']
        for k in keys[1:]:lines.append(diff(d[tag],k,'ref'))
        for k in ['real','lookup']:lines.append(diff(d[tag],k,'plain'))
        lines+=['','方法|改后早于各自原图 %|8 版全错 %|8 版仅错 1 次 %|8 版有错的原画中平均错几版','---|---|---|---|---']
        for k in keys:
            a=d[tag][k];errors=(a['p'][:,1:]!=a['y'][:,None]).sum(1)
            lines.append(f"{k}|{pct(a['t'][:,1:]<a['t'][:,:1])}|{pct(errors==8)}|{pct(errors==1)}|{errors[errors>0].mean():.3f}")
    lines+=['','## 怎么解读','',
        '在前七笔交卷人数完全相同的干净校准集上，换掉每一笔的判断依据。±8 的两批测试画里，逐画风险相对只看等待价值，九版全对分别提高 1.02、1.51 个百分点，改图平均准确率均提高 0.31 点，共同原画答对时提前错分别减少 2.78、2.96 点。改图多看 0.0078、0.0021 笔。干净测试准确率则从 67.117% 降到 66.985%。','',
        '但保留同类同笔次的风险率，打乱每张错图的具体标签后，真实标签相对打乱的九版全对差分别为 −0.02、+0.28 点。两批方向不一致。答案取决于比较对象。风险信息比只学等待更有用，现有证据不足以说明必须知道哪一张图会提前错。简单查表也保留部分收益。','',
        '验证选中的查表方案在两批上都没有超过参照。逐画监督也有代价，保留原方案作为对照。']
    lines+=['',f"全程复用冻结的分类模型和风险权重。校准与验证用时 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。差为百分点及近似配对 95% 区间，按原画计算，未作多重校正。提前错取共同答对分母。"]
    put(D/'交卷节奏.md','\n'.join(lines)+'\n')
if __name__=='__main__':report()
