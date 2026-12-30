"""Reconstruct all 36 stopping rules and compare only within a common cache."""
from sync39 import *
D=O/'round42'
TAGS=['calibration','validation','clean','third','second','4','12']
def audit(name):
    f,res=verified(name);out={}
    for tag in TAGS:
        z=dict(np.load(O/name/(tag+'.npz')))
        if tag in TAGS[:5]:
            with np.load(O/'retain38'/(tag+'.npz')) as ref:
                for key in ('ids','n','y','latest'):assert np.array_equal(ref[key],z[key])
        ids,n,y,l=(z[k] for k in ('ids','n','y','latest'))
        start=n.cumsum()-n
        vals=f[tag] if tag in TAGS[:2] else res['stats'][tag]
        group=1 if tag in ('calibration','clean') else 9
        assert np.all(ids.reshape(-1,group)==ids[::group,None]) and len(set(ids))==len(ids)//group
        assert (n.reshape(-1,group)==n[::group,None]).all()
        if tag in ('4','12'):
            with np.load(O/'amp35'/(tag+'_decisions.npz')) as ref:
                assert np.array_equal(ref['ids'],ids)
                assert np.array_equal(ref['quarter_full'],l[start+n-1])
                assert np.array_equal(ref['quarter_fixed'],l[start+np.minimum(n,3)-1])
        if name=='prior42':
            with np.load(O/'joint42'/(tag+'.npz')) as ref:
                for key in ('ids','n','y','latest'):assert np.array_equal(ref[key],z[key])
                for k in ('one','harm','shuffle'):assert np.array_equal(z['global_'+k+'_t'],ref[('one' if k=='one' else 'one_'+k)+'_t'])
        if tag in TAGS[:5]:
            with np.load(O/'retain38'/(tag+'.npz')) as ref:
                for key in ['global_wait','global_paired']:z['old_'+key+'_t']=ref[key+'_t']
        tab={}
        for k in list(vals)+['fixed','full']+(['old_global_wait','old_global_paired'] if tag in TAGS[:5] else []):
            t=n if k=='full' else np.minimum(n,3) if k=='fixed' else z[k+'_t']
            assert ((t>=1)&(t<=n)).all()
            pred=l[start+t-1];ok=pred==y
            if k in vals:
                assert abs(ok.mean()-vals[k]['acc'])<1e-9 and abs(t.mean()-vals[k]['steps'])<1e-9
            ok=ok.reshape(-1,group);t=t.reshape(-1,group)
            row=dict(hit=ok[:,0],steps=t[:,0],ids=ids[::group],y=y[::group],p=pred.reshape(-1,group),t=t)
            if group==9:
                early=~ok[:,1:]&(t[:,1:]<t[:,:1])
                row.update(robust=ok.all(1),edited=ok[:,1:].mean(1),spent=t[:,1:].mean(1),early=early.any(1),bad=early)
                if k in vals:
                    assert row['robust'].sum()==vals[k]['robust']
                    assert abs(row['early'][row['hit']].mean()-vals[k]['early'])<1e-8
            tab[k]=row
        out[tag]=tab
    assert not np.intersect1d(out['third']['fixed']['ids'],out['second']['fixed']['ids']).size
    assert np.array_equal(out['4']['fixed']['ids'],out['12']['fixed']['ids'])
    return out,f,res
def pct(x):return f'{100*x.mean():.3f}'
def diff(d,k,ref):
    a,b=d[k],d[ref]
    keep=a['hit']&b['hit']
    return f"{k} 减 {ref}|{interval(a['robust'],b['robust'])}|{interval(a['edited'],b['edited'])}|{len(keep.nonzero()[0])}|{interval(a['early'][keep],b['early'][keep])}|{(a['spent']-b['spent']).mean():+.4f}"
def describe(data,keys):
    lines=['方法|原图准确率 %|原图笔数|改后准确率 %|改后笔数|九版全对 %|原图答对后有提前错 %','---|---|---|---|---|---|---']
    for k in keys:
        a=data[k];lines.append(f"{k}|{pct(a['hit'])}|{a['steps'].mean():.4f}|{pct(a['edited'])}|{a['spent'].mean():.4f}|{pct(a['robust'])}|{pct(a['early'][a['hit']])}")
    return lines
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec as l
        for name in ('joint42','prior42'):collect(l,name)
    j,f,r=audit('joint42');p,g,u=audit('prior42')
    print(f['choice'],g['choice'],f['seconds'],r['seconds'],g['seconds'],u['seconds'])
    lines=['# 真的需要每张画的提前误判标签吗？','',
    '两个从零训练的分类器按坐标 Transformer 75%、图像 ResNet-18 25% 合并前五名。所有方法逐笔给出的类别完全相同，只有交卷时间能变。此处不使用 25 路在线分类器或 23 路终图专家。','',
    '在课程验证集内按原画拆为 69,000 张学习等待，6,900 张生成风险训练对，24,150 张调停止阈值，3,450 张检查更改后的效果。各组原画互斥。测试集已在历轮使用，结果属于探索性复核。两个阶段各自先冻结再测试，第二阶段受第一阶段观察启发。','',
    'one 预测下一笔答对与否相对当前的变化。extra 多训练五轮。soft 用相同的五轮，将交卷概率乘以此前未交卷概率，对整个轨迹的错误与每笔 0.075 成本求期望。future 用另一半训练画拟合的策略模拟多看几笔。推断都使用固定阈值，最后一笔强制作答。三次初始化取分数平均。旧版 old_global_wait、old_global_paired 分别是原等待、原风险等待。','',
    'harm 在原图答对的情况下，标记改图目前答错且比原先交卷更早的前缀。shuffle 只在相同真类、相同笔次、当前已错的训练前缀内打乱该标记。两者均附带预测当前是否出错。停止分数为负等待收益减风险，再除以二。推断不输入原图、真类、总笔数或后续笔画。','',
    '第二阶段以组内平均替代逐张标签。constant、class、time、classTime 分别按总体、真类、当前笔次、两者联合估计错例中提前错的比例，乘以当前是否错误作为训练目标。lookup 在推断时直接将当前错误概率乘以逐笔比例，十笔及以上置零。','',
    '每张画首笔最多八个连续点，每个坐标随机偏移正负指定幅度。每幅原图及八个版本对所有方法完全一致。九版全对是九次都正确的原画比例。提前错要求至少一个版本更早交卷且答错。单列用自身原图答对者，配对差改用双方原图都答对者。差的区间用逐原画配对正态近似 95%，不包含训练波动，未作多重校正。','',
    f"训练风险样本共 {f['meta']['rows']:,} 个前缀，当下出错 {f['meta']['wrong']:,} 个，其中提前错 {f['meta']['harm']:,} 个。前五笔各自错例中符合这个定义的比例依次为 "+'、'.join(f'{100*x:.2f}%' for x in g['rates']['time'][1:6])+'。','',
    f"验证先选干净策略 {f['core']}。在干净校准准确率下降至多 0.25 点、改图准确率下降至多 0.50 点、九版平均笔数增加至多 0.03 的候选中，按九版全对数选出 {f['choice']} 和 {g['choice']}。阈值以干净校准集最多三笔的实际均值为参照。",'',
    '## 干净测试集 103,500 张','',
    '方法|验证校准准确率 %|验证九版全对 %|测试准确率 %|平均笔数|相对新单步的百分点差','---|---|---|---|---|---']
    for data,keys in [(j,['full','fixed','old_global_wait','old_global_paired']+list(f['thresholds'])),(p,[k for k in g['calibration'] if k.startswith('global_')][3:])]:
        for k in keys:
            a=data['clean'][k]
            lines.append(f"{k}|{pct(data['calibration'][k]['hit'])}|{pct(data['validation'][k]['robust'])}|{pct(a['hit'])}|{a['steps'].mean():.5f}|{interval(a['hit'],j['clean']['one']['hit'])}")
    lines+=['','global 仅对齐干净平均笔数。cost 在干净校准集按前六笔逐笔对齐单步等待仍未交卷的人数。shift 改用编辑验证集对齐相同曲线，两者均把阈值冻结后再逐图测试。三者的实际笔数仍可不同。正负 4 与 12 是同一批原画的独立缓存，不能把它们算成两个独立样本。']
    for tag,title in [('third','第三组 ±8'),('second','第二组 ±8'),('4','±4'),('12','±12')]:
        lines+=['','## '+title,'']
        if tag in ('second','third'):lines+=describe(j[tag],['old_global_wait','old_global_paired']+list(f['thresholds']))+['']
        lines+=describe(p[tag],list(g['calibration']))+['','比较|九版全对差|改图准确率差|共同答对数|提前错差|改图笔数差','---|---|---|---|---|---']
        for x,y in [('soft','extra'),('future','one'),('future_harm','one_harm'),('one_harm','one'),('one_shuffle','one'),('one_shuffle','one_harm')]:
            lines.append(diff(j[tag],x,y))
        if tag in ('third','second'):lines.append(diff(j[tag],'one_shuffle','old_global_paired'))
        for mode in ('global_','cost_','shift_'):
            for x,y in [('time','constant'),('classTime','time'),('shuffle','classTime'),('shuffle','harm'),('time','harm'),('lookup','time')]:
                lines.append(diff(p[tag],mode+x,mode+y))
    lines+=['','## 同一张画的反例','',
    '从第三组按缓存顺序各取前三个。两种策略在原图上都正确，改图后只有一个策略更早且错。类别编号从 0 开始。','',
    '原画 ID|真类|版本|逐图监督原图笔数|逐图监督改图笔数与类别|打乱原图笔数|打乱改图笔数与类别','---|---|---|---|---|---|---']
    a=j['third']['one_harm'];b=j['third']['one_shuffle']
    for x,y in [(a,b),(b,a)]:
        for i in np.flatnonzero(x['hit']&y['hit']&x['early']&~y['early'])[:3]:
            k=1+np.flatnonzero(x['bad'][i])[0]
            lines.append(f"{a['ids'][i]}|{a['y'][i]}|{k}|{a['t'][i,0]}|{a['t'][i,k]} 笔答 {a['p'][i,k]}|{b['t'][i,0]}|{b['t'][i,k]} 笔答 {b['p'][i,k]}")
    lines+=['',f"在 L40S 主机的两个 CPU 线程上复用逐笔缓存。第一阶段训练与验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。第二阶段分别 {g['seconds']:.1f} 和 {u['seconds']:.1f} 秒。不含原分类器成本。已逐文件校验，逐图重算全部策略。"]
    put(D/'提前错误监督.md','\n'.join(lines)+'\n')
if __name__=='__main__':main()
