"""Offline per-drawing audit and stress pairing with prior round's winners."""
from joint42_sync import *
R=O/'round43'
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec as l
        for name in ('rescue43','scale43'):collect(l,name)
    a,f,r=audit('rescue43');b,g,u=audit('scale43')
    assert f['sha']==g['sha']
    keys=list(f['calibration'])
    for tag in TAGS:
        with np.load(O/'swap42'/(tag+'.npz')) as z:
            for k,ref in [('harm','real'),('shuffle','ref'),('plain','plain')]:
                for d in (a,b):
                    assert np.array_equal(d[tag][k]['t'].ravel(),z[ref+'_t'])
    meta=f['meta']
    lines=['# 只保护那些能靠等待改对的错误，有用吗？','',
    '两个从零训练的专家给出类别，坐标 Transformer 75%、ResNet-18 25%，只合并各自前五名。所有停止规则在同一笔看到同样的分类结果。课程验证画拆分为学习等待 69,000、制作风险样本 6,900、设定阈值 24,150、验证改图 3,450，原画不重叠。每笔停下的人数在干净校准集按上一轮打乱标签组逐笔对齐，规则冻结后才测试。','',
    'plain 只学等待。harm 预测在原图本来答对的前提下，改图现在答错、且比原策略交卷更早的风险。shuffle 在同类、同笔次、当前有错的编辑前缀中打乱这个风险标签。新方案只保留以下一部分风险标签。','',
    '方法|训练时如何判断该错误可以挽回|保留数 / 40,887|占比 %|三次条件打乱实际改变的标签数','---|---|---|---|---']
    for k,note in [('next','再看一笔就对'),('resume','先再看一笔，之后遵循原等待策略，到交卷时答对'),('oldtime','一直看到原图交卷时刻才检查是否正确')]:
        count=meta['counts'][k]
        lines.append(f"{k}|{note}|{count}|{100*count/meta['eligible']:.2f}|"+' / '.join(map(str,meta['changed'][k])))
    lines+=['','带 shuf 的新对照只在同一类、同一笔次、已属于提前错的训练样本中打乱能否挽回，保证正例数相等。真类、后续笔和原图交卷点只用于训练标签及复核。部署只用当前及过去证据。网络预测当前答错和可挽回的提前错，停止时从负等待收益中扣除后一项。三次初始化取平均。','',
    '缩放实验只改变风险权重，乘以 40,887 除以各自的正例数，以控制正例减少造成的影响。它只校正训练总体比例，不能保证逐个样本的预测分布一致。','',
    '验证先限制相对 harm 的改图成本增加至多 0.02 笔，干净校准和改图准确率各下降不超过 0.1 点，校准平均差小于 0.004 笔。然后选九版全对数最多的策略。两个阶段均先冻结再评估。旧测试画已多次使用，结论属于探索性结果。','',
    '## 干净测试与验证选型','',
    '监督|方案|验证九版全对数|测试准确率 %|平均笔数|相对 harm 变化（百分点）','---|---|---|---|---|---']
    for name,d,cfg in [('原始',a,f),('缩放',b,g)]:
        for k in (keys+['fixed','full'] if name=='原始' else keys):
            t=d['clean'][k];pick='（验证选中）' if cfg['choice']==k else ''
            lines.append(f"{name}|{k}{pick}|{d['validation'][k]['robust'].sum()}|{pct(t['hit'])}|{t['steps'].mean():.5f}|{interval(t['hit'],a['clean']['harm']['hit'])}")
    lines+=['','每幅首笔最多 8 个相邻点，每个坐标偏移正负指定幅度，一原图八编辑，全部方案共用。九版全对按原画计算。提前错指至少一个版本答错且比原图更早。单列取自身原图答对者，差值取双方原图都正确者，近似 95% 区间按原画配对，未校正多重比较。±4、±12 使用同一批原画。']
    for tag,title in [('third','第三组 ±8'),('second','第二组 ±8'),('4','±4'),('12','±12')]:
        lines+=['','## '+title,'']
        for name,d in [('原始',a),('缩放',b)]:
            lines+=['','### '+name,'']+describe(d[tag],keys)+['','比较|九版全对差|改图准确率差|共同答对数|提前错差|改图笔数差','---|---|---|---|---|---']
            for k in ('next','resume','oldtime'):
                for ref in ('harm',k+'_shuf'):lines.append(diff(d[tag],k,ref))
    lines+=['','## 先看具体案例','',
    '从第三组取两个方向各三个，原图均答对，改图后一个策略更早且错，另一个改图答对。类别从零编号。','',
    '原画 ID|真类|编辑|harm 原图笔数|harm 编辑笔数与类别|resume 原图笔数|resume 编辑笔数与类别','---|---|---|---|---|---|---']
    a0=a['third']['harm'];b0=a['third']['resume']
    for x,y in [(a0,b0),(b0,a0)]:
        keep=x['bad']&(y['p'][:,1:]==y['y'][:,None])
        for i in np.flatnonzero(x['hit']&y['hit']&keep.any(1))[:3]:
            j=1+np.flatnonzero(keep[i])[0]
            lines.append(f"{x['ids'][i]}|{x['y'][i]}|{j}|{a0['t'][i,0]}|{a0['t'][i,j]} 笔答 {a0['p'][i,j]}|{b0['t'][i,0]}|{b0['t'][i,j]} 笔答 {b0['p'][i,j]}")
    lines+=['',f"在 L40S 主机复用缓存，用两个 CPU 线程。训练与验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒，重标定验证与测试共 {g['seconds']+u['seconds']:.1f} 秒。"]
    put(R/'能否挽回.md','\n'.join(lines)+'\n')
    print('verified',f['choice'],g['choice'])
if __name__=='__main__':main()
