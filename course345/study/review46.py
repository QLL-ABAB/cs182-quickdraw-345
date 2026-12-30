"""Audited full-only result and within-drawing event transitions."""
from finish46 import *
from audit32 import interval
def full():
    lock=read(D/'frozen.json');test=read(D/'results.json')
    assert lock['code']==digest(Path(__file__).with_name('finish46.py')) and test['frozen']==digest(D/'frozen.json')
    assert lock['winner']==min(ARMS,key=lambda k:min(lock['loss'][k]))
    title=dict(stroke='总笔数',endrate='此笔结束占比',points='总点数',first='第一笔点数占比',last='最后一笔点数占比',last_shuffle='打乱末笔',brief='一至两点短笔数',full='笔数、点数、末笔',full_first='笔数、点数、首笔',full_shuffle='笔数、点数、打乱末笔')
    lines=['# 画完后，各类常见的收笔方式能否帮助判断？','',
        '只在收到画完信号后处理。参照是含 ImageNet 初始化专家的原 23 路组合加第 40 轮已锁定的新旧差分。只重排前两名。483,000 张课程训练图按真实类别估计统计表。末笔特征是最后一笔点数除以每笔平均点数，按总笔数和总点数分组。首笔替代末笔、同笔数档同点数档内打乱训练画末笔特征作对照。','',
        '把两类在训练画上的统计频率之比取对数，加权后加到原两类分数的对数比。此笔结束占比等于某类恰好这一笔结束的数量除以至少有这么多笔的数量，16 笔及以上合并。总点数在相近笔数内比较。条件频率使用全体同组分布平滑。仅为重排分数，不把它当成类别的真实概率。','',
        f"34,500 张验证图中第一名答错 {lock['n']-lock['base']} 张，其中 {lock['alt']} 张的第二名正确。只用真类在前二的验证图，按两类条件对数损失在权重 {GRID} 中选型，验证胜者为“{title[lock['winner']]}”。不按测试结果重新选择。",'',
        '方案|权重|验证对数损失|验证答对|测试答对|测试 %|改对|改错|较参照差（百分点）','---|---|---|---|---|---|---|---|---']
    for tag,z in [('val',lock),('test',test)]:
        f=D/(tag+'_out.npz');assert digest(f)==z['sha']
        a=dict(np.load(f));y=a['y'];base=a['base']==y
        assert len(y)==z['n'] and base.sum()==z['base']
        if tag=='test':lines.append(f"参照|0|{lock['loss']['stroke'][0]:.6f}|{lock['base']}|{base.sum()}|{base.mean()*100:.5f}|0|0|—")
        for k in ARMS:
            m=z['metrics'][k];w=m['w'];assert w==GRID[np.argmin(lock['loss'][k])]
            idx=(a['margin']+w*a['z_'+k]<0).astype(int)
            assert np.array_equal(a['pair'][np.arange(len(y)),idx],a[k])
            ok=a[k]==y
            assert ok.sum()==m['right'] and (ok&~base).sum()==m['fixed'] and (~ok&base).sum()==m['lost']
            if tag=='test':lines.append(f"{title[k]}|{w}|{min(lock['loss'][k]):.6f}|{lock['metrics'][k]['right']}|{ok.sum()}|{ok.mean()*100:.5f}|{m['fixed']}|{m['lost']}|{interval(ok,base)}")
    lines+=['',f"末笔的真实对应关系没有稳定优势。验证损失最好的打乱组在测试上净少答对 28 张。保留第 40 轮方案。本地重排与搜索耗时 {lock['seconds']+test['seconds']:.1f} 秒，不含原网络提取及数据传输。没有用于在线预测。"]
    put(R/'画完时的笔数和点数.md','\n'.join(lines)+'\n')
def transitions():
    lines=['# 少掉的提前错，哪些真正改对了？','',
    '第四批 10,350 张画，每张八种改动。选两种规则在原画上都答对且交卷笔数相同的样本，逐幅核查。若任一改动导致比原画早交卷且猜错，该画记一次提前错。三档对应不同交集，不能相加。','',
    '“消失”是原有提前错在新规则下不再发生。若改动八版全部答对，则是“全部修好”。若仍有错，分成两类。第一类是有原先提前错的版本现在晚交仍错。第二类是原先提前错的版本全改对，但另外的版本仍然错。三者之和等于消失数。另列新增提前错。','',
    '组别|笔数档|原规则 → 新规则|同答对同笔数|原有|消失|全部修好|原错版仍错|其他版仍错|新增|现有|提前错差（点）|八版全对差（点）','---|---|---|---|---|---|---|---|---|---|---|---|---']
    aux=['组别|笔数档|原规则 → 新规则|改图纠正|改图新增错|改图多看总笔数|改图少看总笔数|全部改图平均笔数差|提前错消失画的平均笔数差|其他画的平均笔数差','---|---|---|---|---|---|---|---|---|---']
    for key,name in [('iid','随机'),('cluster','聚集')]:
        a=dict(np.load(O/'order44'/(key+'.npz')));z=dict(np.load(O/'rescue46'/(key+'.npz')))
        for k in ['ids','y','latest','n']:assert np.array_equal(a[k],z[k])
        n=a['n'];start=n.cumsum()-n
        def rule(x):
            t=(a if x in a else z)[x].astype(int)
            assert ((t>0)&(t<=n)).all()
            ok=(a['latest'][start+t-1]==a['y']).reshape(-1,9)
            t=t.reshape(-1,9)
            return ok,t,(~ok[:,1:]&(t[:,1:]<t[:,:1]))
        for k in ['2','3','5']:
            for old,new in [('clean','paired'),('rescue','paired'),('rescue','pooled')]:
                label=f'{name}|{k}|{old} → {new}'
                x,s,u=rule(k+'_'+old+'_t');y,t,v=rule(k+'_'+new+'_t')
                keep=x[:,0]&y[:,0]&(s[:,0]==t[:,0]);loss=keep&u.any(1)&~v.any(1)
                fixed=loss&y.all(1);same=loss&(u&~y[:,1:]).any(1)
                other=loss&~(fixed|same);added=keep&~u.any(1)&v.any(1)
                base=u[keep].any(1);current=v[keep].any(1)
                assert current.sum()+loss.sum()==base.sum()+added.sum()
                assert loss.sum()==fixed.sum()+same.sum()+other.sum()
                lines.append(f"{label}|{keep.sum()}|{base.sum()}|{loss.sum()}|{fixed.sum()}|{same.sum()}|{other.sum()}|{added.sum()}|{current.sum()}|{interval(current,base)}|{interval(y[keep].all(1),x[keep].all(1))}")
                dt=t[:,1:]-s[:,1:]
                inc=(~x[:,1:]&y[:,1:]).sum();dec=(x[:,1:]&~y[:,1:]).sum()
                assert np.allclose(dt.sum(),dt[loss].sum()+dt[~loss].sum())
                group=f'{dt[loss].mean():+.4f}' if loss.any() else '—'
                aux.append(f'{label}|{inc}|{dec}|{dt.clip(min=0).sum()}|{-dt.clip(max=0).sum()}|{dt.mean():+.4f}|{group}|{dt[~loss].mean():+.4f}')
    lines+=['','## 额外观察的笔数给了谁？','',
        '这里改用全部 82,800 次编辑。纠正和新增错按每次编辑计数。笔数变化按各组全部编辑取均值。分组来自事后结果，不能作为提前分配笔数的依据。','']+aux+['',
        'clean 使用重复原画训练风险，paired 使用编辑图学习提前错误，rescue 只预测等到原画交卷时能修好的提前错误，pooled 将这种可修复标签在同图同笔次的风险前缀内取平均。区间按原画配对，未校正多重比较。']
    put(R/'提前错误消失之后.md','\n'.join(lines)+'\n')
    print('\n'.join(x for x in lines if 'clean → paired' in x))
if __name__=='__main__':full();transitions()
