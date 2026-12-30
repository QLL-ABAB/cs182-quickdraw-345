from sync39 import *
from clock41b_sync import detail
D=O/'curve43';R=O/'round43'
arms=('old','new','tight','pace','oldlo','oldhi','newlo','newhi')
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec as l
        collect(l,'curve43')
    f,r=verified('curve43')
    lines=['# 把多看的零点几笔扣掉，再比较','',
    '先冻结两轮各档在验证集选中的策略。前后两轮逐笔类别完全一致，单独检查何时停止。第一组直接执行验证阈值。第二组再把新策略验证目标降低 0.01 笔。第三组给新策略逐笔设阈值，尽量复制旧策略在验证集的交卷人数。最后两种都不需要知道测试成本。','',
    '## 可直接运行的策略','',
    '参照|方案|验证笔数|测试笔数|测试准确率 %|相对上轮的百分点差 [95%]|笔数差','---|---|---|---|---|---|---']
    results={}
    seeds=[42,73,91]
    for tag in ('cal','test'):
        stats=f['stats'] if tag=='cal' else r['stats']
        with np.load(D/(tag+'.npz')) as z:t=dict(z)
        for name,k in [('clock41b','old'),('roll43','new')]:
            choice=read(O/name/'frozen.json')['choices']
            with np.load(O/name/(tag+'.npz')) as z:
                for a in ['n','y','ids','new']:assert np.array_equal(t[a],z[a])
                for b in (2,3,5):
                    for seed in seeds:assert np.array_equal(t[f'{b}_{seed}_{k}'],z[f'{choice[str(b)]}_{seed}_{b}'])
        n=t['n'];start=n.cumsum()-n
        if tag=='cal':cal=t['ids']
        else:assert not np.intersect1d(cal,t['ids']).size
        for b in (2,3,5):
            for arm in arms:
                keys=[f'{b}_{s}_{arm}' for s in seeds]
                cost=np.column_stack([t[k] for k in keys])
                assert ((cost>=1)&(cost<=n[:,None])).all()
                hit=t['new'][start[:,None]+cost-1]==t['y'][:,None]
                assert np.array_equal(np.column_stack([hit.sum(0),cost.sum(0)]),[stats[k] for k in keys])
                results[tag,b,arm]=(hit,cost)
    for b in (2,3,5):
        ref,rt=results['test',b,'old']
        for name,who in [('old','上轮'),('new','本轮'),('tight','本轮减 0.01'),('pace','本轮匹配节奏')]:
            a,cost=results['test',b,name]
            lines.append(f"{b}|{who}|{results['cal',b,name][1].mean():.5f}|{cost.mean():.5f}|{100*a.mean():.4f}|{detail(a.mean(1),ref.mean(1))}|{cost.mean()-rt.mean():+.5f}")
    lines+=['','## 同平均笔数的离线估算','',
    '两边都用验证集提前定好三个阈值，目标平均笔数为固定上限的均值以及该值上下各 0.04。对每个随机种子，用测试集的实际平均笔数定位包围固定预算成本的相邻两点。仅为估计曲线上同横坐标的表现，按成本距离给两个准确率做线性插值。没有用测试标签挑阈值。该估算不能作为单个在线策略的直接测试成绩。区间按原画配对，固定插值权重，不包含重新抽样确定权重或训练的波动。','',
    '笔数档|固定实际均值|固定准确率 %|上轮插值 %|本轮插值 %|差（百分点）[95%]|各次训练的差（百分点）','---|---|---|---|---|---|---']
    record={}
    for b in (2,3,5):
        target=np.minimum(n,b).mean()
        fixed=t['new'][start+np.minimum(n,b)-1]==t['y']
        def interp(name):
            scores=[]
            for j,seed in enumerate(seeds):
                pts=[name+suffix for suffix in ('lo','','hi')]
                c=np.array([results['test',b,k][1][:,j].mean() for k in pts])
                assert c[0]<c[1]<c[2] and c[0]<=target<=c[2]
                i=int(target>c[1])
                w=(target-c[i])/(c[i+1]-c[i])
                assert abs(c[i]*(1-w)+w*c[i+1]-target)<1e-8
                scores.append((1-w)*results['test',b,pts[i]][0][:,j]+w*results['test',b,pts[i+1]][0][:,j])
                record[f'{b}_{seed}_{name}']=dict(lower=pts[i],upper=pts[i+1],fraction=w,target=target,costs=c.tolist())
            return np.column_stack(scores)
        a=interp('new');ref=interp('old')
        lines.append(f"{b}|{target:.5f}|{100*fixed.mean():.4f}|{100*ref.mean():.4f}|{100*a.mean():.4f}|{detail(a.mean(1),ref.mean(1))}|{(100*(a-ref).mean(0)).round(3).tolist()}")
    put(D/'mixtures.json',json.dumps(record,indent=2))
    lines+=['',f"重用冻结权重和预测，两个 CPU 线程。验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。"]
    put(R/'同成本对照.md','\n'.join(lines)+'\n')
    print('verified',len(n))
if __name__=='__main__':main()
