"""Paired analysis of the fourth stress group. No label-informed edit search."""
from order44_sync import verify_plan,verify_edits,replay
from audit32 import O,np,interval,digest,read,put,Path
D=O/'length45';P=O/'order44';R=O/'round45'
def summarize(a,b,mask):
    # A positive entry is a gain going from a to b for that metric.
    count=mask.sum(1);idx=count>0
    def mean(v):return (v*mask).sum(1)[idx]/count[idx]
    vals=[interval(mean(b['ok']),mean(a['ok'])),interval(mean(b['bad']),mean(a['bad'])),f"{mean(b['t']-a['t']).mean():+.4f}"]
    return f"{mask.sum()}|{idx.sum()}|"+'|'.join(vals)
def main():
    uid,n=verify_plan();m=read(D/'verified.json')
    assert m['script']==digest(Path(__file__).with_name('length45.py')) and m['sha']==digest(D/'length.npz')
    changes=np.load(P/'changes.npy')
    verify_edits(uid,changes)
    res=read(P/'results.json')
    for k,hh in res['hashes'].items():assert digest(P/k)==hh
    with np.load(D/'length.npz') as z:
        assert np.array_equal(z['ids'],uid);geo=z['values']
    a,v=replay('iid',res,uid,n);b,w=replay('cluster',res,uid,n)
    assert np.array_equal(v,w)
    mat=changes.reshape(-1,8,6)
    same=mat[:,:,5].astype(bool)
    inner=(mat[:,:,1]>0)&(mat[:,:,1]+mat[:,:,2]<mat[:,:,0])
    start=geo[:,0,0];iid=geo[:,1:9,0];group=geo[:,9:,0]
    assert (np.abs(iid[same]-group[same])<1e-9).all()
    short=group<iid-1e-6;long=group>iid+1e-6
    assert np.array_equal(geo[:,1:9,1][inner],geo[:,9:,1][inner])
    def stats(z):
        return f"{z.mean():.3f}|{np.median(z):.3f}|{np.quantile(z,.9):.3f}"
    lines=['# 首笔长度能解释多少扰动损失？','',
      '在已经固定的第四组样本上做事后分析。每幅画对应 8 对编辑，每对改变的点、每点位移上限、横纵向合计和位移向量集合完全相同。以同一方向聚集与随机排列作对照，比较改后首笔总线长。线长为首笔相邻坐标欧氏距离总和，单位是原坐标单位。','',
      '首笔|均值|中位数|90% 分位数','---|---|---|---',f'原画|{stats(start)}',f'随机排列|{stats(iid)}',f'相同方向聚集|{stats(group)}','',
      f"共 {same.size:,} 对。聚集后更短 {short.mean():.2%}，更长 {long.mean():.2%}，长度基本相同 {(~short&~long).mean():.2%}。完全相同的编辑占 {same.mean():.2%}。不动首尾两个端点的有 {int(inner.sum()):,} 对。",'',
      '比较的是单次编辑结果。先在同一幅画内平均，再按原画配对。提前错列指在全部样本中原图答对、改后更早且答错的联合事件。它与“八版中至少错一次，占原图答对者比例”是不同指标。±8 表示每个坐标的改动。区间为近似配对 95%，未校正多重比较。']
    def convert(d,k):
        x=d[k];return dict(ok=x['p'][:,1:]==x['y'][:,None],bad=x['hit'][:,None]&x['bad'],t=x['t'][:,1:].astype(float))
    for k in ['fixed3','full','2_plain','2_paired','3_paired','5_paired']:
        left=convert(a,k);right=convert(b,k)
        assert np.array_equal(a[k]['steps'],b[k]['steps'])
        # BF16 kernels may give tiny numerical differences on duplicate vectors in different batches.
        dupe=int(((left['ok']!=right['ok'])&same).sum())
        lines+=['','## '+k,'',
          '固定三笔与完整图仅比较分类；plain 表示只有等待，paired 表示加入改图风险。重复编辑出现不同正误的次数为 '+str(dupe)+'。','',
          '聚集减随机|编辑对数|原画数|准确率差（百分点）|提前错联合比例差（百分点）|笔数差','---|---|---|---|---|---']
        for name,mask in [('全部',np.ones_like(short)),('变短',short),('变长',long),('端点未动且变短',short&inner),('端点未动且变长',long&inner),('完全相同',same)]:
            lines.append(name+'|'+summarize(left,right,mask))
        def assign(l,r,choose):return {s:np.where(choose,r[s],l[s]) for s in l}
        shorter=assign(left,right,short);longer=assign(left,right,long)
        lines.append('在两种排列中选短减选长|'+summarize(longer,shorter,short|long))
    lines+=['','以上分组不使用预测和真类。长度、转向、折角和局部位置会一同变化，所以结果不单独归因于线长。训练阶段另做固定随机位移、方向聚集、随机二选一、选短、选长的配对实验。']
    put(R/'首笔长度与错误.md','\n'.join(lines)+'\n')
if __name__=='__main__':main()
