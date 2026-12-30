"""Resample whole drawings. Recompute the bracketing thresholds and mixture for each bootstrap."""
from sync39 import *
D=O/'curve43'
def main():
    f,r=verified('curve43')
    with np.load(D/'test.npz') as z:t=dict(z)
    n=t['n'];start=n.cumsum()-n;N=len(n)
    lines=['# 同平均笔数估算的抽样不确定性','',
      '所有阈值已冻结。每次有放回地重抽 103,500 张原画，保留同一幅画上的三次训练、全部策略和各阈值结果。重新计算固定笔数参照成本，再按实际平均笔数定位相邻两点并插值。重复 2,000 次。对结果完全相同的原画合并计数后用多项抽样，等价于逐张重抽。没有重训或重选模型。','',
      '档位|有效重复数|同成本差（百分点）|百分位 95% 区间|固定验证阈值下直接差|直接差区间','---|---|---|---|---|---']
    rec={}
    for k in (2,3,5):
        mats=[]
        for name in ('old','new'):
            for seed in (42,73,91):
                for side in ['lo','','hi']:
                    cost=t[f'{k}_{seed}_{name}{side}']
                    hit=t['new'][start+cost-1]==t['y']
                    mats.extend([cost-np.minimum(n,k),hit.astype('i')])
        X=np.column_stack(mats).astype('int16')
        uni,counts=np.unique(X,axis=0,return_counts=True);uni=uni.astype('d')
        def evaluate(scores):
            a=scores.reshape(-1,2,3,3,2)
            cost=a[...,0];acc=a[...,1]
            assert (np.diff(cost,axis=3)>0).all()
            ok=((cost[...,0]<=0)&(cost[...,2]>=0)).all((1,2))
            lo=np.where(cost[...,1]>0,0,1)
            def get(x,i):return np.take_along_axis(x,i[...,None],axis=-1)[...,0]
            w=-get(cost,lo)/(get(cost,lo+1)-get(cost,lo))
            y=get(acc,lo)*(1-w)+get(acc,lo+1)*w
            diff=(100*(y[:,1]-y[:,0])).mean(1)
            direct=100*(acc[:,1,:,1]-acc[:,0,:,1]).mean(1)
            return diff[ok],direct
        point,d=evaluate(X.mean(0))
        rng=np.random.default_rng(4300+k);draws=[];direct=[]
        for _ in range(40):
            w=rng.multinomial(N,counts/N,50)
            delta,base=evaluate(w@uni/N)
            draws.extend(delta);direct.extend(base)
        lo,hi=np.percentile(draws,[2.5,97.5]);u,v=np.percentile(direct,[2.5,97.5])
        lines.append(f"{k}|{len(draws)}|{point[0]:+.4f}|[{lo:+.4f}, {hi:+.4f}]|{d[0]:+.4f}|[{u:+.4f}, {v:+.4f}]")
        rec[f'diff{k}']=draws;rec[f'fixed{k}']=direct
    lines+=['','同成本是离线估计。实际部署成绩请看同成本对照的第一张表。两组区间都仅反映原画构成变化。']
    np.savez_compressed(D/'bootstrap.npz',**rec)
    put(O/'round43/重抽原画.md','\n'.join(lines)+'\n')
if __name__=='__main__':main()
