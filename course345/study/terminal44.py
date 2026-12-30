"""Use a validation-chosen retention rule only as a tie-breaker at the known end."""
from audit32 import O,digest,read,put,np,interval
import sys,json,time
D=O/'terminal44';D.mkdir(exist_ok=True,parents=True)
C=O/'committee44';B=O/'increment40'
ARMS=dict(six='等权投票',stable='偏保留者',change='偏改变者',hold='只在保留上笔时',replace='只在放弃上笔时',unique='仅两组当前分歧',diff='保留与改变的差')
GRID=(0.,.005,.01,.02,.04,.06,.08,.10,.15,.20)
def read_data(tag):
    assert digest(B/(tag+'.npz'))==read(B/'results.json')['files'][tag+'.npz']
    with np.load(B/(tag+'.npz')) as z:
        ids,y,n,top,prob=(z[k] for k in ('ids','y','n','rank','scores'))
    assert digest(C/(tag+'.npz'))==read(C/('frozen.json' if tag=='val' else 'results.json'))['sha']
    with np.load(C/(tag+'.npz')) as z:
        order=np.argsort(z['ids']);idx=order[np.searchsorted(z['ids'][order],ids)]
        for key,v in [('ids',ids),('n',n),('y',y)]:assert np.array_equal(z[key][idx],v)
        j=z['n'].cumsum()[idx]-1
        same=(z['stable'][j]==z['six'][j-(n>1)])&(n>1)
        changed=~same&(n>1)
        def vote(k):
            c=z[k][j]
            return ((c==top[:,1]).astype('f')-(c==top[:,0]).astype('f'))*z[k+'_p'][j]
        a=vote('stable');b=vote('change')
        score=dict(six=vote('six'),stable=a,change=b,hold=a*same,replace=a*changed,unique=a*z['disagree'][j],diff=a-b)
    return ids,y,top,prob,score
def run(tag):
    start=time.time()
    if tag=='test':lock=read(D/'frozen.json')
    ids,y,top,p,s=read_data(tag)
    margin=p[:,0]-p[:,1];orig=top[:,0];base=orig==y
    assert np.all(margin>=0)
    out=dict(ids=ids,y=y,base=orig,runner=top[:,1],margin=margin)
    if tag=='val':
        assert not (D/'frozen.json').exists()
        mask=np.zeros(len(y),bool);rng=np.random.default_rng(44003)
        for c in range(345):
            r=np.flatnonzero(y==c);assert len(r)==100
            mask[rng.permutation(r)[:50]]=True
        tune={};counts={};out['mask']=mask
        for k in ARMS:
            rows={}
            for w in GRID:
                pick=w*s[k]>margin
                a=(np.where(pick,top[:,1],orig)==y).astype(int)-base
                rows[w]=[int(a[mask].sum()),int(a[~mask].sum())]
            tune[k]=max(GRID,key=lambda w:(min(rows[w]),sum(rows[w]),-w))
            counts[k]=rows
            out[k]=s[k]
        pool=['six','stable','hold','replace','unique','diff']
        winner=max(pool,key=lambda k:(min(counts[k][tune[k]]),sum(counts[k][tune[k]]),-tune[k]))
        if min(counts[winner][tune[winner]])<=0:winner='base'
        np.savez_compressed(D/'val.npz',**out)
        put(D/'frozen.json',json.dumps(dict(counts=counts,weights=tune,winner=winner,sha=digest(D/'val.npz'),seconds=time.time()-start),indent=2))
        print('frozen',winner,[(k,v,counts[k][v]) for k,v in tune.items()]);return
    assert lock['sha']==digest(D/'val.npz')
    with np.load(D/'val.npz') as z:assert not np.intersect1d(z['ids'],ids).size
    with np.load(O/'last41/test.npz') as z:assert np.array_equal(z['orig'],orig) and np.array_equal(z['ids'],ids)
    lines=['# 23 路完整图专家犹豫时，让历史信息打破平局','',
        '只在画完后考虑原先排第二的类别。若六模型的推荐与第二名相同，就用其置信度乘固定权重支持第二名，支持第一名时反向计分。差值方案从偏保留者的信号中扣掉偏改变者的信号。仅在支持超过前两名原始分差时换答案。','',
        '在未用于原融合参数拟合的 34,500 张验证画中，每类随机分两半，优先提高较弱一半的净正确数，允许权重为零。两半必须都增加才替换原组合。偏改变者只作为对照。冻结后评测全部预设方案。测试样本在历次实验中已用，差值按原画配对，近似 95% 区间不含训练波动。','',
        '验证选择为'+ARMS.get(lock['winner'],'原组合')+'。','',
        '方法|权重|验证两半净正确|测试正确|准确率 %|改对 / 改错|相对原组合的差（百分点）','---|---|---|---|---|---|---',
        f"原组合|0|0 / 0|{base.sum()}|{100*base.mean():.5f}|0 / 0|—"]
    for k,label in ARMS.items():
        w=lock['weights'][k];counts=lock['counts'][k][str(w)]
        out[k]=np.where(w*s[k]>margin,top[:,1],orig)
        out[k+'_v']=s[k]
        a=out[k]==y
        lines.append(f"{label}|{w}|{counts[0]} / {counts[1]}|{a.sum()}|{100*a.mean():.5f}|{(a&~base).sum()} / {(base&~a).sum()}|{interval(a,base)}")
    np.savez_compressed(D/'test.npz',**out)
    with np.load(D/'test.npz') as z:
        for k in ARMS:assert np.array_equal(z[k],np.where(z[k+'_v']*lock['weights'][k]>z['margin'],z['runner'],z['base']))
    lines+=['',f"本地验证 {lock['seconds']:.1f} 秒，测试 {time.time()-start:.1f} 秒，使用已有前缀预测。另需六个 ResNet-50 网络的推断开销。"]
    put(O/'round44/终图平局.md','\n'.join(lines)+'\n')
    print('verified',len(y))
if __name__=='__main__':run('val' if '--val' in sys.argv else 'test')
