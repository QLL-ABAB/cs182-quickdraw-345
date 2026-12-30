"""Audit the fourth group without depending on torch. No new threshold fitting."""
from price44_sync import *
from audit32 import REMOTE,digest
D=O/'order44';D.mkdir(exist_ok=True,parents=True)
def fetch(l):
    root=REMOTE+'/runs/order44/'
    info=l.run_remote('cd '+root+" && sha256sum plan.json queue.log chosen.npy; if test -f results.json; then sha256sum ready.json results.json changes.npy cluster.npz iid.npz; fi",timeout=45)
    for line in info.splitlines():
        h,k=line.split()
        assert len(h)==64 and k in ('plan.json','queue.log','chosen.npy','ready.json','results.json','changes.npy','cluster.npz','iid.npz')
        p=D/k
        if p.exists() and digest(p)==h:continue
        tmp=p.with_suffix('.partial')
        l.download_file(root+k,tmp,timeout=180)
        if k!='queue.log':assert digest(tmp)==h
        tmp.replace(p)
def verify_plan():
    plan=read(D/'plan.json')
    assert digest(D/'chosen.npy')==plan['ids'] and plan['proxy']==digest(O/'proxy44/frozen.json')
    assert plan['script']==digest(Path(__file__).with_name('order44.py'))
    ids=np.load(D/'chosen.npy');used=[]
    for p in ['risk31/decisions.npz','retain38/second.npz','retain38/third.npz']:
        with np.load(O/p) as z:used.append(np.unique(z['ids']))
    used=np.concatenate(used)
    assert len(set(used))==31050 and len(set(ids))==10350 and not np.intersect1d(ids,used).size
    counts=[]
    for y in range(345):
        with np.load(O/f'test/{y:03}.npz') as z:
            pool=np.flatnonzero(~np.isin(z['ids'],used))
            assert len(pool)==210
            ix=np.random.default_rng([44001,y]).choice(pool,30,replace=False)
            assert np.array_equal(ids[y*30:y*30+30],z['ids'][ix])
            counts.extend(z['n'][ix])
    print('frozen subset and rules verified',len(ids))
    return ids,np.asarray(counts)
def verify_edits(ids,changes):
    assert changes.shape==(82800,6)
    table=np.array([[8,8],[-8,8],[-8,-8],[8,-8]],dtype=np.int16)
    for u,row in enumerate(changes):
        n,pos,m,raw,ordered,equal=map(int,row)
        rng=np.random.default_rng([44002,int(ids[u//8]),u%8])
        assert m==min(n,8) and pos==rng.integers(0,n-m+1)
        v=rng.integers(0,4,m);rot=int(rng.integers(4))
        left=table[v];right=table[v[np.argsort((v+rot)%4,kind='stable')]]
        assert np.array_equal(left.sum(0),right.sum(0))
        assert np.array_equal(left,right)==bool(equal)
        for a,num in [(left,raw),(right,ordered)]:assert (np.diff(a,axis=0)!=0).any(1).sum()==num
def replay(tag,res,ids,n):
    with np.load(D/(tag+'.npz')) as z:data=dict(z)
    assert np.array_equal(np.repeat(ids,9),data['ids']) and np.array_equal(np.repeat(n,9),data['n'])
    assert np.array_equal(data['y'],np.repeat(np.arange(345),30*9))
    n=data['n'];start=n.cumsum()-n;y=data['y'];l=data['latest']
    assert l.shape==(n.sum(),) and l.min()>=0 and l.max()<345
    table={}
    for k,ref in list(res['stats'][tag].items())+[('full',None),('fixed3',None),('fixed5',None)]:
        t=n if k=='full' else np.minimum(n,int(k[-1])) if k.startswith('fixed') else data[k+'_t']
        assert ((t>0)&(t<=n)).all()
        p=l[start+t-1].reshape(-1,9)
        ok=p==y[::9,None];t=t.reshape(-1,9)
        early=~ok[:,1:]&(t[:,1:]<t[:,:1])
        if ref is not None:assert [ok.sum(),t.sum(),ok.all(1).sum()]==ref
        table[k]=dict(hit=ok[:,0],steps=t[:,0],p=p,t=t,ids=ids,y=y[::9],robust=ok.all(1),edited=ok[:,1:].mean(1),spent=t[:,1:].mean(1),early=early.any(1),bad=early)
    clean_rows=np.repeat(np.arange(len(n))%9==0,n)
    return table,l[clean_rows]
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        fetch(l40s_exec)
    ids,n=verify_plan()
    if not (D/'results.json').exists():
        print('pending', (D/'queue.log').read_text().splitlines()[-1]);return
    res=read(D/'results.json')
    for k,h in res['hashes'].items():assert digest(D/k)==h
    changes=np.load(D/'changes.npy')
    verify_edits(ids,changes)
    first,v=replay('iid',res,ids,n);second,w=replay('cluster',res,ids,n)
    assert np.array_equal(v,w)
    for k in first:assert np.array_equal(first[k]['steps'],second[k]['steps'])
    lines=['# 第四批原画上，改变位移的排列','',
    '从每类原有 300 张测试画中排除前三批压力测试图，再从 210 张里固定随机抽 30 张，共 10,350 张。分组、权重、阈值和主要比较在生成编辑结果前锁定。原画来自以前用过的课程测试集，不属于新采集的数据。','',
    '每幅首笔生成八个编辑，每次选相邻最多八点，每个横纵坐标位移为正负 8。先随机排列，再把同样一组位移向量按随机起点的顺时针方向排序。点位、幅度、位移向量集合、总位移都相同。第二种排列倾向把相同方向放在一起。部分短笔两种排列相同，统计时仍保留。','',
    f"每个编辑内部位移方向平均切换次数从 {changes[:,3].mean():.3f} 变为 {changes[:,4].mean():.3f}。排列完全相同的占 {100*changes[:,5].mean():.2f}%。已逐编辑重建随机序列，每张图的干净预测与交卷时间一致。",'',
    '两个从零训练的专家固定。paired 用编辑样本训练风险，clean 把每份编辑替换为原图保证训练步数相同，fake 在同类同笔次错例中打乱标签。prior 用三笔档风险，mass 只按当前预算整体正例数缩放，plain 不加风险。pace 额外在干净校准集逐笔对齐交卷人数。','',
    '九版全对计算原图和八版全部正确的原画占比。更早且错要求至少一个编辑版本满足。单列以各自原图正确为分母，差值以双方原画同时正确为分母，另列交卷时间也相同者。差为百分点与近似 95% 配对区间，按原画统计。']
    for name,d in [('随机排列',first),('相同方向聚在一起',second)]:
        lines+=['','## '+name,'']+describe(d,['full','fixed3','fixed5']+[k for k in d if not k.endswith('_pace') and k[0].isdigit()])+['',
          '比较|九版全对差|改图准确率差|共同答对数|提前错差|编辑后笔数差|同时交卷数|同时交卷的提前错差','---|---|---|---|---|---|---|---']
        for k in ['5','3','2']:
            for suf in ['','_pace']:
                for other in ['clean','fake','mass','plain']:
                    lines.append(pair(d,k+'_paired'+suf,k+'_'+other+suf))
    lines+=['','## 同一批图更换排列','',
         '聚集减随机|九版全对差|改图准确率差|原图答对者中提前错差|改图平均笔数差','---|---|---|---|---']
    for k in ('fixed3','full','5_paired','5_clean','5_fake','3_paired','2_paired'):
        a,b=second[k],first[k];ok=a['hit']
        lines.append(f"{k}|{interval(a['robust'],b['robust'])}|{interval(a['edited'],b['edited'])}|{interval(a['early'][ok],b['early'][ok])}|{(a['spent']-b['spent']).mean():+.4f}")
    lines+=['',f"GPU 推断 {read(D/'ready.json')['seconds']:.1f} 秒，显存峰值 {read(D/'ready.json')['peak_MB']} MiB。CPU 重放 {res['seconds']:.1f} 秒。"]
    put(R/'第四批位移排列.md','\n'.join(lines)+'\n')
    print('verified outcomes')
if __name__=='__main__':main()
