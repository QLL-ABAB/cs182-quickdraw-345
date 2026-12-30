"""Post hoc decomposition. Fix the clean reference time to separate the
changed error event on edits from the moving definition of earlier."""
from spend49 import *
from audit32 import interval
f=read(D/'frozen.json');r=read(D/'results.json')
assert f['code']==r['code']==digest(Path(__file__).with_name('spend49.py'))
L=['# 提前错增加，是改图更早答错，还是原图等得更久？','',
'以三笔档为例。只纳入原风险策略与分歧策略在原图上均正确的同一幅画、同一次随机重复。每幅画的八个编辑中，只要一个更早且答错就计一次。观察提前错是否增加时，原图的交卷时刻本身也可能改变。',
'',
'以原规则和新规则分别提供原图交卷时刻、改图决策，交叉得到四种统计。先替换原图时刻再替换改图决策，或按相反顺序，各算一次贡献再取平均。两项精确相加得到总差。另列固定原图时刻后只换改图的结果。这是事后诊断，不改变验证选择。','',
'组别|新规则|总差（点）|原图时刻贡献|改图决策贡献|固定原时刻只换改图|共同正确原图等效数','---|---|---|---|---|---|---']
for tag,name in [('validation','验证'),('iid','随机'),('cluster','聚集'),('second','第二组'),('third','第三组')]:
    d=load(tag);a=f[tag] if tag=='validation' else r['results'][tag]
    p=D/(tag+'.npz');assert digest(p)==a['sha']
    s=d['n'].cumsum()-d['n']
    with np.load(p) as z:
        assert np.array_equal(z['ids'],d['ids'])
        def get(key):
            t=z['3_'+key]
            hit=d['old'][s[:,None]+t-1]==d['y'][:,None]
            return t.reshape(-1,9,B),hit.reshape(-1,9,B)
        x,h=get('paired')
        for key in ['disagree','disagree_unfunded','disagree_random']:
            y,j=get(key);m=h[:,0]&j[:,0];mu=m.mean(1)
            def bad(t,u,ok):return (m&((u[:,1:]<t[:,:1])&~ok[:,1:]).any(1)).mean(1)
            a0=bad(x,x,h);c=bad(y,x,h);e=bad(x,y,j);a1=bad(y,y,j)
            fixed=e-a0;clock=.5*(c-a0+a1-e);edit=.5*(e-a0+a1-c)
            assert np.allclose(clock+edit,a1-a0)
            def ci(delta):
                avg=delta.mean()/mu.mean();rad=1.96*(delta-avg*mu).std(ddof=1)/mu.mean()/len(mu)**.5
                return f"{100*avg:+.2f} [{100*(avg-rad):+.2f}, {100*(avg+rad):+.2f}]"
            L.append('|'.join([name,key]+[ci(g) for g in [a1-a0,clock,edit,fixed]]+[f'{mu.sum():.1f}']))
L+=['','disagree 在分歧时续看一笔并在一致时提前交卷。unfunded 只续看，random 用随机续看代替分歧。区间按原画配对近似计算，16 次重复先在原画内平均。共同正确原图等效数为每次重复的平均入组数。分解不等同于对笔画的独立因果效应。','']
put(O/'round49'/'提前错分解.md','\n'.join(L));print('\n'.join(L[11:15]))
