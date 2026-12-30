"""Hold clean inclusion and stopping time fixed to the original learned policy."""
import numpy as np
from fast_sync import BASE,put
D=BASE/'outputs'
with np.load(D/'risk31/decisions.npz') as z:data=dict(z)
out=['# 提前错答减少，究竟是改对了还是推迟了？','',
    '固定原等待策略在干净图上的停止时刻和答对集合，所有策略都相对于它计算。新策略不能通过改变自己在干净图上的答案或时间来改变这条参照。针对性改动在所有策略间完全相同。','',
    '原先提前答错的图分成三组。改对表示新策略最终答对。推迟仍错表示新策略答错但没有早于原干净停止时刻。仍提前错表示错误且仍早于原干净时刻。新增表示原先没有提前错的新提前错误。区间按固定分母内的原画配对估计。','']
for mode in ('fixed','matched'):
    out+=['## '+('固定干净阈值' if mode=='fixed' else '分条件校准阈值'),'',
    '|参照|策略|原提前错 / 分母|新提前错 / 分母|变化及 95% 区间（百分点）|改对|推迟仍错|仍提前错|新增|全体改对 / 改错|',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in [2,3,5]:
        def pair(rule,cond='targeted'):
            key=f'{k}_{mode}_{rule}_{cond}'
            return data[key+'_hit'],data[key+'_t']
        clean,ref=pair('two','clean')
        old,t=pair('two');a=clean&~old&(t<ref)
        for rule,desc in [('error','普通错误风险'),('risk','提前误判风险')]:
            new,u=pair(rule);b=clean&~new&(u<ref)
            fixed=int((a&new).sum());later=int((a&~new&(u>=ref)).sum())
            still=int((a&b).sum());extra=int((~a&b).sum())
            assert fixed+later+still==a.sum() and still+extra==b.sum()
            assert np.array_equal(old[u==t],new[u==t])
            diff=(b*1.-a)[clean];delta=diff.mean()*100
            half=196*diff.std(ddof=1)/np.sqrt(len(diff))
            out.append(f'|{k}|{desc}|{a.sum()}/{clean.sum()} ({a.sum()/clean.sum():.2%})|{b.sum()}/{clean.sum()} ({b.sum()/clean.sum():.2%})|{delta:+.2f} [{delta-half:+.2f}, {delta+half:+.2f}]|{fixed}|{later}|{still}|{extra}|{(~old&new).sum()} / {(old&~new).sum()}|')
    out+=['']
put(D/'round31/固定参照复核.md','\n'.join(out)+'\n')
print('\n'.join(s for s in out if '提前误判风险|' in s))