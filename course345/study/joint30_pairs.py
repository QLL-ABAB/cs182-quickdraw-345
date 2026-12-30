"""Paired changes in stopping accuracy and stroke cost, preserving the unit of observation."""
from pathlib import Path
import csv,json,numpy as np
from joint30_collect import OUT,ARMS,read,put

def paired(d):
    avg=d.mean()
    e=1.96*d.std(ddof=1)/np.sqrt(len(d))
    return [avg,avg-e,avg+e]

def scores(folder):
    with np.load(folder/'test.npz') as z:
        ids,n,y,top=z['ids'],z['n'],z['y'],z['top'][:,0]
    start=n.cumsum()-n
    config=read(folder/'wait.json')
    out={}
    with np.load(folder/'wait_decisions.npz') as d:
        assert np.array_equal(ids,d['ids'])
        for k in [2,3,5,7]:
            t=np.stack([d[f'wait{seed}_{k}'] for seed in (42,73,91)])
            assert np.all((t>0)&(t<=n))
            correct=(top[start+t-1]==y)
            row=config[str(k)]['wait_mean']
            assert abs(row['acc']-correct.mean())<1e-10 and abs(row['mean']-t.mean())<1e-10
            out[k]=(correct,t)
    return np.stack((ids,y,n),1),out

def main():
    if (OUT/'e2e/wait_decisions.npz').exists():ARMS['e2e']='联合微调'
    stages={};rows=[]
    for arm in ARMS:
        ids,stages[arm]=scores(OUT/arm)
        if arm=='late':ref=ids
        assert np.array_equal(ref,ids)
    overview=['# 等待价值在不同笔数下的对照','',
        '同一批 103,500 张独立测试画。固定每组分类器，仅等待网络单独训练三次。每格给出平均准确率及实际平均笔数，各列按验证集固定笔数成本校准，单张不设同样硬上限。','',
        '|融合方法|2 笔参照|3 笔参照|5 笔参照|7 笔参照|','|---|---:|---:|---:|---:|']
    for arm,stats in stages.items():
        overview.append('|'+ARMS[arm]+'|'+'|'.join(f'{a.mean():.2%} / {t.mean():.3f}' for a,t in stats.values())+'|')
        for other,control in stages.items():
            if list(ARMS).index(other)>=list(ARMS).index(arm):continue
            for k,(acc,t) in stats.items():
                base,u=control[k]
                changes=100*(acc.astype(float)-base)
                diff,lo,hi=paired(changes.mean(0))
                cost,_,_=paired((t-u).mean(0))
                rows.append(dict(method=arm,control=other,k=k,drawings=acc.shape[1],
                                 new_acc=acc.mean(),old_acc=base.mean(),new_cost=t.mean(),old_cost=u.mean(),
                                 pp=diff,low_pp=lo,high_pp=hi,stroke_change=cost,
                                 **{'delta_'+str(s):v for s,v in zip([42,73,91],changes.mean(1))}))
    overview+=['','## 相对原始分类分数直接平均的变化','',
        '分数等权不训练额外的融合参数。先对每幅画的三次正确与否求平均，再按原画配对计算 95% 近似区间。单位为百分点。区间不包括分类器重训波动。','',
        '|方法|笔数参照|准确率变化|区间|平均笔数变化|','|---|---:|---:|---:|---:|']
    for row in rows:
        if row['control']!='logits':continue
        overview.append(f"|{ARMS[row['method']]}|{row['k']}|{row['pp']:+.3f}|[{row['low_pp']:+.3f}, {row['high_pp']:+.3f}]|{row['stroke_change']:+.4f}|")
    overview+=['','权重对照只读当前已画笔数和模型分数。特征头另读分类前的向量。微调组如有列出，则同时更新两个分类主干。各组实际平均笔数仍有细微差异，未对齐运算量。','',
               '复算命令为 `python course345/study/joint30_pairs.py`。需要保留各组 test.npz、wait_decisions.npz 与 wait.json。']
    with (OUT/'waiting_paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
    put(OUT/'等待价值配对.md','\n'.join(overview)+'\n')
    print(len(rows),'paired comparisons')
if __name__=='__main__':main()
