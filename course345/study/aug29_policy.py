"""Offline analysis. Run with just NumPy and the compact decision files."""
from pathlib import Path
import csv,json
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'outputs/aug29/policy'
RULES={'confidence':'置信度','two':'等待价值'}
CASES={'own':'按各模型前三笔挑选','common':'共用同一扰动画','random':'随机扰动','any8':'八次中至少一次提前答错'}
ARMS=('geometry','ink','base')
K=(2,3,4,5,7)

def analyse(d,rule,k,case):
    prefix=rule+str(k)
    h=d[prefix+'_hit']
    t=d[prefix+'_t']
    assert np.array_equal(h,d[prefix+'_pred']==d['y'][:,None])
    assert np.all((t>=1)&(t<=d['n'][:,None]))
    clean=h[:,0]
    harm=clean[:,None]&~h&(t<t[:,0,None])
    row=dict(clean_correct=int(clean.sum()),clean_mean=t[:,0].mean(),clean_acc=clean.mean(),
             threshold=float(d[prefix+'_q']))
    if case=='any8':
        event=harm[:,1:].any(1)
    else:
        j=1 if case=='random' else d[case]
        assert np.all((j>=1)&(j<=8))
        ix=np.arange(len(clean)),j
        event=harm[ix]
        row.update(accuracy=h[ix].mean(),mean=t[ix].mean(),shift=(t[ix]-t[:,0]).mean(),
                   same_wrong=int((clean&~h[ix]&(t[ix]==t[:,0])).sum()),
                   later_wrong=int((clean&~h[ix]&(t[ix]>t[:,0])).sum()))
    assert not event[t[:,0]==1].any()
    row.update(early=int(event.sum()),rate=event.sum()/clean.sum())
    return row,clean,event

def compare(a,b):
    # Draw-level influence function for two paired ratios, including changing denominators.
    x,c,e=a
    y,h,f=b
    diff=y['rate']-x['rate']
    influence=(f-h*y['rate'])/h.mean()-(e-c*x['rate'])/c.mean()
    se=influence.std(ddof=1)/np.sqrt(len(c))
    same=c&h
    return dict(delta_pp=100*diff,lo_pp=100*(diff-1.96*se),hi_pp=100*(diff+1.96*se),
                n_both=int(same.sum()),before_both=e[same].mean(),after_both=f[same].mean(),
                prevented=int((same&e&~f).sum()),introduced=int((same&~e&f).sum()))

def main():
    data={a:dict(np.load(OUT/(a+'.npz'),allow_pickle=False)) for a in ARMS}
    old=json.loads((OUT.parent/'stress.json').read_text())['models']
    q=json.loads((OUT.parent/'wait_thresholds.json').read_text())
    rows=[];diffs=[];find={}
    for a,d in data.items():
        assert all(np.array_equal(d[v],data['ink'][v]) for v in ['ids','y','n','common'])
        assert len(np.unique(d['ids']))==10350 and np.all(np.bincount(d['y'])==30)
        conf=json.loads((OUT.parent/a/'results.json').read_text())['policies']
        for k in K:
            assert d['two'+str(k)+'_q']==q[a][str(k)]
            assert d['confidence'+str(k)+'_q']==next(v['q'] for v in conf if v['rule']=='confidence' and v['k']==k)
    for k in K:
        for rule in RULES:
            for case in CASES:
                group={a:analyse(d,rule,k,case) for a,d in data.items()}
                for a,(row,c,e) in group.items():
                    if case!='any8':
                        assert np.all(~e|analyse(data[a],rule,k,'any8')[2])
                    if k==3 and rule=='confidence' and case!='any8':
                        ref=old[a]['shared' if case=='common' else case]['confidence3']
                        assert (row['early'],row['clean_correct'])==(ref['wrong_earlier'],ref['clean_correct'])
                        assert row['accuracy']==ref['acc'] and row['mean']==ref['mean']
                    rows.append(dict(k=k,rule=rule,case=case,arm=a,**row))
                for a in ('geometry','base'):
                    comp=compare(group[a],group['ink'])
                    diffs.append(dict(k=k,rule=rule,case=case,before=a,after='ink',**comp))
                    if a=='geometry':
                        find[k,rule,case]=group[a][0],group['ink'][0],comp
    for file,items in [('rates',rows),('paired',diffs)]:
        with (OUT/(file+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)))
            w.writeheader();w.writerows(items)
    lines=['# 笔画增强能减少自主停止时的提前误判吗？','',
      '在同样训练 66 轮的坐标 Transformer 上，比较几何增强和几何增强加局部扰动。两种策略都由坐标模型报类别。等待价值策略另参考固定的 ResNet18，沿用原来训练好的等待网络。各组只在干净验证集校准停止门槛，在原画和扰动画上使用同一门槛。','',
      '提前误判率 = 原图答对、受扰后更早停止且答错的张数 ÷ 原图答对的张数。同一笔答错或更晚答错单独记录。三笔参照指在验证集对齐最多看三笔的平均成本，单张可超过三笔。','',
      '## 三笔参照下的结果','',
      '|第一笔的扰动选法|停止策略|增强前|增强后|变化及 95% 区间（百分点）|',
      '|---|---|---:|---:|---:|']
    def fmt(r):return f"{r['early']:,} / {r['clean_correct']:,}（{r['rate']:.2%}）"
    for case,label in CASES.items():
        for rule,name in RULES.items():
            x,y,z=find[3,rule,case]
            lines.append(f"|{label}|{name}|{fmt(x)}|{fmt(y)}|{z['delta_pp']:+.2f} [{z['lo_pp']:+.2f}, {z['hi_pp']:+.2f}]|")
    lines+=['','每类 30 张，共 10,350 张。第一笔连续最多 8 个点的横纵坐标各随机加减 8。每幅画生成八个候选，固定这些候选后分别测试。','',
      '- 主结果按各模型最多三笔时的分类结果挑选，优先挑最自信的错误，否则挑最不自信的正确版本。与前一轮 5.45 个百分点的实验一致。同一模型的两种策略看到相同扰动。','- 共用版本按原第 50 轮模型挑选，所有模型和策略看到完全相同的输入。随机组直接取首个候选。',
      '- 八次中至少一次提前答错衡量尝试八次能否触发此错误。只统计能否触发，不为该组指定单张预测或平均笔数。','',
      '## 主结果的停止时间和准确率','',
      '|策略|局部扰动训练|原图准确率|原图平均笔数|扰动准确率|扰动平均笔数|','|---|---|---:|---:|---:|---:|']
    for rule,name in RULES.items():
        for desc,r in zip(['无','有'],find[3,rule,'own'][:2]):
            lines.append(f"|{name}|{desc}|{r['clean_acc']:.2%}|{r['clean_mean']:.3f}|{r['accuracy']:.2%}|{r['mean']:.3f}|")
    lines+=['','## 只看两组原图都答对的样本','',
      '|选法|策略|共同答对|增强前提前误判率|增强后提前误判率|原有错误消失|新增错误|','|---|---|---:|---:|---:|---:|---:|']
    for case in ['own','common']:
        for rule,name in RULES.items():
            z=find[3,rule,case][2]
            lines.append(f"|{CASES[case]}|{name}|{z['n_both']:,}|{z['before_both']:.2%}|{z['after_both']:.2%}|{z['prevented']}|{z['introduced']}|")
    lines+=['','## 不同笔数参照下的主结果','',
            '|参照笔数|置信度增强前 → 后|等待价值增强前 → 后|','|---|---:|---:|']
    for k in K:
        lines.append('|'+str(k)+'|'+'|'.join(' → '.join(f"{r['rate']:.2%}" for r in find[k,rule,'own'][:2]) for rule in RULES)+'|')
    lines+=['','差值用原始计数计算。区间按原画配对，用两个比率之差的一阶近似估计，保留分母变化。区间反映抽样波动，不涵盖重训波动。各策略在扰动后平均观察笔数会变化。选最难版本使用真值，仅用于离线评测，在线停止策略接触不到真值。','',
            '用训练目录中的 python -m study.aug29_policy_cache 生成三份决策记录。将其放入 course345/outputs/aug29/policy 后，在项目根目录运行 python course345/study/aug29_policy.py 即可用 NumPy 复算。rates.csv 为各组结果，paired.csv 为配对比较。']
    (OUT/'自主停止与扰动.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(len(rows),'rates,',len(diffs),'paired comparisons checked')

if __name__=='__main__':
    main()
