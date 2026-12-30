"""Fixed reference for three stopping policies, plus changed stop-time examples."""
from audit32 import O,interval,put,np
out=['# 提前误判的分母是否影响结论？','',
     '第三组，固定三笔为成本参照。全部规则共用“仅几何增强、原等待、无扰动”的正确集合与原停止笔数。受扰后只要有一版比这个时刻更早且答错，就计为一张。另列出以每条策略自身为基准的比例，两种分母不能混算。九版全对与平均笔数以全部原画计算。','']
D=O/'coverage33'
data={k:dict(np.load(D/f'third_{k}.npz')) for k in ('clean','repeat','js','focus')}
ref=data['clean'];anchor=ref['3_two_h'][:,0];t0=ref['3_two_t'][:,0]
out+=['|训练|停止策略|共同参照的提前错|自身参照的提前错|九版全对|原图笔数|编辑笔数|','|---|---|---:|---:|---:|---:|---:|']
values={}
for arm,nm in zip(data,['几何','首笔扰动','一致性','早期加权']):
    d=data[arm]
    for k in ('ids','n','y','common'):assert np.array_equal(d[k],ref[k])
    for rule,label in [('confidence','置信度'),('two','原等待'),('risk','等待加风险')]:
        h=d[f'3_{rule}_h'];t=d[f'3_{rule}_t']
        anybad=lambda base,when:((~h[:,1:])&(t[:,1:]<when[:,None])).any(1)[base]
        harm=anybad(anchor,t0);own=anybad(h[:,0],t[:,0])
        values[arm,rule]=(harm,h.all(1),t[:,1:].mean(),h,t)
        out.append(f'|{nm}|{label}|{harm.sum()}/{harm.size} ({harm.mean():.2%})|{own.sum()}/{own.size} ({own.mean():.2%})|{h.all(1).mean():.2%}|{t[:,0].mean():.3f}|{t[:,1:].mean():.3f}|')
out+=['','## 对同一张图，训练和停止规则各自改变了什么？','',
      '按原画配对，区间为近似 95% 区间，单位为百分点。共同参照记录相对于原等待方案的风险，可能包含更换策略在干净图上的差异。不同策略校准后平均笔数仍略有不同。','']
for a,b,txt in [(('focus','risk'),('focus','two'),'早期加权下，增加风险项'),(('focus','risk'),('js','risk'),'等待加风险下，增加早期加权'),(('focus','risk'),('clean','two'),'训练和策略一起改动')]:
    x,y=values[a],values[b]
    out.append(f"- {txt}，共同提前错 {interval(x[0],y[0])}，九版全对 {interval(x[1],y[1])}，编辑笔数差 {x[2]-y[2]:+.4f}。")
out+=['','## 等待加风险也可能把正确答案改错','',
      '只查看两种策略原图都正确且同一笔停止的图，按原画编号取第一个成功和失败例。两种策略都用早期加权模型，每个例子都用相同的编辑。这里只解释具体样本，不能替代全体统计。','']
_,_,_,h,t=values['focus','two'];_,_,_,r,u=values['focus','risk']
m=(h[:,0]&r[:,0]&(t[:,0]==u[:,0]))[:,None]&(u[:,1:]>t[:,1:])
for mask,kind in [(m&~h[:,1:]&r[:,1:],'纠错'),(m&h[:,1:]&~r[:,1:],'改错')]:
    rows=np.flatnonzero(mask.any(1))
    if not len(rows):continue
    i=rows[ref['ids'][rows].argmin()];j=1+np.flatnonzero(mask[i])[0]
    label=lambda hit:'对' if hit else '错'
    out.append(f"- {kind}例，原画 {ref['ids'][i]}，类别编号 {ref['y'][i]}，原图两者都在第 {t[i,0]} 笔答对。首笔编辑 {j} 后，原等待在第 {t[i,j]} 笔答{label(h[i,j])}，加风险后在第 {u[i,j]} 笔答{label(r[i,j])}。有 {len(rows)} 张原画至少一个编辑符合此模式，两种模式可能重叠。")
put(O/'round33'/'同分母提前误判.md','\n'.join(out)+'\n')
