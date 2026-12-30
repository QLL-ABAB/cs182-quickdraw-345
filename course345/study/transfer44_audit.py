"""Decompose harm with fixed conditioning, two-way and across all budgets."""
from price44_sync import *
def compare(d,x,y,mask):
    a=d[x];b=d[y]
    assert np.all(a['hit'][mask]&b['hit'][mask])
    fail_a=a['edited'][mask]<1;fail_b=b['edited'][mask]<1
    early_a=a['early'][mask];early_b=b['early'][mask]
    aa=a['bad'][mask].mean(1);bb=b['bad'][mask].mean(1)
    ca=fail_a&~early_a;cb=fail_b&~early_b
    assert np.array_equal(fail_a.astype(int),early_a+ca.astype(int))
    ea=(a['t'][mask,1:]<a['t'][mask,:1]).mean(1)
    eb=(b['t'][mask,1:]<b['t'][mask,:1]).mean(1)
    return f"{mask.sum()}|{pct(early_b)} → {pct(early_a)}|{interval(early_a,early_b)}|{interval(ca,cb)}|{interval(fail_a,fail_b)}|{interval(aa,bb)}|{interval(ea,eb)}"
def report():
    lines=['# 提前错误减少后，有多少变成了同一时刻或更晚的错误？','',
    '每张原画有八个首笔扰动版本。只统计两策略对原画均正确的样本。八版中至少一版错，记为失守。失守分两种互斥情况。若其中至少一次交卷比未编辑时早且错，归入提前错。否则所有错都出现在原时刻或更晚，归入其余错。两部分之和恰好等于失守率。','',
    '另外逐个编辑观察提前错和提前交卷的频率，每张原画先对八版取平均。数字是加入风险减去对照的百分点差和近似 95% 配对区间。极少量差别来自舍入。共同答对与同一时刻都是事后诊断，不参与决策。跨档交集更偏向容易的画，不能代表整个测试集。']
    for exp,label in [('proxy44','各档采用对应的等待模型'),('price44','统一采用 0.075 的等待模型')]:
        tables,_,_=audit(exp)
        for tag in ('third','second'):
            d=tables[tag];pairs={}
            for k in ('2','3','5'):
                if exp=='price44':
                    pairs[k]=(k+'_mid_risk'+k,k+'_mid_none')
                else:pairs[k]=(k+'_paired',k+'_plain')
            stable=np.logical_and.reduce([d[t]['hit'] for pair0 in pairs.values() for t in pair0])
            lines+=['','## '+label+' · '+('第三组' if tag=='third' else '第二组')+' ±8','',
            '默认比较用编辑训练风险与不加风险。下方另列只用原图训练风险、按类和笔次打乱风险标签的对照。','',
            '笔数档和分母|原画数|提前错率 %|提前错差|其余错差|失守率差|单次编辑提前错差|单次编辑提前交卷差','---|---|---|---|---|---|---|---']
            for k,(x,y) in pairs.items():
                keep=d[x]['hit']&d[y]['hit'];same=keep&(d[x]['steps']==d[y]['steps'])
                for caption,mask in [('共同正确',keep),('共同正确且同时',same),('同一批跨档交集',stable)]:
                    lines.append(k+' '+caption+'|'+compare(d,x,y,mask))
                if exp=='proxy44':
                    for ctrl,desc in [('clean','对比只看原图'),('fake','对比打乱')]:
                        z=k+'_'+ctrl
                        lines.append(k+' '+desc+'|'+compare(d,x,z,d[x]['hit']&d[z]['hit']))
            if exp=='proxy44':
                lines+=['','### 两笔档逐图对照','',
                    '每一行表示原来怎样，列表示加入风险之后怎样。每张共同答对的原画占一格，八次编辑中只要一次提前且错就归为提前错。','',
                    '参照策略|加入风险前|八版全对|至少一次提前错|仅有同笔或更晚错误|行合计','---|---|---|---|---|---']
                for y,desc in [('2_plain','仅等待'),('2_clean','仅用原画训练风险'),('2_fake','打乱标签')]:
                    x='2_paired';keep=d[x]['hit']&d[y]['hit']
                    def group(k):return np.where(d[k]['early'],1,np.where(d[k]['edited']<1,2,0))[keep]
                    matrix=np.bincount(3*group(y)+group(x),minlength=9).reshape(3,3)
                    assert int(matrix.sum())==keep.sum()
                    for j,state in enumerate(['八版全对','至少一次提前错','仅有同笔或更晚错误']):
                        lines.append(f"{desc}|{state}|"+'|'.join(str(q) for q in matrix[j])+f"|{matrix[j].sum()}")
    put(R/'提前错误转移.md','\n'.join(lines)+'\n')
if __name__=='__main__':report()
