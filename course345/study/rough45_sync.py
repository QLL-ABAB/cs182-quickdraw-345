from price44_sync import *
from order44_sync import replay
R=O/'round45'
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'rough45')
    d,f,r=audit('rough45');path=O/'rough45'
    for tag in ('iid','cluster'):
        with np.load(path/(tag+'.npz')) as z:
            n=z['n'];ids=z['ids'];start=n.cumsum()-n;l=z['latest'];y=z['y']
            with np.load(O/'order44'/(tag+'.npz')) as ref:
                for key in ['ids','n','y','latest']+[f'{k}_{name}_t' for name in ['paired','plain'] for k in (2,3,5)]:
                    assert np.array_equal(ref[key],z[key])
            tab={}
            for k,result in r['stats'][tag].items():
                t=z[k+'_t']
                assert ((t>0)&(t<=n)).all()
                p=l[start+t-1].reshape(-1,9);t=t.reshape(-1,9)
                ok=p==y[::9,None]
                bad=~ok[:,1:]&(t[:,1:]<t[:,:1])
                assert ok.all(1).sum()==result['robust'] and abs(ok.mean()-result['acc'])<1e-10
                assert abs(result['spent']-t[:,1:].mean())<1e-10 and abs(bad.any(1)[ok[:,0]].mean()-result['early'])<1e-10
                tab[k]=dict(hit=ok[:,0],steps=t[:,0],p=p,t=t,ids=ids[::9],y=y[::9],robust=ok.all(1),edited=ok[:,1:].mean(1),spent=t[:,1:].mean(1),early=bad.any(1),bad=bad)
            d[tag]=tab
    for key in d['iid']:assert np.array_equal(d['iid'][key]['steps'],d['cluster'][key]['steps'])
    for k in ('2','3','5'):
        assert f['choices'][k]==max(f['eligible'][k],key=lambda s:(d['validation'][s]['robust'].sum(),d['validation'][s]['edited'].mean()))
    lines=['# 只看第一笔的形状，能更好地预测提前错吗？','',
     '所有方案使用同一个从零训练的坐标 Transformer 与 ResNet-18 组合。每笔的类别完全相同。固定已学到的等待策略，原图和改图都只提取当前看到的第一笔。不需要原画参照，也不查看后面的笔。','',
     'plain 只考虑等待价值。paired 为上轮每种预算分开训练的改图风险模型。新增四组均用同一网络同时输出当前错误和两、三、五笔三档提前错误的概率。训练用 6,900 张原画各八种编辑的 216,640 个非终笔前缀，三次初始化取分数平均。只靠新的风险模型改变交卷时间。','',
     '- zeros 将 11 个新输入全部置零，控制网络宽度和共同训练多个预算的影响。size 只给点数、首笔折线长度、外接框较长边，三者均取加一后的对数。','- rough 再给归一化线长、首尾距离占比、最长线段占比、转角及弯折统计。shuffle 训练时在同一原画的八个改动之间打乱形状输入，保留原画身份及笔次。测试给真实特征。所有标准化统计只用风险训练画。','- pace 在 24,150 张干净校准画上另行匹配 paired 的逐笔交卷人数，不参与选型。3,450 张编辑验证画上，要求相对 paired 的编辑成本最多增加 0.02 笔、干净和改图准确率各最多下降 0.25 点，且干净校准笔数误差小于 0.005 笔，再按九版全对数选型。','',
     '## 干净全量测试画','',
     '方案|验证九版全对数|测试准确率 %|平均笔数|相对 paired 的差（百分点）','---|---|---|---|---']
    for k in f['calibration']:
        if k.endswith('_pace'):continue
        row=d['clean'][k];base=d['clean'][k[0]+'_paired']
        mark='（验证选中）' if f['choices'][k[0]]==k else ''
        lines.append(f"{k}{mark}|{d['validation'][k]['robust'].sum()}|{pct(row['hit'])}|{row['steps'].mean():.5f}|{interval(row['hit'],base['hit'])}")
    lines+=['','每幅有八种首笔编辑。九版全对按全部原画计。提前错是至少一次改图比原画交卷更早且答错。单列以各自原画答对者为分母。差值仅在双方原图都答对者中比较提前错，末列另要求原画交卷笔次相同。按原画配对，差为百分点，近似 95% 区间未校正多重比较。第四组在研究动机阶段已看过，不能当成新盲测。']
    for tag,title in [('iid','第四组随机排列 ±8'),('cluster','第四组方向聚集 ±8'),('third','第三组 ±8'),('second','第二组 ±8'),('4','幅度 ±4'),('12','幅度 ±12')]:
        lines+=['','## '+title,'']+describe(d[tag],[k for k in f['calibration'] if not k.endswith('pace')])+['','比较|九版全对差|改图准确率差|共同答对数|提前错差|改图笔数差|同时交卷数|同时交卷的提前错差','---|---|---|---|---|---|---|---']
        for k in ('2','3','5'):
            for x,y0 in [('rough','zeros'),('rough','shuffle'),('rough','size'),('size','paired'),('rough','paired')]:
                for suffix in ['','_pace']:
                    lines.append(pair(d[tag],k+'_'+x+suffix,k+'_'+y0+suffix))
    lines+=['','## 两笔档具体正反例','',
      '第四组随机编辑，双方原图都对且同时作答，改后一方提前错、另一方答对。按文件顺序取各方向前三个，类别从零编号。','',
      '原图 ID|类别|原图笔数|编辑|size 笔数与类别|paired 笔数与类别','---|---|---|---|---|---']
    a=d['iid']['2_size'];b=d['iid']['2_paired']
    for x,y0 in [(a,b),(b,a)]:
        ok=x['bad']&(y0['p'][:,1:]==y0['y'][:,None])
        for i in np.flatnonzero(x['hit']&y0['hit']&(x['steps']==y0['steps'])&ok.any(1))[:3]:
            j=1+np.flatnonzero(ok[i])[0]
            lines.append(f"{x['ids'][i]}|{x['y'][i]}|{x['steps'][i]}|{j}|{a['t'][i,j]} 笔答 {a['p'][i,j]}|{b['t'][i,j]} 笔答 {b['p'][i,j]}")
    lines+=['',f"复用 L40S 主机的分类缓存，两线程 CPU 训练和验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。"]
    put(R/'第一笔与风险预测.md','\n'.join(lines)+'\n')
    print('verified',f['choices'])
if __name__=='__main__':main()
