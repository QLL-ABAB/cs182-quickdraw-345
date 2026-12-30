from price44_sync import *
from order44_sync import replay
R=O/'round46'
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'rescue46')
    d,f,r=audit('rescue46');path=O/'rescue46'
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
    R.mkdir(exist_ok=True,parents=True)
    assert f['script']==digest(Path(__file__).with_name('rescue46.py'))
    lines=['# 发生提前误判后，等到原本交卷时就能答对吗？','',
        '冻结课程坐标 Transformer、图像 ResNet-18 和等待模型。每一笔的答案不变，只调整是否交卷。原画在参考时刻答对，改图在此前某笔答错，这一笔就记为风险。再把改图回放到原画参考时刻，区分那时能答对与仍答错。原图和后面的笔只用于制作训练标签，实际决策只能看到当前为止的两路预测。','',
        '训练样本来自 6,900 幅画，每图 8 种首笔编辑，共 216,640 个未结束的编辑前缀。每个网络有两层隐藏层（64 和 32），同时预测此刻是否错和指定风险，各训练十轮，三个初始化取平均。沿用第 43 轮 oldtime 目标，本轮在三档成本中新增同画同笔次平均、等比例缩放、拆分再相加等对照。','',
        '笔数档|风险前缀|到参考时刻答对|仍错|到时答对占比 %|同画同笔次出现不同结果的组数 / 有风险的组数','---|---|---|---|---|---']
    for k,rec in f['meta']['targets'].items():
        assert rec['risk']==rec['save']+rec['stuck']
        lines.append(f"{k}|{rec['risk']}|{rec['save']}|{rec['stuck']}|{rec['save']/rec['risk']*100:.2f}|{rec['mixed']} / {rec['groups']}")
    lines+=['','以上是被选中的训练前缀，不能解释成上线后多等就有这个概率答对。','',
        '- plain 只用原等待模型，paired 增加提前错风险。rescue 只学到原交卷时能纠正的风险，stuck 只学到时仍错的风险。pooled 把每个有风险的前缀改成同图同笔次风险中能纠正的比例，保留总量，抹掉是哪种编辑能纠正。','- scaled 将原风险乘该档训练可纠正占比，reweight 做反向缩放。combined 把两种风险模型的分数相加，diff 将 rescue 减 pooled 的差叠加到原风险。pace 另按校准原画逐笔匹配交卷人数。','- 24,150 张原画校准成本，3,450 张编辑验证图选方案。原图和编辑准确率相对 paired 各最多下降 0.25 个百分点，编辑平均笔数最多增加 0.02，校准平均笔数误差小于 0.005。以九版全对数最多、同分时改图准确率较高为排序规则。验证选中 '+str(f['choices'])+'。','',
        '## 干净测试集，103,500 张原画','',
        '方法|验证九版全对数|测试准确率 %|笔数|相对 paired（百分点）','---|---|---|---|---']
    for k in f['calibration']:
        if k.endswith('_pace'):continue
        row=d['clean'][k];base=d['clean'][k[0]+'_paired']
        mark='（验证选中）' if f['choices'][k[0]]==k else ''
        lines.append(f"{k}{mark}|{d['validation'][k]['robust'].sum()}|{pct(row['hit'])}|{row['steps'].mean():.5f}|{interval(row['hit'],base['hit'])}")
    lines+=['','每幅有八种首笔编辑。九版全对按全部原画计。提前错是至少一次改图比原画交卷更早且答错。单列以各自原画答对者为分母。差值仅在双方原图都答对者中比较提前错，末列另要求原画交卷笔次相同。按原画配对，差为百分点，近似 95% 区间未校正多重比较。第四组在研究动机阶段已看过，不能当成新盲测。']
    for tag,title in [('iid','第四组随机排列 ±8'),('cluster','第四组方向聚集 ±8'),('third','第三组 ±8'),('second','第二组 ±8'),('4','幅度 ±4'),('12','幅度 ±12')]:
        lines+=['','## '+title,'']+describe(d[tag],[k for k in f['calibration'] if not k.endswith('pace')])+['','比较|九版全对差|改图准确率差|共同答对数|提前错差|改图笔数差|同时交卷数|同时交卷的提前错差','---|---|---|---|---|---|---|---']
        for k in ('2','3','5'):
            for x,y0 in [('rescue','paired'),('rescue','pooled'),('rescue','scaled'),('combined','paired'),('diff','paired'),('scaled','paired')]:
                for suffix in ['','_pace']:
                    lines.append(pair(d[tag],k+'_'+x+suffix,k+'_'+y0+suffix))
    lines+=['','## 三笔档具体正反例','',
      '第四组随机编辑，双方原图都对且同时作答，改后一方提前错、另一方答对。按文件顺序取各方向前三个，类别从零编号。','',
      '原图 ID|类别|原图笔数|编辑|rescue 笔数与类别|paired 笔数与类别','---|---|---|---|---|---']
    a=d['iid']['3_rescue'];b=d['iid']['3_paired']
    for x,y0 in [(a,b),(b,a)]:
        ok=x['bad']&(y0['p'][:,1:]==y0['y'][:,None])
        for i in np.flatnonzero(x['hit']&y0['hit']&(x['steps']==y0['steps'])&ok.any(1))[:3]:
            j=1+np.flatnonzero(ok[i])[0]
            lines.append(f"{x['ids'][i]}|{x['y'][i]}|{x['steps'][i]}|{j}|{a['t'][i,j]} 笔答 {a['p'][i,j]}|{b['t'][i,j]} 笔答 {b['p'][i,j]}")
    lines+=['',f"复用 L40S 主机的分类缓存，两线程 CPU 训练和验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。"]
    put(R/'等到原画交卷时.md','\n'.join(lines)+'\n')
    print('verified',f['choices'])
if __name__=='__main__':main()

