from price44_sync import *
from order44_sync import replay
R=O/'round47'
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'pivotal47')
    d,f,r=audit('pivotal47');path=O/'pivotal47'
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
    assert f['script']==digest(Path(__file__).with_name('pivotal47.py'))
    lines=['# 一个版本该不该等，和同一幅画的其他改动有什么关系？','',
      '同一原画及其八种改动共有九版。希望九版全部答对。先冻结只在干净画上学的一步参考规则，让它分别交卷。如果其余八版已对，当前版本从错变对就能让整幅画过关。如果其余版本中仍有错误，单独修好这一版不会改变九版全对数。','',
      '在训练集上对每个未结束的编辑前缀，比较现在交卷和多等一笔再沿参考规则作答。错变对记 +1，对变错记 −1，其他为 0。只在制备标签时用后续笔画和其他版本。部署只看当前这一版已经看到的两路预测，不需要原图、其他改图、总笔数或正确类。','',
      '训练 6,900 张原画 × 8 种改图，216,640 个未结束前缀。两层隐藏层为 96、48，均方误差，AdamW，学习率 0.003，批量 2,048，10 轮，三次初始化分数平均。下表是训练标签统计，不是测试改对数。','',
      '档位|错变对|对变错|其余八版全对|其中错变对|其中对变错','---|---|---|---|---|---']
    for k,u in f['meta']['targets'].items():
        lines.append(f"{k}|{u['repair']}|{u['spoil']}|{u['critical']}|{u['saved']}|{u['broken']}")
    lines+=['','- paired 为原有等待加风险。average 在此基础上加入额外等待净收益。critical 将该收益乘其余八版全对的指示量。fake 在同类、同笔次、同收益方向内打乱该指示量，保留正负样本数。fraction 改乘其他版本答对比例。hybrid 对关键与均值两种收益取均值。residual 只加 critical 减 fake 的差。plain 只使用原等待模型。','- 使用 24,150 张干净画校准成本，另 3,450 张改图验证。允许干净、编辑准确率相对 paired 各降低至多 0.25 点，校准笔数偏差小于 0.005，编辑最多多看 0.02 笔。按九版全对数选型，平局按编辑准确率。pace 用相同校准图另行匹配逐笔交卷人数，不参与选型。验证选中 '+str(f['choices'])+'。','',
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
            for x,y0 in [('critical','paired'),('critical','fake'),('critical','average'),('fraction','paired'),('hybrid','paired'),('residual','paired')]:
                for suffix in ['','_pace']:
                    lines.append(pair(d[tag],k+'_'+x+suffix,k+'_'+y0+suffix))
    lines+=['','## 三笔档具体正反例','',
      '第四组随机编辑，双方原图都对且同时作答，改后一方提前错、另一方答对。按文件顺序取各方向前三个，类别从零编号。','',
      '原图 ID|类别|原图笔数|编辑|critical 笔数与类别|paired 笔数与类别','---|---|---|---|---|---']
    a=d['iid']['3_critical'];b=d['iid']['3_paired']
    for x,y0 in [(a,b),(b,a)]:
        ok=x['bad']&(y0['p'][:,1:]==y0['y'][:,None])
        for i in np.flatnonzero(x['hit']&y0['hit']&(x['steps']==y0['steps'])&ok.any(1))[:3]:
            j=1+np.flatnonzero(ok[i])[0]
            lines.append(f"{x['ids'][i]}|{x['y'][i]}|{x['steps'][i]}|{j}|{a['t'][i,j]} 笔答 {a['p'][i,j]}|{b['t'][i,j]} 笔答 {b['p'][i,j]}")
    lines+=['',f"复用 L40S 主机的分类缓存，两线程 CPU 训练和验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。"]
    put(R/'其他八版的影响.md','\n'.join(lines)+'\n')
    print('verified',f['choices'])
if __name__=='__main__':main()

