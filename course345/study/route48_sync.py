from vote48_sync import *
NAMES={'new':'原组合','base39':'39 路','mix25':'原组合 + 25 路新评分','mix39':'原组合 + 39 路新评分','mixhistory':'原组合 + 39 路带历史'}
def audit48():
    D,f,res=sync('route48')
    assert f['model']==digest(D/'model.pt') and f['weights']==digest(O/'vote48/trained.json')
    assert res['thresholds']==f['thresholds']
    tables={}
    for tag,record in [('cal',f),('test',res)]:
        path=D/(tag+'.npz');assert digest(path)==record['sha']
        z=dict(np.load(path))
        with np.load(O/'vote48'/(tag+'.npz')) as a:
            for k in ['ids','n','y']:assert np.array_equal(a[k],z[k])
            assert np.array_equal(z['base39'],a['base39'][:,0]) and np.array_equal(z['new'],a['old'])
        n=z['n'];y=z['y'];start=n.cumsum()-n
        tab={}
        with np.load(O/'roll43'/(tag+'.npz')) as ref:
            for k in ['2','3','5']:
                for name in NAMES:
                    label=z[name];key='future' if name=='new' else name
                    times=np.stack([z[f'{key}_{seed}_{k}'] for seed in (42,73,91)],1)
                    assert ((times>=1)&(times<=n[:,None])).all()
                    base=np.stack([ref[f'future_{seed}_{k}'] for seed in (42,73,91)],1)
                    if name=='new':assert np.array_equal(base,times)
                    def correct(p,t):return (p[start[:,None]+t-1]==y[:,None]).mean(1)
                    old=correct(z['new'],base);swap=correct(label,base);time=correct(z['new'],times);both=correct(label,times)
                    delta=.5*((swap-old)+(both-time))
                    rec=record['stats'][k][name]
                    assert abs(rec['acc']-both.mean())<1e-12 and abs(rec['steps']-times.mean())<1e-12
                    error=abs(times.mean(0)-np.minimum(n,int(k)).mean()).max()
                    assert abs(error-rec['err'])<1e-10
                    tab[k,name]=dict(old=old,swap=swap,time=time,both=both,delta=delta,err=error,steps=times.mean(),diff=(times!=base).mean(),fixed=(label[start+np.minimum(n,3)-1]==y),full=(label[start+n-1]==y))
                if tag=='cal':assert f['selected'][k]==max([a for a in NAMES if tab[k,a]['err']<.005],key=lambda a:tab[k,a]['both'].mean())
        tables[tag]=tab
    return tables,f,res,z
def main():
    tables,f,res,z=audit48()
    rows=['# 是分类器不准，还是交卷时刻选错了？','',
        '每张图交叉回放四种情况，分别使用原答案与原时刻、只换答案、只换时刻、同时更换。固定结果后可复算任意组合。所有方法都没有结束提示，不调用完整图专家。任何方法看到末笔都必须交卷。','',
        '原组合为 25 路的逐笔分类器。新评分器对每一笔的候选类打分。混合方案先将原组合和新评分器各自前五名的分数等权相加，再保留前五名。25 路对照没有增加上游模型。带历史方案给每个模型上一笔对同一类的支持。','',
        '每类验证图前 150 张供分类组合学习，接下来 80 张用于重训等待模型，最后 70 张校准成本和选择方案。这里的次序来自预先固定的类内随机排列。先按原画分两折，另一折训练的模型判断是否值得继续，后续每笔成本 0.075，得到净纠错训练标签。三个种子分别拟合，校准时每个种子的笔数误差须低于 0.005。','',
        '## 同一分类器匹配自己的等待模型','',
        '笔数档|方法|验证交卷 %|测试交卷 %|平均笔数|较原方案（点）|最多三笔 %|完整图 %','---|---|---|---|---|---|---|---']
    for (k,name),a in tables['test'].items():
        mark='（验证选中）' if name==f['selected'][k] else ''
        val=tables['cal'][k,name]
        rows.append(f"{k}|{NAMES[name]}{mark}|{val['both'].mean()*100:.4f}|{a['both'].mean()*100:.4f}|{a['steps']:.5f}|{interval(a['both'],a['old'])}|{a['fixed'].mean()*100:.4f}|{a['full'].mean()*100:.4f}")
    rows+=['','## 三笔档的交叉试验','',
        '分别沿先换分类和先换时间两条路径计算平均增量，两项合计等于总差。区间按原画配对，先在每幅画上平均三种子。末列是两种规则交卷笔数不同的比例。','',
        '方法|原组合 %|只换答案 %|只换时刻 %|两者都换 %|分类增量（点）|时刻增量（点）|换时刻比例 %','---|---|---|---|---|---|---|---']
    for name in list(NAMES)[1:]:
        a=tables['test']['3',name]
        rows.append(f"{NAMES[name]}|{a['old'].mean()*100:.4f}|{a['swap'].mean()*100:.4f}|{a['time'].mean()*100:.4f}|{a['both'].mean()*100:.4f}|{interval(a['delta'],0)}|{interval(a['both']-a['old']-a['delta'],0)}|{a['diff']*100:.3f}")
    rows+=['',f"两线程 CPU，训练和验证 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。复用已有模型预测，不包括上游推断。最多三笔的实际均值 2.56618，完整图均值 4.94301。"]
    put(R/'换答案与换交卷时刻.md','\n'.join(rows)+'\n')
    print('\n'.join(a for a in rows if '验证选中）' in a or a.startswith('39 路|')))
if __name__=='__main__':main()
