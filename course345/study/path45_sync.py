"""Local validation, pre-registered branch selection and temporal transition audit."""
from progress36_sync import *
from fetch45 import fetch
C=O/'path45';R=O/'round45';BASE=O/'cons32/focus'
LABELS=dict(iid='随机位移',grouped='方向聚集',mix='随机二选一',short='选短',long='选长')
def iid():
    dest=C/'iid';h=read(BASE/'history.json')
    cf=read(BASE/'frozen.json')
    assert digest(BASE/'model.pt')==cf['sha256']
    q=next(v['q'] for v in cf['thresholds'] if v['rule']=='confidence' and v['k']==3)
    for tag in ('val','test'):
        with np.load(dest/(tag+'.npz')) as z:
            n,y,c,p=z['n'],z['y'],z['top'],z['prob']
        start=n.cumsum()-n;last=start+n-1
        ready=p[:,0]>=q;ready[last]=True
        t=np.minimum.reduceat(np.where(ready,np.arange(len(c)),len(c)),start)
        info=dict(q=q,sha256=cf['sha256'])
        for name,j in [('full',last),('fixed',start+np.minimum(n,3)-1),('policy',t)]:
            info[name]=dict(mean=float((j-start+1).mean()),acc=float((c[j,0]==y).mean()),correct=int((c[j,0]==y).sum()))
        if tag=='test':
            old=read(BASE/'results.json')
            for key,prior in [('full',old['curves'][-1]),('fixed',old['curves'][2]),('policy',next(v for v in old['policies'] if v['rule']=='confidence' and v['k']==3))]:
                assert info[key]['correct']==prior['correct']
        put(dest/('frozen.json' if tag=='val' else 'results.json'),json.dumps(info,indent=2))
    return h
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec as l
        collect(l,'path45')
        if not (C/'iid/test.npz').exists():fetch(l,'cons32/focus',C/'iid',['val.npz','test.npz'])
    plan=read(C/'plan.json')
    assert digest(Path(__file__).with_name('path45.py'))==plan['script']
    prior=iid()
    out=['# 同一组点，怎样移动更有用？','',
         '课程坐标 Transformer 从同一个从零训练的几何增强检查点继续四轮，每轮 483,000 张画，批量 256。每张画有两个视图，共用全局几何变化。第二个视图有一半概率改变首笔最多八个相邻点，每轴偏移 4 或 8。两个视图都预测类别，另加预测一致性损失。前三笔原本答对、改后答错时额外加权。','',
         '方向聚集将同方向位移排到一起，随机二选一在原随机排列和聚集排列之间等概率选择。选短和选长只比较这两种排列产生的首笔折线长度。可见前缀、改动点、位移集合、总位移和优化设置均相同。只从可见的首笔计算长度，推断不输入增强或原始参照。','',
         '原随机组复用 cons32/focus，其他组逐轮核对前缀索引。用验证集完整图和置信度停止准确率之和选型后才测试新模型。训练秒数不含最后的逐笔回放。','',
         '方案|完成轮数|训练秒数|改图数|选聚集比例 %|两候选平均线长|实际选中平均线长','---|---|---|---|---|---|---']
    tables={'val':{},'test':{}};ids={};refs={}
    for k,title in LABELS.items():
        dest=C/k
        hist=prior if k=='iid' else read(dest/'history.json') if (dest/'history.json').exists() else []
        if k!='iid' and (dest/'config.json').exists():
            c=read(dest/'config.json');c['arm']='focus'
            assert c==read(BASE/'config.json')
        for j,row in enumerate(hist):
            assert row['signature']==prior[j]['signature'] and row['train_n']==483000
            if k!='iid':
                a=np.array(row['geometry'])[[0,2,3]]
                assert np.allclose(refs.setdefault(j,a),a,rtol=1e-6)
        runtime=sum(a['seconds'] for a in hist)
        row=f"{title}|{len(hist)}/4|{runtime:.1f}"
        if k=='iid' or not hist:row+='|—|—|—|—'
        else:
            g=np.sum([v['geometry'] for v in hist],axis=0)
            row+=f"|{int(g[0])}|{100*g[1]/g[0]:.3f}|{g[2]/g[0]:.3f} / {g[3]/g[0]:.3f}|{g[4]/g[0]:.3f}"
        out.append(row)
        if not (dest/'frozen.json').exists():continue
        cfg=read(dest/'frozen.json')
        if k!='iid':assert digest(dest/'model.pt')==cfg['sha256']
        for split in ('val','test'):
            if split=='test' and not (dest/'results.json').exists():continue
            i,z=replay(dest,split,cfg)
            assert np.array_equal(ids.setdefault(split,i),i)
            tables[split][k]=z
    assert not np.intersect1d(ids['val'],ids['test']).size
    if (C/'frozen.json').exists():
        pick=read(C/'frozen.json')['selected']
        assert pick==max(plan['arms']+['iid'],key=lambda k:sum(tables['val'][k][s].mean() for s in ('full','policy')))
        out+=['','验证选中'+LABELS[pick]+'。']
    for tag,title in [('val','验证'),('test','测试')]:
        out+=['','## '+title,'','组别|完整图 %|最多三笔 %|固定平均笔数|置信度停止 %|平均笔数|相邻改错 %|相邻纠错 %','---|---|---|---|---|---|---|---']
        for k,z in tables[tag].items():
            out.append(f"{LABELS[k]}|{100*z['full'].mean():.3f}|{100*z['fixed'].mean():.3f}|{z['fixed_cost'].mean():.5f}|{100*z['policy'].mean():.3f}|{z['policy_cost'].mean():.5f}|{100*z['loss'].mean():.3f}|{100*z['gain'].mean():.3f}")
    out+=['','## 测试配对差与近似 95% 区间','',
        '测试按原画配对，相邻变化率先在每张至少两笔的画内算比例。置信度在验证集按最多三笔的实际均值校准。','',
        '左减右（百分点）|完整图|最多三笔|置信度停止|相邻改错|相邻纠错','---|---|---|---|---|---']
    te=tables['test']
    for x,y in [('short','long'),('short','mix'),('long','mix'),('grouped','iid'),('short','iid'),('long','iid')]:
        if x in te and y in te:out.append(LABELS[x]+' 减 '+LABELS[y]+'|'+'|'.join(interval(te[x][s],te[y][s]) for s in ('full','fixed','policy','loss','gain')))
    put(R/'位移排列训练.md','\n'.join(out)+'\n')
    print('val',list(tables['val']),'test',list(te))
if __name__=='__main__':main()
