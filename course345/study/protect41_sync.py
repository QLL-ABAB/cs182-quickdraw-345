"""Compare disjoint parts of the loss; verify exact input-pair schedule and test replay."""
from progress36_sync import *
T=O/'round41';C=O/'protect41'
arms=dict(ce='只做分类',monotone='整体保护',capped='只保护答对且限幅',correct='只保护答对不限幅',wrong='只保护原来答错',rivals='按竞争类别分别保护')
def report41():
    rows=[];val=[];seen={};logs=[]
    base=read(D/'ce'/'config.json')
    for k,label in arms.items():
        root=(D if k in ('ce','monotone','capped') else C)/k
        if not (root/'config.json').exists():continue
        cfg=read(root/'config.json');cfg['tag']='ce';assert cfg==base
        hist=read(root/'history.json') if (root/'history.json').exists() else []
        for x in hist:
            assert x['n']==483000 and x['views']==966000
            assert x['signature']==seen.setdefault(x['epoch'],x['signature'])
        logs.append(f"|{label}|{len(hist)}/3|{sum(x['seconds'] for x in hist):.1f}|")
        if not (root/'frozen.json').exists():continue
        f=read(root/'frozen.json')
        assert f['sha256']==digest(root/'model.pt')
        vid,v=replay(root,'val',f)
        val.append((k,v,vid))
        if not (root/'results.json').exists():continue
        tid,t=replay(root,'test',f)
        assert not np.intersect1d(vid,tid).size
        rows.append((k,t,tid))
    if len(rows)>3:
        lock=read(C/'frozen.json')
        assert lock['selected']==max(lock['arms'],key=lambda k:sum(lock['arms'][k][s]['acc'] for s in ('full','policy')))
    out=['# 为什么保护上一笔的正确判断不如整体保护？','',
         '同一 ImageNet 初始化后在课程集训练的 ResNet-50，三轮，两个相邻可见前缀和相同增强，实际原画顺序与前缀索引已逐轮核对。每步分类外，只要真实类相对最强错误类的领先缩小，就加上缩小量的 0.12 倍，上一笔不接收该项梯度。限幅组只在上一笔正确时启用，并把保护目标截到 1。新增两组将整体项按是否已答对拆开，第三组在最强错误类改变时分别跟踪前后两个对手并平均。','',
         '所有收益均在同批原画上配对。改错和纠错按每张至少两笔的画先算转移次数占相邻笔对数，再对画平均。区间反映测试画变动，未覆盖重新训练的波动。没有把验证结果当作测试结果。','',
         '训练进度|轮次|训练秒数（不含回放）','---|---|---',*logs]
    for title,table in [('验证集',val),('测试集',rows)]:
        out+=['','## '+title,'','方法|完整图 %|最多三笔 %|置信度停止 %|平均笔数|相邻改错 %|相邻纠错 %','---|---|---|---|---|---|---']
        for k,t,i in table:
            assert np.array_equal(i,table[0][2])
            out.append(f"{arms[k]}|{t['full'].mean()*100:.3f}|{t['fixed'].mean()*100:.3f}|{t['policy'].mean()*100:.3f}|{t['policy_cost'].mean():.5f}|{t['loss'].mean()*100:.3f}|{t['gain'].mean()*100:.3f}")
    result={k:t for k,t,i in rows}
    out+=['','## 测试配对差（百分点）与近似 95% 区间','','左减右|完整图|最多三笔|置信度停止|相邻改错|相邻纠错','---|---|---|---|---|---']
    for a,b in [('monotone','ce'),('capped','monotone'),('correct','capped'),('correct','monotone'),('wrong','ce'),('wrong','monotone'),('rivals','monotone')]:
        if a in result and b in result:out.append(arms[a]+' 减 '+arms[b]+'|'+'|'.join(interval(result[a][j],result[b][j]) for j in ('full','fixed','policy','loss','gain')))
    put(T/'保护项拆分.md','\n'.join(out)+'\n')
    print('verified tests',list(result))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'protect41')
    report41()
