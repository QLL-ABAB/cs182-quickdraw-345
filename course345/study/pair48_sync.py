from vote48_sync import *
D=O/'pair48'
def evaluate(tag,stats):
    z=dict(np.load(D/(tag+'.npz')))
    with np.load(O/('order44' if tag in ('iid','cluster') else 'proxy44')/(tag+'.npz')) as ref:
        for key in ['ids','n','y']+[f'{k}_{q}_t' for k in (2,3,5) for q in ('plain','paired')]:assert np.array_equal(z[key],ref[key])
        assert np.array_equal(z['old'],ref['latest'])
    n=z['n'];y=z['y'];start=n.cumsum()-n
    g=1 if tag in ('clean','calibration') else 9
    assert (z['ids'].reshape(-1,g)==z['ids'][::g,None]).all()
    rows={}
    for key,a in stats.items():
        p=z[key];hit=p==np.repeat(y,n)
        assert hit[start+n-1].sum()==a['full'] and hit[start+np.minimum(3,n)-1].sum()==a['fixed']
        for rule in ('3_plain','2_paired','3_paired','5_paired'):
            t=z[rule+'_t'];assert ((t>=1)&(t<=n)).all()
            choice=p[start+t-1].reshape(-1,g)
            ok=choice==y[::g,None];t=t.reshape(-1,g)
            x=dict(hit=ok[:,0],t=t,choice=choice,y=y[::g],ids=z['ids'][::g],full=hit[start+n-1],fixed=hit[start+np.minimum(3,n)-1])
            if g==9:
                bad=~ok[:,1:]&(t[:,1:]<t[:,:1])
                x.update(robust=ok.all(1),edit=ok[:,1:].mean(1),bad=bad,early=bad.any(1))
                if rule=='3_paired':assert x['robust'].sum()==a['robust'] and ok[:,1:].sum()==a['edited']
            if rule=='3_paired':assert ok.sum()==a['correct']
            rows[key,rule]=x
    return rows
def main():
    _,f,res=sync('pair48')
    assert digest(D/'model.pt')==f['sha'] and f['core']==digest(Path(__file__).with_name('vote48.py'))
    for name,h in res['files'].items():assert digest(D/name)==h
    data={k:evaluate(k,s) for k,s in {**f['stats'],**res['stats']}.items()}
    cs,vs=f['stats']['calibration'],f['stats']['validation']
    allowed=[k for k in cs if cs[k]['correct']>=cs['old']['correct']-.0025*24150 and vs[k]['edited']>=vs['old']['edited']-.0025*3450*8]
    assert allowed==f['eligible'] and max(allowed,key=lambda k:(vs[k]['robust'],cs[k]['correct']))==f['selected']
    rows=['# 笔画变形后，应该保留哪一笔的判断？','',
       '课程数据从零训练的坐标 Transformer 和图像 ResNet-18。原组合根据两者前五名按 75 比 25 加权。所有新方法直接给两路候选评分，完全保留每幅画原有的交卷笔数，隔离改答案的作用。','',
       '每次训练复用 69,000 幅干净原画，加上 6,900 幅画各八种首笔改动，或八次重复原图。613,850 个前缀。每位候选输入当前两路概率、平方根、对数、各前两名概率与已见笔数。三个种子分别训练 48、16 两层网络，八轮，按概率平均。训练时真类不在候选中就跳过，测试全部保留。','',
       'current 只用当前概率。prior 加入上一笔对同类别的支持。same 输入同模型同类别的支持变化。sorted 将两路支持各自排序再求差。clean 和 same 用完全相同的网络，但以原图代替训练中的改图。','',
       '按三笔档风险等待时刻评估。24,150 幅干净校准图与 3,450 幅编辑验证图准确率各最多下降 0.25 点，再按九版全对数选型。选中 '+f['selected']+'。完整图和固定三笔均使用同一逐笔分类器，不用结束通知。','',
       '方法|验证九版全对数|干净完整图 %|最多三笔 %|普通等待 %|风险等待 %|风险等待比原组合（点）','---|---|---|---|---|---|---']
    clean=data['clean'];base=clean['old','3_paired']
    for k in cs:
        a=clean[k,'3_paired']
        rows.append(f"{k}|{vs[k]['robust']}|{a['full'].mean()*100:.3f}|{a['fixed'].mean()*100:.3f}|{clean[k,'3_plain']['hit'].mean()*100:.3f}|{a['hit'].mean()*100:.3f}|{interval(a['hit'],base['hit'])}")
    rows+=['',f"干净普通等待 {clean['old','3_plain']['t'].mean():.5f} 笔，风险等待 {base['t'].mean():.5f} 笔。各个方法交卷时刻逐张相同。差按原画配对，95% 区间未校正多重比较。提前错指任一改动比原画早交卷且答错，仅对双方原画都答对者比较。第四组两种排列共享原画，不相加。以下为对已有测试集的机制诊断。"]
    for tag in ('iid','cluster','third','second'):
        d=data[tag]
        rows+=['','## '+tag,'','比较|交卷策略|九版全对差（点）|改图准确率差（点）|共同正确|提前错差（点）|改图笔数','---|---|---|---|---|---|---']
        for rule in ('3_paired','3_plain','2_paired','5_paired'):
            for first,other in [('same','sorted'),('same','clean'),('same','current'),('same','old'),('current','old')]:
                a=d[first,rule];b=d[other,rule];keep=a['hit']&b['hit']
                assert np.array_equal(a['t'],b['t'])
                rows.append(f"{first} 减 {other}|{rule}|{interval(a['robust'],b['robust'])}|{interval(a['edit'],b['edit'])}|{keep.sum()}|{interval(a['early'][keep],b['early'][keep])}|{a['t'][:,1:].mean():.5f}")
    rows+=['','## 同样的输入与交卷笔数，改变答案的正例和反例','',
          '第四组随机排列，原图均正确，按文件顺序各取三例。类别从 0 编号。','',
          '原画 ID|类别|编辑序号|原图交卷|编辑交卷|same 答案|原答案','---|---|---|---|---|---|---']
    a,b=[data['iid'][k,'3_paired'] for k in ('same','old')]
    for x,y in [(a,b),(b,a)]:
        m=x['bad']&(y['choice'][:,1:]==y['y'][:,None])
        for i in np.flatnonzero(x['hit']&y['hit']&m.any(1))[:3]:
            j=np.flatnonzero(m[i])[0]+1
            rows.append(f"{x['ids'][i]}|{x['y'][i]}|{j}|{x['t'][i,0]}|{x['t'][i,j]}|{a['choice'][i,j]}|{b['choice'][i,j]}")
    rows+=['',f"两线程 CPU，复用已缓存预测，训练验证 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。"]
    put(R/'只改变答案的抗扰对照.md','\n'.join(rows)+'\n')
    print('\n'.join(r for r in rows if r.startswith(('same|','current|','old|','same 减 clean|3_paired','current 减 old|3_paired'))))
if __name__=='__main__':main()