"""Verify realized costs, expert access and predictions for every drawing."""
from sync39 import O,read,put,np,interval,digest,sys,Path,collect
D=O/'request47';W=O/'roll43';R=O/'round47';A=O/'external47'
def table(tag):
    f=read(D/('frozen.json' if tag=='cal' else 'results.json'))
    assert digest(D/(tag+'.npz'))==f['digest'] and f['script']==digest(Path(__file__).with_name('request47.py'))
    assert f['expert']==digest(A/'lock.json') and f['wait']==digest(W/'model.pt')
    z=dict(np.load(D/(tag+'.npz')));n=z['n'];y=z['y']
    assert np.all(np.bincount(y)==(35 if tag=='cal' else 300))
    w=dict(np.load(W/(tag+'.npz')))
    original=dict(np.load(O/'eof47'/(tag+'_audit.npz')))
    if tag=='cal':
        take=np.ones(len(w['ids']),bool)
        for k in range(345):
            i=np.flatnonzero(w['y']==k)
            take[np.random.default_rng([47,k]).permutation(i)[:35]]=False
    else:take=np.ones(len(n),bool)
    for k in ('ids','n','y'):assert np.array_equal(w[k][take],z[k])
    assert np.array_equal(original['expert'][take],z['expert'])
    start=(w['n'].cumsum()-w['n'])[take,None]
    assert z['estimated'].shape==(n.sum(),4) and np.allclose(z['estimated'].sum(1),1)
    rows={}
    for name,stats in f['stats'].items():
        ask=z[name+'_ask'];t=z[name+'_t']
        assert (t>0).all() and (t<=n[:,None]).all() and (t[ask]==np.broadcast_to(n[:,None],t.shape)[ask]).all()
        p=w['new'][start+t-1]
        new=np.where(ask,z['expert'][:,None],p)
        ok=(new==y[:,None]);base=(p==y[:,None])
        for key,a in [('acc',ok),('raw',base),('calls',ask),('steps',t)]:assert abs(a.mean()-stats[key])<1e-9
        rows[name]=dict(hit=ok.mean(1),raw=base.mean(1),steps=t.mean(1),calls=ask.mean(1),p=new,t=t)
    return rows,z['ids']
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'request47')
    for file,val in read(D/'manifest.json').items():assert digest(D/file)==val
    f=read(D/'frozen.json');res=read(D/'results.json')
    assert f['params']==res['params'] and digest(D/'model.pt')==f['model']
    v,ids=table('cal');t,ids2=table('test')
    assert not np.intersect1d(ids,ids2).size
    lines=['# 要不要主动等待一次结束通知？','',
      '上轮的逐笔规则在请求下一笔却发现流已结束时才使用完整图模型。本实验问，在作决定前先估计这次请求能不能挽救一个错误，是否值得改变请求时机。输入只用可见的 25 路预测及历史，结束信号只在请求发出后检查。','',
      '原 24,150 张校准图每类随机拆成各 35 张，12,075 张拟合，12,075 张重新校准并选型。整个集合曾参与旧模型选型，本实验是探索性复用。训练标签有四种，分别是还有下一笔、已完且正误不变、已完由错变对、已完由对变错。各有 '+str(f['meta']['counts'])+' 个前缀。三次初始化的 64、32 两层隐藏网络，四分类交叉熵，批量 1,024，AdamW 学习率 0.003，十轮。','',
      '原等待分数加预期改对概率减改错概率为 net。odds 再除以尚未结束的概率（分母至少 0.2，增量最多 ±0.4），half 只加一半。gain 只加改对概率。fake、sham 在相同原画笔数内打乱末笔收益标签，分别对应 net、odds。original 使用相同原等待分数，阈值也重新校准。所有方法都只在请求落空时调用同一个完整图模型。','',
      '每档校准时，各种子平均笔数与固定上限的差须小于 0.005 笔，按换答案后的准确率选方案。选型和阈值在测试前冻结。三种初始化按原画平均后做配对，95% 区间没有多重比较校正。测试笔数允许自然偏离，要一并比较。','',
      '方法|验证 %|原答案测试 %|落空换后测试 %|实际笔数|调用 %|对 original 差（点）|笔数差','---|---|---|---|---|---|---|---']
    for k in '235':
        choose=max([key for key in v if key[0]==k and f['stats'][key]['error']<.005],key=lambda key:v[key]['hit'].mean())
        assert choose==f['choices'][k]
        base=t[k+'_original']
        for key,a in t.items():
            if key[0]!=k:continue
            mark='（验证选中）' if choose==key else ''
            lines.append(f"{key}{mark}|{v[key]['hit'].mean()*100:.4f}|{a['raw'].mean()*100:.4f}|{a['hit'].mean()*100:.4f}|{a['steps'].mean():.5f}|{a['calls'].mean()*100:.3f}|{interval(a['hit'],base['hit'])}|{(a['steps']-base['steps']).mean():+.5f}")
    lines+=['','## 三笔档的等结构打乱对照','']
    for x,y in [('3_net','3_fake'),('3_odds','3_sham')]:
        a=t[x];b=t[y]
        lines.append(f"- {x} 减 {y} 为 {interval(a['hit'],b['hit'])} 个百分点，笔数差 {(a['steps']-b['steps']).mean():+.5f}。")
    lines+=['',f"两线程 CPU 训练和校准 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。复用此前分类概率，未计入 25 路网络和完整图模型的运行时间。"]
    put(R/'预测结束通知的价值.md','\n'.join(lines)+'\n')
    print('\n'.join(x for x in lines if x.startswith(('3_','- 3_'))))
if __name__=='__main__':main()
