from benefit49 import *
from audit32 import interval
R=O/'round49';R.mkdir(exist_ok=True,parents=True)
def pct(a):return f'{a.mean()*100:.4f}'
def verify(tag,cfg,params):
    z=data(tag);path=D/(tag+'.npz')
    assert cfg['digest']==digest(path) and cfg['code']==digest(Path(__file__).with_name('benefit49.py'))
    a=dict(np.load(path));assert np.array_equal(z['ids'],a['ids'])
    if tag=='cal':assert np.array_equal(a['train'],split(z['y']))
    else:assert not a['train'].any()
    p=route(z,dict(np.load(D/'weights.npz')))
    for k,x in p.items():assert np.allclose(a[k],x,atol=1e-8)
    ix=~a['train']
    s,qs,choices=items(z,a,ix,params if tag=='test' else None)
    assert s==cfg['stats'] and qs==params
    if tag=='cal':assert choices==cfg['picks']
    return z,a
def main():
    f=read(D/'frozen.json');r=read(D/'results.json')
    assert digest(D/'weights.npz')==f['weights']
    verify('cal',f,f['params'])
    z,a=verify('test',r,f['params']);y=z['y'][:,None];light=z['prior'][:,0,None];big=z['heavy'][:,None]
    rows=['# 等到画完后，能预测哪张画值得用更重的模型吗？','',
      '只在原 25 路模型请求继续却没有下一笔时评估。先用 25 路已有分数和上一笔信息重排。决定是否再调用 plus 时，只读取轻量预测、可见笔数及同样 25 路其他评分结果。调用之后才读取 plus 的答案。提前主动交卷的样本全部保持不变。','',
      '在原有的 24,150 张校准图中，每类 35 张训练、35 张定阈值与选方法。此前旧模型已用过校准集。新规则在全部已完成图上学习，再在实际请求落空的子集定阈值。训练中两组正误相同、换成 plus 改对、换成 plus 改错依次有 '+str(f['counts'])+' 张。小网络为一层 24 个单元，tanh 激活，交叉熵，18 轮，三次初始化平均。','',
      'margin 优先分差小，uncertain 优先最高分低。gapnet 只用分差学净收益。win 预测换后改对，net 再减改错概率，两者共享模型。shuffled 在分差十分位内打乱训练标签。history 另给两种轻量评分器的信息，disagree 是这同一个模型预测正误不同的概率。','',
      '每档选验证改对减改错最多的方法，要求调用比例距目标不超过 0.5 个百分点。并列按列出的固定次序。这里是重新划分校准集后的比较，与上轮的验证分位数不要求一致。','',
      '## 三笔档，目标为落空后约四分之一的请求','',
      '方法|验证净增|测试调用次数|全部调用 %|改对|改错|准确率 %|较分差的差（点）|约束到相同调用数量后较分差（点）','---|---|---|---|---|---|---|---|---']
    summary=[];out={};examples=[]
    for k in K:
        ask=z[f'{k}_ask'];base=z[f'{k}_base'];t=z[f'{k}_t']
        assert ((t==z['n'][:,None])|~ask).all()
        light_only=np.where(ask,light,base)
        all_heavy=np.where(ask,big,base)
        for b in RATES:
            key=f'{k}_{b}';pick=f['picks'][key];prices=f['params'][key]
            for mode in NAMES:
                u=ask&(a[mode][:,None]>=prices[mode])
                p=np.where(u,big,light_only);hit=(p==y)
                assert (p[~ask]==base[~ask]).all()
                fixed=((light_only!=y)&hit).sum();lost=((light_only==y)&~hit).sum()
                stats=r['stats'][key][mode]
                assert int(fixed-lost)==stats['net'] and u.sum()==stats['calls']
                if mode=='margin':
                    count=int(u.sum());ref=hit.mean(1);refcall=u
                # Retrospective quota comparison: identical number of requests, no deployment claim.
                ix,j=np.nonzero(ask)
                sel=np.argsort(-a[mode][ix],kind='stable')[:count]
                match=np.zeros_like(ask);match[ix[sel],j[sel]]=True
                hm=(np.where(match,big,light_only)==y).mean(1)
                if mode=='margin':assert np.array_equal(match,u)
                if key=='3_25':
                    out[mode]=u
                    note='（验证选中）' if mode==pick else ''
                    rows.append(f"{mode}{note}|{f['stats'][key][mode]['net']}|{u.sum()}|{pct(u)}|{fixed}|{lost}|{pct(hit)}|{interval(hit.mean(1),ref)}|{interval(hm,ref)}")
                if mode==pick:
                    summary.append(f"{k}|{b}|{mode}|{t.mean():.5f}|{pct(u)}|{pct(hit)}|{pct(all_heavy==y)}|{interval(hit.mean(1),ref)}")
                    if key=='3_25':
                        for sign in (1,-1):
                            d=hit.mean(1)-ref
                            for i in np.flatnonzero(sign*d>0)[:3]:
                                examples.append(f"{z['ids'][i]}|{y[i,0]}|{light[i,0]}|{big[i,0]}|{refcall[i].sum()}|{u[i].sum()}")
    rows+=['','最后一列按分数在整批测试请求内排序，取与分差组实际相同的调用数。只作等次数诊断。其他列用验证阈值逐张作答。三次等待种子合计 310,500 个决策，区间以 103,500 张原画配对，各图先平均三次。','',
      '## 各档验证选中方案','',
      '档位|目标转交 %|方法|平均笔数|全部调用 %|准确率 %|全部落空都调用 %|对分差（点）','---|---|---|---|---|---|---|---']+summary+['',
      '## 三笔档正反例','',
      '按顺序各取前三张验证选中方法改进或退步的测试图。调用数为三次等待种子中的次数。类别从 0 编号。','',
      '原图 ID|真类|轻量答案|plus 答案|分差调用数|选中方法调用数','---|---|---|---|---|---']+examples+['',
      f"复用缓存，训练和验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。调用比例不能直接换算成节省的时间。"]
    put(R/'请求结束后的转交收益.md','\n'.join(rows)+'\n')
    np.savez_compressed(D/'calls.npz',ids=z['ids'],**out)
    print('\n'.join(x for x in rows if x.startswith(('margin|','win（','net|','3|25|','5|25|'))))
if __name__=='__main__':main()