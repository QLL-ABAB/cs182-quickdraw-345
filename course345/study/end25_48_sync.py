"""Offline audit of true failed-next-input requests; no heavy model at voluntary submission."""
from vote48_sync import *
D=O/'end25_48'
M=['current','change','prior']
def load(tag,source):
    file=D/(tag+'.npz')
    assert digest(file)==source['digest']
    z=dict(np.load(file))
    a=dict(np.load(O/'eof47'/(tag+'_audit.npz')))
    for k in ('ids','n','y'):assert np.array_equal(z[k],a[k])
    ask=a['future_3_ask']
    for name in M:
        hit=z[name][:,0]==z['y']
        assert [hit.sum(),(hit[:,None]&ask).sum()]==source['stats'][name]
    return z,a
def main():
    _,f,res=sync('end25_48')
    assert f['parent']==digest(Path(__file__).with_name('vote48.py')) and f['model']==digest(D/'model.pt')
    assert f['sources']==read(O/'vote48'/'trained.json')['sources'][:25]
    name=f['selected']
    assert name==max(M,key=lambda k:f['stats'][k][1])
    val,v=load('cal',f)
    # Fixed call fractions; no choice of thresholds from test statistics.
    plan={}
    for k in (2,3,5):
        mask=v[f'future_{k}_ask']
        p=val[name+'_p'];gap=p[:,0]-p[:,1]
        plan[k]={b:float(np.quantile(np.repeat(gap,mask.sum(1)),b)) for b in (.10,.25,.50,.75)}
    path=D/'call_thresholds.json'
    if not path.exists():put(path,json.dumps(plan,indent=2))
    assert read(path)==json.loads(json.dumps(plan))
    z,a=load('test',res)
    assert not np.intersect1d(v['ids'],a['ids']).size
    lines=['# 请求下一笔却拿不到时，复用已有 25 路能做到多少？','',
       '完整图评分器只在输入确已结束后介入，主动交卷一律保留原答案。分类器仍是原先运行的 25 路网络，复用当前和上一步的前五名，训练一个小网络专门在完成时挑答案，不增加视觉网络。阈值和候选在测试前锁定。后面的按比例转交是单独的探索性成本分析，只用验证分布确定分差阈值。','',
       '51,750 张原画用于拟合，其中 51,034 张的真类位于当前总分前十名，另外的图不计算分类损失。三个随机种子，两个隐藏层 48、16，八轮，批量 2,048，AdamW 初始学习率 0.004。current 只给当前支持，change 加入各模型相对上笔的支持变化，prior 则直接给上一笔支持。校准 24,150 张，按三笔档原等待模型请求落空时改对总数选择 '+name+'。','',
       '## 只能在请求落空时换答案','',
       '档位|模型|完整图单用 %|落空请求答对 %|整体 %|平均笔数|相对原策略差（点）|plus 减本项（点）','---|---|---|---|---|---|---']
    more=[];y=z['y'][:,None]
    for k in (2,3,5):
        key=f'future_{k}';ask=a[key+'_ask'];base=a[key+'_base'];t=a[key+'_t']
        assert (t[ask]==np.broadcast_to(z['n'][:,None],ask.shape)[ask]).all()
        plus=a['expert'][:,None]
        ref=(base==y).mean(1);full=(np.where(ask,plus,base)==y).mean(1)
        for item in ['原策略']+M+['plus']:
            p=base if item=='原策略' else plus if item=='plus' else z[item][:,0,None]
            single='83.2531' if item=='原策略' else f'{100*(p==y).mean():.4f}'
            pred=np.where(ask,p,base);hit=pred==y
            assert np.array_equal(pred[~ask],base[~ask])
            lines.append(f"{k}|{item}|{single}|{hit[ask].mean()*100:.4f}|{hit.mean()*100:.4f}|{t.mean():.5f}|{interval(hit.mean(1),ref)}|{interval(full,hit.mean(1))}")
        p=z[name+'_p'];gap=p[:,0]-p[:,1];light=z[name][:,0,None]
        simple=(np.where(ask,light,base)==y).mean(1)
        for rate,threshold in plan[k].items():
            use=ask&(gap[:,None]<=threshold)
            active=np.where(ask,np.where(use,plus,light),base)
            expected=simple+(full-simple)*use.sum()/ask.sum()
            hit=(active==y).mean(1)
            more.append(f"{k}|{rate:.0%}|{use.sum()/ask.sum()*100:.2f}|{use.mean()*100:.3f}|{hit.mean()*100:.4f}|{interval(hit,expected)}|{interval(full,hit)}")
    lines+=['','## 只在轻量评分器分差较小时使用 plus','',
        '分差是第一名和第二名的分数之差。按验证集落空请求中的分位数设阈值，不知未来画长。随机转交参照使用同样的平均调用率，报告其解析期望。按原画配对，三次等待初始化先平均。这里只衡量请求次数，未测端到端推断耗时。','',
        '档位|预设转交比例|落空中实际转交 %|全部中调用 plus %|整体 %|较等次数随机期望差（点）|全部用 plus 减本项（点）','---|---|---|---|---|---|---']+more+['',
        f"两线程 CPU 复用预测，训练和验证 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。所有实验共享同一批测试原画，不保证新数据也有相同效果。"]
    put(R/'只换末笔评分器.md','\n'.join(lines)+'\n')
    print('\n'.join(a for a in lines if a.startswith('3|')))
if __name__=='__main__':main()