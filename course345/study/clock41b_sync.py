"""Verify all stop indices and cross both classification choices at each saved timestamp."""
from sync39 import *
D=O/'clock41b'
names=dict(orig='原输入原标签',label='仅改标签',input='仅改输入',both='输入标签都改',trust='预测当前能否答对',future='折外续看',persist='换答案时多等')
def detail(x,y):
    d=x*1.-y;v=d.mean()*100;err=196*d.std(ddof=1)/len(x)**.5
    return f'{v:+.3f} [{v-err:+.3f}, {v+err:+.3f}]'
def report():
    f,res=verified('clock41b')
    out=['# 换了分类答案，还需要重新学什么时候提交吗？','',
         '冻结原有 25 路在线分类器，含通用图像预训练。原答案是原组合首选。重加权答案给已计算的坐标 Transformer、ResNet-18 和 ViT 三路的平均分再加 0.5 倍权重。三者都来自原组合，无需再次运行骨干。','',
         '类别融合器训练、等待训练、等待校准分别用每类 150、80、70 张不同的验证画。输入改动指把原组合的可见候选、分数和各组支持替换为重加权后的版本。标签改动指计算下一笔对错变化时也用重加权答案。另比较预测当前答对概率、换答案时扣 0.05 提交分，以及允许继续多等的折外方案。','',
         '折外续看把等待训练画随机分成两半。每半用另一半训练的一笔模型来模拟多等，一笔净收益不超过 0.075 时停止。监督值为最终是否答对减去当前是否答对，再减去第一笔以后每追加一笔的 0.075 成本。只在训练时使用未来结果。部署只用当前与过去的分数，每笔重新决定。所有等待头宽度 96、48，训练十轮，三次独立训练按原画配对平均。','',
         '验证阶段的置信度对照存在一次符号写反。该次只做验证，已弃用。以下全组重新训练，已检查阈值对应的平均笔数。']
    for tag in ('cal','test'):
        with np.load(D/(tag+'.npz')) as z:t=dict(z)
        with np.load(O/'step40'/(tag+'.npz')) as z:
            for key in ('n','ids','y'):assert np.array_equal(t[key],z[key])
            assert np.array_equal(t['old'],z['repeat'][:,0]) and np.array_equal(t['new'],z['repeat'][:,5])
        n=t['n'];y=t['y'];start=n.cumsum()-n
        if tag=='cal':val=t['ids']
        else:assert not np.intersect1d(val,t['ids']).size
        ref=f['stats'] if tag=='cal' else res['stats']
        scores={};cost={};stops={}
        for b in (2,3,5):
            for arm in names:
                p=[f'{arm}_{s}_{b}' for s in f['seeds']]
                time=np.column_stack([t[key] for key in p])
                assert ((time>=1)&(time<=n[:,None])).all()
                if tag=='cal':assert np.max(abs(time.mean(0)-np.minimum(n,b).mean()))<.005
                j=start[:,None]+time-1
                a=t['new'][j]==y[:,None];o=t['old'][j]==y[:,None]
                assert np.array_equal(np.array([ref[key] for key in p]),np.column_stack([a.sum(0),time.sum(0),o.sum(0)]))
                scores[b,arm]=a.mean(1),o.mean(1);cost[b,arm]=time.mean();stops[b,arm]=time
            if tag=='cal':
                assert max(names,key=lambda a:sum(ref[f'{a}_{s}_{b}'][0] for s in f['seeds']))==f['choices'][str(b)]
        if tag=='cal':
            out+=['','## 验证选择','']
            for b in (2,3,5):out.append(f"- {b} 笔档，{names[f['choices'][str(b)]]}。")
            continue
        with np.load(O/'vote35'/'pred.npz') as old:
            assert np.array_equal(t['ids'],old['ids'])
            agreements=[(stops[b,'orig']==np.stack([old[f'family_history_{s}_{b}_t'] for s in f['seeds']],1)).mean() for b in (2,3,5)]
        out+=['','## 测试集','',
             f"共 {len(y):,} 张、{len(t['new']):,} 个可见前缀。重加权答案完整图 {(t['new'][n.cumsum()-1]==y).mean():.4%}，最多三笔 {(t['new'][start+np.minimum(3,n)-1]==y).mean():.4%}。重新训练的原停止头与旧记录逐图逐种子的时刻吻合率为 "+'、'.join(f'{x:.3%}' for x in agreements)+'。','',
            '预算|训练方案|平均笔数|原答案 %|重加权答案 %|只换答案差 [95%]|固定新答案换时刻差 [95%]','---|---|---|---|---|---|---']
        for b in (3,2,5):
            for arm,label in names.items():
                a,o=scores[b,arm]
                star='（选中）' if f['choices'][str(b)]==arm else ''
                out.append(f'{b}|{label}{star}|{cost[b,arm]:.5f}|{100*o.mean():.4f}|{100*a.mean():.4f}|{detail(a,o)}|{detail(a,scores[b,"orig"][0])}')
        out+=['','## 三笔档，在同一个重加权回答规则下比较','',
              '比较|准确率差（百分点）[95%]|平均笔数差|停止时刻不同的比例','---|---|---|---']
        for a,b in [('label','orig'),('input','orig'),('both','orig'),('future','both'),('persist','both'),('both','trust')]:
            out.append(f'{names[a]} 减 {names[b]}|{detail(scores[3,a][0],scores[3,b][0])}|{cost[3,a]-cost[3,b]:+.5f}|{(stops[3,a]!=stops[3,b]).mean():.2%}')
    out+=['','## 三笔档把等待时间从哪些画移到了哪些画？','',
        '固定重加权答案，逐个种子比较折外续看与原停止头。提前与推迟两组都列出改对和改错次数，净变化包含两组。','',
        '种子|提前图数|提前改对 / 改错|推迟图数|推迟改对 / 改错|总笔数差|净增正确数|准确率差（百分点）[95%]','---|---|---|---|---|---|---|---']
    for i,seed in enumerate(f['seeds']):
        a=stops[3,'orig'][:,i];b=stops[3,'future'][:,i]
        x=t['new'][start+a-1]==y;z=t['new'][start+b-1]==y
        assert np.array_equal(x[a==b],z[a==b])
        items=[str(seed)]
        for mask in (b<a,b>a):
            items.extend([str(mask.sum()),f'{(mask&~x&z).sum()} / {(mask&x&~z).sum()}'])
        out.append('|'.join(items+[str(int(b.sum())-int(a.sum())),str(int(z.sum())-int(x.sum())),detail(z,x)]))
    out+=['',f"训练及校准 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒，不含原骨干训练及缓存。测试画已经复用，区间只反映原画抽样。"]
    put(O/'round41'/'改答案还是改时刻.md','\n'.join(out)+'\n');print('verified',len(y))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'clock41b')
    report()
