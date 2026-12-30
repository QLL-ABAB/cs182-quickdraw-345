"""Validate the learned schedule and compare to re-using the existing three components."""
from stream40_sync import delta,collect,read,digest,np,O,Path,sys,put
D=O/'step40'
names=dict(repeat_flat='旧三路固定',repeat_step='旧三路分笔',schedule_flat='新三路固定',schedule_step='新三路分笔',half_flat='新旧等权固定',half_step='新旧等权分笔',prior='上轮新三路 0.40')
def report():
    f=read(D/'frozen.json');r=read(D/'results.json')
    for fn,h in {**read(D/'manifest.json'),**r['files']}.items():assert digest(D/fn)==h
    for tag in ('cal','test'):
        with np.load(D/(tag+'.npz')) as z:d=dict(z)
        with np.load(O/'stream40'/(tag+'.npz')) as z:
            for key in ('ids','n','y'):assert np.array_equal(z[key],d[key])
            for key in ('repeat','schedule'):assert np.array_equal(z[key][:,-1],d[key][:,4])
        ids,n,y=d['ids'],d['n'],d['y']
        start=n.cumsum()-n;row=np.repeat(np.arange(len(n)),n)
        t=np.arange(len(row))-start[row]+1
        bins=np.searchsorted([1,2,3,4,7],t)
        train=row%70<35
        answers={}
        for key,z in f['cfg'].items():
            choices=d['schedule' if key=='prior' else key.split('_')[0]]
            ix=bins if key.endswith('_step') else bins*0
            answers[key]=choices[np.arange(len(t)),np.asarray(z['weights'])[ix]]
            if tag=='cal':
                for j,a in enumerate(z['weights']):
                    u=train&(ix==j)
                    if key!='prior':
                        rates=(choices[u]==y[row[u],None]).T@(1/n[row[u]])
                        assert np.isclose(rates[a],rates.max(),atol=1e-9)
                h=answers[key]==y[row]
                per_drawing=np.add.reduceat(h.astype(float),start)/n
                assert abs(per_drawing[np.arange(len(n))%70>=35].mean()-z['score'])<1e-9
    win=f['choice'];assert win==max(names,key=lambda k:f['cfg'][k]['score'])
    out=['# 真需要新增三路模型，还是给旧模型更高权重就够了？','',
         '冻结 25 路在线组合、原始停止时刻和所有分类器。旧三路已包含在组合中，重复给它们投票不增加骨干推理。新三路为课程数据训练的新坐标 Transformer、ResNet-18 和 ViT。固定系数从 0 到 5 选，分笔版本按 1、2、3、4、5 至 7、8 及以上选择。每类 70 张验证画中，35 张选系数，35 张比较方案。原先 0.40 已经用过整批验证画，后半组仅作追加检查。','',
         '选中「'+names[win]+'」。测试仍用同一批原画。','',
         '方案|系数|验证后半组逐画平均 %','---|---|---']
    for k,rule in f['cfg'].items():out.append(f"{names[k]}|"+' / '.join(str(f['grid'][i]) for i in rule['weights'])+f"|{rule['score']*100:.4f}")
    out+=['','停止策略|平均笔数|原组合 %|旧三路固定 %|旧三路 0.40 %|新三路 0.40 %|新三路减旧三路同权重差 [95%]|选中减旧三路固定差 [95%]','---|---|---|---|---|---|---|---']
    plans={'完整图':n[:,None],'最多三笔':np.minimum(n,3)[:,None]}
    with np.load(O/'vote35'/'pred.npz') as z:
        assert np.array_equal(z['ids'],ids) and np.array_equal(d['repeat'][:,0],z['top1'])
        for rule,title in [('family_history','分组等待'),('roll','多步等待')]:
            for budget in (3,2,5,7):
                plans[title+str(budget)]=np.stack([z[f'{rule}_{seed}_{budget}_t'] for seed in (42,73,91)],1)
    for title,s in plans.items():
        assert ((s>0)&(s<=n[:,None])).all()
        j=start[:,None]+s-1
        def score(a):return (a[j]==y[:,None]).mean(1)
        base=score(d['repeat'][:,0]);old=score(answers['repeat_flat']);dup=score(d['repeat'][:,4]);new=score(answers['prior'])
        out.append(f'{title}|{s.mean():.5f}|{base.mean()*100:.4f}|{old.mean()*100:.4f}|{dup.mean()*100:.4f}|{new.mean()*100:.4f}|{delta(new,dup)}|{delta(score(answers[win]),old)}')
    out+=['',f"区间按原画配对，单位为百分点。验证 {f['seconds']:.1f} 秒，测试回放 {r['seconds']:.1f} 秒，不含已有骨干推理。"]
    put(O/'round40'/'重复投票.md','\n'.join(out)+'\n');print('verified',len(row))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'step40')
    report()
