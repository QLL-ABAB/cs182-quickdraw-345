from spend49 import *
from audit32 import interval
f=read(D/'frozen.json');r=read(D/'results.json')
assert f['code']==r['code']==digest(Path(__file__).with_name('spend49.py'))
L=['# 分歧时多看一笔，能否补偿其他画提前交卷的风险？','',
'两路从零训练的模型分别看坐标和图像。最终始终按坐标 Transformer 75%、ResNet-18 25% 合并前五名，固定三笔及完整图沿用原预测。只修改何时交卷。',
'',
'paired 是原风险等待规则。disagree 在原本准备交卷时，若原答案和当前两路分数重排结果不同，就请求下一笔，随后必须提交。若没有下一笔就提交原答案。为节省相应笔数，当普通等待已允许交卷、风险等待仍建议继续、四种读法又完全同意时，以校准概率提前交卷。四种读法为原加权、当前分数重排、加入上笔支持、加入支持变化。它们复用同两个网络。',
'',
'对照 random 在相同笔序按校准频率随机续看，沿用同样的提前交卷规则。unfunded 只加笔，不提前交卷。opposition 要求其余三种读法一致反对，history 看支持变化重排是否反对，flip 要求本笔改判且当前重排支持上笔答案。',
'',
f"校准原画 24,150 张。三笔档有 {f['params']['3']['disagree']['delay']} 张分歧后可多看一笔，{f['params']['3']['disagree']['early']} 张可省笔，提前交卷概率 {100*f['params']['3']['disagree']['q']:.3f}%。模拟 {B} 次随机数，同一原画的各版本和策略共用随机数。每档要求校准平均笔数差小于 0.001、校准与验证编辑准确率分别最多降 0.25 点、验证编辑最多多用 0.02 笔，再按原画及八版全部正确率选，2、3、5 笔分别选中 "+'、'.join(f['winners'].values())+'。以下保留失败候选。',
'','## 普通测试集','',
'档位|方法|准确率 %|平均笔数|相对 paired（百分点）','---|---|---|---|---']
Q=['','## 三笔档下的同图压力检验','',
'验证 3,450 张，测试每组 10,350 张，同一组的不同排列共用原画。九版全对要求同一图的原画与八份改图全对。提前错指原图正确时，至少有一份改图更早提交且出错。只在校准原画上对齐笔数，因此逐行列出编辑后的实际开销。','',
'组别|方法|编辑准确率 %|编辑笔数|九版全对 %|提前错 %','---|---|---|---|---|---']
T=['','## 分歧续看减对照，差值及近似 95% 区间（百分点）','',
'先按原画平均随机重复，再按原画配对。提前错差值只用两种策略在原图都答对的样本，比率用线性化近似。分组、策略及既有测试集有重复使用，区间未作多重校正。随机对照匹配校准频率，实际编辑笔数仍有细微差异。','',
'组别|对照|编辑准确率差|九版全对差|共同原图答对时提前错差','---|---|---|---|---']
C=['','## 第一组随机数的例子，第四组随机排列','',
'原图编号|真类|编辑编号|原规则原图 / 改图笔数|分歧规则原图 / 改图笔数|改图答案变化','---|---|---|---|---|---']
for tag,entry in dict(calibration=f['calibration'],validation=f['validation'],**r['results']).items():
    d=load(tag);p=D/(tag+'.npz')
    assert digest(p)==entry['sha']
    n=d['n'];s=n.cumsum()-n
    assert len(n)==dict(clean=103500,calibration=24150,validation=3450*9).get(tag,10350*9)
    with np.load(p) as z:
        assert np.array_equal(d['ids'],z['ids'])
        for k in K:
            a=entry['stats'][str(k)]
            outs=replay(d,k,f['params'][str(k)])
            for key,u in outs.items():
                assert np.array_equal(z[f'{k}_{key}'],u) and stats(d,u)==a[key]
            if tag=='calibration':continue
            def hit(key):
                return (d['old'][s[:,None]+outs[key]-1]==d['y'][:,None])
            arms=['paired','disagree','disagree_random','disagree_unfunded','opposition','history','flip']
            if tag=='clean':
                base=hit('paired').mean(1)
                for key in arms if k==3 else arms[:3]:
                    L.append(f"{k}|{key}|{100*a[key]['acc']:.4f}|{a[key]['cost']:.5f}|{interval(hit(key).mean(1),base)}")
                if k==3:L.append(f"3|disagree 减随机|—|—|{interval(hit('disagree').mean(1),hit('disagree_random').mean(1))}")
                continue
            if k!=3:continue
            nm=dict(validation='验证',iid='第四组随机排列',cluster='第四组聚集排列',second='第二组',third='第三组')[tag]
            for key in arms if tag in ('iid','validation') else arms[:4]:
                b=a[key]
                Q.append(f"{nm}|{key}|{100*b['edit']:.3f}|{b['spent']:.5f}|{100*b['robust']:.3f}|{100*b['early']:.3f}")
            def parts(key):
                h=hit(key).reshape(-1,9,B);t=outs[key].reshape(-1,9,B)
                return h[:,0],h[:,1:].mean((1,2)),h.all(1).mean(1),~h[:,1:]&(t[:,1:]<t[:,:1]),t
            x,e,g,w,t=parts('disagree')
            for key in ['paired','disagree_random']:
                y,j,h,v,u=parts(key)
                common=x&y;mu=common.mean(1);delta=(common*(w.any(1)*1.-v.any(1))).mean(1)
                avg=delta.mean()/mu.mean();rad=1.96*(delta-avg*mu).std(ddof=1)/mu.mean()/len(mu)**.5
                T.append(f"{nm}|{key}|{interval(e,j)}|{interval(g,h)}|{100*avg:+.2f} [{100*(avg-rad):+.2f}, {100*(avg+rad):+.2f}]")
                if tag=='iid' and key=='paired':
                    for bad,other in [(w,v),(v,w)]:
                        for i in np.flatnonzero(common[:,0]&bad[:,:,0].any(1)&~other[:,:,0].any(1))[:3]:
                            o=bad[i,:,0].argmax()+1;idx=9*i+o
                            C.append(f"{d['ids'][idx]}|{d['y'][idx]}|{o}|{u[i,0,0]} / {u[i,o,0]}|{t[i,0,0]} / {t[i,o,0]}|{d['old'][s[idx]+u[i,o,0]-1]} → {d['old'][s[idx]+t[i,o,0]-1]}")
L+=Q+T+C+['',f"本地缓存回放，校准验证 {f['seconds']:.1f} 秒、测试 {r['seconds']:.1f} 秒，不含上游模型计算。已逐图复核所有 {len(K)*(1+3*len(M))} 组决策及摘要，每 89 行抽查两次随机数的逐笔实现。", '']
put(O/'round49'/'分歧时多等一笔.md','\n'.join(L))
print('\n'.join(L[12:19]+T[6:10]+C[-6:]))
