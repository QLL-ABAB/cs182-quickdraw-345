"""Check saved prefix decisions and separate the effect of the reference clock."""
from elapsed40 import *
from audit32 import interval
T=O/'round40'
def replay(tag):
    d=inputs(tag);plans=read(D/'frozen.json')['plans']
    with np.load(D/(tag+'.npz')) as z:u=dict(z)
    assert np.array_equal(d['ids'],u['ids'])
    n=d['n'];idx=d['idx'];end=d['end'];s=d['start']
    for k,plan in plans.items():
        for name,p in plan['policies'].items():
            t=u[k+'_'+name];assert ((t>=1)&(t<=n)).all()
            q=score(d,p);cross=q>=p['q'];cross[end]=True
            j=idx[cross];beg=np.searchsorted(j,s)
            assert np.array_equal(j[beg]-s+1,t)
            if tag=='calibration':
                assert abs(t.sum()-np.minimum(int(k),n).sum())<.005*len(t)
                assert (d['cross'][s+t-1]==d['y']).sum()==p['count']
    return d,u
def outputs(d,t,k,answer='cross'):
    idx=d['start']+t-1
    return (d[answer][idx]==d['y']).reshape(-1,k),t.reshape(-1,k)
def early(h,t,anchor):
    return ((~h[:,1:])&(t[:,1:]<anchor[:,:1])).any(1)
def main():
    f=read(D/'frozen.json');r=read(D/'tested.json')
    assert digest(D/'frozen.json')==r['lock']
    for k,v in r['files'].items():assert digest(D/k)==v
    out=['# 逐笔单图决策，简单的笔数惩罚能追上等待模型吗？','',
         '每张画自己决定何时停。坐标 Transformer 和 ResNet-18 均用课程图训练，按 75∶25 融合，各保留前五。统一使用上轮的改口网络决定交卷答案。当前可见分差为最高和次高类别的融合分数之差。时间项为已看笔数减一，或已看笔数的自然对数。不会除以一张画将来才知道的总笔数。','',
         '线性规则把置信度和分差加权平均，再加上随笔数增加的分数，达到阈值就交卷。只用 24,150 张干净验证画，把平均笔数调到对应固定上限的实际均值。固定参数后逐图测试，分布改变时成本可能漂移。所有差值按原画配对，八版一起平均。','',
         '预算|线性置信度权重|每多一笔加分|阈值|验证择优','---|---|---|---|---']
    for k,z in f['plans'].items():
        p=z['policies']['linear']
        out.append(f"{k}|{p['alpha']}|{p['lam']}|{p['q']:.5f}|{NAMES[z['choice']]}")
    for tag,name in [('calibration','干净验证'),('validation','扰动验证'),('clean','干净测试'),('third','第三组编辑'),('second','第二组编辑')]:
        d,u=replay(tag);k=1 if tag in ('clean','calibration') else 9
        out+=['','## '+name,'','预算|方法|准确率 %|平均笔数|原图正确数|自身提前错 %|九版全对 %|相对普通等待的准确率差 [95%]','---|---|---|---|---|---|---|---']
        for b in (3,2,5):
            orig=outputs(d,u[str(b)+'_wait'],k)[0][:,int(k==9):].mean(1)
            for key in ['fixed','gap','conf','decay','linear','log','wait','risk','mix']:
                if b!=3 and key not in ('fixed','linear','wait','risk','mix'):continue
                t=np.minimum(d['n'],b) if key=='fixed' else u[str(b)+'_'+key]
                h,t=outputs(d,t,k)
                ext='—|—'
                if k==9:ext=f'{100*early(h,t,t)[h[:,0]].mean():.3f}|{100*h.all(1).mean():.3f}'
                hit=h[:,int(k==9):].mean(1)
                out.append(f"{b}|{NAMES.get(key,'固定上限')}|{100*hit.mean():.3f}|{t[:,int(k==9):].mean():.5f}|{h[:,0].sum()}|{ext}|{interval(hit,orig)}")
        if k==9:
            out+=['','### 三笔档，提前错的参考时刻是否导致假改善？','',
              '仅取两个策略在原图上都答对的画。普通或风险的干净时刻只用作统计参照。任一版更早且错计一张。随机一版取八个版本的平均，等价于从中均匀抽一个的期望。', '',
              '回答规则|共同正确|编辑策略|参照策略|任一提前错 %|随机一版 %|平均绝对时刻偏移','---|---|---|---|---|---|---']
            for answer,title in [('cross','允许改口'),('latest','只用当前')]:
                vals={z:outputs(d,u['3_'+z],9,answer) for z in ('wait','risk')}
                m=vals['wait'][0][:,0]&vals['risk'][0][:,0];pairs=[]
                for method,anchor in [('wait','wait'),('risk','wait'),('wait','risk'),('risk','risk')]:
                    h,t=vals[method];a=vals[anchor][1]
                    wrong=((~h[:,1:])&(t[:,1:]<a[:,:1]))[m];pairs.append(wrong.any(1))
                    out.append(f'{title}|{m.sum()}|{NAMES[method]}|{NAMES[anchor]}|{100*pairs[-1].mean():.3f}|{100*wrong.mean():.3f}|{np.abs(t[:,1:]-a[:,:1])[m].mean():.4f}')
                out+=['',f'{title}时风险减普通，各自参照为 {interval(pairs[3],pairs[0])} 个百分点，统一按普通时刻为 {interval(pairs[1],pairs[0])} 个百分点。']
                if answer=='cross':out+=['','回答规则|共同正确|编辑策略|参照策略|任一提前错 %|随机一版 %|平均绝对时刻偏移','---|---|---|---|---|---|---']
    out+=['',f"本地校准 {f['seconds']:.1f} 秒，测试回放 {r['seconds']:.1f} 秒，均从缓存开始。固定上限不因输入改变而改时刻，所以该提前错定义对它必为零。"]
    put(T/'单图停止.md','\n'.join(out)+'\n')
    print('verified all 5 panels')
if __name__=='__main__':main()
