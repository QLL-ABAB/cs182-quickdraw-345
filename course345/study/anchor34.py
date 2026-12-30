"""Reuse the exact round 33 clean reference. The branches differ, so this is a system comparison."""
from audit32 import O,put,np,interval
out=['# 和上一轮增强系统用同一分母比较','',
     '每批均用上轮仅几何增强、原等待在干净图上答对的原画及停止时刻作参照。八个首笔编辑中只要一次更早答错，就记为提前错。上一轮系统用增强后的坐标预测，图像用于辅助停止。这一轮两个模型一起给出答案，坐标分支还没有换成增强版。三个种子只在新系统内平均。两套系统训练条件和观察成本不同，仅用于判断是否值得替换。','']
for name,label in [('third','第三批'),('second','第二批')]:
    def get(f):
        with np.load(O/f) as z:return dict(z)
    ref=get(f'coverage33/{name}_clean.npz')
    last=get(f'coverage33/{name}_focus.npz')
    a=get(f'align34/{name}.npz');s=get(f'stability34/{name}.npz')
    for k in ('ids','y','n'):
        assert np.array_equal(ref[k],last[k])
        assert np.array_equal(np.repeat(ref[k],9),a[k]) and np.array_equal(a[k],s[k])
    mask=ref['3_two_h'][:,0];t0=ref['3_two_t'][:,0]
    def met(h,t):
        return (h[:,0],h[:,1:].mean(1),h.all(1),((~h[:,1:])&(t[:,1:]<t0[:,None])).any(1)[mask],t[:,1:].mean(1))
    old=met(last['3_risk_h'],last['3_risk_t'])
    new=[]
    for z,tag in ((a,'pool_s_risk'),(s,'pool_s1000'),(s,'pool_s2000')):
        new.append(met((z[tag+'_p']==z['y']).reshape(-1,9),z[tag+'_t'].reshape(-1,9)))
    mean=[np.mean(col,axis=0) for col in zip(*new)]
    out+=['',f'## {label}，参照 {mask.sum():,} 张','',
          '|方案|原图|八版均值|九版全对|提前错|编辑平均笔数|','|---|---:|---:|---:|---:|---:|']
    for tag,v in [('上轮增强',old),('双模型合答与监督对齐',mean)]:
        out.append('|'+tag+'|'+''.join(f'{x.mean():.3%}|' for x in v[:4])+f'{v[4].mean():.4f}|')
    out+=['','合答减上轮增强，按原画配对的百分点变化及近似 95% 区间。','']
    for i,key in enumerate(('原图','八版均值','九版全对','提前错')):
        out.append(f'- {key} {interval(mean[i],old[i])}。')
put(O/'round34'/'跨轮同分母.md','\n'.join(out)+'\n')
