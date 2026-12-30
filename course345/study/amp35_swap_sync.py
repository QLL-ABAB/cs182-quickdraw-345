"""Audit a conditional change to the answer, holding observed strokes exactly fixed."""
from amp35_sync import D,O,names,collect,interval,np,digest,sys,Path,put,read
def report():
    memo=read(D/'swap.json')
    out=['# 同一笔交卷时，把图像权重从 25% 提到 50% 会怎样？','',
         '直接锁定原策略逐张图的交卷笔数。只改交卷答案，不改停止策略，不重训。这里的升权特指图像模型连续两笔首选类别一致时才升到 50%，第一笔保持 25%。反向规则用于对照。此项是在检查不同幅度表现后增加的解释性分析。','']
    for tag in ('clean','4','12'):
        f=D/(tag+'_swap.npz')
        assert digest(f)==memo['hashes'][tag]
        n=1 if tag=='clean' else 9
        with np.load(f) as z:d={k:v.reshape(-1,n) for k,v in z.items()}
        with np.load(D/(tag+'_decisions.npz')) as z:
            for k in ['ids','n','y']:assert np.array_equal(z[k],d[k].ravel())
            for s in ['point','quarter','persist']:
                assert np.array_equal(z[s+'_risk_t'],d[s+'_t'].ravel())
                assert np.array_equal(z[s+'_risk_p'],d[s+'_'+s].ravel())
        out+=['','## '+('干净测试集' if n==1 else '位移 ±'+tag+' 的 8 种编辑，按画配对'),'',
          '|固定哪套策略的交卷时刻|平均笔数|固定 25% 准确率|连续一致升权准确率|纠错 / 改错次数|平均准确率差|九版全对差|','|---|---:|---:|---:|---:|---:|---:|']
        for s in ('point','quarter','persist'):
            same=d[s+'_same'];t=d[s+'_t']
            assert not same[t==1].any()
            assert np.array_equal(d[s+'_persist'],np.where(same,d[s+'_half'],d[s+'_quarter']))
            old=d[s+'_quarter']==d['y'];new=d[s+'_persist']==d['y']
            start=0 if n==1 else 1
            a,b=old[:,start:],new[:,start:]
            r=interval(new.all(1),old.all(1)) if n>1 else '—'
            out.append(f"|{names[s]}|{t[:,start:].mean():.4f}|{a.mean():.3%}|{b.mean():.3%}|{(~a&b).sum()} / {(a&~b).sum()}|{interval(b.mean(1),a.mean(1))}|{r}|")
        h=d['quarter_image']==d['y'];stable=d['quarter_same']
        hm=h[:,start:];st=stable[:,start:]
        out+=['',f"固定图像占 25% 策略的交卷时刻，共有 {st.sum():,} 次图像首选连续相同，其中 {((~hm)&st).sum():,} 次图像首选依然错误，占 {((~hm)&st).sum()/st.sum():.2%}。"]
    out+=['','纠错与改错按各个版本计数，区间按原画配对，单位为百分点。连续两笔一致不保证答案正确。该表只隔离投票的直接影响，动态改变时机的综合效果见增强与投票。']
    put(O/'round35'/'固定交卷笔数.md','\n'.join(out)+'\n')
    print('swap verified')
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
