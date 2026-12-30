"""Same stops and answers as retain38. Split by whether the drawing had ended at the stopping time."""
from audit32 import O,np,put,interval
def main():
    out=['# 收益来自提前认对，还是画完时改对？','',
         '按原策略实际交卷的时刻拆分。末笔交卷既可能因为达标，也可能因为必须回答，不能据此判断是哪一种。两列净增之和严格等于总净增。百分点按该行全部评测画折算，配对区间按原图聚合。此为看过总结果后的探索。','',
         '样本|策略|未画完交卷次数|未画完改对 / 改错|未画完贡献 [95%]|末笔改对 / 改错|末笔贡献 [95%]|净增','---|---|---|---|---|---|---|---']
    for tag,name in [('calibration','干净验证'),('validation','编辑验证'),('clean','干净测试'),('third','第三组编辑'),('second','第二组编辑')]:
        with np.load(O/'retain38'/(tag+'.npz')) as z:d=dict(z)
        k=1 if tag in ('calibration','clean') else 9
        view=lambda x:x.reshape(-1,k)[:,int(k==9):]
        n=d['n'];start=n.cumsum()-n
        for pol,t in [('普通等待',d['global_wait_t']),('风险等待',d['global_paired_t']),('逐笔风险',d['clean_paired_t']),('最多三笔',np.minimum(n,3))]:
            j=start+t-1;old=view(d['latest'][j]==d['y']);new=view(d['cross'][j]==d['y'])
            early=view(t<n)
            row=[name,pol,str(early.sum())];total=0
            for g in (early,~early):
                plus=(~old&new&g);minus=(old&~new&g)
                total+=int(plus.sum())-int(minus.sum())
                row+=[f'{plus.sum()} / {minus.sum()}',interval(plus.mean(1),minus.mean(1))]
            assert total==int(new.sum())-int(old.sum())
            out.append('|'.join(row+[str(total)]))
    put(O/'round38'/'末笔拆解.md','\n'.join(out)+'\n')
if __name__=='__main__':main()
