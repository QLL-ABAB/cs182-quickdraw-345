"""What changed between one-shot and repeated allocation? Hold first two strokes and group bills constant."""
from budget39_sync import D,T,inputs,batches,np,put,pair,verified
def allocate(n,start,ix,s,repeat):
    good=ix>=0;row=ix.clip(min=0);base=start[row]
    end=np.where(good,n[row],0)
    used=np.minimum(end,2);left=(used<end).sum(1)//2
    bill=used.sum(1)+left
    rr=np.arange(len(used))
    for _ in range(32):
        eligible=used<end
        if not repeat:eligible&=used==2
        active=left>0
        if not active.any():break
        assert eligible[active].any(1).all()
        col=np.argmin(np.where(eligible,s[base+used.clip(min=1)-1],np.inf),axis=1)
        used[rr[active],col[active]]+=1;left[active]-=1
    assert np.array_equal(used.sum(1),bill) and (used<=end).all()
    t=np.zeros(len(n),'i');t[ix[good]]=used[good]
    return t
def early_pair(x,y,t1,t2,g):
    mask=x[:,0]&y[:,0]
    def early(hit,t):return ((t[:,1:]<t[:,:1])&~hit[:,1:]).any(1)
    a=early(x,t1);b=early(y,t2)
    # ratio-of-totals cluster variance, all versions of an original in its group
    w=g.clip(min=0);m=mask[w]&(g>=0)
    diff=(a.astype(float)-b)[w];delta=diff[m].mean()
    res=((diff-delta)*m).sum(1);se=np.sqrt((res**2).sum()*len(res)/(len(res)-1))/mask.sum()
    return f'{mask.sum()}|{a[mask].mean():.3%}|{b[mask].mean():.3%}|{100*delta:+.2f} [{100*(delta-1.96*se):+.2f}, {100*(delta+1.96*se):+.2f}]'
def main():
    verified('budget39')
    out=['# 能不能把两次追加机会都给同一张图？','',
        '探索性复核。每 64 张先看最多两笔，按还在画的张数的一半向下取整分配额外笔数。此时已经知道哪些画已结束。第一组每幅画最多再看一次，第二组可连续获得多次机会。两个规则的笔数支出在每组、每个编辑版本完全相等。除了能否重复，分组、排序分数和回答模型都不变。前两名差越小越先看，普通等待优先给预计纠错收益高的图。每次只读当时可见的分数。','',
        '区间按组配对，差值单位为百分点。扰动准确率只用八个改动版，按原画平均。额外检验使用相同原始答案与允许改口两种口径。','',
        '样本|提交方式|可重复|平均笔数|分差 %|普通等待 %|普通等待减分差 [95%]|普通等待看四笔及以上 %','---|---|---|---|---|---|---|---']
    rows=[];other=[]
    for tag,name in [('calibration','干净验证'),('validation','扰动验证'),('clean','干净测试'),('third','第三组编辑'),('second','第二组编辑')]:
        d,v,k=inputs(tag);ix,g=batches(len(d['n']),k)
        n=d['n'];start=n.cumsum()-n
        with np.load(D/(tag+'.npz')) as z:v.update(dict(z))
        view=lambda x:x.reshape(-1,k)[:,int(k==9):]
        stats={}
        for repeat in (False,True):
            t={key:allocate(n,start,ix,v[key],repeat) for key in ['wait','gap']}
            for key in ('wait','gap'):
                assert (t[key]<=n).all() and (t[key]>=np.minimum(n,2)).all()
            assert t['wait'].sum()==t['gap'].sum()
            for ans,title in [('latest','当前'),('cross','可改口')]:
                z={key:view(d[ans][start+t[key]-1]==d['y']).mean(1) for key in t}
                stats[repeat,ans]=z
                out.append(f"{name}|{title}|{'是' if repeat else '否'}|{t['gap'].mean():.5f}|{100*z['gap'].mean():.3f}|{100*z['wait'].mean():.3f}|{pair(z['wait'],z['gap'],g)}|{100*view(t['wait']>=4).mean():.2f}")
        for ans,title in [('latest','当前'),('cross','可改口')]:
            new,old=stats[True,ans],stats[False,ans]
            rows.append(f"{name}|{title}|{pair(new['wait'],old['wait'],g)}|{pair(new['gap'],old['gap'],g)}|{pair(new['wait']-new['gap'],old['wait']-old['gap'],g)}")
        if k==9:
            with np.load(D/(tag+'_decisions.npz')) as z:
                assert np.array_equal(z['ids'],d['ids'])
                for a,b,title in [('risk','wait','风险等待 vs 普通等待'),('ratio_raw','one','续看原答案 vs 联合一笔'),('wait','gap','普通等待 vs 前两名差'),('wait','round','普通等待 vs 轮流看')]:
                    u=z[a+'_2.5625'];w=z[b+'_2.5625']
                    h=lambda t:(d['cross'][start+t-1]==d['y']).reshape(-1,9)
                    other.append(f"{name}|{title}|"+early_pair(h(u),h(w),u.reshape(-1,9),w.reshape(-1,9),g))
    out+=['','## 同样的总笔数，允许重复减禁止重复','','样本|提交方式|普通等待变化|分差变化|两种方法差距的变化','---|---|---|---|---',*rows,
        '','## 对原先的 164 笔方案更换提前错定义','',
        '此表单独复核《严格同成本》，每组第一笔后就可自由分配。仅取两种策略在原图都答对的画，与每种策略自己的原图交卷时刻比较。八版有任一版更早且错即计入。每个版本整组同时重放，邻图变化也能影响同组顺序。这一口径不可当作单图独立扰动的因果效应。','',
        '样本|左 vs 右|共同原图正确|左提前错|右提前错|左减右 [95%]','---|---|---|---|---|---',*other]
    put(T/'追加机会.md','\n'.join(out)+'\n')
if __name__=='__main__':main()
