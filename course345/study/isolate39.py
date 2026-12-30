"""Change one drawing at a time and replay the rest of the batch unchanged.
Precompute the sequence of competitors' best available scores without the focal drawing,
then merge it with the focal trajectory, breaking ties by original slot.
"""
from budget39_sync import *
from repeat39 import early_pair
def simulate(n,g,score):
    m=len(n)//9
    start=n.cumsum()-n
    group,slot=np.where(g>=0)
    block=np.empty(m,'i');col=block.copy()
    block[g[group,slot]]=group;col[g[group,slot]]=slot
    idx=g[block];keep=(idx>=0)&(np.arange(64)!=col[:,None])
    first=idx.clip(min=0)*9;origin=start[first]
    end=np.where(keep,n[first],0)
    quota=np.rint((keep.sum(1)+1)*1.5625).astype('i')
    peers=np.ones_like(end);r=np.arange(m)
    # Compute the competitors' actions. Only the head of the queue is exposed to the target.
    v=np.full((m,100),np.inf,'f');p=np.zeros((m,100),'i')
    for i in range(100):
        priority=np.where(peers<end,score[origin+peers-1],np.inf)
        q=priority.argmin(1);v[:,i]=priority[r,q];p[:,i]=q
        peers[r,q]+=np.isfinite(v[:,i])
    rr=np.arange(m)[:,None];t=np.ones((m,9),'i');j=t*0
    n9=n.reshape(-1,9);ix=start.reshape(-1,9)
    for i in range(100):
        other=v[rr,j];who=p[rr,j];s=score[ix+t-1]
        live=i<quota[:,None]
        pick=live&(t<n9)&((s<other)|((s==other)&(col[:,None]<who)))
        t+=pick;j+=live&~pick&np.isfinite(other)
    possible=(end-np.where(keep,1,0)).sum(1)[:,None]+n9-1
    assert np.array_equal(t-1+j,np.minimum(quota[:,None],possible))
    # Independent replay for all nine versions of one focal drawing per sampled group.
    subset=np.arange(0,len(g),11);q=np.repeat(g[subset],9,axis=0)
    q=np.where(q<0,-1,q*9);q[:,0]+=np.arange(len(q))%9
    cnt=np.where(q>=0,1,0);bounds=np.where(q>=0,n[q],0)
    num=np.rint((q>=0).sum(1)*1.5625).astype('i')
    for k in range(100):
        active=(cnt<bounds)&(k<num[:,None])
        z=np.where(active,score[start[q.clip(min=0)]+cnt.clip(min=1)-1],np.inf)
        live=np.flatnonzero(active.any(1))
        cnt[live,z.argmin(1)[live]]+=1
    assert np.array_equal(cnt[:,0],t[g[subset,0]].ravel())
    return t
def main():
    start=time.time();verified('budget39')
    out=['# 只改一幅画，其余同组画全部保持原状','',
        '每次仅改变目标画第一笔。其他画的笔迹和组内顺序固定，仍允许策略重新分配有限总笔数。每 64 张共 164 笔，尾组按人数调整。每个策略、每次模拟的全组支出相同，表中平均笔数只统计被编辑的那一张，不要求它恰好用全组均值。每张画各有八个版本，准确率按所有版本计。九版全对还要求原图答对。','',
        '先按其余画可见前缀预演竞争顺序，再与目标画按当前分数合并。核对每张未改原画的停止时刻与完整批量重放一致，并另用直接逐笔重放抽查每第 11 组的 9 种输入。所有区间以原画所在组为单位。']
    methods=dict(wait='普通等待',risk='风险等待',one='联合一笔',ratio_raw='续看原答案',gap='前两名差')
    for tag,name in [('validation','扰动验证'),('third','第三组'),('second','第二组')]:
        d,v,k=inputs(tag);_,g=batches(len(d['n']),9);n=d['n'];base=n.cumsum()-n
        with np.load(D/(tag+'.npz')) as z:v.update(dict(z))
        res={};dump=dict(ids=d['ids'])
        out+=['','## '+name,'','方法|改动目标准确率 %|目标平均笔数|九版全对 %|原图准确率 %|单独改减整组改的目标准确率差 [95%]','---|---|---|---|---|---']
        with np.load(D/(tag+'_decisions.npz')) as z:
            for key,label in methods.items():
                t=simulate(n,g,v[key])
                assert np.array_equal(t[:,0],z[key+'_2.5625'][::9])
                hit=lambda x:(d['cross'][base+x.ravel()-1]==d['y']).reshape(-1,9)
                h=hit(t);allh=hit(z[key+'_2.5625'])
                res[key]=h,t;dump[key]=t.astype('int16')
                out.append(f"{label}|{100*h[:,1:].mean():.3f}|{t[:,1:].mean():.5f}|{100*h.all(1).mean():.3f}|{100*h[:,0].mean():.3f}|{pair(h[:,1:].mean(1),allh[:,1:].mean(1),g)}")
        np.savez_compressed(D/(tag+'_isolate.npz'),**dump)
        out+=['','只取双方原图都对的画，各自相对本策略原图，任一编辑版在更早时刻答错即计入。各行分母不同。','',
             '左 vs 右|共同原图正确|左提前错|右提前错|左减右 [95%]|编辑准确率差 [95%]|九版全对差 [95%]','---|---|---|---|---|---|---']
        for x,y in [('risk','wait'),('ratio_raw','one'),('wait','gap')]:
            u,s=res[x];w,j=res[y]
            out.append(methods[x]+' vs '+methods[y]+'|'+early_pair(u,w,s,j,g)+'|'+pair(u[:,1:].mean(1),w[:,1:].mean(1),g)+'|'+pair(u.all(1),w.all(1),g))
        print(tag,flush=True)
    out+=['',f'本地模拟和复算共 {time.time()-start:.1f} 秒。此项为同一批原画的探索性分析。']
    put(T/'单图改动.md','\n'.join(out)+'\n')
if __name__=='__main__':main()
