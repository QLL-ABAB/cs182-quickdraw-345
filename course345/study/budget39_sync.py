"""Offline equal-budget diagnostic, replayed in lockstep across independent batches.
Each step reads only a score at the current prefix and an end flag. No use of future n to rank.
"""
from option39_sync import names,inputs
from sync39 import *
import time
D=O/'budget39';T=O/'round39'
RULES=dict(round='轮流看',conf='置信度',gap='前两名差',wait='旧等待',risk='旧风险等待',**names)
def batches(n,k):
    perm=np.random.default_rng(3939).permutation(n//k)
    order=np.full((int(np.ceil(len(perm)/64)),64),-1,dtype=np.int32)
    order.ravel()[:len(perm)]=perm
    ix=np.repeat(order,k,0)
    return np.where(ix<0,-1,ix*k+np.arange(len(ix))[:,None]%k),order
def play(n,start,ix,score):
    valid=ix>=0;fill=ix.clip(min=0)
    origin=start[fill];stop=np.where(valid,n[fill],0)
    sizes=valid.sum(1)
    # Always reveal the first stroke. Additional turns are per group, not per sketch.
    count=valid.astype('i')
    out={};row=np.arange(len(ix))
    for level,quota in [(2,sizes),(2.5625,np.rint(1.5625*sizes).astype(int)),(3,2*sizes)]:
        used=count.sum(1)-sizes
        for _ in range(128):
            active=count<stop
            eligible=active.any(1)&(used<quota)
            if not eligible.any():break
            # Padded positions are masked before ranking.
            if score is None:priority=count
            else:priority=score[origin+count.clip(min=1)-1]
            col=np.argmin(np.where(active,priority,np.inf),axis=1)
            rr=row[eligible];count[rr,col[rr]]+=1;used[eligible]+=1
        assert np.array_equal(count.sum(1),np.minimum(stop.sum(1),sizes+quota))
        seen=np.zeros(len(n),dtype='int16');seen[ix[valid]]=count[valid]
        assert ((seen>=1)&(seen<=n)).all()
        out[level]=seen
    return out
def pair(x,y,order):
    z=x*1.-y
    total=np.where(order>=0,z[order],0).sum(1)
    count=(order>=0).sum(1);err=total-z.mean()*count
    se=np.sqrt((err**2).sum()*len(err)/(len(err)-1))/len(z)
    return f'{100*z.mean():+.3f} [{100*(z.mean()-1.96*se):+.3f}, {100*(z.mean()+1.96*se):+.3f}]'
def prepare(tag):
    d,v,k=inputs(tag)
    with np.load(D/(tag+'.npz')) as z:
        assert np.array_equal(z['ids'],d['ids'])
        v.update(dict(z))
    ix,order=batches(len(d['n']),k);n=d['n'];start=n.cumsum()-n
    assert (n.reshape(-1,k)==n[::k,None]).all()
    bank={key:play(n,start,ix,None if key=='round' else v[key]) for key in RULES}
    metric={};dump={'ids':d['ids']}
    if k==9:
        with np.load(O/'blend35/clean'/(tag+'.npz')) as z:
            assert np.array_equal(z['ids'],d['ids'])
            anchor=(z['point_wait_p']==d['y'])[::9];ref=z['point_wait_t'][::9,None]
    for budget in (2.5625,2,3):
        record={};j=int(k==9)
        for key in RULES:
            t=bank[key][budget];idx=start+t-1
            dump[f'{key}_{budget}']=t
            hit=(d['cross'][idx]==d['y']).reshape(-1,k)
            readout=t.reshape(-1,k)
            row=dict(accuracy=hit[:,j:].mean(1),cost=readout[:,j:].mean(1),robust=hit.all(1))
            if k==9:row.update(early=((~hit[:,1:])&(readout[:,1:]<ref)).any(1)[anchor])
            record[key]=row
        assert np.ptp([z['cost'].sum() for z in record.values()])<1e-6
        metric[budget]=record
    np.savez_compressed(D/(tag+'_decisions.npz'),**dump)
    return metric,order
def main():
    start=time.time()
    f,res=verified('budget39')
    assert f['group']==64 and f['seed']==3939 and f['budget']==[2,2.5625,3]
    q,_=prepare('calibration');score=q[2.5625]
    winner=max(score,key=lambda k:score[k]['accuracy'].mean())
    choice=dict(winner=winner,validation={k:float(w['accuracy'].mean()) for k,w in score.items()})
    lock=D/'batch_selection.json'
    if lock.exists():assert choice==read(lock)
    else:put(lock,json.dumps(choice,indent=2))
    out=['# 如果全班只有同样多的笔，该让谁再画一笔？','',
      '这是批量分配实验，和每张画单独决定是否提交不同。每 64 张画最多花 164 笔。先每张看一笔，再把下一笔给最值得等、且还未画完的样本。每次只更新这张画的分数。固定顺序处理并列，按原画打乱分组。尾组按实际人数四舍五入。组内全画完则结束。各组、各版本、每种规则的总支出逐项相同。','',
      '所有方法用同一改口网络回答。轮流看优先给当前看得最少的图。置信度和分差优先给最难确定的图，旧等待和旧风险使用已有权重。训练目标名称见同目录《改口与等待》。各版本按完全相同的原画顺序分别模拟。95% 区间按组配对，八版保留在同一组。','',
      '在 24,150 张干净验证画上按 164 笔档选中「'+RULES[winner]+'」。另列 128 和 192 笔档作检查。']
    for tag,title in [('calibration','干净验证'),('validation','扰动验证'),('clean','干净测试'),('third','第三组编辑'),('second','第二组编辑')]:
        panel,order=prepare(tag)
        out+=['','## '+title,'','每组笔数|方法|平均笔数|准确率 %|九版全对 %|提前错 %|相对只等一笔的百分点差 [95%]','---|---|---|---|---|---|---']
        for b,r in panel.items():
            for k,name in RULES.items():
                if b!=2.5625 and k not in (winner,'one','gap','ratio_raw'):continue
                z=r[k];ext='—|—'
                if 'early' in z:ext=f"{100*z['robust'].mean():.3f}|{100*z['early'].mean():.3f}"
                out.append(f"{int(b*64)}|{name}|{z['cost'].mean():.5f}|{100*z['accuracy'].mean():.3f}|{ext}|{pair(z['accuracy'],r['one']['accuracy'],order)}")
        r=panel[2.5625]
        out+=['','验证选中方法减前两名差，'+pair(r[winner]['accuracy'],r['gap']['accuracy'],order)+' 个百分点。']
    out+=['',f"基线分数重算用时 {res['seconds']:.1f} 秒。逐笔模拟及核验用时 {time.time()-start:.1f} 秒。使用同一批测试样本的追加分析。"]
    put(T/'严格同成本.md','\n'.join(out)+'\n');print('verified',winner)
if __name__=='__main__':main()
