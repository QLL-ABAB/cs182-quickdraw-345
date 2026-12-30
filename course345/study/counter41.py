"""Cross the clean/edited decision times and the two frozen class trajectories.
Counterfactual times are offline diagnostics only. Keep all eight edits with their source.
"""
from elapsed40_sync import replay,T,O,put,np,interval
import time
T=O/'round41';D=O/'counter41';D.mkdir(exist_ok=True,parents=True)
def stats(d,t,ans):
    j=d['start'].reshape(-1,9);n=d['n'].reshape(-1,9);y=d['y'].reshape(-1,9)
    ids=d['ids'].reshape(-1,9)
    for a in [n,ids,y]:assert (a==a[:,:1]).all()
    assert len(np.unique(ids))==len(ids)
    t=t.reshape(-1,9)
    assert ((t>=1)&(t<=n)).all()
    u=t[:,1:];r=t[:,:1]
    hit=lambda i:d[ans][i]==y[:,:1]
    good=hit(j[:,:1]+r-1)[:,0]
    original_early=hit(j[:,:1]+u-1)
    edited_later=hit(j[:,1:]+r-1)
    edited=hit(j[:,1:]+u-1)
    one=hit(j[:,1:]+np.minimum(u+1,n[:,1:])-1)
    early=u<r
    assert (n[:,1:][early]>u[early]).all()
    bad=early&~edited
    parts=[bad&b&c for b,c in [(~original_early,edited_later),(original_early,~edited_later),(original_early,edited_later),(~original_early,~edited_later)]]
    assert (sum(z.astype('i') for z in parts)==bad).all()
    return dict(good=good,early=early,bad=bad,parts=parts,one=one,orig=original_early,late=edited_later,
            edited=edited,t=t)
def main():
    begin=time.time()
    out=['# 首笔改动后，是看少了，还是图形已经认不出？','',
         '冻结相同的两路分类器和停止阈值。每张图独立回放。主比较只取普通等待和风险等待在原图上都答对的画。每张有八个首笔编辑，每个版本有独立的停止笔数。“提前错”要求编辑后相对本策略原图更早且答错。','',
         '对每次提前错做两个离线检查。第一，原画在编辑后那个较早的时刻能否答对。第二，编辑画如果等回原来的时刻能否答对。两个变量都只用于解释，部署时不会读取原图或未来笔画。','',
         '下表按编辑事件计数，四类互斥。不能根据这些回放推断唯一原因。比例差的区间按原画配对，不把八个版本当独立样本。']
    for tag,name in [('validation','编辑验证'),('third','第三组'),('second','第二组')]:
        d,ts=replay(tag);dump={'ids':d['ids']}
        out+=['','## '+name]
        for ans,title in [('cross','允许改口'),('latest','只用当前答案')]:
            rec={k:stats(d,ts['3_'+k],ans) for k in ('wait','risk')}
            mask=rec['wait']['good']&rec['risk']['good']
            out+=['',f"### {title}，共同答对 {mask.sum():,} 张",'',
            '策略|更早停|更早且错|原画早错，编辑等回能对|原画早对，编辑等回仍错|两项都对|两项都错|多等一笔可纠正|等回原时刻可纠正','---|---|---|---|---|---|---|---|---']
            events={};detail=[];rates={}
            for k,label in [('wait','普通等待'),('risk','风险等待')]:
                z=rec[k];bad=z['bad'][mask];early=z['early'][mask]
                count=lambda x:int(x[mask].sum())
                parts=[count(x) for x in z['parts']]
                assert sum(parts)==bad.sum()
                nxt=count(z['bad']&z['one']);late=count(z['bad']&z['late'])
                out.append('|'.join(map(str,[label,int(early.sum()),int(bad.sum()),*parts,f'{nxt} ({nxt/bad.sum():.2%})',f'{late} ({late/bad.sum():.2%})'])))
                events[k]=bad
                for item in ('good','bad','orig','late','one','early','t','edited'):dump[ans+'_'+k+'_'+item]=z[item]
                prob=bad.sum()/early.sum()
                # A delay can also spoil an originally correct answer.
                keep=z['edited'][mask]&early
                spoil=(keep&~z['one'][mask]).sum()
                detail.append(f'{label}|{early.mean():.3%}|{prob:.3%}|{bad.mean():.3%}|{bad.any(1).mean():.3%}|{spoil}|{nxt-int(spoil):+d}')
                rates[k]=(early.mean(),prob)
            common=(events['wait']&events['risk']).sum()
            saved=(events['wait']&~events['risk']).sum();added=(events['risk']&~events['wait']).sum()
            (p,q),(u,v)=rates['wait'],rates['risk']
            freq=(u-p)*(q+v)*.5;err=(v-q)*(p+u)*.5
            assert abs(freq+err-(u*v-p*q))<1e-10
            out+=['','策略|所有编辑更早停 %|更早停中错误 %|单版提前错 %|任一版提前错 %|提前停且对，多等一笔反而错|假设所有更早停都多等一笔净增','---|---|---|---|---|---|---',*detail,'',
              f'针对相同编辑，风险等待消除 {saved:,} 次提前错，新增 {added:,} 次，仍有 {common:,} 次。风险减普通的单版差 {interval(events["risk"].mean(1),events["wait"].mean(1))} 个百分点。任一版差 {interval(events["risk"].any(1),events["wait"].any(1))} 个百分点。','',
              f'单版提前错率等于更早停比例乘以其中错误率。把两项交互平均分配，更早停频率变化贡献 {freq*100:+.3f} 个百分点，其中错误率变化贡献 {err*100:+.3f} 个百分点。这是算术拆分，两种策略提前交卷的样本构成不同。']
        np.savez_compressed(D/(tag+'.npz'),**dump)
    out+=['',f'从已存逐笔结果回放并复核用时 {time.time()-begin:.1f} 秒。仅对原两路模型和同一批既有编辑成立。']
    put(T/'早错的两种检查.md','\n'.join(out)+'\n')
if __name__=='__main__':main()
