"""Matched expert committee: can the temporal group break ties on a visible change?"""
from audit32 import O,read,digest,np,interval,put
from progress36_sync import replay
import time,sys,json
D=O/'committee44';D.mkdir(exist_ok=True,parents=True)
R=O/'round44'
roots=[O/x for x in ['progress36/monotone','protect41/correct','protect41/rivals','select42/random','select42/near','select42/hard']]
names=dict(three='三个历史保护模型',ctrl='三个对照模型',six='六个等权',favor='始终偏历史组',defer='始终偏对照组',stable='偏保留上一笔者',change='偏改答案者',rand='按奇偶轮流偏一组')
def predict(tag):
    votes=[]
    for folder in roots:
        assert digest(folder/'model.pt')==read(folder/'frozen.json')['sha256']
        with np.load(folder/(tag+'.npz')) as z:
            if not votes:ids,n,y=z['ids'],z['n'],z['y']
            else:assert all(np.array_equal(v,z[k]) for k,v in [('ids',ids),('n',n),('y',y)])
            votes.append((z['top'],z['prob']))
    t=n.cumsum()-n;r=np.arange(n.sum());prev=r-(r!=np.repeat(t,n))
    a=np.empty(len(r),'i');b=a.copy();c=a.copy()
    pred={k:np.zeros(len(r),'int16') for k in names}
    conf={k:np.zeros(len(r),'f') for k in names}
    steps=r-np.repeat(t,n)
    for offset in range(0,len(r),3072):
        sl=slice(offset,offset+3072);idx=np.arange(len(r[sl]))[:,None]
        x=np.zeros((len(idx),345),'f');v=np.zeros_like(x)
        for j,(cat,p) in enumerate(votes):
            group=x if j<3 else v
            group[idx,cat[sl]]+=p[sl]/3.
        z=(x+v)/2
        a[sl]=x.argmax(1);b[sl]=v.argmax(1);c[sl]=z.argmax(1)
        previous=c[prev[sl]]
        agree=(a[sl]==previous).astype('i')-(b[sl]==previous).astype('i')
        direction=np.where(r[sl]==prev[sl],0,agree)[:,None]
        # Deterministic parity of the observed stroke count, independent of true length.
        parity=(1-2*(steps[sl]%2))[:,None]
        for k,w in [('three',1),('ctrl',-1),('six',0),('favor',.5),('defer',-.5),('stable',direction*.5),('change',direction*-.5),('rand',parity*.5*(direction!=0))]:
            s=z+(x-v)*(.5*w)
            best=s.argmax(1)
            pred[k][sl]=best;conf[k][sl]=s[idx[:,0],best]
    assert np.array_equal(pred['six'],c)
    return ids,n,y,pred,conf,a!=b
def evaluate(tag,cfg=None):
    begin=time.time()
    ids,n,y,p,prob,disagree=predict(tag)
    if tag=='test':assert not np.intersect1d(ids,np.load(D/'val.npz')['ids']).size
    t=n.cumsum()-n;end=t+n-1;fixed=t+np.minimum(3,n)-1
    rows=np.arange(n.sum())
    out=dict(ids=ids,y=y,n=n,disagree=disagree)
    stats={}
    for k in names:
        def stop(q):
            ok=prob[k]>=q;ok[end]=True
            return np.minimum.reduceat(np.where(ok,rows,len(rows)),t)
        if cfg is None:
            lo,hi=0.,1.;best=(np.inf,0.)
            for _ in range(25):
                q=(lo+hi)*.5;cost=stop(q).sum()
                best=min(best,(abs(cost-fixed.sum()),q))
                if cost<fixed.sum():lo=q
                else:hi=q
            q=best[1];assert best[0]/len(t)<.005
        else:q=cfg[k]['q']
        j=stop(q)
        out[k]=p[k];out[k+'_t']=(j-t+1).astype('int16');out[k+'_p']=prob[k]
        stats[k]=dict(q=q,full=int((p[k][end]==y).sum()),fixed=int((p[k][fixed]==y).sum()),policy=int((p[k][j]==y).sum()),cost=int((j-t+1).sum()))
    np.savez_compressed(D/(tag+'.npz'),**out)
    return dict(stats=stats,seconds=time.time()-begin,sha=digest(D/(tag+'.npz')))
def main():
    if '--val' in sys.argv:
        assert not (D/'frozen.json').exists()
        f=evaluate('val')
        f['choice']=max(names,key=lambda k:sum(f['stats'][k][s] for s in ('full','policy')))
        f['primary']='stable vs change and six members. Per-committee confidence calibrated. Parity as temporal control.'
        put(D/'frozen.json',json.dumps(f,indent=2));print('locked',f['choice']);return
    f=read(D/'frozen.json');assert digest(D/'val.npz')==f['sha']
    if not (D/'results.json').exists():
        put(D/'results.json',json.dumps(evaluate('test',f['stats']),indent=2))
    r=read(D/'results.json');assert digest(D/'test.npz')==r['sha']
    lines=['# 两组模型分歧时，信哪一组？','',
    '固定六个用同一批画继续训练的 ImageNet ResNet-50。历史组的额外训练信号来自上一笔和当前笔之间的变化，对照组按各自触发次数改用随机、最难、最靠近边界的画。每个模型只保留前五名概率，其余记零。先在组内平均。','',
    '六个等权是两组各半。倾向一方给该组 75% 权重，另一组 25%。若恰好一组当前仍支持六模型上笔的答案，分别偏向保留者或改变者。第一笔或没有唯一保留者时等权。用当前笔次奇偶作无关对照。置信度在验证集逐组校准。验证用终图加置信度策略准确率选型。每笔需要运行三个或六个网络，参数平均只需要一个。','',
    '方案|验证完整图 %|验证置信度 %|测试完整图 %|最多三笔 %|置信度停止 %|平均笔数|相邻改错 %|相邻纠错 %','---|---|---|---|---|---|---|---|---']
    data={}
    for tag,log in [('val',f),('test',r)]:
        with np.load(D/(tag+'.npz')) as z:
            n=z['n'];y=z['y'];end=n.cumsum()-1;start=end-n+1;rows=np.arange(n.sum());keep=n>1
            assert (np.bincount(y)==300).all()
            for k,label in names.items():
                check=log['stats'][k];pred=z[k];tt=z[k+'_t'];ok=z[k+'_p']>=f['stats'][k]['q'];ok[end]=True
                j=np.minimum.reduceat(np.where(ok,rows,len(rows)),start)
                assert np.array_equal(j-start+1,tt) and tt.sum()==check['cost']
                d={a:pred[ix]==y for a,ix in [('full',end),('fixed',start+np.minimum(n,3)-1),('policy',j)]}
                for a in d:assert d[a].sum()==check[a]
                if tag=='val':continue
                hit=pred==np.repeat(y,n)
                for a,bits in [('loss',hit[:-1]&~hit[1:]),('gain',~hit[:-1]&hit[1:])]:
                    mask=np.r_[bits,False];mask[end]=False
                    d[a]=np.add.reduceat(mask,start)[keep]/(n[keep]-1)
                data[k]=d;v=f['stats'][k]
                name=label+('（验证选中）' if k==f['choice'] else '')
                lines.append(f"{name}|{100*v['full']/len(y):.3f}|{100*v['policy']/len(y):.3f}|{100*d['full'].mean():.3f}|{100*d['fixed'].mean():.3f}|{100*d['policy'].mean():.3f}|{tt.mean():.5f}|{100*d['loss'].mean():.3f}|{100*d['gain'].mean():.3f}")
    names2=dict(names);pairs=[('stable','change'),('stable','six'),('stable','rand'),('three','ctrl'),('six','three')]
    for k in ('six','three'):
        path=O/'contrast44'/k
        if not (path/'results.json').exists():continue
        ids,d=replay(path,'test',read(path/'frozen.json'))
        with np.load(D/'test.npz') as z:assert np.array_equal(z['ids'],ids)
        data['w'+k]=d;names2['w'+k]=names[k]+'的参数平均';pairs.append((k,'w'+k))
    lines+=['','## 逐画配对差（百分点与近似 95% 区间）','',
        '左减右|完整图|最多三笔|置信度停止|相邻改错|相邻纠错','---|---|---|---|---|---']
    for x,y in pairs:
        lines.append(names2[x]+' 减 '+names2[y]+'|'+'|'.join(interval(data[x][z],data[y][z]) for z in ('full','fixed','policy','loss','gain')))
    lines+=['',f"本地复用缓存，验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。未计原网络训练和回放开销。"]
    put(R/'分歧时保留或修改.md','\n'.join(lines)+'\n')
    print('verified',f['choice'])
if __name__=='__main__':main()
