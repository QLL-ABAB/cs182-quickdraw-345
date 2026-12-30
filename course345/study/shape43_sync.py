"""Full drawings only. Frozen 23-way teacher; fit class frequencies on train, not test."""
from audit32 import O,digest,put,read,np,interval
import json,sys,time
D=O/'shape43';R=O/'round43'
KEYS=dict(n='笔数',shape='长宽与墨量',parts='分笔方式',endpoints='起止位置',reverse='倒序读起止位置',style='形状与分笔',all='合并',minus='合并去笔数',swap='合并倒序',placebo='打乱训练类别',order='起止位置相对倒序差')
GRID=[0.,.01,.025,.05,.075,.1,.15,.20,.30,.40]
def load(tag):
    p=D/(tag+'.npz');assert digest(p)==read(p.with_suffix('.json'))['sha']
    with np.load(p) as z:ids,y,x=z['ids'],z['y'],z['x']
    assert np.isfinite(x).all() and len(set(ids))==len(y)
    assert (np.bincount(y)==(1400 if tag=='train' else 300)).all()
    assert (x[:,0]>0).all()
    return ids,y,x
def encode(x):
    n,points,ink,dot,closed,aspect,share,first,last,revfirst,revlast=x.T
    return np.stack([np.minimum(n,15),np.digitize(aspect,np.arange(-1.6,1.61,.2)),np.digitize(ink,[1,1.5,2,2.5,3,3.5,4,4.5,5,6,7,8,10]),
                     np.minimum(5,dot),np.minimum(6,closed),np.minimum(9,share*10),np.minimum(15,np.floor(np.log2(points)*2)),first,last,revfirst,revlast],1).astype(int)
def tables(x,y):
    v=encode(x);out=[]
    for g in v.T:
        assert g.min()>=0 and g.max()<20
        hist=np.bincount(y.astype(int)*20+g,minlength=345*20).reshape(345,20)
        bg=(hist.sum(0)+1)/(len(y)+20)
        out.append(np.log((hist+40*bg[None,:])/(1400+40)/bg[None,:]))
    return np.stack(out).astype('f')
def ideas(z,rank,tables):
    v=encode(z)
    def get(t,k,j=None):return t[k,rank,v[:,k if j is None else j,None]]
    g=[get(tables[0],i) for i in range(9)]
    shape=g[1]+g[2]
    parts=sum(g[3:7]);ep=g[7]+g[8]
    rev=get(tables[0],7,9)+get(tables[0],8,10)
    assert np.array_equal(rev[z[:,0]==1],ep[z[:,0]==1])
    style=shape+parts+g[0]
    return dict(n=g[0],shape=shape,parts=parts,endpoints=ep,reverse=rev,style=style,all=style+ep,minus=style-g[0]+ep,swap=style+rev,placebo=sum(get(tables[1],i) for i in range(9)),order=ep-rev)
def predict(tag,conf=None):
    ti,ty,tx=load('train');vi,vy,vx=load(tag)
    assert not np.intersect1d(ti,vi).size
    if tag=='test':assert not np.intersect1d(load('val')[0],vi).size
    base=O/'increment40';p=base/(tag+'.npz')
    assert digest(p)==read(base/'results.json')['files'][p.name]
    with np.load(p) as z:ids,y,n,rank,score=(z[k] for k in ('ids','y','n','rank','scores'))
    sort=vi.argsort();ix=sort[np.searchsorted(vi[sort],ids)]
    assert np.array_equal(ids,vi[ix]) and np.array_equal(y,vy[ix]) and np.array_equal(n,vx[ix,0])
    grid=[tables(tx,ty),tables(tx,np.random.default_rng(4343).permutation(ty))]
    extras=ideas(vx[ix],rank,grid)
    b=np.log(np.maximum(score,1e-30));b[score<=0]=-np.inf
    idx=np.arange(len(y));ref=rank[:,0];out={}
    assert np.array_equal(ref,rank[idx,b.argmax(1)])
    for k,z in extras.items():
        out[k]={}
        for w in GRID if not conf else sorted(set([conf[k],0.,.1])):
            out[k][w]=rank[idx,(b+w*z).argmax(1)]
    return ids,y,ref,out
def validation():
    start=time.time()
    assert not (D/'locked.json').exists()
    ids,y,ref,out=predict('val')
    fold=np.zeros(len(y),bool);rng=np.random.default_rng(430)
    for c in range(345):
        sel=np.flatnonzero(y==c);assert len(sel)==100
        fold[rng.permutation(sel)[:50]]=True
    delta={};cfg={}
    for k,versions in out.items():
        delta[k]={}
        for w,v in versions.items():
            a=(v==y).astype(int)-(ref==y)
            delta[k][w]=[int(a[fold].sum()),int(a[~fold].sum())]
        cfg[k]=max(GRID,key=lambda w:(min(delta[k][w]),sum(delta[k][w]),-w))
    pool=['n','shape','parts','endpoints','style','all','minus','order']
    pick=max(pool,key=lambda k:(min(delta[k][cfg[k]]),sum(delta[k][cfg[k]]),-cfg[k]))
    pred=dict(ids=ids,y=y,reference=ref,fold=fold,**{k:v[cfg[k]] for k,v in out.items()})
    np.savez_compressed(D/'val_answers.npz',**pred)
    lock=dict(weights=cfg,choice=pick,baseline=int((ref==y).sum()),changes=delta,seconds=time.time()-start,primary='preselected by worst of two validation halves vs baseline, order reversal and label shuffle at common 0.10',hashes={k:digest(D/k) for k in ('train.npz','val.npz','val_answers.npz')})
    put(D/'locked.json',json.dumps(lock,indent=2))
    print(pick,[(k,w,delta[k][w]) for k,w in cfg.items()])
def test():
    start=time.time();f=read(D/'locked.json')
    for k,u in f['hashes'].items():assert digest(D/k)==u
    ids,y,ref,out=predict('test',f['weights'])
    with np.load(O/'last41/test.npz') as old:
        assert all(np.array_equal(old[k],v) for k,v in [('ids',ids),('y',y),('orig',ref)])
    base=ref==y
    lines=['# 画完后，笔画怎样分组还有额外信息吗？','',
    '仅用于完整图。23 路专家包含通用图像预训练。用课程训练集 483,000 幅图估计每个类别的分箱频率。每项加 40 个等效总体样本平滑，取相对总体频率的对数。将这些分数相加，乘一个小权重，再加到冻结专家已有候选的对数分数上。未进入候选的类别不能补回。各项相关，因此只作为加分线索。','',
    '形状包括长宽比与归一化线长。分笔包括短点数、近似闭环数、最长一笔占比、总点数。起止位置按外接框划成 4×4 格。倒序对照只交换笔的先后，不改变笔内方向。整图单笔时已核对起止信号不变。打乱类别保持每类训练数。','',
    '原融合训练之外的 34,500 张验证画等分成两半，每半每类 50 张。选两半中较差一半净增加正确数最多的权重，允许为零，平局先比较总和再偏向小权重。对照不参与最终选型。冻结后才读取测试特征。测试集沿用历轮，仅作探索性检查。','',
    '方法|验证权重|两半净改对数|测试正确数|准确率 %|改对 / 改错|相对原组合的差（百分点，近似 95% 区间）','---|---|---|---|---|---|---',
    f'原组合|0|0 / 0|{base.sum()}|{100*base.mean():.5f}|0 / 0|—']
    saved=dict(ids=ids,y=y,reference=ref)
    for k,v in out.items():
        w=f['weights'][k];a=v[w]==y;d=f['changes'][k][str(w)]
        name=KEYS[k]+('（验证选中）' if k==f['choice'] else '')
        lines.append(f"{name}|{w}|{d[0]} / {d[1]}|{a.sum()}|{100*a.mean():.5f}|{(a&~base).sum()} / {(base&~a).sum()}|{interval(a,base)}")
        saved[k]=v[w];saved[k+'_shared']=v[.1]
    lines+=['','相同权重 0.10 下的差异（百分点）','']
    for a,b in [('all','swap'),('endpoints','reverse'),('all','placebo'),('all','minus'),('style','shape')]:
        lines.append(f"- {KEYS[a]} 减 {KEYS[b]} 为 {interval(out[a][.1]==y,out[b][.1]==y)}。")
    np.savez_compressed(D/'test_answers.npz',**saved)
    with np.load(D/'test_answers.npz') as z:
        for k,v in saved.items():assert np.array_equal(z[k],v)
    lines+=['',f"远端提取三份特征共 {sum(read(D/(k+'.json'))['seconds'] for k in ['train','val','test']):.1f} 秒。复用已有预测，本地验证 {f['seconds']:.1f} 秒、测试 {time.time()-start:.1f} 秒。"]
    put(R/'画完后分笔信息.md','\n'.join(lines)+'\n')
    put(D/'verified.json',json.dumps({k:digest(D/k) for k in ('test.npz','test_answers.npz','locked.json')}))
    print('verified',len(y),f['choice'])
if __name__=='__main__':validation() if '--val' in sys.argv else test()
