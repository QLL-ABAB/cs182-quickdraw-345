"""Restricted full-only reranking of the two leading classes. Use only calibration
to estimate weights and freeze. Preserve the strong ensemble in every tie."""
from benefit49 import O,np,read,put,Path,digest,data,split,sys,json,time
from audit32 import interval
D=O/'tie49';D.mkdir(exist_ok=True)
NAMES=['plus','branches','last','history','placebo']
RANKS=['clean_spec','clean_route','clean_transition','reduced_spec','reduced_route','reduced_transition','control','count','shape','logits','all','union','peer_control','peer','old']
GRID=(1.,.75,.65,.60,.55,.50)
def design(tag):
    z=data(tag);file=O/'external47'/('replay_'+('val' if tag=='cal' else 'test')+'.npz')
    with np.load(file) as a:
        o=a['ids'].argsort();i=o[np.searchsorted(a['ids'][o],z['ids'])]
        for k in ('ids','y','n'):assert np.array_equal(a[k][i],z[k])
        top=a['plus'][i];u,v=top[:,:2].T
        assert (u==z['heavy']).all() and (u!=v).all()
        def rank(pred):
            return ((pred==v[:,None])*1.-(pred==u[:,None]))@np.array([1.,.5,1/3,.25,.2])
        r=np.column_stack([rank(a[key][i]) for key in RANKS])
    def light(key):
        label=z[key];p=z[key+'_p'].astype(float)
        x=(p*(label==v[:,None])).sum(1);y=(p*(label==u[:,None])).sum(1)
        return np.column_stack([x-y,np.log((x+.01)/(y+.01)),rank(label),x+y])
    def votes(key):
        return (z[key]==v)*1.-(z[key]==u)
    branch=np.column_stack([r,r.mean(1),r.std(1),np.log1p(z['n'])])
    last=np.column_stack([branch,light('current'),votes('end25')])
    extra=np.column_stack([light('prior'),light('change'),votes('prev25')])
    return z,top,dict(branches=branch,last=last,history=np.column_stack([last,extra]),placebo=np.column_stack([last,extra])),digest(file)
def train(x,y):
    m=x.mean(0);s=x.std(0).clip(.001);z=np.column_stack([np.ones(len(y)),(x-m)/s])
    w=np.zeros(z.shape[1]);reg=np.diag([0.]+[32.]*x.shape[1])
    for _ in range(12):
        p=1/(1+np.exp(-np.clip(z@w,-40,40)))
        w-=np.linalg.solve(z.T@((p*(1-p))[:,None]*z)+reg,z.T@(p-y)+reg@w)
    return np.r_[w[0]-m@(w[1:]/s),w[1:]/s]
def run(tag):
    st=time.time();cal=tag=='cal';path=D/'frozen.json'
    code={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('benefit49.py')]}
    if cal:assert not path.exists()
    else:
        f=read(path);assert f['code']==code and not (D/'results.json').exists()
    z,top,features,sha=design(tag);y=z['y'];u,v=top[:,:2].T
    tr=split(y) if cal else np.zeros(len(y),bool);hold=~tr
    assert len(np.unique(z['ids']))==len(y)
    if not cal:assert not np.intersect1d(z['ids'],np.load(D/'cal.npz')['ids']).size
    learn=tr&((u==y)|(v==y))
    # Negative control: permute the added history jointly within broad vote bins,
    # only on fitting examples. Keep evaluation entirely unmodified.
    bins=np.clip(np.floor(10*features['branches'][:,:len(RANKS)].mean(1)),-5,5)
    rng=np.random.default_rng(491182)
    for group in np.unique(bins[learn]):
        q=np.flatnonzero(learn&(bins==group))
        features['placebo'][q,-9:]=features['history'][rng.permutation(q),-9:]
    saved=dict(ids=z['ids'],y=y,top=top,hold=hold);rows={}
    for name in NAMES:
        if name=='plus':p=np.zeros(len(y));t=1.;w=np.array([])
        else:
            x=features[name]
            w=train(x[learn],(v[learn]==y[learn])*1.) if cal else np.array(f['rows'][name]['w'])
            p=1/(1+np.exp(-np.clip(w[0]+x@w[1:],-40,40)))
            t=max(GRID,key=lambda a:int(((np.where(p>=a,v,u)==y)&hold).sum())) if cal else f['rows'][name]['threshold']
        sel=p>=t;pred=np.where(sel,v,u)
        saved[name]=pred;saved[name+'_p']=p
        h=pred==y;base=u==y
        rows[name]=dict(w=w.tolist(),threshold=t,changes=int(sel[hold].sum()),gain=int((h&~base&hold).sum()),lost=int((~h&base&hold).sum()),
                        hit=int(h[hold].sum()),acc=float(h[hold].mean()),diff=interval(h[hold],base[hold]))
    choice=max(NAMES[:-1],key=lambda a:rows[a]['hit']) if cal else f['choice']
    np.savez_compressed(D/(tag+'.npz'),**saved)
    rec=dict(code=code,choice=choice,rows=rows,seconds=time.time()-st,source=sha,digest=digest(D/(tag+'.npz')),learn=int(learn.sum()),n=int(hold.sum()))
    put(path if cal else D/'results.json',json.dumps(rec,indent=2))
    print(tag,choice,[(key,b['threshold'],b['gain'],b['lost'],round(b['acc'],6)) for key,b in rows.items()])
def report():
    L=['# 完整图只改第一、第二名的顺序','',
    '原完整图组合 plus 包含通用图像预训练模型，来自同项目的 top1_qd47。旧验证选型用过这批样本，本轮结果属探索。仅在画完的离线任务中使用，不改提前识别。所有方法前五名集合相同。',
    '',
    '对 plus 前二名，学习哪一个应排第一。只用真类在前二的训练例学习二分类，所有评估例都计入准确率。branches 读 15 个已有子组合给前两名的倒数排名差、组间均值与标准差、笔数。last 加入原 25 路末笔分数重排结果及投票。history 另给上一笔投票和两组利用上笔的评分。placebo 在相近投票差内联合打乱训练时新增的历史信号，评估输入不动。',
    '',
    '用每类 35 张拟合、另 35 张验证。标准化后做带二次惩罚的逻辑回归，惩罚系数 32，12 次牛顿迭代。换名阈值从 1、0.75、0.65、0.60、0.55、0.50 按验证答对数选，平手保留保守阈值。placebo 不参与选型。',
    '',
    '方法|阈值|验证净增|测试改动|改对|改错|测试准确率 %|较 plus 差值（点）','---|---|---|---|---|---|---|---']
    f=read(D/'frozen.json');r=read(D/'results.json')
    assert f['code']==r['code'] and f['choice']==r['choice']
    for tag,meta in [('cal',f),('test',r)]:
        z,top,feat,sha=design(tag);file=D/(tag+'.npz')
        assert digest(file)==meta['digest'] and meta['source']==sha
        with np.load(file) as a:
            assert np.array_equal(a['top'],top) and np.array_equal(a['ids'],z['ids']) and np.array_equal(a['y'],z['y'])
            idx=a['hold'];u,v=top[:,:2].T;y=z['y']
            for name in NAMES:
                b=meta['rows'][name];c=f['rows'][name]
                assert b['w']==c['w'] and b['threshold']==c['threshold']
                pred=a[name]
                if name!='plus':
                    w=np.array(c['w'])
                    p=1/(1+np.exp(-np.clip(w[0]+feat[name]@w[1:],-40,40)))
                    assert np.allclose(p[idx],a[name+'_p'][idx])
                    assert np.array_equal(pred[idx],np.where(p>=c['threshold'],v,u)[idx])
                else:assert np.array_equal(pred,u)
                assert b['hit']==((pred==y)&idx).sum()
                assert b['gain']-b['lost']==b['hit']-meta['rows']['plus']['hit']
                if tag=='test':
                    L.append(f"{name}{'（验证选中）' if name==f['choice'] else ''}|{b['threshold']}|{c['gain']-c['lost']}|{b['changes']}|{b['gain']}|{b['lost']}|{100*b['acc']:.4f}|{b['diff']}")
    L+=['',f"实际参与拟合 {f['learn']:,} 张。验证 {f['n']:,} 张，测试 {r['n']:,} 张。区间为按原画配对的近似 95% 区间，未做多重校正。只计缓存回放，校准 {f['seconds']:.2f} 秒，测试 {r['seconds']:.2f} 秒，不含上游推理。",'']
    put(O/'round49'/'完整图前二重排.md','\n'.join(L));print('\n'.join(L[-7:]))
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:run('cal' if '--val' in sys.argv else 'test')
