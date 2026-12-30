"""Frozen 23-view full specialist. Try image votes, and isolating the evidence added by the final stroke.
This experiment never supplies the end marker to an online policy."""
from audit32 import O,digest,put,read,np,interval
import sys,json,time
D=O/'last41';D.mkdir(exist_ok=True,parents=True)
BASE=O/'increment40';GROUP=O/'progress36'
SOURCES={'gray':O/'ink32/gray',**{k:GROUP/k for k in ('ce','monotone','capped')}}
LABEL=dict(gray='原灰度',ce='常规续训',monotone='整体保护',capped='限幅保护',gain='整体保护最后一笔增量',control='常规最后一笔增量',diff='整体减常规',mix='整体加半份增量')
GRID=(0.,.01,.025,.05,.075,.10,.15,.2,.3,.4)
def data(tag):
    path=BASE/(tag+'.npz');assert digest(path)==read(BASE/'results.json')['files'][path.name]
    with np.load(path) as z:ids,y,top,scores,n=(z[k] for k in ('ids','y','rank','scores','n'))
    assert len(np.unique(ids))==len(ids)
    scratch={}
    for key,src in SOURCES.items():
        assert digest(src/'model.pt')==read(src/'frozen.json')['sha256']
        with np.load(src/(tag+'.npz')) as z:
            order=np.argsort(z['ids']);j=order[np.searchsorted(z['ids'][order],ids)]
            for k,a in [('ids',ids),('n',n),('y',y)]:assert np.array_equal(z[k][j],a)
            end=z['n'].cumsum()[j]-1;indices=np.column_stack((end,end-(n>1)))
            scratch[key]=z['top'][indices],z['prob'][indices]
    return ids,y,top,scores,scratch
def predict(tag,cfg=None):
    ids,y,top,scores,v=data(tag)
    rows={k:{w:[] for w in (GRID if cfg is None else sorted({0.,.10,cfg[k]}))} for k in LABEL}
    for i in range(0,len(y),2048):
        j=slice(i,i+2048);b=np.zeros((len(y[j]),345),'f');r=np.arange(len(b))[:,None]
        b[r,top[j]]=scores[j]
        a={};prev={}
        for key,(t,p) in v.items():
            a[key]=np.zeros_like(b);prev[key]=np.zeros_like(b)
            a[key][r,t[j,0]]=p[j,0];prev[key][r,t[j,1]]=p[j,1]
        a.update(gain=a['monotone']-prev['monotone'],control=a['ce']-prev['ce'],diff=a['monotone']-a['ce'])
        a['mix']=a['monotone']+.5*a['gain']
        for k,run in rows.items():
            for w in run:run[w].append((b+w*a[k]).argmax(1).astype('int16'))
    return ids,y,{k:{w:np.concatenate(a) for w,a in variants.items()} for k,variants in rows.items()}
def validation():
    start=time.time();ids,y,g=predict('val')
    stat={k:{w:int((z==y).sum()) for w,z in v.items()} for k,v in g.items()}
    picked={k:max(v,key=v.get) for k,v in stat.items()}
    win=max(LABEL,key=lambda k:stat[k][picked[k]])
    assert stat['gray'][0]==29386 and len(y)==34500
    np.savez_compressed(D/'val.npz',ids=ids,y=y,**{k:np.stack(list(z.values())) for k,z in g.items()})
    put(D/'frozen.json',json.dumps(dict(counts=stat,picked=picked,winner=win,val=digest(D/'val.npz'),seconds=time.time()-start,
       primary='selected vs unmodified. Monotone vs CE; last gain vs CE last gain at shared weight 0.1.'),indent=2))
    print('frozen',win,picked,flush=True)
def test():
    start=time.time();cfg=read(D/'frozen.json')
    ids,y,g=predict('test',cfg['picked']);assert len(y)==103500
    assert cfg['val']==digest(D/'val.npz')
    with np.load(D/'val.npz') as z:
        assert not np.intersect1d(ids,z['ids']).size
        for k in LABEL:
            counts=(z[k]==z['y']).sum(1)
            assert GRID[int(counts.argmax())]==cfg['picked'][k]
    with np.load(BASE/'decisions.npz') as z:
        assert np.array_equal(z['ids'],ids) and np.array_equal(g['gray'][0],z['original'])
        baseline=z['original']==y
    assert baseline.sum()==88031
    out=['# 画完后，最后一笔给出的新证据能改善组合吗？','',
        '冻结含通用预训练的 23 路完整图专家，只改变最终类别分数。额外输入来自灰度 ResNet-50 与相邻前缀训练的三个版本。增量是画完时的前五类分数减去倒数第二笔的前五类分数，不在前五名记零。单笔图的增量为零。用独立于原融合器参数训练的 34,500 张验证画选择权重和方案，允许权重为零。','',
        '加入项|验证权重|验证正确数|测试正确数|测试准确率 %|改对 / 改错|与原 23 路差（百分点）[95%]','---|---|---|---|---|---|---']
    store=dict(ids=ids,y=y,orig=g['gray'][0])
    for k,label in LABEL.items():
        w=cfg['picked'][k];a=g[k][w];hit=a==y
        if cfg['winner']==k:label+='（验证选中）'
        out.append(f"{label}|{w}|{cfg['counts'][k][str(w)]}|{hit.sum()}|{100*hit.mean():.5f}|{(~baseline&hit).sum()} / {(baseline&~hit).sum()}|{interval(hit,baseline)}")
        store[k]=a;store[k+'_shared']=g[k][.1]
    out+=['','相同强度 0.10 时的配对差','']
    for k,l in [('monotone','ce'),('gain','control'),('mix','monotone')]:
        out.append(f"- {LABEL[k]} 减 {LABEL[l]}，{interval(g[k][.1]==y,g[l][.1]==y)} 个百分点。")
    np.savez_compressed(D/'test.npz',**store)
    out+=['',f"本地验证 {cfg['seconds']:.1f} 秒、测试 {time.time()-start:.1f} 秒，复用已有预测。测试画已多次使用。"]
    put(O/'round41'/'末笔增量.md','\n'.join(out)+'\n')
    print('verified',len(y))
if __name__=='__main__':
    if not (D/'frozen.json').exists():validation()
    if '--val' not in sys.argv:test()
