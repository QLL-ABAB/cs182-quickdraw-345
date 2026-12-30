"""Sync completed CPU experiments, with a local digest check for each file."""
from audit32 import O,REMOTE,put,read,digest,interval,np
import json,sys,hashlib
from pathlib import Path
def collect(l,name):
    D=O/name;remote=REMOTE+'/runs/'+name
    raw=l.run_remote('cd '+remote+" && sha256sum *.json *.npz *.log",timeout=50)
    hashes={}
    for row in raw.splitlines():
        if not row.strip():continue
        h,fn=row.split()
        assert len(h)==64 and Path(fn).name==fn
        dest=D/fn;dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists() or digest(dest)!=h:
            tmp=dest.with_suffix(dest.suffix+'.partial')
            l.download_file(remote+'/'+fn,tmp,timeout=180)
            assert digest(tmp)==h
            tmp.replace(dest)
        hashes[fn]=h
    assert 'results.json' in hashes
    put(D/'manifest.json',json.dumps(hashes,indent=2))

D=O/'increment40'
NAMES=dict(repeat='重复旧三路',schedule='新训练对照',augmented='增强组',all='新增全部',residual='新增减旧',matched='增强减新对照',spread='新增减一半旧')
def verify(tag,expected):
    with np.load(D/(tag+'.npz')) as z:d=dict(z)
    with np.load(O/'rival36'/(tag+'_features.npz')) as z:
        assert all(np.array_equal(d[k],z[k]) for k in ('ids','y','n'))
        original=z['first']
    assert np.all(np.bincount(d['y'])==(100 if tag=='val' else 300))
    assert np.isfinite(d['prob']).all() and np.isfinite(d['scores']).all()
    result={key:{w:[] for w in expected[key]} for key in NAMES}
    for low in range(0,len(original),1024):
        j=slice(low,low+1024);y=d['y'][j];r=np.arange(len(y))[:,None]
        base=np.zeros((len(y),345),'f');base[r,d['rank'][j]]=d['scores'][j]
        assert np.array_equal(base.argmax(1),original[j])
        v=[]
        for i in range(11):
            a=np.zeros_like(base);a[r,d['top'][j,i]]=d['prob'][j,i];v.append(a)
        old=(v[0]+v[1]+v[2])/3
        schedule=(v[3]+v[6]+v[9])/3
        augment=((v[4]+v[5])/2+(v[7]+v[8])/2+v[10])/3
        fresh=((v[3]+v[4]+v[5])/3+(v[6]+v[7]+v[8])/3+(v[9]+v[10])/2)/3
        for k,term in zip(NAMES,[old,schedule,augment,fresh,fresh-old,augment-schedule,fresh-.5*old]):
            for w,rows in result[k].items():rows.append((base+float(w)*term).argmax(1).astype('int16'))
    for k in result:
        for w,x in result[k].items():
            result[k][w]=np.concatenate(x)
            assert (result[k][w]==d['y']).sum()==expected[k][w],(tag,k,w)
    return d['ids'],d['y'],original,result
def report():
    f=read(D/'frozen.json');res=read(D/'results.json')
    for path,h in read(D/'manifest.json').items():assert digest(D/path)==h
    for path,h in res['files'].items():assert digest(D/path)==h
    assert digest(O/'expert31/addall30/model.pt')==f['hashes']['teacher']
    val,vy,vb,v=verify('val',f['counts'])
    test,y,b,results=verify('test',res['counts'])
    assert not np.intersect1d(val,test).size
    for k,m in f['counts'].items():
        assert float(max(m,key=m.get))==f['choice'][k]
    assert max(NAMES,key=lambda k:max(f['counts'][k].values()))==f['winner']
    hit=b==y;assert hit.sum()==88031
    out=['# 完整图组合，额外的同类模型有多少新信息？','',
       '已知画完才能用。锁定含通用图像预训练的原 23 路专家。新加八组仅用课程数据训练的输出，包括坐标 Transformer 三组、ResNet-18 三组、ViT 两组。每路各取前五项，先按架构内部求均值，再让三种架构等权。原专家已经用过三种架构的旧版。这里分别检验重复计分、加新训练版、只加新版相对旧版的分数变化。调整后只用类别排序，不将分数当概率。','',
       '每种方法在 34,500 张验证画上选正确张数最高的强度，允许为零。验证择优用同一原则。另用固定强度 0.10 对照，避免用测试集选参。以下均为同一批 103,500 张测试画。','',
       '调整项|验证权重|验证正确|测试正确|Top-1 %|改对 / 改错|相对原组合差（百分点）[95%]','---|---|---|---|---|---|---',
       f'原组合|0|{(vb==vy).sum()}|{hit.sum()}|{100*hit.mean():.5f}|0 / 0|—']
    def diff(p,q):
        v=(p==y)*1.-(q==y)
        err=196*v.std(ddof=1)/np.sqrt(len(v))
        return f'{100*v.mean():+.4f} [{100*v.mean()-err:+.4f}, {100*v.mean()+err:+.4f}]'
    selected={}
    for key,title in NAMES.items():
        w=str(f['choice'][key]);pred=results[key][w];p=pred==y;selected[key]=pred
        if key==f['winner']:title+='（验证选中）'
        out.append(f"{title}|{w}|{f['counts'][key][w]}|{p.sum()}|{100*p.mean():.5f}|{(p&~hit).sum()} / {(hit&~p).sum()}|{diff(pred,b)}")
    out+=['','固定强度 0.10 的配对对照','']
    for m,n in [('all','repeat'),('residual','all'),('augmented','schedule')]:
        out.append(f"- {NAMES[m]} 减 {NAMES[n]}，{diff(results[m]['0.1'],results[n]['0.1'])} 个百分点。")
    out+=['',f"验证选中方案相对原模型净变化 {int((selected[f['winner']]==y).sum())-int(hit.sum()):+d} 张。验证和测试分别耗时 {f['seconds']:.1f}、{res['seconds']:.1f} 秒，不含已有模型训练和缓存。测试集在本项目中已多次使用。"]
    np.savez_compressed(D/'decisions.npz',ids=test,y=y,original=b,**selected)
    put(O/'round40'/'新增模型.md','\n'.join(out)+'\n')
    print('verified',len(y))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'increment40')
    report()
