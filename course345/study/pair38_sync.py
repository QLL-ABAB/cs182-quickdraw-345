"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'pair38'
def collect(l):
    hashes={p.relative_to(D).as_posix():digest(p) for p in D.rglob('*') if p.is_file()}
    cmd="""from pathlib import Path
import json,hashlib,base64
data={}
for p in Path('.').rglob('*'):
    if p.suffix not in ['.npz','.json','.pt','.log'] or '.tmp.' in p.name:continue
    b=p.read_bytes(); h=hashlib.sha256(b).hexdigest()
    if KNOWN.get(str(p))!=h:data[str(p)]=[h,base64.b64encode(b).decode()]
print(json.dumps(data))""".replace('KNOWN',repr(hashes))
    raw=l.run_remote("cd "+REMOTE+"/runs/pair38 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))

V=O/'rival36'
names=dict(independent='各自找邻居',shuffled='类内打乱配对',paired='保留同画配对',excess='真配对减独立',excess_shuffle='打乱减独立')
def report():
    f=read(D/'frozen.json');res=read(D/'results.json')
    for name,h in res['files'].items():assert digest(D/name)==h
    assert digest(V/'bank.pt')==f['bank']
    out=['# 最像的图像和最像的笔迹，需要来自同一张画吗？','',
         '完整图专用实验。冻结含通用图像预训练的 23 路组合。只在前两名之间改判。分别在两类的各 1,400 张训练画中，比较图像与坐标两个特征的余弦相似度。每个分支各取最像的 16 张再平均，对比要求同一张训练画同时匹配两路，以及在类内打乱两路配对。最后比较同画要求带来的额外分数变化。','',
         '在 34,500 张验证画里，仅用前两名包含正确类且对数概率差不超过 2 的样本，把每种证据按均方根缩放、截断到正负 3。选使二选一对数损失最小的权重，可以取 0。表中准确率始终按全组。主对照另固定为 0.10。','',
         '方法|验证选权重|验证正确|测试正确|测试准确率|改对 / 改错|相对原组合百分点 [95%]','---|---|---|---|---|---|---']
    for tag in ('val','test'):
        with np.load(V/(tag+'_features.npz')) as z:d=dict(z)
        with np.load(D/(tag+'.npz')) as z:
            assert np.array_equal(z['ids'],d['ids'])
            v=z['scores']
        assert np.isfinite(v).all() and (v[:,:,0,None]+1e-5>=v[:,:,1:]).all()
        b=np.log(d['p'][:,0].clip(1e-10))-np.log(d['p'][:,1].clip(1e-10))
        hits=d['y']==d['first'];alt=d['y']==d['second']
        pool=(hits|alt)&(b<=2.)&(d['p'][:,1]>0)
        diff=v[:,1]-v[:,0]
        variants=[*diff.T,diff[:,2]-diff[:,0],diff[:,1]-diff[:,0]]
        if tag=='val':val=d['ids'];nval=hits.sum()
        else:
            assert not np.intersect1d(val,d['ids']).size
            assert hits.sum()==88031
            out.append(f'原组合|0|{nval}|{hits.sum()}|{hits.mean():.4%}|0 / 0|—')
        fixed={};selected={}
        for (key,title),x in zip(names.items(),variants):
            a=f['cfg'][key]
            z=np.clip(x/a['scale'],-3,3)
            if tag=='val':
                assert abs(np.sqrt(np.mean(x[pool]**2))-a['scale'])<1e-6
                losses=[np.logaddexp(0,np.where(hits[pool],w*z[pool]-b[pool],b[pool]-w*z[pool])).mean() for w in f['weights']]
                assert np.allclose(losses,a['loss']) and f['weights'][np.argmin(losses)]==a['weight']
            def predict(w):return np.where((w*z>b)&(d['p'][:,1]>0),alt,hits)
            fixed[key]=predict(.1);p=selected[key]=predict(a['weight'])
            ref=a if tag=='val' else res['results'][key]
            assert p.sum()==ref['correct'] and fixed[key].sum()==ref['fixed']
            if tag=='test':out.append(f"{title}|{a['weight']}|{a['correct']}|{p.sum()}|{p.mean():.4%}|{(~hits&p).sum()} / {(hits&~p).sum()}|{interval(p,hits)}")
    assert f['winner']==min(names,key=lambda k:min(f['cfg'][k]['loss']))
    out+=['',f"按验证损失选中「{names[f['winner']]}」，相对原组合净增 {int(selected[f['winner']].sum())-int(hits.sum()):+d} 张。固定强度 0.10 下真配对 {fixed['paired'].mean():.4%}，类内打乱 {fixed['shuffled'].mean():.4%}，差 {interval(fixed['paired'],fixed['shuffled'])} 个百分点。", '',
        f"验证 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒，使用已缓存的候选和特征，未计入提取成本。"]
    put(O/'round38'/'同画近邻.md','\n'.join(out)+'\n')
    print('verified',len(hits))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
