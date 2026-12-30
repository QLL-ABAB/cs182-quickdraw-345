"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'retain38'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/retain38 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))

names=dict(latest='总用当前',maxconf='谁分高用谁',mix='两笔等权',current='只看当前',history='加上笔',cross='加交叉支持')
def report():
    f=read(D/'frozen.json');res=read(D/'results.json')
    for p,h in res['files'].items():assert digest(D/p)==h
    assert digest(D/'model.pt')==f['sha']
    assert f['winner']==max(names,key=lambda k:f['base'][k]+f['edit'][k])
    out=['# 多等一笔，也可以保留上笔的答案','',
      '在完全相同的停止时刻，原分类器改口了才需要选择。比较当前答案与上笔答案，两者都错时判断哪一个更好没有收益。只对外提交一次。分支、阈值和每张画的笔数都不变。','',
      '验证组留出 24,150 张干净画和 3,450 张各八种首笔编辑的画，普通等待下两组准确率等权选方法。参考普通等待的纠错信号，但这里分类目标是上笔对、都错、当前对。取两笔各自的候选分数，再检查上一笔选的类在当前还剩多少支持，当前首选此前是否已经出现。三种网络保留同样宽度，缺失特征填零，每组训练三次后平均。','',
      f"训练用 {f['clean']:,} 个干净改口和 {f['edited']:,} 个编辑改口。当前对、都错、上笔对的训练数依次为 {f['train_counts']}。删短 {f['audit']['truncated']} 张画并更换标签及编号后，六组在 {f['audit']['rows']} 个可见前缀上的答案全相同。此项从已有分数起查。",'',
      '对照规则中，两笔等权只比较前后两个首选类在两个时刻的分数和。区间按原画配对近似计算，编辑的八个版本一起平均。原图及两组编辑都沿用课程测试画。验证选中「'+names[f["winner"]]+'」。']
    seen=set()
    for tag,title in [('calibration','干净验证'),('validation','扰动验证'),('clean','干净测试'),('third','第三组扰动'),('second','第二组扰动')]:
        k=1 if tag in ('clean','calibration') else 9
        with np.load(D/(tag+'.npz')) as z:d=dict(z)
        n,y,ids=d['n'],d['y'],d['ids'];start=n.cumsum()-n;end=start+n-1
        assert np.array_equal(ids,np.repeat(ids[::k],k))
        assert len(np.unique(ids))==len(n)//k
        if tag in ('third','second'):
            assert seen.isdisjoint(ids.tolist());seen.update(ids.tolist())
        with np.load(O/'horizon37'/(tag+'.npz')) as z:
            for key in ('ids','y','n','global_wait_t','global_paired_t','clean_paired_t'):assert np.array_equal(d[key],z[key])
            assert np.array_equal(d['latest'][end],z['full'])
            assert np.array_equal(d['latest'][start+np.minimum(3,n)-1],z['fixed'])
            for pol in ('global_wait','global_paired','clean_paired'):
                idx=start+d[pol+'_t']-1
                assert np.array_equal(d['latest'][idx],z[pol+'_p'])
        prev=np.arange(n.sum());prev-=1;prev[start]=start
        for key in names:assert ((d[key]==d['latest'])|(d[key]==d['latest'][prev])).all()
        j=int(k==9)
        def panel(x):return x.reshape(-1,k)[:,j:]
        def mean(x):return panel(x).mean(1)
        target=f['base'] if tag=='calibration' else f['edit'] if tag=='validation' else res['stats'][tag]
        if k==9:
            with np.load(O/'blend35/clean'/(tag+'.npz')) as z:
                assert np.array_equal(z['ids'],ids)
                mask=(z['point_wait_p']==y)[::9];t0=z['point_wait_t'][::9,None]
        out+=['','## '+title,'','策略|回答规则|平均笔数|准确率 %|改对 / 改错|相对总用当前的百分点差 [95%]|九版全对 %|提前错 %','---|---|---|---|---|---|---|---']
        for title2,t in [('普通等待',d['global_wait_t']),('风险等待',d['global_paired_t']),('逐笔风险',d['clean_paired_t']),('最多三笔',np.minimum(n,3)),('完整图',n)]:
            idx=start+t-1
            base=d['latest'][idx]==y
            for key,label in names.items():
                hit=d[key][idx]==y
                if title2=='普通等待':assert abs(mean(hit).mean()-target[key])<1e-10
                elif key not in ('latest',f['winner']):continue
                extra='—|—'
                if k==9:
                    early=((~panel(hit))&(panel(t)<t0)).any(1)[mask]
                    extra=f'{hit.reshape(-1,k).all(1).mean():.3%}|{early.mean():.3%}'
                out.append(f'{title2}|{label}|{mean(t).mean():.5f}|{mean(hit).mean()*100:.3f}|{panel(~base&hit).sum()} / {panel(base&~hit).sum()}|{interval(mean(hit),mean(base))}|{extra}')
            if title2=='普通等待':
                diff=interval(mean(d['cross'][idx]==y),mean(d['history'][idx]==y))
        out+=['','普通等待下交叉支持减只加上笔，差 '+diff+' 个百分点。']
        if k==9:out+=['',f'共同参照为旧坐标模型普通等待原图答对的 {mask.sum():,} 张及其交卷时间。有任一编辑比该时间更早且错即计一张。']
    out+=['',f"训练与验证 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。均未计入骨干推理。"]
    put(O/'round38'/'改口.md','\n'.join(out)+'\n')
    print('audited',len(seen))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
