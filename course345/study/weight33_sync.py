"""Sync and audit the time and risk weighting controls."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'weight33'
def collect(l):
    hashes={p.relative_to(D).as_posix():digest(p) for p in D.rglob('*') if p.is_file()}
    cmd="""from pathlib import Path
import json,hashlib,base64
data={}
for p in Path('.').rglob('*'):
    if p.suffix not in ('.log','.json') and p.name not in ('model.pt','decisions.npz') and not (p.parent.name=='coverage' and p.suffix=='.npz' and '.part.' not in p.name):continue
    b=p.read_bytes(); h=hashlib.sha256(b).hexdigest()
    if KNOWN.get(str(p))!=h:data[str(p)]=[h,base64.b64encode(b).decode()]
print(json.dumps(data))""".replace('KNOWN',repr(hashes))
    raw=l.run_remote("cd "+REMOTE+"/runs/weight33 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
def report():
    out=['# 早期加权的收益究竟来自哪里？','',
        '沿用同一坐标 Transformer 起点。每组续训 4 轮，样本、前缀、训练扰动和训练量对齐。原方法对前三笔中受扰后由对变错的样本加权。打乱组只在前三笔样本间重新分配当批权重，保留本组批内分布。全程组去掉前三笔条件。模型随训练分化，各组权重本身不会完全相同。','',
        '固定以往的等待加风险网络，在各自的干净验证集重新校准。第三组 10,350 张画为主比较，参照三笔，原图及八种编辑都正确才算九版全对。每张画等权。前期实验已用过这些画，本轮属于探索性复核。','',
        '|坐标分类训练|完整图|最多三笔|等待加风险原图（笔）|八种编辑均值（笔）|九版全对|','|---|---:|---:|---:|---:|---:|']
    data={}
    for a,label in [('js','不加权'),('focus','早期加权'),('shuffle','早期打乱'),('alltime','全程加权')]:
        old=a in ('js','focus')
        f=(O/'cons32' if old else D)/a
        z=(O/'coverage33' if old else D/'coverage')/('third_'+a+'.npz')
        if not (f/'results.json').exists():continue
        assert digest(f/'model.pt')==read(f/'frozen.json')['sha256']
        hist=read(f/'history.json')
        assert len(hist)==4 and [r['signature'] for r in hist]==[r['signature'] for r in read(O/'cons32/focus/history.json')]
        r=read(f/'results.json')['curves']
        s=f"|{label}|{r[-1]['acc']:.3%}|{r[2]['acc']:.3%}|"
        if not z.exists():out.append(s+'待评估|待评估|待评估|');continue
        with np.load(z) as q:
            h=q['3_risk_h'];t=q['3_risk_t']
            assert h.shape==t.shape==(10350,9) and np.all((t>=1)&(t<=q['n'][:,None]))
            with np.load(O/'coverage33/third_focus.npz') as ref:
                for key in ('ids','y','n','common'):assert np.array_equal(q[key],ref[key])
            out.append(s+f'{h[:,0].mean():.3%} ({t[:,0].mean():.3f})|{h[:,1:].mean():.3%} ({t[:,1:].mean():.3f})|{h.all(1).mean():.3%}|')
            data[a]=(h.all(1),h[:,1:].mean(1),t[:,1:].mean())
    out+=['','前两列是单一坐标分类器在完整测试集的结果。后三列用坐标与图像合并的停止策略，分母仅为第三组。下列为逐图配对差值与近似 95% 区间，单位为百分点。']
    for a,label in [('shuffle','早期打乱'),('alltime','全程加权')]:
        if a not in data:continue
        x,y=data['focus'],data[a]
        out+=['',f'早期加权减{label}，九版全对 {interval(x[0],y[0])}，八种编辑均值 {interval(x[1],y[1])}，平均笔数差 {x[2]-y[2]:+.4f}。']
    put(O/'round33'/'权重对照.md','\n'.join(out)+'\n')
    print('audited',list(data))
    return len(data)==4
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
