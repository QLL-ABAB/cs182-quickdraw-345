"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'rule37'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/rule37 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))

from priority37_sync import blocks,paired,check
def report():
    a=O/'priority37'
    f=read(D/'frozen.json');res=read(D/'results.json')
    for fname,h in res['files'].items():assert digest(D/fname)==h
    out=['# 等一笔给谁，和简单规则比','',
      '同一坐标和图像模型、同一批次顺序、同一笔数。对仍在画的草图，每组最多 64 张，一半多看一笔，其余立即回答。优先给最高分最低、前两名差距最小或估计等待收益最大的图。同分按随机打乱后的顺序。两个分数均来自各模型前五名按 75∶25 的加权和，未入围类别在对应分支记零。', '',
      '主要看已看两笔时的结果。区间按打乱后的组配对近似估计，八个版本始终跟随同一原图。所有差值单位为百分点。本轮复用了测试集，只作追加诊断。']
    for name,tag in [('验证扰动','validation'),('原图','clean'),('第三组扰动','third'),('第二组扰动','second')]:
        val=tag=='validation'
        baseline=read(a/'frozen.json')['validation'] if val else read(a/'results.json')['stats'][tag]
        stats=f['validation'] if val else res['stats'][tag]
        d,rec=check(tag,baseline)
        with np.load(D/(tag+'.npz')) as z:q=dict(z)
        for key in ('ids','n','y','h1','h2','h3','h4','h5'):assert np.array_equal(q[key],d[key])
        n=d['n'];j=int(tag!='clean')
        out+=['','## '+name,'','起始上限|平均笔数|随机期望 %|置信度 %|前两名差 %|普通等待 %|重训分类 %|等待减置信度 [95%]|等待减前两名差 [95%]|重训减前两名差 [95%]','---|---|---|---|---|---|---|---|---|---']
        for t,(cost,sc) in rec.items():
            for key in ('conf','gap'):
                chosen=q[f'{key}_{t}'];assert not chosen[n<=t].any()
                assert all((chosen[b].sum(0)==len(b)//2).all() for b in blocks(n,t))
                sc[key]=np.where(chosen,q[f'h{t+1}'],q[f'h{t}'])[:,j:].mean(1)
                if t==2:assert abs(sc[key].mean()-stats[key])<1e-9
            out.append('|'.join([str(t),f'{cost:.5f}']+[f'{sc[k].mean()*100:.3f}' for k in ('random','conf','gap','wait','ce')]+[paired(sc[x],sc[y],n,t) for x,y in [('wait','conf'),('wait','gap'),('ce','gap')]]))
        out+=['','独立在线停止（另用 24,150 张干净验证图匹配最多三笔的平均成本，扰动后实际成本会变化）','','方法|准确率 %|实际平均笔数','---|---|---']
        for key,title in [('conf','置信度'),('gap','前两名差'),('wait','普通等待'),('ce','重训分类')]:
            src=q if key in ('conf','gap') else d
            ts=src[key+'_t'];assert ((ts>=1)&(ts<=n[:,None])).all()
            out.append(f"{title}|{100*src[key+'_h'][:,j:].mean():.3f}|{ts[:,j:].mean():.5f}")
    out+=['',f"缓存后追加回放耗时 {res['seconds']:.1f} 秒。"]
    put(O/'round37'/'一笔给谁_强对照.md','\n'.join(out)+'\n')
    print('Verified rule37')
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
