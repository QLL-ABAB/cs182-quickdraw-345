"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'stability34'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/stability34 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
arms={'point':'坐标监督','point_s':'坐标监督＋权重敏感性','pool':'融合监督','pool_s':'融合监督＋权重敏感性'}
modes={f'{a}_{k}':n+' · '+v for a,n in arms.items() for k,v in [('wait','等待'),('risk','等待加风险')]}
def report():
    cfg=read(D/'plan.json');fr=read(D/'frozen.json');end=read(D/'results.json')
    assert digest(O/'align34/frozen.json')==cfg['parent']
    for part in (fr['models'],end['hashes']):
        for k,h in part.items():assert digest(D/k)==h
    out=['# 更换训练随机数，还能看到相同效果吗？','',
        '沿用等权融合、三笔参照和提前误判风险项。四组的初始维度、训练轮数和批次一致，只有训练标签与八个投票敏感性特征不同。等待模型的三个种子为 42、1042、2042。各自搭配三个风险网络，种子使用 42、73、91 加相同偏移。分类骨干固定。未重新挑选方案。','',
        '每张画先对三个训练结果取平均，再按原画计算配对差及近似 95% 区间。各个种子共用同一张画，不能把样本数乘三。区间反映画之间的差异，未涵盖所有训练随机性。']
    for name,k,title in [('clean',1,'全部干净测试画'),('third',9,'第三批，主比较'),('second',9,'第二批，复查')]:
        with np.load(O/'align34'/(name+'.npz')) as z:ref={key:v.reshape(-1,k) for key,v in z.items()}
        with np.load(D/(name+'.npz')) as z:data={key:v.reshape(-1,k) for key,v in z.items()}
        for key in ('ids','y','n'):assert np.array_equal(ref[key],data[key])
        y=ref['y'];h0=ref['point_wait_p'][:,0]==y[:,0];t0=ref['point_wait_t'][:,0]
        out+=['','## '+title,'']
        if k==9:out+=[f'三次均以首次普通等待在原图上答对的 {h0.sum():,} 张为参照，停止笔数也固定为首次原图记录。九版全对要求原图和八个编辑均正确，提前错为八个编辑至少一次比固定参照更早答错。','']
        group={}
        for a in arms:
            records=[]
            for offset in cfg['seed_offsets']:
                r,pre=(data,a+str(offset)) if offset else (ref,a+'_risk')
                h=r[pre+'_p']==y;t=r[pre+'_t']
                assert ((t>=1)&(t<=ref['n'])).all()
                assert ((r[pre+'_p']>=0)&(r[pre+'_p']<345)).all()
                row=[h[:,0],t[:,0]]
                if k==9:row.extend([h.all(1),(~h[:,1:]&(t[:,1:]<t0[:,None])).any(1)[h0],h[:,1:].mean(1),t[:,1:].mean(1)])
                records.append(row)
            group[a]=[np.stack(col) for col in zip(*records)]
        out+=['|配置|原图准确率（平均笔数）|'+('九版全对|提前错|八版均值（平均笔数）|' if k==9 else ''),'|---|---:|'+('---:|---:|---:|' if k==9 else '')]
        for a,g in group.items():
            v=[z.mean() for z in g]
            out.append(f'|{arms[a]}|{v[0]:.3%} ({v[1]:.4f})|'+(f'{v[2]:.3%}|{v[3]:.3%}|{v[4]:.3%} ({v[5]:.4f})|' if k==9 else ''))
        out+=['','差值单位为百分点。每项依次列出三个种子的差值，以及合并的配对差与区间。','']
        for a,b,lab in [('pool_s','point','两项同时改'),('pool','point','只改监督'),('point_s','point','只加特征'),('pool_s','pool','融合监督下加特征')]:
            for j,metric in ([(0,'原图准确率')] if k==1 else [(2,'九版全对'),(3,'提前错'),(4,'编辑均值')]):
                x,y1=group[a][j],group[b][j]
                seq=' / '.join(f'{v:+.3f}' for v in (x.mean(1)-y1.mean(1))*100)
                out.append(f'- {lab}，{metric} {seq}，合并 {interval(x.mean(0),y1.mean(0))}。')
    out+=['',f"两组追加训练及重放共耗时 {end['seconds']:.1f} 秒。均在同一课程测试集上复核，结果属于探索性分析。"]
    put(O/'round34'/'等待监督三种子.md','\n'.join(out)+'\n')
    print('checked all seeds')
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    if (D/'results.json').exists():report()
    else:print('pending')
