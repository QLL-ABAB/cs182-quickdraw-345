"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'switch36'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/switch36 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
names=dict(quarter='图像占 25%',half='图像占 50%',persist='连续一致才升权',reverse='答案变化才升权',single='学当前纠错',shuffled='同笔打乱辅助信号',siblings='同图同笔辅助信号')
def review(d,k,raw):
    y=d['y'];t=d['t'];anchor=(d['quarter']==y)[:,0]
    assert np.all((t>=1)&(t<=d['n']))
    ids=d['ids'];assert len(np.unique(ids))==len(y)
    assert (ids==ids[:,:1]).all() and (y==y[:,:1]).all()
    stats={}
    for key in names:
        assert ((d[key]==d['quarter'])|(d[key]==d['half'])).all()
        h=d[key]==y
        row=dict(clean=h[:,0])
        if k>1:
            row.update(edit=h[:,1:].mean(1),robust=h.all(1),early=((~h[:,1:])&(t[:,1:]<t[:,:1])).any(1)[anchor])
        for f,v in row.items():assert abs(v.mean()-raw[key][f])<1.e-9
        stats[key]=row
    return stats
def report():
    cfg=read(D/'frozen.json');re=read(D/'results.json')
    assert cfg['sha']==digest(D/'model.pt')
    out=['# 投票权重可以从同一幅画的不同版本中学到吗？','',
        '保持增强坐标模型和图像模型不变。所有方法都在已冻结的图像占 25% 风险策略指定的同一笔交卷。只当 25% 与 50% 会给出不同答案时，尝试学习是否改用后者。','',
        '训练取 69,000 张干净验证画，另取 6,900 张配对画及每图 8 个首笔编辑。共有 70,445 个两答案不同的前缀。切换能纠错记 +1，反而错记 −1，结果一样记 0。辅助信号为另八个版本在同一笔切换的平均净收益，与当前信号各占一半。打乱组只在同一笔数与同一原图或编辑类型内打乱辅助信号。输入只含本幅画的可见分数和历史，推理时不需要其他版本。','',
        '模型是 48、24 单元两层网络，三种子预测平均，只有预测收益为正才升权。验证选择含规则基线，固定评分为原图、八版均值、九版全对率之和减提前错率。±8 用 GPU 缓存，±4 和 ±12 用另一轮 CPU 坐标缓存与对应的停止模型。仅在同一批次和幅度内比较。','']
    cases={}
    for tag,label in [('validation','验证选择，±8'),('clean','干净课程测试'),('third','第三批 ±8，主比较'),('second','第二批 ±8，复查'),('4','第二批 ±4'),('12','第二批 ±12')]:
        k=1 if tag=='clean' else 9
        with np.load(D/(tag+'.npz')) as z:d={a:b.reshape(-1,k) for a,b in z.items()}
        old=O/'amp35'/(tag+'_decisions.npz') if tag in ('4','12') else O/'blend35/focus'/(tag+'.npz')
        with np.load(old) as z:
            for key,key0 in [('ids','ids'),('n','n'),('y','y'),('t','quarter_risk_t'),('quarter','quarter_risk_p')]:
                assert np.array_equal(d[key].ravel(),z[key0])
        v=review(d,k,cfg['val'] if tag=='validation' else re['stats'][tag]);cases[tag]=v
        if tag=='validation':
            u={a:sum(b[z].mean() for z in ('clean','edit','robust'))-b['early'].mean() for a,b in v.items()}
            assert max(u,key=u.get)==cfg['selected']
            out.append('验证选中 **'+names[cfg['selected']]+'**。')
        out+=['','## '+label,'']
        if k==1:
            out+=[f"全部 103,500 张，平均观察 {d['t'].mean():.4f} 笔。",'','|答案|准确率|相对 25% 的变化（百分点）|','|---|---:|---:|']
            for a,b in v.items():out.append(f"|{names[a]}|{b['clean'].mean():.3%}|{interval(b['clean'],v['quarter']['clean'])}|")
            continue
        out+=[f"编辑版平均 {d['t'][:,1:].mean():.4f} 笔。提前错固定以图像占 25% 在原图答对的 {v['quarter']['clean'].sum():,} 张及其停止时刻为参照，八个编辑里至少一次更早答错就计入。",'',
              '|答案|原图|编辑均值|九版全对|提前错|','|---|---:|---:|---:|---:|']
        for name,row in v.items():out.append('|'+names[name]+'|'+''.join(f'{row[key].mean():.3%}|' for key in ('clean','edit','robust','early')))
        out+=['','原画配对的百分点差，近似 95% 区间。','']
        for a,b in [('siblings','shuffled'),('siblings','single'),('siblings','quarter'),('persist','quarter')]:
            out.append('- '+names[a]+' 减 '+names[b]+'，九版全对 '+interval(v[a]['robust'],v[b]['robust'])+'，提前错 '+interval(v[a]['early'],v[b]['early'])+'。')
        if tag=='third':
            for good,desc in [(True,'纠错'),(False,'改错')]:
                y=d['y'];before=d['quarter']==y;after=d['siblings']==y
                ix,jx=np.where(((after!=before)&(after==good))[:,1:])
                if len(ix):
                    i,j=ix[0],jx[0]+1
                    out.append(f"- {desc}例，画 {d['ids'][i,j]} 的编辑 {j}，第 {d['t'][i,j]} 笔，原答案 {d['quarter'][i,j]}，新答案 {d['siblings'][i,j]}，真值 {y[i,j]}。")
    out+=['',f"固定原画划分，训练验证 {cfg['seconds']:.1f} 秒，测试 {re['seconds']:.1f} 秒。沿用既有测试画和压力场景。"]
    put(O/'round36'/'同笔切换.md','\n'.join(out)+'\n')
    print('audited',len(cases))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
