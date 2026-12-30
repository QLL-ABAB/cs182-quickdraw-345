"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'horizon37'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/horizon37 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
def load(tag):
    k=1 if tag in ('clean','calibration') else 9
    with np.load(D/(tag+'.npz')) as z:d={j:v.reshape(-1,k) for j,v in z.items()}
    assert len(np.unique(d['ids']))==len(d['n']) and (d['ids']==d['ids'][:,:1]).all()
    assert np.all(d['n']==d['n'][:,:1]) and np.all(d['y']==d['y'][:,:1])
    for field,t in d.items():
        if field.endswith('_t'):assert ((t>=1)&(t<=d['n'])).all()
        if field.endswith('_p'):
            assert ((t>=0)&(t<345)).all()
            j=d[field[:-1]+'t']==d['n']
            assert (t[j]==d['full'][j]).all()
    if tag!='calibration':
        with np.load(O/'blend35/focus'/(tag+'.npz')) as z:
            for key in ['ids','n','y']:assert np.array_equal(d[key].ravel(),z[key])
            for key,old in [('global_wait','quarter_wait'),('global_paired','quarter_risk')]:
                for suf in ['_p','_t']:assert np.array_equal(d[key+suf].ravel(),z[old+suf])
    return d
def rows(d,keys,ref=None):
    y=d['y'];late=d['full']==y
    result={}
    for key in keys:
        h=(d[key+'_p']==y);t=d[key+'_t']
        row=dict(clean=h[:,0],clean_t=t[:,0])
        if ref is not None:
            hit,when=ref
            row.update(edit=h[:,1:].mean(1),cost=t[:,1:].mean(1),robust=h.all(1),early=(~h[:,1:]&(t[:,1:]<when[:,None])).any(1)[hit],
                    lost=(~h[:,1:]&late[:,1:]).mean(1))
        result[key]=row
    return result
def report():
    f=read(D/'frozen.json');res=read(D/'results.json')
    for k,h in res['files'].items():assert digest(D/k)==h
    assert digest(D/'model.pt')==f['sha'] and digest(O/'blend35/focus/quarter.pt')==f['source']
    policies=f['policies']
    scores={'wait':'普通等待','paired':'配对风险','terminal':'末笔风险','both':'两风险等权'}
    modes={'global':'统一阈值','clean':'干净分笔','edited':'编辑分笔'}
    def pretty(key):
        a,b=key.split('_');return modes[a]+' · '+scores[b]
    c,v=load('calibration'),load('validation')
    assert not np.intersect1d(c['ids'],v['ids']).size and len(c['ids'])==24150 and len(v['ids'])==3450
    for key,rule in policies.items():
        if rule['time']:
            clean=key.startswith('clean_')
            sample=c if clean else v
            times=sample[key+'_t'][:,0] if clean else sample[key+'_t'][:,1:]
            ref=sample['global_wait_t'][:,0] if clean else sample['global_wait_t'][:,1:]
            for i,(target,got) in enumerate(rule['expected_actual'],1):
                assert target==(ref>i).sum() and got==(times>i).sum()
    test=load('clean');r=rows(test,policies)
    assert len(test['ids'])==103500 and not np.intersect1d(test['ids'],np.r_[c['ids'].ravel(),v['ids'].ravel()]).size
    out=['# 相同的平均笔数，是否也需要相同的交卷节奏？','',
        '冻结增强坐标 Transformer 和 ResNet-18，图像权重固定 25%。只变停止分数及阈值。普通等待预测下一笔的净纠错，配对风险惩罚比原图提前且会错的时刻。末笔风险预测当前会错、同一编辑画完能对的概率。两风险等权取两个惩罚的平均。风险越高，越倾向多看一笔。末笔标签只在训练或评估时读取。','',
        '6,900 张验证原画及编辑用于风险训练。末笔风险与配对风险使用相同的网络、数据、训练轮数和三个种子。共有 216,640 个非终笔编辑前缀，其中 83,297 个当前错而末笔对。','',
        '统一阈值在 24,150 张干净验证画上匹配最多三笔的平均成本。干净分笔在同一校准组逐笔调整阈值，使每一笔结束后还在等待的画数尽量接近普通等待。编辑分笔改用另 3,450 张画的 27,600 个编辑版校准，假设已知扰动分布。前六笔单独校准，之后沿用原阈值。推理只查当前笔对应的常数，不读取同批别的画。校准集匹配不代表测试集成本严格相同。','',
        '## 干净测试集','',f"全部 103,500 张。完整图 {(test['full']==test['y']).mean():.3%}，固定三笔 {(test['fixed']==test['y']).mean():.3%}（{np.minimum(test['n'],3).mean():.4f} 笔）。",'',
        '|停止方式|准确率|平均笔数|','|---|---:|---:|']
    for key,z in r.items():out.append(f"|{pretty(key)}|{z['clean'].mean():.3%}|{z['clean_t'].mean():.4f}|")
    seen=set()
    for tag,title in [('third','第三批，主比较'),('second','第二批，复查')]:
        d=load(tag);ids=d['ids'][:,0]
        assert len(ids)==10350 and not seen.intersection(ids) and np.isin(ids,test['ids']).all()
        seen.update(ids)
        with np.load(O/'blend35/clean'/(tag+'.npz')) as z:
            assert np.array_equal(z['ids'][::9],ids)
            anchor=z['point_wait_p'][::9]==z['y'][::9];when=z['point_wait_t'][::9]
        stats=rows(d,policies,(anchor,when))
        out+=['','## '+title,'',f'同一批 10,350 张，每图 8 个首笔编辑。提前错沿用几何增强坐标普通等待初始答对的 {anchor.sum():,} 张及原交卷时刻，任一版更早答错就计入。末笔可对指该编辑当前已经答错、在最后一笔会答对，占全部编辑的比例。','',
              '|停止方式|编辑均值|平均笔数|九版全对|提前错|末笔可对|','|---|---:|---:|---:|---:|---:|']
        for key,z in stats.items():
            out.append(f"|{pretty(key)}|{z['edit'].mean():.3%}|{z['cost'].mean():.4f}|{z['robust'].mean():.3%}|{z['early'].mean():.3%}|{z['lost'].mean():.3%}|")
        out+=['','差值按原画配对，单位为百分点，方括号为近似 95% 区间。首行预先指定，其余为诊断。','',
              '|比较|编辑均值|九版全对|提前错|笔数差|','|---|---:|---:|---:|---:|']
        for key,base,label in [('clean_paired','global_paired','配对风险改用干净分笔'),('edited_paired','global_paired','配对风险改用编辑分笔'),('clean_paired','global_wait','干净分笔配对减普通等待'),('global_terminal','global_paired','末笔风险减配对风险'),('global_both','global_paired','两风险等权减配对风险')]:
            x,y=stats[key],stats[base]
            out.append('|'+label+'|'+''.join(interval(x[k],y[k])+'|' for k in ('edit','robust','early'))+f"{x['cost'].mean()-y['cost'].mean():+.4f}|")
    out+=['',f"模型训练和校准 {f['seconds']:.1f} 秒，测试重放 {res['seconds']:.1f} 秒，均不含骨干推理。使用既有课程测试画复核，不是新的盲测。"]
    put(O/'round37'/'分笔校准与末笔风险.md','\n'.join(out)+'\n')
    print('audited',len(policies),len(seen))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
