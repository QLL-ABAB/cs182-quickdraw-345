"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'amp35'
def collect(l):
    hashes={p.relative_to(D).as_posix():digest(p) for p in D.rglob('*') if p.is_file()}
    cmd="""from pathlib import Path
import json,hashlib,base64
data={}
for p in Path('.').rglob('*'):
    if p.name in ('4.npz','12.npz','val.npz'):continue
    if p.suffix not in ['.npz','.json','.pt','.log'] or '.tmp.' in p.name:continue
    b=p.read_bytes(); h=hashlib.sha256(b).hexdigest()
    if KNOWN.get(str(p))!=h:data[str(p)]=[h,base64.b64encode(b).decode()]
print(json.dumps(data))""".replace('KNOWN',repr(hashes))
    raw=l.run_remote("cd "+REMOTE+"/runs/amp35 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
names={'point':'只用增强坐标答题','quarter':'图像占 25%','half':'图像占 50%','persist':'连续一致才升至 50%','reverse':'答案变化才升至 50%'}
keys=[a+'_'+b for a in names for b in ['wait','risk']]
def load(tag):
    k=1 if tag=='clean' else 9
    f='validation' if tag=='val' else tag+'_decisions'
    with np.load(D/(f+'.npz')) as z:d={a:v.reshape(-1,k) for a,v in z.items()}
    size=len(d['ids'])
    assert size=={'clean':103500,'val':3450,'4':10350,'12':10350}[tag]
    assert len(np.unique(d['ids']))==size
    assert np.all(np.bincount(d['y'][:,0])==size//345)
    for key in ('ids','n','y'):assert (d[key]==d[key][:,:1]).all()
    for key in keys:
        t=d[key+'_t'];p=d[key+'_p']
        assert ((1<=t)&(t<=d['n'])).all() and ((0<=p)&(p<345)).all()
    return d
def records(d,raw):
    base=(d['point_wait_p']==d['y'])[:,0];ref=d['point_wait_t'][:,0]
    out={}
    for a in keys:
        h=d[a+'_p']==d['y'];t=d[a+'_t']
        row=dict(clean=h[:,0],clean_t=t[:,0])
        if h.shape[1]>1:
            bad=(~h[:,1:]&(t[:,1:]<ref[:,None])).any(1)[base]
            row.update(edit=h[:,1:].mean(1),robust=h.all(1),edit_t=t[:,1:].mean(1),early=bad)
        for key,x in row.items():assert abs(x.mean()-raw[a][key])<1e-9,(a,key)
        out[a]=row
    return out
def report():
    cfg=read(D/'frozen.json')
    for a,h in cfg['sha256'].items():assert h==digest(D/(a+'.pt'))
    val=load('val');v=records(val,cfg['validation'])
    score={}
    for a in names:
        z=v[a+'_risk']
        score[a]=sum(z[k].mean() for k in ('clean','robust','edit'))-z['early'].mean()-.15*max(0,z['edit_t'].mean()-2.7)
    sel=max(score,key=score.get);assert sel+'_risk'==cfg['selected']
    out=['# 图像模型什么时候值得多听一点？','',
         '坐标 Transformer 用首笔扰动、两视图一致性和早期加权训练，ResNet-18 保持原样。两者从课程数据训练。比较五种答案规则。两模型各保留概率最高的五类，未出现的类按零计。图像分支权重为 25% 时，坐标分支为 75%。','',
         '连续一致组只在图像模型连续两笔首选同类时把它的投票权重从 25% 提到 50%。反向组只在首选改变时提高，第一笔都给 25%。反向组的升权频率未强制匹配。每种规则都用自身的对错做等待与提前风险标签，训练配置和输入特征相同。对照包括普通等待和带风险的等待。','',
         '按原画分隔训练、校准和选择。等待模型用每类 200 张验证画，风险模型用另 20 张和首笔扰动，70 张干净画校准笔数，最后 10 张和相应扰动选型。训练风险与选型只见坐标位移 ±8。主比较在 ±12 上预先指定为连续一致减固定 25% 的九版全对差。只在验证集按原图准确率、九版全对及八版均值之和减提前错率选型，编辑平均超过 2.7 笔的部分每笔扣 0.15。','',
         '## 验证选中 '+names[sel],'','|规则（等待加风险）|验证指标|原图|八版均值|九版全对|提前错|','|---|---:|---:|---:|---:|---:|']
    for a,label in names.items():
        m=v[a+'_risk']
        out.append(f'|{label}|{score[a]:.5f}|'+''.join(f'{m[k].mean():.3%}|' for k in ['clean','edit','robust','early']))
    dest=O/'round35'/'增强与投票.md'
    if not (D/'results.json').exists():
        put(dest,'\n'.join(out+['','已冻结，测试重放中。'])+'\n');print('locked',sel);return
    results=read(D/'results.json')
    d=load('clean');stats=records(d,results['metrics']['clean'])
    assert not np.intersect1d(d['ids'],val['ids']).size
    out+=['','## 课程测试全部 103,500 张原画','',f"三笔上限的实际平均笔数为 {np.minimum(d['n'],3).mean():.4f}。自主停止允许超过三笔，末笔强制交卷。",'',
          '|答案规则|完整图|最多三笔|等待（笔）|等待加风险（笔）|','|---|---:|---:|---:|---:|']
    for a,label in names.items():
        out.append(f'|{label}|'+''.join(f"{(d[a+'_'+k]==d['y']).mean():.3%}|" for k in ['full','fixed'])+''.join(f"{stats[a+'_'+k]['clean'].mean():.3%} ({stats[a+'_'+k]['clean_t'].mean():.4f})|" for k in ['wait','risk']))
    out+=['',f"验证所选减坐标，等待加风险准确率变化 {interval(stats[sel+'_risk']['clean'],stats['point_risk']['clean'])} 个百分点。"]
    both={}
    for amp in ('4','12'):
        z=load(amp);both[amp]=z
        assert np.isin(z['ids'],d['ids']).all()
        with np.load(O/'check31'/amp/'decisions.npz') as old:
            assert np.array_equal(z['ids'][:,0],old['ids'])
        m=records(z,results['metrics'][amp]);count=int(m['point_wait']['clean'].sum())
        out+=['',f'## 位移 ±{amp}，同一批 10,350 张原画','',
              f'每张首笔连续至多 8 点，两个坐标每点独立正负移动，各生成 8 个编辑。九版全对要求原图及所有编辑均答对。以坐标普通等待原图答对的 {count:,} 张和其停止笔数为固定参照，提前错指至少一个编辑更早且答错。下表用等待加风险。','',
              '|规则|八版均值|平均笔数|九版全对|提前错|','|---|---:|---:|---:|---:|']
        for a,label in names.items():
            s=m[a+'_risk']
            out.append(f"|{label}|{s['edit'].mean():.3%}|{s['edit_t'].mean():.4f}|{s['robust'].mean():.3%}|{s['early'].mean():.3%}|")
        out+=['','差值按原画配对，方括号为近似 95% 区间，单位为百分点。不同策略的实际观察成本可能有差异。','',
              '|比较|九版全对|提前错|八版均值|笔数差|','|---|---:|---:|---:|---:|']
        for a,b,title in [('persist_risk','quarter_risk','一致升权减固定 25%'),('persist_risk','reverse_risk','一致升权减反向'),('persist_risk','half_risk','一致升权减固定 50%'),('persist_risk','point_risk','一致升权减只用坐标'),('persist_risk','persist_wait','一致升权下增加风险项')]:
            x,y=m[a],m[b]
            out.append(f'|{title}|'+''.join(interval(x[k],y[k])+'|' for k in ['robust','early','edit'])+f"{x['edit_t'].mean()-y['edit_t'].mean():+.4f}|")
        out+=['','相对固定 25%，一致升权的两个方向的变化如下。','']
        for success,title in [(True,'纠错'),(False,'改错')]:
            old=z['quarter_risk_p']==z['y'];new=z['persist_risk_p']==z['y']
            ix=np.where(((new!=old)&(new==success))[:,1:])
            if len(ix[0]):
                i,j=ix[0][0],ix[1][0]+1
                out.append(f"- {title}例，原画 {z['ids'][i,j]}，首笔编辑 {j}，类别编号 {z['y'][i,j]}。固定权重第 {z['quarter_risk_t'][i,j]} 笔答 {z['quarter_risk_p'][i,j]}，一致升权第 {z['persist_risk_t'][i,j]} 笔答 {z['persist_risk_p'][i,j]}。")
    for k in both['4']:
        if k in ('ids','n','y'):assert np.array_equal(both['4'][k],both['12'][k])
        else:assert np.array_equal(both['4'][k][:,0],both['12'][k][:,0]),k
    meta=[read(D/(a+'.json')) for a in ('val','4','12')]
    out+=['','## 计算与限制','',f"完整测试使用原始 GPU 缓存。压力测试使用同一增强坐标网络的 CPU BF16 重放和已缓存的 GPU 图像分数。验证、±4、±12 中无扰动坐标前缀的 CPU 与原 GPU 首选一致率依次为 "+'、'.join(f"{a['agreement']:.3%}" for a in meta)+f"。两种幅度在未编辑版上的答案和停止时刻逐图完全一致。组间比较共享同一份分数。重放坐标耗时 {sum(a['seconds'] for a in meta):.1f} 秒，训练及验证 {cfg['seconds']:.1f} 秒，策略测试 {results['seconds']:.1f} 秒。等待网络单种子，风险网络三次平均。沿用旧测试画和编辑，本轮是探索性研究，不能宣称适用于任意扰动。"]
    put(dest,'\n'.join(out)+'\n')
    print('verified',sel)
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
