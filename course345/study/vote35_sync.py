"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'vote35'
def collect(l):
    hashes={p.relative_to(D).as_posix():digest(p) for p in D.rglob('*') if p.is_file()}
    cmd="""from pathlib import Path
import json,hashlib,base64
data={}
for p in Path('.').rglob('*'):
    if p.name in ('train.npz','cal.npz'):continue
    if p.suffix not in ['.npz','.json','.pt','.log'] or '.tmp.' in p.name:continue
    b=p.read_bytes(); h=hashlib.sha256(b).hexdigest()
    if KNOWN.get(str(p))!=h:data[str(p)]=[h,base64.b64encode(b).decode()]
print(json.dumps(data))""".replace('KNOWN',repr(hashes))
    raw=l.run_remote("cd "+REMOTE+"/runs/vote35 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
arms={'blank':'新增特征全置零','random':'随机分组','family':'按输入分组','random_history':'随机分组＋上笔','family_history':'按输入分组＋上笔','family_two':'按输入分组＋上笔，学两笔','single':'此前的一步等待','roll':'此前的多步等待'}
def report():
    f=read(D/'frozen.json');re=read(D/'results.json');di=read(D/'diagnostic.json')
    assert sha(D/'model.pt')==f['sha256'] and sha(D/'pred.npz')==re['sha256']
    with np.load(D/'pred.npz') as z:d=dict(z)
    n,y,ids,top=[d[k] for k in ['n','y','ids','top1']]
    start=n.cumsum()-n;assert len(np.unique(ids))==len(n)==103500 and len(top)==n.sum()
    assert np.all(d['fixed']==top[start+np.minimum(n,3)-1]) and np.all(d['full']==top[start+n-1])
    old=read(O/'trials30/mgroup32/results.json')
    out=['# 25 路投票的分歧能告诉模型何时停吗？','',
         '用已冻结的 25 路在线分类器，包含通用图像预训练。25 路包含不同视图与检查点，不能视为 25 个独立模型。按输入拆成 11 路坐标、10 路图像和 4 路混合。每组记录对当前答案的支持、相对最强竞争者的概率差、投票率及是否胜出，再加入坐标和图像的差异。随机分组保持组大小相同。所有新模型等宽，相同的缺省项填零。','',
         '## 建模依据','',
         '验证集中每类前 150 张（固定乱序）已用于训练分类融合器，接下来的 80 张训练停止策略，另 70 张校准笔数和选择方案。观察仍有下一笔的训练前缀，分类器当前置信度至少 70%。分歧指图像和坐标中一方支持当前赢家，另一方有更强候选。净纠错等于下一笔改对数减去改错数，再除以本行前缀数。','',
         '|观察到|分歧|前缀数|当前准确率|多等一笔净纠错|','|---|---|---:|---:|---:|']
    for row in di['train']:
        if row['lo']==.7:
            out.append(f"|{row['t']} 笔|{'有' if row['discordant'] else '无'}|{row['n']}|{row['right']/row['n']:.2%}|{row['gain']/row['n']:.2%}|")
    out+=['','## 逐画测试','',f"在线分类器看完准确率 {(d['full']==y).mean():.3%}，最多三笔 {(d['fixed']==y).mean():.3%}，平均 {np.minimum(n,3).mean():.3f} 笔。学两笔指下一、二笔内最多再看两笔的净正确性变化除以实际等待步数，终笔强制交卷。所有方案在测试画的同一笔取同一缓存答案，只改停止时刻。三个种子按画平均。","",
    '|策略|参照 2 笔|参照 3 笔|参照 5 笔|参照 7 笔|','|---|---:|---:|---:|---:|']
    records={}
    for arm,label in arms.items():
        line='|'+label+'|'
        for k in ('2','3','5','7'):
            r=[];times=[]
            for seed in ('42','73','91'):
                name=f'{arm}_{seed}_{k}';p=d[name+'_p'];t=d[name+'_t']
                assert np.all((t>=1)&(t<=n)) and np.array_equal(p,top[start+t-1])
                r.append(p==y);times.append(t)
                if arm in f['settings']:assert re['metrics'][name]==[int((p==y).sum()),int(t.sum())]
                else:assert abs(old[k][seed][arm]['acc']-r[-1].mean())<1e-9
            hit=np.mean(r,axis=0);cost=np.mean(times,axis=0);records[arm,k]=(hit,cost)
            line+=f"{hit.mean():.3%} ({cost.mean():.4f}){' *' if f['selected'][k]==arm else ''}|"
        out.append(line)
    out+=['','星号表示在新六组中按验证平均准确率选中。括号是平均笔数。下表为逐图配对的百分点变化与近似 95% 区间，后三列为补充诊断。','',
          '|参照|按输入分组＋上笔 减 随机分组＋上笔|验证选中 减 此前多步|两笔目标 减 一笔目标（同特征）|选中与此前多步的平均笔数差|','|---|---:|---:|---:|---:|']
    for k,a in f['selected'].items():
        assert a==max(f['settings'],key=lambda tag:np.mean([r[k]['acc'] for r in f['settings'][tag].values()]))
        x=lambda t:records[t,k][0]
        out.append(f"|{k}|{interval(x('family_history'),x('random_history'))}|{interval(x(a),x('roll'))}|{interval(x('family_two'),x('family_history'))}|{records[a,k][1].mean()-records['roll',k][1].mean():+.4f}|")
    out+=['',f"预设主比较为三笔参照下真实分组与随机分组都含上笔时的差异。每个新配置三个种子。同一张画不会被当作三个独立观测。CPU 训练和校准 {f['secs']:.1f} 秒，测试重放 {re['seconds']:.1f} 秒，不含前置特征提取。"]
    put(O/'round35'/'分组等待.md','\n'.join(out)+'\n')
    print('verified',len(ids))
sha=digest
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
