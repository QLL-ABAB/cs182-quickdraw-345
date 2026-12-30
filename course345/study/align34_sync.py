"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'align34'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/align34 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
arms={'point':'坐标监督','point_s':'坐标监督＋权重敏感性','pool':'融合监督','pool_s':'融合监督＋权重敏感性'}
modes={f'{a}_{k}':n+' · '+v for a,n in arms.items() for k,v in [('wait','等待'),('risk','等待加风险')]}
def audit(name,n,k,raw):
    with np.load(D/(name+'.npz')) as z:
        d={tag:v.reshape(n,k) for tag,v in z.items()}
    with np.load(O/'route34'/(name+'.npz')) as z:
        for a in ('ids','n','y'):assert np.array_equal(z[a],d[a].ravel())
        for a in ('fixed','full'):assert np.array_equal(z[a+'_avg50'],d[a+'_p'].ravel())
    t0=d['point_wait_t'][:,0];h0=d['point_wait_p'][:,0]==d['y'][:,0]
    data={}
    for a in modes:
        p=d[a+'_p'];h=p==d['y'];t=d[a+'_t']
        assert ((t>=1)&(t<=d['n'])).all() and ((p>=0)&(p<345)).all()
        scores={'clean':h[:,0],'clean_t':t[:,0]}
        if k==9:
            scores.update(edit=h[:,1:].mean(1),edit_t=t[:,1:].mean(1),robust=h.all(1),
                early=(~h[:,1:]&(t[:,1:]<t0[:,None])).any(1)[h0])
        for tag,x in scores.items():assert abs(x.mean()-raw[a][tag])<1e-9
        data[a]=scores
    return data,d
def report():
    f=read(D/'frozen.json');res=read(D/'results.json')
    for arm,h in f['model'].items():assert digest(D/(arm+'.pt'))==h
    val,_=audit('validation',3450,9,f['val'])
    utility={a:v['clean'].mean()+v['edit'].mean()+v['robust'].mean()-v['early'].mean()-.15*max(0,v['edit_t'].mean()-2.7) for a,v in val.items()}
    pick=max(utility,key=utility.get)
    assert pick==f['selected']
    clean,c=audit('clean',103500,1,res['stats']['clean'])
    out=['# 两个模型合答时，用谁的对错教系统等待？','',
     '坐标 Transformer 和 ResNet-18 都只看已画的笔。每一步把各自前五名的概率合并，同类相加后按等权选第一。交卷答案始终用这套规则。下面只改变何时交卷。','',
     '1. **改变监督信号**。坐标监督用坐标模型下一笔是否能纠错来教等待，融合监督改用合答的对错变化。风险项也按对应答案生成标签。如果受扰画在当前笔会猜错，而配对原图稍后才停且答对，就标为高风险。配对原图只在训练中可见。','2. **检查答案对投票权重是否敏感**。把图像权重临时改成 25% 和 75%，看胜者是否变化。再看等权胜者与上一步及两个模型首选是否相同。共 8 项，消融组把同位置的输入清零，网络维度和初始化保持一致。实际交卷一直等权。','',
     '等待模型用 69,000 张验证画的非终笔训练。风险网络用另外 6,900 张及配对扰动，阈值用 24,150 张干净画校准，剩余 3,450 张及编辑版用于验证选型。等待分数与风险概率按固定系数 1 合并。验证指标用原图准确率、八版均值与九版全对率之和，减提前错率，编辑平均多于 2.7 笔时每笔扣 0.15。系数和比较在查看本实验测试结果前固定。','',
     '## 干净测试集','',
     f'共 103,500 张。完整图 {(c["full_p"]==c["y"]).mean():.3%}，最多三笔 {(c["fixed_p"]==c["y"]).mean():.3%}，平均 {np.minimum(c["n"],3).mean():.3f} 笔。验证选中 **{modes[pick]}**。','',
     '|策略|验证指标|自主停止准确率|平均笔数|','|---|---:|---:|---:|']
    for a,n in modes.items():out.append(f"|{n}|{utility[a]:.5f}|{clean[a]['clean'].mean():.3%}|{clean[a]['clean_t'].mean():.4f}|")
    out+=['',f"预设主比较在干净测试集的差值为 {interval(clean['pool_s_risk']['clean'],clean['point_risk']['clean'])} 个百分点。"]
    for name,title in [('third','第三批，主比较'),('second','第二批，复查')]:
        rows,d=audit(name,10350,9,res['stats'][name])
        base=rows['point_wait']['clean'].sum()
        out+=['','## '+title,'',f'10,350 张，每张有原图和 8 个首笔编辑。以本实验坐标监督、无附加特征的普通等待为固定参照。原图答对的 {base:,} 张中，至少一种编辑让系统比该参照更早答错即计入。该分母独立于上一轮。','',
        '|策略|原图（笔）|八版均值（笔）|九版全对|提前错|','|---|---:|---:|---:|---:|']
        for a,label in modes.items():
            m={k:v.mean() for k,v in rows[a].items()}
            out.append(f"|{label}|{m['clean']:.3%} ({m['clean_t']:.3f})|{m['edit']:.3%} ({m['edit_t']:.3f})|{m['robust']:.3%}|{m['early']:.3%}|")
        out+=['','按原画配对的变化，单位为百分点，方括号内为近似 95% 区间。笔数差为编辑后平均，非逐图同笔。仅第一行为预设主比较，其他为探索。','',
        '|比较|九版全对|提前错|八版均值|笔数差|','|---|---:|---:|---:|---:|']
        for a,b,txt in [('pool_s_risk','point_risk','一起改监督与特征'),('pool_risk','point_risk','仅改监督'),('point_s_risk','point_risk','仅加特征'),('pool_s_risk','pool_risk','融合监督下加特征'),('pool_s_risk','pool_s_wait','同配置加风险')]:
            x,y=rows[a],rows[b]
            out.append('|'+txt+'|'+''.join(interval(x[k],y[k])+'|' for k in ['robust','early','edit'])+f"{x['edit_t'].mean()-y['edit_t'].mean():+.4f}|")
        out+=['','主比较逐画反例，两组看同一版首笔编辑。','']
        a='pool_s_risk';b='point_risk'
        for pos,label in [(True,'纠错'),(False,'改错')]:
            diff=(d[a+'_p']==d['y'])!= (d[b+'_p']==d['y'])
            match=diff&((d[a+'_p']==d['y'])==pos)
            ii,jj=np.where(match[:,1:]);i=ii[0];j=jj[0]+1
            out.append(f"- {label}例，原画 {d['ids'][i,0]}，编辑 {j}，类别编号 {d['y'][i,j]}。旧策略第 {d[b+'_t'][i,j]} 笔答 {d[b+'_p'][i,j]}，新策略第 {d[a+'_t'][i,j]} 笔答 {d[a+'_p'][i,j]}。")
    out+=['',f"固定骨干，仅 CPU 训练和重放。训练及验证耗时 {f['seconds']:.1f} 秒，测试重放 {res['seconds']:.1f} 秒，不含骨干提取。四组共训练 4 个等待网络及 12 个风险网络。重复使用课程测试，不能视为独立新数据。"]
    put(O/'round34'/'等待监督对齐.md','\n'.join(out)+'\n')
    print('checked',pick)
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
