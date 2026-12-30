"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'blend35'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/blend35 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
names={'point':'仅坐标','quarter':'图像占 25%','half':'图像占 50%','persist':'连续一致才升至 50%'}
keys=[a+'_'+b for a in names for b in ['wait','risk']]
def load(arm,tag):
    k=1 if tag=='clean' else 9
    f='validation' if tag=='val' else tag
    with np.load(D/arm/(f+'.npz')) as z:d={a:v.reshape(-1,k) for a,v in z.items()}
    size=len(d['ids'])
    assert size=={'clean':103500,'val':3450,'third':10350,'second':10350}[tag]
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
arms={'clean':'几何','js':'扰动＋一致性','focus':'再加早期权重'}
def report():
    for f,h in read(D/'verified.json').items():assert digest(D/f)==h
    trained=read(D/'frozen.json')
    assert set(trained)==set(arms)
    out=['# 增强后的坐标分类器，应该分给图像模型多少票？','',
         '同一 ResNet-18 图像分支配三种坐标 Transformer，均只用课程数据。三组从同一检查点各续训 4 轮，前缀和训练量一致。第一组只有几何增强，第二组加入首笔编辑并要求编辑前后预测一致，第三组对前三笔中编辑导致猜错的样本再加权。每个投票方案都用自己的逐笔对错重新训练等待与风险模型。','',
         '每类 200 张验证原画学等待，20 张及其 8 个编辑学风险，70 张校准平均笔数，10 张和编辑用于选择。验证按原图准确率、编辑平均准确率、九版全对率之和减提前错率选方案，编辑平均笔数超出 2.7 的部分每笔扣 0.15。验证时用各训练组自身的坐标普通等待作为参照。验证选型和主比较分开，主比较始终固定图像权重为 25%。','',
         '## 全量干净测试集','',
         '同一批 103,500 张，固定三笔表示最多看三笔，自主策略可超过三笔并在末笔强制答。括号中为实际平均笔数。连续一致指图像首选连续两笔相同，满足时图像权重由 25% 升至 50%。星号表示组内验证选中。','',
         '|训练|答案|完整图|最多三笔|等待|等待加风险|','|---|---|---:|---:|---:|---:|']
    logs={};held={};clean={};secs=0
    for arm,label in arms.items():
        p=D/arm;assert digest(p/'frozen.json')==trained[arm]
        f=read(p/'frozen.json');logs[arm]=read(p/'results.json');secs+=f['seconds']
        for scheme,h in f['sha256'].items():assert digest(p/(scheme+'.pt'))==h
        v=load(arm,'val');vr=records(v,f['validation'])
        def metric(s):
            z=vr[s+'_risk']
            return sum(z[a].mean() for a in ['clean','edit','robust'])-z['early'].mean()-.15*max(0,z['edit_t'].mean()-2.7)
        sel=max(names,key=metric)
        assert sel+'_risk'==f['selected']
        d=load(arm,'clean');clean[arm]=d
        assert not np.intersect1d(d['ids'],v['ids']).size
        assert np.array_equal(d['ids'],clean['clean']['ids'])
        r=records(d,logs[arm]['clean'])
        truth=d['y']
        for scheme,nm in names.items():
            text='|'+label+'|'+nm+(' *' if scheme==sel else '')+'|'
            text+=f"{(d[scheme+'_full']==truth).mean():.3%}|{(d[scheme+'_fixed']==truth).mean():.3%} ({np.minimum(d['n'],3).mean():.3f})|"
            out.append(text+''.join(f"{r[scheme+'_'+a]['clean'].mean():.3%} ({r[scheme+'_'+a]['clean_t'].mean():.4f})|" for a in ('wait','risk')))
    seen=set()
    for tag,title in [('third','第三批，主比较'),('second','第二批，复查')]:
        ref=load('clean',tag)
        ids=ref['ids'][:,0]
        assert np.isin(ids,clean['clean']['ids']).all() and not seen.intersection(ids);seen.update(ids)
        with np.load(O/f'coverage33/{tag}_clean.npz') as previous:
            assert np.array_equal(ids,previous['ids'])
        anchor=(ref['point_wait_p']==ref['y'])[:,0];when=ref['point_wait_t'][:,0]
        out+=['','## '+title,'',f'每组 10,350 张原画，首笔连续最多八个点，各坐标独立移动 ±8，共 8 个编辑版本。九版全对要求原图和全部编辑均答对。共同参照用几何组坐标普通等待在原图上答对的 {anchor.sum():,} 张和对应交卷时刻。至少有一版更早答错计一次。表内使用等待加风险。','',
        '|训练|答案|原图|编辑均值（笔）|九版全对|提前错|','|---|---|---:|---:|---:|---:|']
        stats={};detail={}
        for arm,label in arms.items():
            d=load(arm,tag);detail[arm]=d
            for key in ('ids','y','n'):assert np.array_equal(d[key],ref[key])
            r=records(d,logs[arm][tag])
            for k,z in r.items():
                h=d[k+'_p']==d['y'];t=d[k+'_t']
                z['early']=(~h[:,1:]&(t[:,1:]<when[:,None])).any(1)[anchor]
                stats[arm+'_'+k]=z
            for scheme,nm in names.items():
                z=r[scheme+'_risk']
                out.append(f"|{label}|{nm}|{z['clean'].mean():.3%}|{z['edit'].mean():.3%} ({z['edit_t'].mean():.4f})|{z['robust'].mean():.3%}|{z['early'].sum()}/{anchor.sum()} ({z['early'].mean():.3%})|")
        out+=['','按原画配对的百分点差与近似 95% 区间。笔数差为编辑版实际平均笔数的变化。首行是主比较。','',
              '|对照|九版全对|提前错|编辑均值|笔数差|','|---|---:|---:|---:|---:|']
        for u,v,desc in [('focus_quarter_risk','clean_quarter_risk','图像 25%，全部增强减几何'),('js_quarter_risk','clean_quarter_risk','图像 25%，加入扰动和一致性'),('focus_quarter_risk','js_quarter_risk','图像 25%，额外加权'),('focus_quarter_risk','focus_point_risk','早期加权，图像 25% 减仅坐标'),('focus_persist_risk','focus_quarter_risk','早期加权，连续一致升权减固定 25%'),('focus_quarter_risk','focus_quarter_wait','早期加权，图像 25%，增加风险项')]:
            x,y=stats[u],stats[v]
            out.append('|'+desc+'|'+''.join(interval(x[k],y[k])+'|' for k in ['robust','early','edit'])+f"{x['edit_t'].mean()-y['edit_t'].mean():+.4f}|")
        for good,kind in [(True,'纠错'),(False,'改错')]:
            old=detail['clean'];new=detail['focus'];k='quarter_risk'
            u=old[k+'_p']==old['y'];v=new[k+'_p']==new['y']
            ix,jx=np.where(((u!=v)&(v==good))[:,1:]);i,j=ix[0],jx[0]+1
            out+=['',f"{kind}例，原画 {ids[i]} 的编辑 {j}，真值 {new['y'][i,j]}，几何组在第 {old[k+'_t'][i,j]} 笔答 {old[k+'_p'][i,j]}，增强组第 {new[k+'_t'][i,j]} 笔答 {new[k+'_p'][i,j]}。"]
    out+=['',f'三组训练与验证合计 {secs:.1f} 秒，不含骨干及评估重放。等待网络一个种子，风险网络三个种子平均。和前期分母未必相同，不能直接按百分比跨表相减。课程原画及其扰动已在此前探索中用过。']
    put(O/'round36'/'增强融合与停止.md','\n'.join(out)+'\n')
    print('verified',len(seen))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
