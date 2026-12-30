"""Sync and audit the fixed-stop routing comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'priority37'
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
    raw=l.run_remote("cd "+REMOTE+"/runs/priority37 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
names={'wait':'原等待','paired':'配对风险','terminal':'末笔风险','both':'两风险等权','ce':'重训分类','mixed':'重训＋跨笔混排','step':'重训＋同笔排序'}
def blocks(n,t):
    order=np.random.default_rng(3737+t).permutation(np.flatnonzero(n>t))
    return [order[i:i+64] for i in range(0,len(order),64)]
def paired(x,y,n,t):
    # Conditional on the roster of eligible drawings. Keep all versions together.
    diff=x*1.-y;parts=blocks(n,t)
    assert (diff[n<=t]==0).all()
    by=np.array([diff[ix].sum() for ix in parts]);size=np.array([len(ix) for ix in parts])
    err=by-by.sum()*size/size.sum()
    se=np.sqrt((err**2).sum()*len(err)/(len(err)-1))/len(diff)
    return f'{100*diff.mean():+.2f} [{100*(diff.mean()-1.96*se):+.2f}, {100*(diff.mean()+1.96*se):+.2f}]'
def check(tag,metrics):
    groups=1 if tag=='clean' else 9
    with np.load(D/(tag+'.npz')) as z:d=dict(z)
    ids,n,y=(d[key] for key in ('ids','n','y'))
    assert len(np.unique(ids))==len(n) and np.all(np.bincount(y)==len(ids)//345)
    with np.load(O/'horizon37'/(tag+'.npz')) as old:
        assert np.array_equal(old['ids'],np.repeat(ids,groups))
        assert np.array_equal(old['n'],np.repeat(n,groups))
        assert np.array_equal(d['h3'].ravel(),old['fixed']==old['y'])
        for key in ('wait','paired','terminal','both'):
            assert np.array_equal(d[key+'_h'].ravel(),old['global_'+key+'_p']==old['y'])
            assert np.array_equal(d[key+'_t'].ravel(),old['global_'+key+'_t'])
    start=int(groups==9)
    summary={}
    for t in [1,2,3,4]:
        ix=blocks(n,t)
        now=d[f'h{t}'];after=d[f'h{t+1}']
        assert (now[n<=t]==after[n<=t]).all()
        expected=now.astype(float)
        for b in ix:
            expected[b]+=((len(b)//2)/len(b))*(after[b].astype(float)-now[b])
        scores={'random':expected[:,start:].mean(1)}
        for key in names:
            chosen=d[f'{key}_{t}'];assert not chosen[n<=t].any()
            assert all((chosen[b].sum(0)==len(b)//2).all() for b in ix)
            answer=np.where(chosen,after,now)
            scores[key]=answer[:,start:].mean(1)
            if t==2:assert abs(scores[key].mean()-metrics[key])<1.e-9
        summary[t]=((np.minimum(n,t).sum()+(n>t).sum()//2)/len(n),scores)
    return d,summary
def report():
    f=read(D/'frozen.json');res=read(D/'results.json')
    assert f['sha']==digest(D/'model.pt')
    for fname,h in res['files'].items():assert digest(D/fname)==h
    check('validation',f['validation'])
    out=['# 同样多看一笔，给谁才划算？','',
    '冻结坐标和图像的合答规则，图像占 25%。先让每张图看到第 t 笔，已画完的立即答。把还在画的按固定随机顺序分组，每组最多 64 张，恰好一半可以多看一笔，奇数向下取整。按当前可见证据排序，最值得等的获得名额。八个编辑版本分开重放，版本之间不交换信息。各方法在同一批画上追加笔数逐组相等。','',
    '这是一项批量诊断，用来判断分数能否区分谁值得多看。真实单图交卷使用独立验证集校准的阈值，不需要同时看到其他图。两种场景分开报告。','',
    '新网络在 69,000 张干净原画和另外 6,900 张画的八种编辑上训练。489,650 个非终笔前缀中，11,396 个下一笔会改错，396,521 个对错不变，81,733 个会改对。三种子平均。重训分类只用三分类损失。同笔排序额外对同一笔数的前缀配对，按真实净收益差加权，鼓励多等会答对的图优先于多等会答错的图。跨笔混排在相同批内随机配对，不要求两幅图笔数相同。','',
    '排序损失借鉴 [RankNet 原论文](https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf)，同笔配对和限额评估是本项目的检验。分数不使用任何未来笔画。随机分配一行是按各组名额求出的准确率期望。预设主比较是第三批在第二笔后分配名额时，同笔排序减重训分类。']
    seen=set()
    for tag,title in [('clean','干净测试'),('third','第三批，主比较'),('second','第二批，复查')]:
        d,rec=check(tag,res['stats'][tag])
        if tag=='clean':fullset=d['ids']
        else:
            assert not seen.intersection(d['ids']) and np.isin(d['ids'],fullset).all()
            seen.update(d['ids'])
        n=d['n']
        out+=['','## '+title,'',f'原画 {len(n):,} 张。'+('按干净图计算。' if tag=='clean' else '只统计八个编辑版，每张原画等权。'),'',
              '|分配名额的依据|第 1 笔后|第 2 笔后|第 3 笔后|第 4 笔后|','|---|---:|---:|---:|---:|']
        for key,label in {'random':'随机分配期望',**names}.items():
            out.append('|'+label+'|'+''.join(f'{v[1][key].mean():.3%}|' for v in rec.values()))
        out+=['|实际平均笔数|'+''.join(f'{v[0]:.5f}|' for v in rec.values()),'',
              '第 2 笔后，以下差值按相同分配小组配对，保留同图的全部版本。区间为给定分组和已结束图占比下的近似 95% 区间，单位为百分点。','']
        z=rec[2][1]
        for k,b in [('step','ce'),('step','mixed'),('step','wait'),('paired','wait'),('wait','random')]:
            out.append(f"- {names[k]} 减 {names.get(b,'随机分配')}，{paired(z[k],z[b],n,2)}。")
        out+=['','### 逐图独立交卷','',
            '|策略|准确率|实际笔数|九版全对|至少一次提前错|','|---|---:|---:|---:|---:|']
        if tag!='clean':
            with np.load(O/'blend35/clean'/(tag+'.npz')) as b:
                assert np.array_equal(b['ids'][::9],d['ids'])
                mask=b['point_wait_p'][::9]==b['y'][::9];when=b['point_wait_t'][::9,None]
        for k,name in names.items():
            t=d[k+'_t'];hit=d[k+'_h'];start=int(tag!='clean')
            line=f"|{name}|{hit[:,start:].mean():.3%}|{t[:,start:].mean():.4f}|"
            if tag=='clean':line+='—|—|'
            else:
                harm=(~hit[:,1:]&(t[:,1:]<when)).any(1)[mask]
                line+=f"{hit.all(1).mean():.3%}|{harm.mean():.3%}|"
            out.append(line)
        if tag!='clean':out+=['',f'提前错使用几何组坐标普通等待原图答对的 {mask.sum():,} 张及对应时刻作为共同参照。']
    out+=['',f"训练验证 {f['seconds']:.1f} 秒，测试重放 {res['seconds']:.1f} 秒。图像和坐标分数已缓存，未计入。全部沿用现有课程测试画。"]
    put(O/'round37'/'一笔给谁.md','\n'.join(out)+'\n')
    print('verified',len(seen))
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
