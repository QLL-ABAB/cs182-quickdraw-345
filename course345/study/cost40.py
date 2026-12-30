"""Risk or just elapsed time? Tune controls using validation only.
Split the 3,450 robustness validation drawings into 1,725 selection and 1,725 check.
"""
from elapsed40 import inputs,stop,put,read,digest,O,np,json,time,sys
from elapsed40_sync import T,outputs,early
from audit32 import interval
D=O/'cost40';D.mkdir(exist_ok=True,parents=True)
BETA=[0,.125,.25,.5,.75,1,1.25,1.5,2]
ALPHA=[0,.005,.01,.015,.02,.025,.03,.04,.05,.06,.075,.10,.15,.20]
NAMES=dict(wait='普通等待',old='原风险等待',time='仅按笔数',risk='仅按风险',both='风险加笔数',clock='匹配风险组逐笔停留数')
def fields(d):
    w=d['wait'].astype('d');g=w-2*d['risk']
    assert g.min()>-1e-5 and g.max()<1.00001
    return w,g
def run(d,rule):
    w,g=fields(d)
    if 'schedule' in rule:
        q=np.array(rule['schedule'])
        return stop(d,w,q[d['step'].clip(max=len(q)-1)])
    return stop(d,w-rule['beta']*g+rule['alpha']*d['step'],rule['q'])
def calibrated(d,alpha,beta):
    w,g=fields(d);v=w-beta*g+alpha*d['step']
    lo,hi=-3.,2.;target=np.minimum(d['n'],3).sum()
    best=(np.inf,None)
    for _ in range(24):
        mid=(lo+hi)/2;idx=stop(d,v,mid);cost=(idx-d['start']+1).sum()
        best=min(best,(abs(cost-target),mid))
        if cost<target:lo=mid
        else:hi=mid
    assert best[0]<.005*len(d['n'])
    return dict(alpha=alpha,beta=beta,q=best[1])
def schedule(d,ordinary,risk):
    # Derive per-lift constants on clean calibration only, without using class labels.
    wanted=run(d,risk)-d['start']+1;live=np.ones(len(wanted),bool)
    thresholds=[];counts=[]
    for t in range(1,9):
        j=np.flatnonzero(live&(d['n']>t));target=int((wanted>t).sum())
        w=d['wait'][d['start'][j]+t-1].astype('d')
        if target==0:q=-2.
        elif target>=len(j):q=2.
        else:q=float(np.partition(w,target)[target])
        live[:]=False;live[j[w<q]]=True
        thresholds.append(q);counts.append((target,int(live.sum())))
    return dict(schedule=thresholds+[ordinary['q']],counts=counts)
def view(d,rule,k=9):
    j=run(d,rule);return outputs(d,j-d['start']+1,k)
def summarize(cal,v,p,ix):
    h,t=view(cal,p,1);a,b=view(v,p)
    return dict(clean=float(h.mean()),clean_t=float(t.mean()),avg=float(a[ix,1:].mean()),cost=float(b[ix,1:].mean()),
                robust=float(a[ix].all(1).mean()),early=float(early(a,b,b)[ix&a[:,0]].mean()))
def select():
    begin=time.time();cal=inputs('calibration');v=inputs('validation')
    assert not np.intersect1d(cal['ids'],v['ids']).size
    assert (v['y'][::9]==np.repeat(np.arange(345),10)).all()
    ix=np.arange(3450)%10<5
    grid=[]
    for alpha in ALPHA:
        for beta in BETA:
            rule=calibrated(cal,alpha,beta);metrics=summarize(cal,v,rule,ix)
            grid.append(dict(rule=rule,**metrics))
    base=grid[0]
    # Prespecified tolerances are constraints on selection data, not claims about test equivalence.
    keep=[p for p in grid if p['clean']>=base['clean']-.0025 and p['avg']>=base['avg']-.0025 and abs(p['cost']-base['cost'])<=.020]
    def best(which):
        g=[p for p in keep if (which!='time' or p['rule']['beta']==0) and (which!='risk' or p['rule']['alpha']==0)]
        return max(g,key=lambda p:(p['robust'],-p['early'],p['clean']))['rule']
    chosen={'wait':base['rule'],'old':next(z['rule'] for z in grid if z['rule']['alpha']==0 and z['rule']['beta']==1)}
    chosen.update({k:best(k) for k in ('time','risk','both')})
    chosen['clock']=schedule(cal,chosen['wait'],chosen['old'])
    checks={k:summarize(cal,v,p,~ix) for k,p in chosen.items()}
    put(D/'frozen.json',json.dumps(dict(chosen=chosen,check=checks,grid=grid,eligible=len(keep),seconds=time.time()-begin,
       primary='per-drawing: both vs time and old vs clock. Third edited set then second, shared original-correct denominator, own clock; paired all nine and edited accuracy.'),indent=2))
    print(chosen,flush=True)
def compare(l,r,ix):
    a,t=l;b,u=r
    m=ix&a[:,0]&b[:,0];e=early(a,t,t);f=early(b,u,u)
    return f"{m.sum()}|{interval(e[m],f[m])}|{interval(a[ix].all(1),b[ix].all(1))}|{interval(a[ix,1:].mean(1),b[ix,1:].mean(1))}|{(t[ix,1:]-u[ix,1:]).mean():+.5f}"
def test():
    begin=time.time();cfg=read(D/'frozen.json');arms=cfg['chosen']
    out=['# 风险模型的收益能否靠调整笔数阈值获得？','',
       '普通等待给出立即交卷的倾向分。先减去预测的提前答错风险乘以权重，再加上已多看笔数乘以固定系数。所有组都在同一批 24,150 张干净画上匹配最多三笔的平均成本。原风险模型等价于风险权重 1、笔数系数 0。另用普通等待分数逐笔匹配原风险模型的干净留存数，前八笔各设阈值，之后恢复原值。','',
       '每类另留的十张扰动画，前五张选参数，后五张只检查。每张八个首笔编辑。候选要求干净准确率和编辑版平均准确率各至多损失 0.25 个百分点，编辑平均笔数与普通等待差不超过 0.020。再按原图和八版全对比例选优。约束仅对选型集生效。全部组使用同一改口网络，单图独立运行。既有测试画已多次使用。','',
       '策略|风险权重|笔数系数|统一交卷阈值','---|---|---|---']
    for key,p in arms.items():
        out.append(f"{NAMES[key]}|{p.get('beta',0)}|{p.get('alpha',0)}|"+('分笔' if 'schedule' in p else f"{p['q']:.6f}"))
    out+=['',f"匹配参照，前八笔后仍在等待的目标数与实际数为 {arms['clock']['counts']}。"]
    for tag,title in [('calibration','干净校准'),('validation','编辑验证检查半组'),('clean','干净测试'),('third','第三组编辑'),('second','第二组编辑')]:
        d=inputs(tag);k=1 if tag in ('calibration','clean') else 9
        j=int(k==9)
        data={key:view(d,p,k) for key,p in arms.items()}
        ix=np.ones(len(d['n'])//k,bool)
        if tag=='validation':ix=np.arange(3450)%10>=5
        out+=['','## '+title,'','策略|准确率 %|平均笔数|九版全对 %|自身原图正确数|自身提前错 %','---|---|---|---|---|---']
        payload=dict(ids=d['ids'])
        for key,(h,t) in data.items():
            payload[key]=t.ravel().astype('int16')
            last='—|—|—'
            if j:
                m=ix&h[:,0]
                last=f"{100*h[ix].all(1).mean():.3f}|{m.sum()}|{100*early(h,t,t)[m].mean():.3f}"
            out.append(f"{NAMES[key]}|{100*h[ix,j:].mean():.3f}|{t[ix,j:].mean():.5f}|{last}")
        np.savez_compressed(D/(tag+'.npz'),**payload)
        if j:
            out+=['','取双方原图都对的画，用各自原图时刻判断任一编辑是否更早且错。其余指标按全部原画。差值为左减右，近似 95% 区间按原画配对。','',
                '比较|共同正确|提前错差（百分点）|九版全对差（百分点）|编辑准确率差（百分点）|平均笔数差','---|---|---|---|---|---']
            for a,b in [('old','wait'),('old','clock'),('old','time'),('both','time'),('both','old'),('risk','time')]:
                out.append(f'{NAMES[a]} 减 {NAMES[b]}|'+compare(data[a],data[b],ix))
    out+=['',f"验证选型 {cfg['seconds']:.1f} 秒，回放 {time.time()-begin:.1f} 秒。均从缓存开始。"]
    put(T/'风险与笔数.md','\n'.join(out)+'\n')
    put(D/'manifest.json',json.dumps({p.name:digest(p) for p in [D/'frozen.json',*D.glob('*.npz')]}))
if __name__=='__main__':
    if not (D/'frozen.json').exists():select()
    if '--val' not in sys.argv:test()
