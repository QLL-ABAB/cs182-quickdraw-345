"""Permit at most one additional stroke on a weak stop, with matched average cost.
Direct event simulation and an equivalent score rule are checked for every selected trajectory.
"""
from elapsed40 import inputs,stop,put,read,digest,O,np,json,time,sys
from elapsed40_sync import outputs,early
from audit32 import interval
D=O/'grace41';D.mkdir(exist_ok=True,parents=True)
names=dict(none='不追加',all='所有临界',changed='刚换答案',conf='置信度低',gap='分差小',risk='提前错风险高',joint='低置信且风险高')
def trigger(d,k):
    z=d['wait']-2*d['risk']
    if k=='none':return np.zeros(len(z),bool)
    if k=='all':return np.ones(len(z),bool)
    if k=='changed':return (d['step']>0)&(d['cross']!=np.roll(d['cross'],1))
    if k=='gap':return d['gap']<.30
    if k=='conf':return d['conf']<.50
    if k=='risk':return z>.08
    if k=='joint':return (z>.08)&(d['conf']<.50)
    raise ValueError(k)
def policy(d,key,base,delta):
    score=d[base].astype(float)
    prior=np.where(d['step']==0,-np.inf,np.roll(score,1))
    return np.maximum(score-delta*trigger(d,key),prior)
def calibrate(d,s):
    v=s.copy();n=d['n'];i=1
    while i<n.max():
        j=np.flatnonzero(d['step']>=i);v[j]=np.maximum(v[j],v[j-i]);i*=2
    target=np.minimum(n,3).sum()-len(n)
    v[d['end']]=np.inf
    q=float(np.partition(v,target)[target])
    q=min((q,float(np.nextafter(q,np.inf))),key=lambda x:abs((v<x).sum()-target))
    if abs((v<q).sum()-target)>=.005*len(n):return None
    return q
def replay(d,p):
    key,base,delta,q=[p[k] for k in ('key','base','delta','q')]
    idx=stop(d,policy(d,key,base,delta),q)
    soft=stop(d,d[base].astype(float),q)
    defer=(soft<d['end'])&trigger(d,key)[soft]&(d[base][soft].astype(float)-delta<q)
    assert np.array_equal(soft+defer,idx)
    return idx,defer
def assess(d,p,k,subset):
    idx,defer=replay(d,p)
    h=(d['cross'][idx]==d['y']).reshape(-1,k)[subset];t=(idx-d['start']+1).reshape(-1,k)[subset]
    j=int(k==9)
    return dict(avg=float(h[:,j:].mean()),cost=float(t[:,j:].mean()),robust=float(h.all(1).mean()),
       early=float(early(h,t,t)[h[:,0]].mean()) if j else 0.,defer=float(defer.reshape(-1,k)[subset,j:].mean()))
def select():
    start=time.time();c=inputs('calibration');d=inputs('validation')
    assert np.array_equal(d['y'][::9],np.repeat(np.arange(345),10))
    ix=np.arange(3450)%10<5
    grid=[];chosen={}
    for base in ['wait','risk']:
        for name in names:
            group=[]
            for delta in ([0.] if name=='none' else [0.,.005,.01,.02,.035,.05,.075,.10,.15]):
                q=calibrate(c,policy(c,name,base,delta))
                if q is None:
                    print('unmatched tie',name,base,delta);continue
                p=dict(key=name,base=base,delta=delta,q=q)
                clean=assess(c,p,1,slice(None));edit=assess(d,p,9,ix)
                val=dict(p=p,clean=clean,edit=edit)
                if delta==0:ref=val
                if clean['avg']>=ref['clean']['avg']-.0025 and edit['avg']>=ref['edit']['avg']-.0025 and abs(edit['cost']-ref['edit']['cost'])<=.02:group.append(val)
                grid.append(val)
            v=max(group,key=lambda r:(r['edit']['robust'],-r['edit']['early'],r['clean']['avg']))
            chosen[base+'_'+name]=v
    winners={}
    for base in ['wait','risk']:
        winners[base]=max([k for k in chosen if k.startswith(base+'_')],key=lambda k:(chosen[k]['edit']['robust'],-chosen[k]['edit']['early'],chosen[k]['clean']['avg']))
    check={key:assess(d,r['p'],9,~ix) for key,r in chosen.items()}
    put(D/'frozen.json',json.dumps(dict(grid=grid,selected=chosen,winners=winners,check=check,seconds=time.time()-start,
         primary='per base validation winner minus no extra, third panel then second. Compare wait with risk score as binary guard versus continuous risk. Same stop cost on clean validation only.'),indent=2))
    print(winners,[chosen[k]['p'] for k in winners.values()])
def test():
    begin=time.time();f=read(D/'frozen.json');win=f['winners']
    out=['# 交卷前最多再看一笔，能防止提前错吗？','',
        '每一笔先算原有交卷分。达到阈值时，只有分数刚过线且警示条件满足才多等一笔，随后必须交卷。任何时候画完都立即回答。不读未修改原图，不知道自己是否被扰动。警示条件为置信度低于 0.50、分差小于 0.30、预测风险大于 0.08 或刚换答案。','',
        '用 24,150 张干净验证画重调阈值，避免靠普遍多看来提高成绩。每类十张扰动验证画中，前五张选临界带宽，后五张复核。选型要求干净和编辑版准确率各至多下降 0.25 个百分点，编辑平均成本差不超过 0.02 笔，优先使九个版本全对的比例最高。并列分数导致干净平均笔数相差达 0.005 的候选被排除。验证数据已用于探索。','',
        '普通等待临界带选中「'+names[f['selected'][win['wait']]['p']['key']]+'」，风险等待选中「'+names[f['selected'][win['risk']]['p']['key']]+'」。']
    for tag,title in [('validation','验证后半组'),('clean','干净测试'),('third','第三组编辑'),('second','第二组编辑')]:
        d=inputs(tag);k=1 if tag=='clean' else 9
        ix=np.arange(3450)%10>=5 if tag=='validation' else slice(None)
        out+=['','## '+title,'','基础|触发条件|带宽|触发率 %|平均笔数|准确率 %|九版全对 %|自身提前错 %','---|---|---|---|---|---|---|---']
        dump={'ids':d['ids']};obs={}
        for key,r in f['selected'].items():
            p=r['p'];a=assess(d,p,k,ix)
            idx,extra=replay(d,p);t=idx-d['start']+1
            dump[key]=t.astype('int16');dump[key+'_e']=extra
            h,t=outputs(d,t,k);obs[key]=(h[ix],t[ix])
            title='普通' if p['base']=='wait' else '风险'
            ext='—|—' if k==1 else f"{100*a['robust']:.3f}|{100*a['early']:.3f}"
            out.append(f"{title}|{names[p['key']]}|{p['delta']}|{100*a['defer']:.3f}|{a['cost']:.5f}|{100*a['avg']:.3f}|{ext}")
        np.savez_compressed(D/(tag+'.npz'),**dump)
        if k==1:continue
        out+=['','比较|共同正确|提前错差 [95%]|九版全对差 [95%]|编辑准确率差 [95%]|平均笔数差','---|---|---|---|---|---']
        for title,l,r in [('普通选中减普通',win['wait'],'wait_none'),('风险选中减风险',win['risk'],'risk_none'),('普通选中减原风险',win['wait'],'risk_none'),('风险作为开关减连续风险','wait_risk','risk_none')]:
            a,s=obs[l];b,t=obs[r];m=a[:,0]&b[:,0]
            out.append(f'{title}|{m.sum()}|{interval(early(a,s,s)[m],early(b,t,t)[m])}|{interval(a.all(1),b.all(1))}|{interval(a[:,1:].mean(1),b[:,1:].mean(1))}|{(s[:,1:]-t[:,1:]).mean():+.5f}')
    out+=['',f"配对区间按原画计算，差值单位为百分点。参数选择 {f['seconds']:.1f} 秒，回放 {time.time()-begin:.1f} 秒，不含原模型训练。"]
    put(O/'round41'/'多看一笔.md','\n'.join(out)+'\n')
if __name__=='__main__':
    if not (D/'frozen.json').exists():select()
    if '--val' not in sys.argv:test()
