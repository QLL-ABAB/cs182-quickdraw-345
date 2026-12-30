"""Paired audits of the fixed candidate pool. Treat each original as one observation."""
import sys,time,json,base64,hashlib
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'coverage33';DOC=O/'round33'
arms={'clean':'仅几何增强','repeat':'加首笔扰动','js':'再加一致性','focus':'早期加权一致性'}
def collect(l):
    hashes={p.name:digest(p) for p in D.glob('*.npz')}
    cmd="""from pathlib import Path
import json,hashlib,base64
data={}
for p in Path('.').glob('*'):
    if p.suffix not in ['.log','.json','.npz'] or '.part.' in p.name:continue
    b=p.read_bytes(); h=hashlib.sha256(b).hexdigest()
    if KNOWN.get(p.name)!=h:data[p.name]=[h,base64.b64encode(b).decode()]
print(json.dumps(data))""".replace('KNOWN',repr(hashes))
    raw=l.run_remote("cd "+REMOTE+"/runs/coverage33 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=110)
    D.mkdir(parents=True,exist_ok=True)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        assert Path(f).name==f
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        tmp=D/(f+'.incoming');tmp.write_bytes(payload);tmp.replace(D/f)
def evalarm(d,k,r):
    h=d[f'{k}_{r}_h'];t=d[f'{k}_{r}_t']
    assert h.shape==t.shape==(10350,9)
    assert np.all((t>=1)&(t<=d['n'][:,None]))
    if r=='fixed':assert np.all(t==np.minimum(d['n'][:,None],k))
    return h,t
def report():
    out=['# 只换挑选扰动的方式，结论还成立吗？','',
    '所有策略固定参数和停止阈值。每类 30 张，共 10,350 张原画，每张有 8 个首笔编辑版本。每次编辑连续最多 8 点，两个坐标各位移 ±8。主比较为第三组、三笔参照、加入提前误判风险的等待策略。每组均用同一批原画做配对，不能将同一原画的 8 个编辑看作独立样本。','',
    '八版均值是每图 8 个版本的平均准确率。九版全对要求原图和全部编辑都答对，只衡量有限集合。共用难例由独立旧分类器按最多三笔选，模型自选用本行自己的三笔结果选。两者都优先取高置信错答，真值只用于离线压力测试。前者便于公平对比，后者检验挑选器依赖。固定参照提前错指在仅几何增强组的同策略原图上本来答对，受扰后更早答错。','']
    seen=set();complete=0
    for batch,title in [('third','第三组，预设的复核组'),('second','第二组，复查既有结论')]:
        data={}
        for arm in arms:
            f=D/(batch+'_'+arm+'.npz')
            if not f.exists():continue
            with np.load(f) as z:d=dict(z)
            assert len(np.unique(d['ids']))==10350 and np.all(np.bincount(d['y'])==30)
            with np.load(O/('recover32/new.npz' if batch=='third' else 'check31/8/decisions.npz')) as ref:
                for a in ['ids','n','y']:assert np.array_equal(ref[a],d[a])
                assert np.array_equal(ref['hard'],d['common'])
            for key in ('own','common'):assert np.all((d[key]>=1)&(d[key]<=8))
            if batch=='second':
                folder=O/('prefix31' if arm=='repeat' else 'cons32/'+arm)
                with np.load(folder/'decisions.npz') as prev:
                    for k in (2,3,5):
                        for rule in ('confidence','risk','two'):
                            h,t=evalarm(d,k,rule)
                            for j,name in [(0,'clean'),(1,'random'),(d['common'],'targeted')]:
                                prefix=f'{arm}_{k}_{rule}_{name}'
                                assert np.array_equal(prev[prefix+'_hit'],h[np.arange(len(h)),j])
                                assert np.array_equal(prev[prefix+'_t'],t[np.arange(len(h)),j])
            data[arm]=d;complete+=1
        if 'clean' not in data:continue
        assert not seen.intersection(data['clean']['ids']);seen.update(data['clean']['ids'])
        out+=['','## '+title,'']
        for k in [3,2,5]:
            out+=['','### 参照 '+str(k)+' 笔','','|停止方式|训练|原图|八版均值（笔）|九版全对|共用难例|模型自选|至少一次提前错|','|---|---|---:|---:|---:|---:|---:|---:|']
            measures={}
            for rule,name in [('risk','等待加风险'),('two','原等待'),('confidence','置信度'),('fixed','固定')]:
                measures[rule]={}
                hr,tr=evalarm(data['clean'],k,rule)
                anchor=hr[:,0];ref=tr[:,0]
                for arm,d in data.items():
                    h,t=evalarm(d,k,rule);idx=np.arange(len(h))
                    mean=h[:,1:].mean(1);all9=h.all(1)*1.
                    common=h[idx,d['common']];own=h[idx,d['own']]
                    anyearly=((t[:,1:]<ref[:,None])&~h[:,1:]).any(1)[anchor]
                    if rule=='fixed':assert anyearly.sum()==0
                    measures[rule][arm]=(mean,all9,common,own,anyearly,t[:,1:].mean())
                    out.append(f'|{name}|{arms[arm]}|{h[:,0].mean():.2%}|{mean.mean():.2%} ({t[:,1:].mean():.3f})|{all9.mean():.2%}|{common.mean():.2%}|{own.mean():.2%}|{anyearly.sum()}/{anchor.sum()} ({anyearly.mean():.2%})|')
            out+=['','误差区间按原画配对。表中为准确率或误判率的变化和 95% 区间（百分点），最后一列为平均观察笔数差。','',
              '|等待加风险下的变化|八版均值|九版全对|共用难例|模型自选|至少一次提前错|笔数差|','|---|---:|---:|---:|---:|---:|---:|']
            for a,b in [('repeat','clean'),('js','repeat'),('focus','js'),('js','clean')]:
                if not {a,b}<=set(data):continue
                m=measures['risk'];x=m[a];y=m[b]
                out.append('|'+arms[a]+' 减 '+arms[b]+'|'+'|'.join(interval(x[i],y[i]) for i in range(5))+f'|{x[5]-y[5]:+.4f}|')
    if complete==8 and (D/'verified.json').exists():
        hashes=read(D/'verified.json');assert len(hashes)==8
        for f,h in hashes.items():assert digest(D/f)==h
        done=True
    else:done=False
    out.insert(2,f'本地已复核 {complete}/8 组逐图记录。')
    put(DOC/'候选选择复核.md','\n'.join(out)+'\n')
    print(time.ctime(),complete,done,flush=True)
    return done
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        for i in range(100):
            try:
                collect(l40s_exec)
                if report():break
            except Exception as exc:print(time.ctime(),repr(exc),flush=True)
            time.sleep(40)
    else:report()