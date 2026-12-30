"""Recover archived predictions, audit per-drawing comparisons and regenerate notes."""
import sys,json,numpy as np,hashlib,time,subprocess,argparse
from pathlib import Path
from fast_sync import BASE,REMOTE,put
O=BASE/'outputs'
D=O/'round31'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sync(l):
    cmd="""import hashlib,json
from pathlib import Path
a={}
for key in ['expert31','risk31']:
    for p in Path(key).rglob('*'):
        if p.name in ['train.log','frozen.json','results.json','decisions.npz','model.pt'] and (p.name=='train.log' or (p.parent/'results.json').exists()):
            a[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps(a))"""
    raw=l.run_remote("cd "+REMOTE+"/runs && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=60)
    manifest=json.loads(raw.strip().splitlines()[-1])
    conn=l._connect_direct(timeout=20)
    try:
        s=conn.open_sftp();s.get_channel().settimeout(45)
        for f,h in manifest.items():
            p=O/f
            assert O.resolve() in p.resolve().parents
            if p.exists() and sha(p)==h:continue
            p.parent.mkdir(exist_ok=True,parents=True)
            part=p.with_suffix('.partial')
            s.get(REMOTE+'/runs/'+f,str(part),max_concurrent_prefetch_requests=24)
            if p.name!='train.log':assert sha(part)==h
            part.replace(p)
    finally:conn.close()
    put(D/'sha256.json',json.dumps(manifest,indent=2))
def check():
    out=['# 按类别调整专家的权重，有帮助吗？','',
        '仅评估画完时的 103,500 张测试图。各方案使用同一批原始模型输出。基础方法为当前与上笔联合重排。变化分支显式增加各模型概率变化，按类分支另学 345 行模型偏好。新分支各训练三个种子并取概率平均，与原模型的等权混合也作为候选。每类 200 张验证原画训练，100 张选配置。只有选中的行用于主比较。','',
        '|输入组合|候选|验证准确率|测试准确率|相对基础方法变化及 95% 区间（百分点）|','|---|---|---:|---:|---:|']
    for k,name in [('purejoint30','课程数据联合模型'),('addmatched30','含预训练坐标 Tiny'),('addall30','含五种预训练分支')]:
        f=O/'expert31'/k
        if not (f/'results.json').exists():continue
        cfg=read(f/'frozen.json');res=read(f/'results.json')
        assert sha(f/'model.pt')==cfg['sha256'] and cfg['selected']==res['selected']
        assert max(cfg['validation'].values())==cfg['validation'][cfg['selected']]
        with np.load(f/'decisions.npz') as z:
            assert len(np.unique(z['ids']))==103500 and (np.bincount(z['y'])==300).all()
            old=z['baseline']==z['y']
            for a,desc in [('baseline','基础'),('change','变化'),('specialist','变化加类别偏好'),('blend_change','基础与变化平均'),('blend_specialist','基础与类别偏好平均')]:
                new=z[a]==z['y'];diff=new*1.-old;d=100*diff.mean();e=196*diff.std(ddof=1)/len(new)**.5
                ref=res['results'][a]
                assert np.isclose(d/100,ref['delta']) and np.isclose((d-e)/100,ref['lo'])
                if a==cfg['selected']:desc+='（验证选中）'
                out.append(f"|{name}|{desc}|{cfg['validation'][a]:.3%}|{new.mean():.3%}|{d:+.3f} [{d-e:+.3f}, {d+e:+.3f}]|")
    put(D/'专家组合.md','\n'.join(out)+'\n')
    f=O/'risk31'
    if not (f/'results.json').exists():return
    cfg=read(f/'frozen.json');assert cfg['sha256']==sha(f/'model.pt')
    a=read(f/'results.json')
    labels={'confidence':'置信度','two':'原等待价值','error':'等待加普通错误风险','risk':'等待加提前误判风险'}
    out=['# 多等一笔能否减少扰动导致的提前误判？','',
    '坐标 Transformer 始终负责回答，等待策略另看 ResNet-18 的预测。训练时对同一张图同时看原图和八个首笔改动版。如果原策略在干净图晚些会答对，而改动版现在会答错，就给这个时刻标 1。对照只标现在对不对。两种风险由同一个双输出网络预测，分别从原停止分数中扣除，越不适合立即回答就越愿意等。实际答题只看当前及过去的预测。','',
    '每类 300 张验证图分成四组。200 张拟合原等待模型、70 张校准干净成本、20 张拟合风险、10 张选择惩罚权重和校准分布变化后的成本。风险训练不接触测试集。每类 30 张独立测试画，共 10,350 张。首笔连续最多 8 个点，每坐标改动 ±8。随机取第一个版本，针对性版本由同一个坐标模型在最多三笔处从八选一，优先高置信错答。此选择用真值，仅做离线压力测试。','',
    '提前误判率 = 干净能答对、改后更早且答错的数量 ÷ 干净答对数。分母随策略变化。区间按原画配对估计，三个风险网络取概率均值。只代表这一批图的抽样波动。','']
    with np.load(f/'decisions.npz') as z:
        cache=dict(z)
    n=cache['n'];assert len(np.unique(cache['ids']))==len(n)==10350 and (np.bincount(cache['y'])==30).all()
    for mode,label in [('fixed','固定干净验证阈值，模拟未知扰动'),('matched','各条件分别校准，模拟提前知道扰动分布')]:
        out+=['## '+label,'','各格为准确率和平均笔数。最后两列只看针对性扰动。共同答对指两种策略在原图都答对的子集。','',
        '|参照|策略|干净|随机|针对性|提前误判率|比原等待变化及 95% 区间（百分点）|共同答对中避免 / 新增|','|---|---|---:|---:|---:|---:|---:|---:|']
        for k in [2,3,5]:
            rates={}
            for rule,desc in labels.items():
                prefix=f'{k}_{mode}_{rule}_'
                vals=[]
                for cond in ('clean','random','targeted'):
                    row=a[f'{k}_{mode}'][rule][cond]
                    h=cache[prefix+cond+'_hit'];t=cache[prefix+cond+'_t']
                    if cond=='clean':old=h;t0=t
                    e=old&~h&(t<t0);rate=e.sum()/old.sum()
                    assert (t>=1).all() and (t<=n).all() and row['early']==e.sum()
                    assert h.mean()==row['accuracy'] and t.mean()==row['mean'] and rate==row['rate']
                    vals.append(f'{h.mean():.2%} ({t.mean():.3f})')
                rates[rule]=(rate,e,old,(e-old*rate)/old.mean())
                if rule=='confidence':delta=counts='—'
                else:
                    p,b,c,g=rates['two'];d=100*(rate-p);w=196*(rates[rule][-1]-g).std(ddof=1)/len(n)**.5
                    diff=a[f'{k}_{mode}'][rule]['vs_wait']
                    assert np.isclose(d,diff['delta_pp']) and np.isclose(d-w,diff['lo'])
                    delta=f'{d:+.2f} [{d-w:+.2f}, {d+w:+.2f}]'
                    counts=f'{(old&c&b&~e).sum()} / {(old&c&~b&e).sum()}'
                out.append(f'|{k}|{desc}|'+ '|'.join(vals)+f'|{e.sum()}/{old.sum()} ({rate:.2%})|{delta}|{counts}|')
        out.append('')
    put(D/'等待与提前误判.md','\n'.join(out)+'\n')
    print(time.ctime(),'audit OK',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('client',nargs='?');ap.add_argument('--watch',type=int,default=0);args=ap.parse_args()
    if args.client:
        sys.path.insert(0,str(Path(args.client).parent));import l40s_exec
    end=time.monotonic()+args.watch
    while True:
        try:
            if args.client:sync(l40s_exec)
            check()
            if (O/'expert31/addall30/results.json').exists() and (O/'risk31/results.json').exists():break
        except Exception as exc:
            print(time.ctime(),repr(exc),flush=True)
            if not args.watch:raise
        if time.monotonic()>=end:break
        time.sleep(90)