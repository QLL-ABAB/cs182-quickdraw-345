"""Reconstruct outcomes on the PC. No example counts from the console are used."""
import time,sys,hashlib,json,base64
from pathlib import Path
import numpy as np
from fast_sync import put,BASE,REMOTE
O=BASE/'outputs'
D=O/'round32'
def read(p):return json.loads(p.read_text('utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sync(l):
    manifest={}
    for root in ('recover32','cons32','unseen32'):
        for p in (O/root).glob('**/*'):
            if p.is_file() and p.suffix in ('.npz','.pt'):manifest[str(p.relative_to(O).as_posix())]=digest(p)
    cmd="""import base64,json,hashlib
from pathlib import Path
seen=KNOWN
data={}
for root in ['recover32','cons32','unseen32']:
    for p in Path(root).rglob('*'):
        if not p.is_file():continue
        if p.suffix in ('.log','.json') or p.name in ('first.npz','new.npz','second.npz','decisions.npz','model.pt'):
            b=p.read_bytes();h=hashlib.sha256(b).hexdigest()
            if seen.get(str(p))!=h:data[str(p)]=[h,base64.b64encode(b).decode()]
print(json.dumps(data))""".replace('KNOWN',repr(manifest))
    raw=l.run_remote("cd "+REMOTE+"/runs && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,v) in json.loads(raw.strip().splitlines()[-1]).items():
        p=O/f;assert O.resolve() in p.resolve().parents
        b=base64.b64decode(v)
        assert hashlib.sha256(b).hexdigest()==h
        if p.suffix=='.json':json.loads(b)
        tmp=p.with_suffix(p.suffix+'.incoming')
        tmp.parent.mkdir(exist_ok=True,parents=True);tmp.write_bytes(b);tmp.replace(p)
        manifest[f]=h
    put(D/'sha256.json',json.dumps(manifest,indent=2))
def interval(x,y):
    d=x*1.-y;delta=100*d.mean();e=196*d.std(ddof=1)/len(d)**.5
    return f'{delta:+.2f} [{delta-e:+.2f}, {delta+e:+.2f}]'
def audit_recover():
    f=O/'recover32'
    if not (f/'frozen.json').exists():return False
    cfg=read(f/'frozen.json')
    assert cfg['sha256']==digest(f/'model.pt')
    labels={'wait':'原等待','harm':'扣除提前错风险','repair':'只考虑能改对的错误','net':'再减去等错的代价'}
    lines=['# 继续等，能把提前猜错的图改对吗？','',
    '锁定原等待网络。用同一网络的三个输出预测下列事件。① 原本晚些能猜对，受扰图现在会猜错。② 满足①且受扰图下一笔会猜对。③ 受扰图现在猜对，下一笔反而猜错。比较不调整、用①、用②、用②减③这四种停止规则。各规则共享坐标分类器与 ResNet-18 证据。在线只读已完成的笔。','',
    '每类验证画中 200 张训练原等待、20 张连同扰动训练三输出网络、70 张校准阈值、10 张选择权重。效果以固定原等待在干净图上的答对集合和停止时刻计算，避免因改变参照而制造收益。各组每类 30 张。前两组为已研究过的扰动画，第三组是另外抽取的未参与前两批扰动评测的测试画，仍属于同一课程测试集。所有图最早的笔有 8 种等幅 ±8 候选，每次最多改首笔 8 个点。独立于停止策略按三笔分类错误优先挑选，选图时的真值不输入策略。','',
    '预先指定首要比较为第三组、三笔参照、针对性扰动。区间为相对原等待的逐图配对 95% 估计，单位为百分点。未校正多重比较。观测笔数在干净验证集上对齐，扰动后可能发生偏移。','']
    seen=set();counts=0
    for group,name in [('new','第三组，预设主要评估'),('first','第一组，探索'),('second','第二组，探索')]:
        p=f/(group+'.npz')
        if not p.exists():continue
        with np.load(p) as z:d=dict(z)
        assert len(set(d['ids']))==10350 and not seen.intersection(d['ids'])
        seen.update(d['ids']);counts+=1
        assert np.all(np.bincount(d['y'])==30) and np.all((d['hard']>=1)&(d['hard']<=8))
        if group!='new':
            with np.load(O/('risk31/decisions.npz' if group=='first' else 'check31/8/decisions.npz')) as z:
                assert np.array_equal(d['ids'],z['ids'])
                for k in (2,3,5):
                    for cond in ('clean','random','targeted'):
                        assert np.array_equal(d[f'{k}_wait_{cond}_h'],z[f'{k}_fixed_two_{cond}_hit'])
                        assert np.array_equal(d[f'{k}_wait_{cond}_t'],z[f'{k}_fixed_two_{cond}_t'])
        lines+=['## '+name,'','|参照|调整依据|权重|原图准确率（笔）|随机准确率（笔）|针对性准确率（笔）|针对性准确率变化|提前误判|提前误判率变化|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for k in ('3','2','5'):
            for key,title in labels.items():
                opts=cfg['config'][k]['parameters'][key]
                w=opts['best']['w']
                assert opts['best']['utility']==max(v['utility'] for v in opts['trials'])
                row=[]
                for cond in ['clean','random','targeted']:
                    idx=f'{k}_{key}_{cond}'
                    h,t=d[idx+'_h'],d[idx+'_t']
                    assert (t>=1).all() and (t<=d['n']).all()
                    if key=='wait' and cond=='clean':anchor=h;ref=t
                    if key!='wait':
                        ix=f'{k}_wait_{cond}'
                        eq=d[ix+'_t']==t
                        assert np.array_equal(h[eq],d[ix+'_h'][eq])
                    row.append(f'{h.mean():.2%} ({t.mean():.3f})')
                e=(~h&(t<ref))[anchor]
                if key=='wait':old=e;orig=h
                lines.append(f'|{k}|{title}|{w}|'+ '|'.join(row)+f'|{interval(h,orig)}|{e.sum()}/{len(e)} ({e.mean():.2%})|{interval(e,old)}|')
        lines.append('')
    put(D/'可纠正性.md','\n'.join(lines)+'\n')
    return counts==3
def audit_control():
    f=O/'cons32';base=O/'prefix31'
    labels={'clean':'未加首笔扰动','repeat':'首笔扰动','js':'扰动加一致性','focus':'扰动加早期加权一致性'}
    with np.load(base/'decisions.npz') as z:cache=dict(z)
    sig=[v['signature'] for v in read(base/'repeat/history.json')]
    lines=['# 同等训练量下，首笔扰动与一致性各有多少收益？','',
    '四组从同一课程坐标模型出发，续训 4 轮，原画、可见进度、两次前向计算、优化器、种子与几何增强一致。未加扰动组复制同一视图，首笔扰动组在第二视图以 50% 概率改首笔连续最多 8 点，每坐标 ±4 或 ±8。标准一致性组在分类损失上增加两视图 Jensen–Shannon 散度的两倍。最后一组让前三笔中原本识别正确、改后答错的高置信样本得到较大权重，批内平均权重固定为 1。','',
    '首笔扰动组沿用 prefix31/repeat。比较最后一轮，未按测试选轮。验证列按最后完成的轮次填写。压力测试沿用第二组 ±8 的同一候选，风险网络固定，每组分别在相同的干净验证集校准。','',
    '|方案|轮次|验证完整图|验证三笔|测试完整图|最多三笔|置信度（平均笔数）|','|---|---:|---:|---:|---:|---:|---:|']
    done=[]
    for arm,name in labels.items():
        path=base/arm if arm=='repeat' else f/arm
        if not (path/'history.json').exists():continue
        hist=read(path/'history.json');a=hist[-1]
        assert [v['signature'] for v in hist]==sig[:len(hist)]
        assert all(v['train_n']==483000 and v['views']==966000 for v in hist)
        line=f"|{name}|{len(hist)}|{a['full']:.2%}|{a['k3']:.2%}|"
        if (path/'results.json').exists():
            assert digest(path/'model.pt')==read(path/'frozen.json')['sha256']
            r=read(path/'results.json');m={v['k']:v for v in r['curves']}
            v=next(x for x in r['policies'] if x['rule']=='confidence' and x['k']==3)
            for q in [m['full'],m[3],v]:assert q['correct']/103500==q['acc']
            line+=f"{m['full']['acc']:.2%}|{m[3]['acc']:.2%}|{v['acc']:.2%} ({v['mean']:.3f})|"
        else:line+='—|—|—|'
        lines.append(line)
        if arm=='repeat':done.append(arm)
        elif (path/'comparison.json').exists() and (path/'decisions.npz').exists():
            with np.load(path/'decisions.npz') as z:
                assert all(np.array_equal(cache[u],z[u]) for u in ['ids','y','n','hard'])
                cache.update(dict(z))
            done.append(arm)
    for k in ['3','2','5']:
        lines+=['','## 参照 '+k+' 笔','','准确率差与 95% 配对区间按同一原画计算。针对性提前误判参照同一策略在未加首笔扰动组的干净答对集合和停止时刻。','',
        '|方案|停止规则|原图（笔）|随机（笔）|针对性（笔）|相对上一个训练方案的针对性准确率变化（百分点）|固定参照提前误判|','|---|---|---:|---:|---:|---:|---:|']
        if 'clean' not in done:continue
        for rule,title in [('risk','等待加提前误判风险'),('two','原等待'),('confidence','置信度')]:
            for arm in done:
                row=[]
                for cond in ('clean','random','targeted'):
                    key=f'{arm}_{k}_{rule}_{cond}'
                    h,t=cache[key+'_hit'],cache[key+'_t']
                    assert (t>=1).all() and (t<=cache['n']).all()
                    if arm=='clean' and cond=='clean':c=h;s=t
                    if arm!='repeat':
                        ref=read(f/arm/'comparison.json')[arm][k][rule][cond]
                        assert h.mean()==ref['accuracy'] and t.mean()==ref['mean']
                    row.append(f'{h.mean():.2%} ({t.mean():.3f})')
                e=(~h&(t<s))[c]
                change='—' if arm=='clean' else interval(h,prior)
                prior=h
                lines.append('|'+labels[arm]+'|'+title+'|'+'|'.join(row)+f'|{change}|{e.sum()}/{len(e)} ({e.mean():.2%})|')
    put(D/'同量训练.md','\n'.join(lines)+'\n')
    return len(done)==4
if __name__=='__main__':
    if len(sys.argv)==1:
        print(audit_recover(),audit_control())
    else:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        for i in range(120):
            try:
                sync(l40s_exec);a=audit_recover();b=audit_control()
                print(time.ctime(),a,b,flush=True)
                if a and b:break
            except Exception as e:print(time.ctime(),repr(e),flush=True)
            time.sleep(52)