import json,hashlib,sys,time,base64
from pathlib import Path
import numpy as np
from fast_sync import REMOTE,BASE,put
D=BASE/'outputs/prefix31'
def sync(l):
    cmd="""import base64,json,hashlib
from pathlib import Path
a={}
root=Path('.')
for p in root.rglob('*'):
    if p.suffix in ('.log','.json') or p.name in ('decisions.npz','model.pt'):
        b=p.read_bytes()
        a[str(p)]=[hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode()]
print(json.dumps(a))"""
    raw=l.run_remote("cd "+REMOTE+"/runs/prefix31 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=120)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        p=D/f
        assert D.resolve() in p.resolve().parents
        data=base64.b64decode(b)
        assert hashlib.sha256(data).hexdigest()==h
        p.parent.mkdir(exist_ok=True,parents=True)
        tmp=p.with_suffix('.tmp31')
        tmp.write_bytes(data);tmp.replace(p)
def read(p):return json.loads(p.read_text())
def report():
    a={'geometry':'66 轮起点','repeat':'同进度两视图','pair':'相邻进度','rescue':'相邻进度加惩罚'}
    out=['# 相邻进度监督能否降低受扰时的高置信错误？','',
         '从同一个课程坐标模型出发，三组均再训练 4 轮。每轮 483,000 张训练图，每张输入两次。第一份取混合进度、做几何增强，第二份用相同几何变化并有一半概率轻微改动首笔。同进度组保留相同笔数。相邻组第二份少看一笔，单笔图保留首笔。第三组还在稍后答对但当前答错且错误概率超过 40% 时加平方惩罚。训练时使用稍后标签，实际预测时只能看到当前画面。','',
         '## 完整测试集 103,500 张','','|方案|完整图|首笔|最多三笔|置信度三笔参照|平均笔数|','|---|---:|---:|---:|---:|---:|']
    paths={k:D/k if k!='geometry' else BASE/'outputs/aug29/geometry' for k in a}
    sig=None
    for k,d in paths.items():
        if not (d/'results.json').exists():continue
        if k!='geometry':
            assert hashlib.sha256((d/'model.pt').read_bytes()).hexdigest()==read(d/'frozen.json')['sha256']
            hist=read(d/'history.json')
            assert len(hist)==4 and all(i['train_n']==483000 and i['views']==966000 for i in hist)
            check=[i['signature'] for i in hist]
            if sig is not None:assert sig==check
            sig=check
        r=read(d/'results.json');m={q['k']:q for q in r['curves']}
        c=next(q for q in r['policies'] if q['rule']=='confidence' and q['k']==3)
        for v in [m['full'],m[1],m[3],c]:assert abs(v['correct']/103500-v['acc'])<1e-9
        out.append(f"|{a[k]}|{m['full']['acc']:.2%}|{m[1]['acc']:.2%}|{m[3]['acc']:.2%}|{c['acc']:.2%}|{c['mean']:.3f}|")
    if (D/'comparison.json').exists():
        data=read(D/'comparison.json')
        with np.load(D/'decisions.npz') as z:cache=dict(z)
        assert len(np.unique(cache['ids']))==10350
        with np.load(BASE/'outputs/check31/8/decisions.npz') as z:
            assert np.array_equal(z['hard'],cache['hard']) and np.array_equal(z['ids'],cache['ids'])
        out+=['','## 第二组 10,350 张压力测试图','',
              '每组共用同一个独立模型挑选的 ±8 编辑，沿用已训练的等待网络与风险模型，只重新校准干净验证阈值。各格是准确率和平均笔数。提前误判以每组自身干净结果为参照。','']
        for b in [3,2,5]:
            out+=['### 参照 '+str(b)+' 笔','','|模型|策略|原图|随机|针对性|针对性提前误判率|','|---|---|---:|---:|---:|---:|']
            for arm in a:
                for rule,title in [('confidence','置信度'),('two','原等待'),('risk','加提前错误风险')]:
                    vals=[]
                    for cond in ['clean','random','targeted']:
                        key=f'{arm}_{b}_{rule}_{cond}'
                        hit,t=cache[key+'_hit'],cache[key+'_t']
                        assert np.all((t>=1)&(t<=cache['n']))
                        if cond=='clean':c,t0=hit,t
                        e=c&~hit&(t<t0)
                        v=data[arm][str(b)][rule][cond]
                        assert v['early']==e.sum() and v['mean']==t.mean() and v['accuracy']==hit.mean()
                        vals.append(f'{hit.mean():.2%} ({t.mean():.3f})')
                    out.append(f'|{a[arm]}|{title}|'+ '|'.join(vals)+f'|{e.sum()}/{c.sum()} ({e.sum()/c.sum():.2%})|')
            out+=['']
    put(D/'进度.md','\n'.join(out)+'\n')
    print(time.ctime(),len(out),'rows',flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        for i in range(60):
            try:
                sync(l40s_exec);report()
                if (D/'comparison.json').exists():break
            except Exception as e:print(time.ctime(),repr(e),flush=True)
            time.sleep(45)
    else:report()