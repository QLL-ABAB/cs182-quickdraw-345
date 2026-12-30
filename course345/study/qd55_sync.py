"""Download and independently check QD55 results only. Never starts remote training."""
import sys,json,time,hashlib,traceback,base64,gzip,os,re
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1]
O=BASE/'outputs'/'qd55'
W=os.environ.get('QD55_WORK','')
O.mkdir(exist_ok=True,parents=True)
script="""import json,hashlib,gzip,base64,time
from pathlib import Path
root=Path(__REMOTE_WORK__)
old=Path(__REMOTE_ROOT__)/'runs/top1_qd48'
data={};files={}
for f in list(root.rglob('*'))+[old/k for k in ['lock.json','test_report.json','val_report.json','qd48_ablate.py']]:
    if not f.is_file():continue
    k=str(f.relative_to(root)) if root in f.parents else 'qd48/'+f.name
    if f.suffix in ('.json','.sh','.log','.py'):
        data[k]=f.read_text(errors='replace')[-90000:]
    if f.name in ('trace.npz','heads.pt','model.pt','validation.npz','pred.npz'):
        with f.open('rb') as h:files[k]=hashlib.file_digest(h,'sha256').hexdigest()
active=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        a=p.read_bytes().split(bytes(1))
        if any(str(root/name).encode() in a for name in ['qd55_dino.py','fit.sh','mix.sh','qd55_mix.py']):active.append(p.parent.name)
    except OSError:pass
print(base64.b64encode(gzip.compress(json.dumps([data,files,time.strftime('%F %T'),active]).encode())).decode())
"""
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def put(f,v):
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.part'+str(os.getpid()));tmp.write_bytes(v.encode());tmp.replace(f)
def sync(client):
    if not W or not os.environ.get('QD55_ROOT'):
        raise ValueError('Set QD55_WORK and QD55_ROOT to the remote paths')
    query=script.replace('__REMOTE_WORK__',repr(W)).replace('__REMOTE_ROOT__',repr(os.environ['QD55_ROOT']))
    out=client.run_remote("python3 - <<'PY'\n"+query+"\nPY",timeout=65)
    data,files,when,active=json.loads(gzip.decompress(base64.b64decode(out.strip().splitlines()[-1])))
    for k in list(data)+list(files):assert O.resolve() in (O/k).resolve().parents
    for k,v in data.items():put(O/k,v)
    put(O/'status.json',json.dumps(dict(when=when,pids=active)))
    for k,h in sorted(files.items(),key=lambda t:('model.pt' in t[0],t[0])):
        f=O/k
        if f.exists() and sha(f)==h:continue
        f.parent.mkdir(exist_ok=True,parents=True)
        tmp=f.with_suffix('.down'+str(os.getpid()))
        client.download_file(W+'/'+k,tmp,timeout=320)
        assert sha(tmp)==h
        tmp.replace(f)
    return bool(active)
def report():
    st=read(O/'status.json')
    lines=['# QD55 · 345 类完整图识别','',f"北京时间 {st['when']} 同步，远程训练或评测进程"+('存在' if st['pids'] else '已退出')+'。','',
        '所有准确率按 103,500 张画计算。上游模型选轮用过部分验证图，本轮结果是同一课程划分上的探索性比较。','',
        '实验 | 验证选中的方法 | 答对数 | 第一名准确率 | 前五名命中率 | 相对原 85.30% 组合的差值及配对 95% 区间（百分点）',
        '---|---|---:|---:|---:|---:']
    with np.load(O.parent/'fixed_confidence/primary_traces.npz') as a:
        ids,y=a['ids'],a['y']
    assert len(ids)==103500 and np.unique(ids).size==len(ids)
    rows=[]
    for name,title in [('', '候选名次与跨尺度证据'),('fusion_base','加入原模型连续分数'),('fusion_age','再加笔序 ViT'),('fusion_both','再加灰度 ViT')]:
        d=O/name
        if not (d/'result.json').exists():continue
        r=read(d/'result.json');meta=read(d/'lock.json')
        assert meta['selected']==r['selected'] and sha(d/'lock.json')==r['lock'] and sha(d/'trace.npz')==r['trace'] and sha(d/'heads.pt')==meta['weights']
        with np.load(d/'trace.npz') as t:
            assert np.array_equal(t['ids'],ids) and np.array_equal(t['y'],y)
            ref=t['previous' if name else 'plus_reference'][:,0]==y
            assert ref.sum()==88283
            for key,s in r['stats'].items():
                correct=t[key]==y[:,None];hit=correct[:,0]
                assert hit.sum()==s.get('top1',s.get('correct')) and correct.any(1).sum()==s['top5']
                delta=100*(hit.astype(float)-ref);ci=1.96*delta.std(ddof=1)/len(delta)**.5
                diff=delta.mean()
                rows.append(f"{name or 'rank'},{key},{int(key==r['selected'])},{hit.sum()},{hit.mean():.9f},{correct.any(1).mean():.9f},{diff:.6f},{ci:.6f}")
                if key==r['selected']:
                    lines.append(f"{title} | {key} | {hit.sum():,} | {100*hit.mean():.4f}% | {100*correct.any(1).mean():.4f}% | {diff:+.3f} [{diff-ci:+.3f}, {diff+ci:+.3f}]")
    if (O/'pairs/paired.json').exists():
        q=read(O/'pairs/paired.json')
        assert sha(O/'pairs/lock.json')==q['lock'] and sha(O/'pairs/pred.npz')==q['pred']
        with np.load(O/'pairs/pred.npz') as z:
            assert np.array_equal(ids,z['ids']) and np.array_equal(y,z['y'])
            for key,a in q['stats'].items():assert (z[key]==y).sum()==a['correct']
        lines+=['','验证集的前两名换位实验选中 '+q['selected']+'。加入末笔变化后改对 607 张、改错 698 张，保留原排序。']
    lines+=['','## 通用图像预训练 ViT-S/14 的两组对照','','每组 8 轮，使用相同的课程数据、初始化和训练顺序。完整图测试只在固定轮数结束后读取。日志里的 loss 是训练误差，不等于准确率。','']
    for mode,label in [('age','笔序加权'),('gray','纯灰度')]:
        d=O/mode
        hist=read(d/'history.json') if (d/'history.json').exists() else []
        msg=f'- {label}已完成 {len(hist)}/8 轮'
        current=[ln.split() for ln in (O/'dino.log').read_text().splitlines() if re.match(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d '+mode+r' \d+ ',ln)]
        if current and int(current[-1][3])>len(hist):msg+=f"，最近记录到第 {current[-1][3]} 轮的第 {current[-1][4]}/{current[-1][5]} 步"
        if hist:msg+=f"，最近一轮在 6,900 张诊断验证图上准确率 {100*hist[-1]['acc']:.2f}%"
        if (d/'test.json').exists():
            for k,v in read(d/'test.json')['results'].items():
                msg+=f"，{k} 测试 {100*v['correct']/v['n']:.3f}%"
        lines.append(msg+'。')
    lines+=['','[完整设置](../../docs/qd55.md) · [所有对照](metrics.csv) · [ViT 日志](dino.log) · [评测日志](mix.log)']
    put(O/'metrics.csv','\n'.join(['stage,method,selected,correct,top1,top5,pp_vs_plus,half_CI95']+rows)+'\n')
    put(O/'进度与结果.md','\n'.join(lines)+'\n')
    print(st,len(rows),flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:
        if (O/'status.json').exists() and (O/'trace.npz').exists():
            report()
        else:
            from qd55_verify import verify
            verify()
    else:
        sys.path.insert(0,str(Path(sys.argv[1]).resolve().parent))
        import l40s_exec as client
        for i in range(200):
            try:
                active=sync(client);report()
                if '--follow' not in sys.argv or not active or (O/'fusion_both/result.json').exists():break
            except Exception:
                traceback.print_exc()
                if '--follow' not in sys.argv:raise
            time.sleep(240)
