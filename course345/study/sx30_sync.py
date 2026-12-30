"""Mirror the two ImageNet-initialized stroke experiments from the L40S."""
import argparse,base64,gzip,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from fast_sync import REMOTE,BASE,put

OUT=BASE/'outputs/sx30'
SRC=REMOTE+'/runs/sx30'
ARMS=('tiny','base','matched')
CMD="""
import json,base64,gzip,hashlib
from pathlib import Path
files={};blobs={}
for arm in ('tiny','base','matched'):
    root=Path(arm)
    for name in ('train.log','init.json','history.jsonl','results.json','frozen.json','audit.json'):
        p=root/name
        if p.is_file():files[str(p)]=p.read_text()
    if (root/'results.json').exists():
        for name in ('model.pt','val.npz','test.npz'):
            p=root/name
            with p.open('rb') as f:blobs[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
print(base64.b64encode(gzip.compress(json.dumps([files,blobs]).encode())).decode())
"""
def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf8'))

def report():
    lines=['# 笔画模型 · 通用图像预训练','',
      '课程 345 类，每类训练 1,400 张。各组采用同样的逐笔输入、原画顺序和进度。每次有 40% 概率给完整图，其余均匀抽取进度，包括最后一笔。没有使用外部草图权重。','',
      'Tiny 从 Meta DeiT-Tiny 迁移，Base 从 torchvision ViT-B/16 迁移。分别载入 12 层注意力网络、最后的归一化和类别标记。笔内双向 LSTM、起点、笔序和 345 类输出层从头训练。两者共用 20 轮、每批最多 768 张和相同旋转。两种模型的预训练来源、宽度和主干学习率都不同。','',
      'matched 是额外的 Tiny 初始化对照。沿用从头训练的原始 20 轮训练脚本、网络、学习率和所有其他训练参数，只替换 147 个张量的初值。','',
      '## 固定验证子集，每轮 10,350 张','',
      '|模型|完成轮次|最多三笔|完整图|最近进度|','|---|---:|---:|---:|---|']
    hist={}
    for arm in ARMS:
        root=OUT/arm
        hist[arm]=[json.loads(v) for v in (root/'history.jsonl').read_text().splitlines() if v.endswith('}')] if (root/'history.jsonl').exists() else []
        row=hist[arm][-1] if hist[arm] else {}
        progress='启动'
        if (root/'train.log').exists():
            last=(root/'train.log').read_text().splitlines()[-1]
            if last.startswith('{') and last.endswith('}'):
                j=json.loads(last)
                if 'step' in j:progress=f"第 {j['epoch']} 轮，{j['step']}/{j['steps']} 步"
                elif 'seconds' in j:progress=f"本轮用时 {j['seconds']:.1f} 秒"
            else:progress='请检查日志'
        if (root/'verified.json').is_file():progress='完整测试已复算'
        def pct(k):return f'{row[k]:.2%}' if k in row else '—'
        lines.append(f"|{arm}|{row.get('epoch',0)}/20|{pct('k3')}|{pct('full')}|{progress}|")
    lines+=['','## 独立测试集，103,500 张','',
       '|模型|第一笔|最多三笔|完整图|置信度停止|平均观察笔数|','|---|---:|---:|---:|---:|---:|']
    for name,root in [('同结构 Tiny 从头训练',OUT.parent/'stroke29/mixed')]+[(a,OUT/a) for a in ARMS]:
        if not (root/'results.json').exists():continue
        data=read(root/'results.json')
        c=data['curves'];r=next(x for x in data['policies'] if x['rule']=='confidence' and x['k']==3)
        lines.append(f"|{name}|{c[0]['acc']:.2%}|{c[2]['acc']:.2%}|{c[-1]['acc']:.2%}|{r['acc']:.2%}|{r['mean']:.3f}|")
    lines+=['','## 与原混合进度 Tiny 的逐图配对差值','',
            '单位为百分点。括号内是按原画估计的 95% 区间，未计入重训波动。','',
            '|组别|最多三笔|完整图|','|---|---:|---:|']
    for a in ARMS:
        if not (OUT/a/'audit.json').exists():continue
        audit=read(OUT/a/'audit.json')['scratch_tiny']
        def effect(k):
            v=audit[k]
            return f"{100*v['delta']:+.2f} [{100*v['lo']:+.2f}, {100*v['hi']:+.2f}]"
        lines.append(f"|{a}|{effect('3')}|{effect('full')}|")
    lines+=['','原 Tiny 和 matched 采用统一学习率。另两组调整了主干学习率和归一化参数，识别率的差异不能完全归因于预训练。置信度停止的门槛按最多三笔的实际平均成本在完整验证集上确定。','',
            '## 复现','',
            '在包含 fastdata 和 study 的工作目录下分别运行 `python -u -m study.sx30 tiny` 和 `python -u -m study.sx30 base`。初始值对照用 `python -u -m study.sx30_matched`。脚本会按完整 SHA-256 核对来源，再逐一核对实际载入的 147 个张量。每轮保存训练状态。','',
            '来源及参数见各组 init.json。history.jsonl 是每轮验证记录，frozen.json 记录停止门槛，results.json 记录最终测试，verified.json 来自逐张复算。']
    put(OUT/'进度.md','\n'.join(lines)+'\n')

def verify(root):
    frozen=read(root/'frozen.json')
    assert checksum(root/'model.pt')==frozen['sha256']
    data=read(root/'results.json')
    ids={}
    for split in ['val','test']:
        with np.load(root/(split+'.npz')) as z:
            ids[split]=z['ids']
            n,y,top,p=(z[k] for k in ['n','y','top','prob'])
        assert len(np.unique(ids[split]))==len(n)==103500 and np.all(np.bincount(y)==300)
        assert top.shape==p.shape==(int(n.sum()),5) and np.isfinite(p).all()
        assert np.all(p[:,:-1]>=p[:,1:]) and np.all((top>=0)&(top<345))
    assert not np.intersect1d(*ids.values()).size
    end=n.cumsum()-1;start=end-n+1
    for row in data['curves']+data['policies']:
        k=row['k']
        if 'rule' not in row:
            j=end if k=='full' else np.minimum(end,start+k-1)
        else:
            assert any(all(row[k]==q[k] for k in ('rule','k','q')) for q in frozen['thresholds'])
            value=p[:,0] if row['rule']=='confidence' else p[:,0]-p[:,1]
            flag=value>=row['q'];flag[end]=True
            j=np.minimum.reduceat(np.where(flag,np.arange(len(flag)),len(flag)),start)
        assert (top[j,0]==y).sum()==row['correct']
        assert (j-start+1).mean()==row['mean'] and (top[j,0]==y).mean()==row['acc']
        assert (top[j]==y[:,None]).any(1).mean()==row['top5']
    put(root/'verified.json',json.dumps(dict(n=len(n),prefixes=int(n.sum()),curves=len(data['curves']),policies=len(data['policies']),
        sha256={k:checksum(root/k) for k in ['model.pt','test.npz','val.npz']}),indent=2))

def sync(client):
    raw=client.run_remote("cd "+SRC+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+CMD+'\nPY',timeout=60)
    files,blobs=json.loads(gzip.decompress(base64.b64decode(raw.strip().splitlines()[-1])))
    for rel in [*files,*blobs]:
        if OUT.resolve() not in (OUT/rel).resolve().parents:raise ValueError(rel)
    for rel,text in files.items():put(OUT/rel,text)
    report()
    for arm in ARMS:
        root=OUT/arm
        if (root/'verified.json').exists():continue
        for name in ('test.npz','val.npz','model.pt'):
            rel=arm+'/'+name
            if rel not in blobs:continue
            p=OUT/rel
            if p.is_file() and checksum(p)==blobs[rel]:continue
            tmp=p.with_suffix('.partial')
            client.download_file(SRC+'/'+rel,tmp,timeout=650)
            assert checksum(tmp)==blobs[rel]
            tmp.replace(p)
        if arm+'/model.pt' in blobs:verify(root)
    report()
    return all((OUT/a/'verified.json').exists() and (OUT/a/'audit.json').exists() for a in ARMS)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--client',type=Path,required=True)
    p.add_argument('--watch',type=int,default=0)
    a=p.parse_args()
    sys.path.insert(0,str(a.client.resolve().parent))
    import l40s_exec
    deadline=time.monotonic()+a.watch
    while True:
        try:
            done=sync(l40s_exec)
            print(time.ctime(),done,flush=True)
            if done:break
        except Exception as e:
            print(time.ctime(),type(e).__name__,str(e)[:85],flush=True)
            if not a.watch:raise
        if time.monotonic()>=deadline:break
        time.sleep(55)
