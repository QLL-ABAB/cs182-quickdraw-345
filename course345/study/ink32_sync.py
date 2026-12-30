"""Download completed classifier outputs and audit every fixed and confidence policy."""
import sys,time,json,hashlib
from pathlib import Path
import numpy as np
from fast_sync import BASE,REMOTE,put
from round30_sync import audit
D=BASE/'outputs/ink32'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sync(l):
    cmd="""import json,hashlib
from pathlib import Path
files={};large={}
for p in Path('.').rglob('*'):
    if p.suffix in ('.log','.json'):files[str(p)]=p.read_text()
    if p.name in ('model.pt','test.npz','val.npz') and (p.parent/'results.json').exists():
        with p.open('rb') as f:large[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps([files,large]))"""
    folder=REMOTE+'/runs/ink32'
    raw=l.run_remote("cd "+folder+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=60)
    files,big=json.loads(raw.strip().splitlines()[-1])
    for f,body in files.items():
        p=D/f;assert D.resolve() in p.resolve().parents
        put(p,body)
    conn=None
    try:
        for f,h in big.items():
            dst=D/f;assert D.resolve() in dst.resolve().parents
            if dst.exists() and sha(dst)==h:continue
            if conn is None:
                conn=l._connect_direct(timeout=20);s=conn.open_sftp();s.get_channel().settimeout(60)
            tmp=dst.with_suffix('.loading')
            s.get(folder+'/'+f,str(tmp),max_concurrent_prefetch_requests=32)
            assert sha(tmp)==h
            tmp.replace(dst)
    finally:
        if conn is not None:conn.close()
    put(D/'sha256.json',json.dumps(big,indent=2))
def report():
    lines=['# 只突出最近一笔有用吗？','','三组从同一个通用图像预训练的 ResNet-50 课程检查点起步，再训 4 轮。128×128 图用当前可见点统一缩放。突出组只在红色通道减淡选中的墨迹。只有一笔时，两组都突出第一笔。前一笔对照控制突出单笔这个操作，无法保证各笔墨迹面积完全相同。','',
       '|输入|进度|验证子集完整图|验证子集最多三笔|测试完整图|测试最多三笔|置信度策略及平均笔数|','|---|---|---:|---:|---:|---:|---:|']
    sig={};ids=None;done=0
    for arm,label in [('gray','灰度'),('previous','倒数第二笔'),('latest','最新一笔')]:
        root=D/arm;path=root/'history.json'
        hist=json.loads(path.read_text()) if path.exists() else []
        for v in hist:
            assert v['train_n']==483000
            assert sig.setdefault(v['epoch'],v['signature'])==v['signature']
        t=hist[-1] if hist else None
        row=f'|{label}|{len(hist)}/4|'+(f"{t['full']:.2%}|{t['k3']:.2%}|" if t else '—|—|')
        if all((root/k).is_file() for k in ('results.json','test.npz','model.pt','val.npz')):
            res=json.loads((root/'results.json').read_text())
            test=audit(root,res)
            if ids is not None:assert np.array_equal(test,ids)
            ids=test
            with np.load(root/'val.npz') as z:assert not np.intersect1d(z['ids'],ids).size
            c={v['k']:v['acc'] for v in res['curves']};q=next(v for v in res['policies'] if v['k']==3)
            row+=f"{c['full']:.2%}|{c[3]:.2%}|{q['acc']:.2%} ({q['mean']:.3f})|"
            done+=1
        else:row+='—|—|—|'
        lines.append(row)
    put(D/'进度.md','\n'.join(lines)+'\n')
    print(time.ctime(),done,'finished',flush=True)
    return done==3
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        for i in range(130):
            try:
                sync(l40s_exec)
                if report():break
            except Exception as e:print(time.ctime(),repr(e),flush=True)
            time.sleep(70)
    else:report()