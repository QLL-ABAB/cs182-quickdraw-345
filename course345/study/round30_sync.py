"""Fetch and audit decision records. Client remains local, archive contains no connection details."""
import sys,time,json,hashlib,base64,gzip,csv,argparse
from pathlib import Path
import numpy as np
from fast_sync import BASE,REMOTE,put

O=BASE/'outputs'
D=O/'round30'
modules=['phase30','round30','tri30','mean30','stack30','mirror30','flip30','wide30','all30','transfer30','final30','policy30','seq30','dr30','mix30']
cmd="""
import json,gzip,base64,hashlib
from pathlib import Path
files={};blobs={}
for name in NAMES:
    root=Path(name)
    if not root.exists():continue
    for p in root.rglob('*'):
        if not p.is_file():continue
        if p.suffix in ('.json','.log','.jsonl') and p.stat().st_size<2000000:
            files[str(p)]=p.read_text(errors='replace')
        elif p.name in ('model.pt','test.npz','decisions.npz') and (p.parent/'results.json').is_file():
            with p.open('rb') as f:blobs[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
for root in ['sx30','joint30','kd30']:
    for p in Path(root).rglob('*.log'):
        s=p.read_text(errors='replace').strip().splitlines()
        if s:files['round30/status/'+str(p)]=s[-1][:500]
print(base64.b64encode(gzip.compress(json.dumps([files,blobs]).encode())).decode())
""".replace('NAMES',repr(modules))

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sync(client):
    raw=client.run_remote("cd "+REMOTE+"/runs && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=60)
    files,blobs=json.loads(gzip.decompress(base64.b64decode(raw.strip().splitlines()[-1])))
    for f,s in files.items():
        p=O/f
        assert O.resolve() in p.resolve().parents
        if f.endswith('.json'):json.loads(s)
        put(p,s)
    for f,h in blobs.items():
        p=O/f
        assert O.resolve() in p.resolve().parents
        if p.exists() and digest(p)==h:continue
        part=p.with_suffix('.partial')
        client.download_file(REMOTE+'/runs/'+f,part,timeout=360)
        assert digest(part)==h
        part.replace(p)
    put(D/'sha256.json',json.dumps(blobs,indent=2))
def read(p):return json.loads(p.read_text('utf8'))

def audit(folder,r):
    with np.load(folder/'test.npz') as z:
        ids,y,n,p,c=[z[v] for v in ['ids','y','n','prob','top']]
        assert len(np.unique(ids))==len(ids)==103500 and n.sum()==511602 and np.isfinite(p).all()
        assert np.all(np.bincount(y)==300)
        assert np.all((p>=0)&(p<=1)) and np.all(np.diff(p,axis=1)<=0)
        start=n.cumsum()-n;end=n.cumsum()-1
        ordered=[]
        for row in r['curves']+r['policies']:
            k=row['k']
            if 'rule' in row:
                if 'stops' in z:j=z['stops'][len(ordered)]
                else:
                    v=p[:,0] if row['rule']=='confidence' else p[:,0]-p[:,1]
                    ok=v>=row['q'];ok[end]=True
                    j=np.minimum.reduceat(np.where(ok,np.arange(len(ok)),len(ok)),start)
                ordered.append(1)
            else:j=end if k=='full' else np.minimum(start+k-1,end)
            assert np.all((j>=start)&(j<=end))
            assert (c[j,0]==y).sum()==row['correct'] and abs((j-start+1).mean()-row['mean'])<1e-10
            assert np.isclose(row['acc'],row['correct']/len(y))
        if (folder/'model.pt').exists():assert digest(folder/'model.pt')==read(folder/'frozen.json')['sha256']
        return ids

names={'aug29_fusion/geometry':'原三模型几何增强','aug29/geometry':'坐标几何增强对照','aug29/base':'坐标续训对照','phase30/e58':'先只看完整图 8 轮','phase30/e66':'再混合前缀 8 轮','joint30/late':'双模型概率平均','joint30/logits':'双模型原始得分平均','joint30/learned':'特征融合','joint30/route':'自适应门控','kd30/student':'完整图蒸馏至前缀','sx30/tiny':'预训练笔画 Tiny','sx30/base':'预训练笔画 Base','tri30':'三模型学习融合','mean30':'七模型前五概率等权','stack30':'七模型学习融合','flip30':'七模型加镜像','wide30':'再加蒸馏、分段与特征融合','all30':'再加两种预训练笔画模型','transfer30':'通用图像预训练','seq30':'扩展坐标模型','final30':'扩展集成','mix30':'最终融合'}
def report():
    table=['# CS182 · 345 类实验跟踪','',time.strftime('本地核对时间 %F %T').replace('F','') if sys.platform!='win32' else time.strftime('本地核对时间 %Y-%m-%d %H:%M:%S'),'',
        '完整测试集 103,500 张。提前识别采用最多三笔与自主停止，后两列括号内为平均笔数。仅完成全部评测后才列入，训练进度另见下方。','',
        '|方法|完整图|一笔|最多三笔|置信度停止|等待价值|','|---|---:|---:|---:|---:|---:|']
    checked={};ref=None
    for key,name in names.items():
        root=O/key
        if not (root/'results.json').exists():continue
        d=read(root/'results.json')
        if not all(i in d for i in ['curves','policies']):continue
        if key.split('/')[0] in modules:
            if not (root/'test.npz').exists():continue
            ids=audit(root,d)
            if ref is None:ref=ids
            assert np.array_equal(ref,ids)
            checked[key]=len(d['curves'])+len(d['policies'])
        a={v['k']:v for v in d['curves']}
        if not all(k in a for k in ('full',1,3)):continue
        s='|'+name+'|'+'|'.join(f"{a[k]['acc']:.2%}" for k in ('full',1,3))+'|'
        for rule in ['confidence','value']:
            v=next((v for v in d['policies'] if v['rule']==rule and v['k']==3),None)
            s+=(f"{v['acc']:.2%} ({v['mean']:.3f})" if v else '—')+'|'
        table.append(s)
    table+=['','## 阶段检查','']
    for f in ['phase30/history.json','kd30/student/history.jsonl','sx30/tiny/history.jsonl','sx30/base/history.jsonl','transfer30/history.json','seq30/history.json']:
        p=O/f
        if not p.exists() or not p.stat().st_size:continue
        v=read(p)[-1] if p.suffix=='.json' else json.loads(p.read_text().strip().splitlines()[-1])
        if 'k3' in v and 'full' in v:table.append(f"- {f.split('/history')[0]} 第 {v['epoch']} 轮，验证子集完整图 {v['full']:.2%}、最多三笔 {v['k3']:.2%}。")
    table+=['','本机按逐图输出复算 '+str(sum(checked.values()))+' 组结果。三笔参照的固定策略实际平均看 2.566 笔。不同模型的计算量未对齐。','',
        '七模型分支用每类 150 张验证画训练融合网络、80 张训练停止网络、70 张定阈值。原始类别预测取自课程集上训练的坐标、图像和笔画模型。镜像分支增加翻转后的输入，属于额外计算。','',
        '补充实验是在已看过早期测试汇总后追加的探索，不将最高数值视作新盲测，也不能据此宣称刷新文献纪录。']
    put(D/'进度.md','\n'.join(table)+'\n')
    put(D/'verified.json',json.dumps(checked,indent=2))
    print(time.ctime(),checked,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('client');ap.add_argument('--watch',type=int,default=0)
    a=ap.parse_args()
    sys.path.insert(0,str(Path(a.client).parent))
    import l40s_exec
    until=time.monotonic()+a.watch
    while True:
        try:
            sync(l40s_exec);report()
            if (O/'all30/results.json').exists() and (O/'all30/test.npz').exists():break
        except Exception as e:
            print(time.ctime(),repr(e)[:250],flush=True)
            if not a.watch:raise
        if time.monotonic()>=until:break
        time.sleep(75)
