"""Fetch this distillation run only. Recompute all student decisions locally with NumPy."""
from pathlib import Path
import sys,argparse,time,json,hashlib,gzip,base64
import numpy as np
from fast_sync import put,REMOTE,BASE

DEST=BASE/'outputs/kd30'
FOLDER=DEST/'student'
REF=DEST.parent/'aug29/base'
SRC=REMOTE+'/runs/kd30'
CMD="""
from pathlib import Path
import json,base64,gzip
files={}
for f in ('teacher.json','kd30.log','kd30_teacher.log','kd30_wait.log','student/history.jsonl',
          'student/wait_thresholds.json','student/wait.json',
          'student/config.json','student/frozen.json','student/results.json',
          'student/paired.json','student/manifest.json'):
    p=Path(f)
    if p.exists():files[f]=p.read_text(errors='replace')
print(base64.b64encode(gzip.compress(json.dumps(files).encode())).decode())
"""
def read(p):return json.loads(p.read_text(encoding='utf8'))
def history(folder):
    f=folder/'history.jsonl'
    return {r['epoch']:r for r in (json.loads(line) for line in f.read_text().splitlines() if line.endswith('}'))} if f.exists() else {}

def verify():
    config=read(FOLDER/'config.json')
    teacher=read(DEST/'teacher.json')
    manifest=read(FOLDER/'manifest.json')
    for filename in ('model.pt','val.npz','test.npz'):
        assert hashlib.sha256((FOLDER/filename).read_bytes()).hexdigest()==manifest[filename]
    assert manifest['model.pt']==read(FOLDER/'frozen.json')['sha256']
    assert config['teacher']==teacher['cache_hash'] and teacher['train_n']==483000
    assert all(config[k]==read(REF/'config.json')[k] for k in ('seed','batch','optimizer_start_sha256','parent_sha256','lr_max','lr_min'))
    assert sorted(history(FOLDER))==list(range(51,67))
    result=read(FOLDER/'results.json')
    paired=read(FOLDER/'paired.json')
    for split in ('val','test'):
        with np.load(FOLDER/f'{split}.npz',allow_pickle=False) as z:
            ids,n,y,p,c=(z[k] for k in ('ids','n','y','prob','top'))
        assert len(np.unique(ids))==103500 and len(c)==n.sum() and n.min()>=1
        assert np.all(np.bincount(y)==300) and np.all(np.isfinite(p))
        if split=='val':val=ids
        else:assert not np.intersect1d(val,ids).size
        start=n.cumsum()-n;end=n.cumsum()-1
        v={'confidence':p[:,0],'margin':p[:,0]-p[:,1]}
        for item in result['curves']+result['policies']:
            k=item['k'];rule=item.get('rule','fixed')
            if rule=='fixed':
                ix=end if k=='full' else np.minimum(start+k-1,end)
            else:
                accept=v[rule]>=item['q'];accept[end]=True
                ix=np.minimum.reduceat(np.where(accept,np.arange(len(c)),len(c)),start)
            got=(c[ix,0]==y);mean=(ix-start+1).mean()
            if split=='test':
                assert item['correct']==got.sum() and item['mean']==mean
                assert item['top5']==(c[ix]==y[:,None]).any(1).mean()
            row=paired[split].get(rule+str(k))
            if row is not None:
                assert row['new']==got.mean() and row['new_mean']==mean
                assert row['gained']-row['lost']==round((row['new']-row['old'])*len(y))
                if split=='test':
                    b=read(REF/'results.json')
                    ref=next(z for z in b['curves']+b['policies'] if z['k']==k and z.get('rule','fixed')==rule)
                    assert (row['old'],row['old_mean'])==(ref['acc'],ref['mean'])

def render(done):
    base=history(REF);kd=history(FOLDER)
    lines=['# 完整图教师能否帮助学生提前识别？','',
      '教师为第 50 轮坐标 Transformer、ResNet-18、ViT 的概率加权平均，比例为 4∶4∶2。只为 483,000 幅训练原画生成 345 类分布，不用验证或测试图生成教师标签。教师也在这些训练图上训练过，训练正确率不代表独立测试成绩。','',
      '学生为第 50 轮坐标 Transformer。对照组沿用 aug29/base。两组都在相同的 16 轮上续训，重用优化器、逐轮随机种子、原图顺序、可见笔数和基础旋转。40% 直接输入完整画，其余从第 1 笔到最后一笔均匀抽取。每轮用图序和截取笔数的 SHA-256 核对。','',
      '对照只用正确类别，标签平滑为 0.03。蒸馏组对每个训练输入使用 55% 同一类别目标与 45% 完整画教师概率，温度为 1，损失为交叉熵。推理时只有学生看当前可见的点，终笔必须回答。','',
      '## 每轮固定验证子集，共 10,350 幅','',
      '|轮次|对照三笔|蒸馏三笔|对照完整|蒸馏完整|','|---|---:|---:|---:|---:|']
    for ep,r in sorted(kd.items()):
        b=base[ep]
        assert all(b[k]==r[k] for k in ('lr','train_n','prefix_signature','full_views','val_n'))
        lines.append(f"|{ep}|{b['k3']:.2%}|{r['k3']:.2%}|{b['full']:.2%}|{r['full']:.2%}|")
    if done:
        verify()
        test=read(FOLDER/'paired.json')['test']
        changes=[f"{100*test['fixed'+str(k)]['delta']:+.2f}" for k in [1,2,3,5,7,'full']]
        brief=['**独立测试结果**　蒸馏对短笔画预算更有帮助。第一、二、三、五、七笔和完整图准确率变化依次为 '+
               '、'.join(changes)+' 个百分点。五笔时区间包含零，七笔和完整图均有下降。','']
        if (FOLDER/'wait.json').exists():
            w=read(FOLDER/'wait.json')
            brief += [f"以三笔平均成本为参照，置信度停止提高 {100*test['confidence3']['delta']:.2f} 个百分点。固定原等待网络后，二笔参照提高 {100*w['2']['paired']['delta']:.2f} 个百分点，三笔参照仅提高 {100*w['3']['paired']['delta']:.2f} 个百分点且区间包含零。等待网络需要额外图像推理，比较控制了观察笔数，未控制运行时间。",'']
        lines[2:2]=brief
        for split,title in [('val','全验证集'),('test','独立测试集')]:
            p=read(FOLDER/'paired.json')[split]
            lines+=['',f'## {title}，共 103,500 幅','',
              '|策略|对照|蒸馏|变化与逐图配对 95% 区间（百分点）|对照笔数|蒸馏笔数|','|---|---:|---:|---:|---:|---:|']
            for key in ('fixed1','fixed2','fixed3','fixed5','fixed7','fixedfull','confidence2','confidence3','confidence5','margin3'):
                r=p[key]
                lines.append(f"|{key}|{r['old']:.2%}|{r['new']:.2%}|{r['delta']*100:+.3f} [{r['lo']*100:+.3f}, {r['hi']*100:+.3f}]|{r['old_mean']:.3f}|{r['new_mean']:.3f}|")
        lines+=['','fixed 为固定最多看几笔，fixedfull 等到终笔。confidence 使用第一名概率，margin 使用第一名减第二名概率，门槛只在验证集匹配平均笔数。区间只反映逐图抽样波动，不计单次重训的波动。']
        if (FOLDER/'wait.json').exists():
            lines+=['','## 固定等待网络，替换报答案的坐标模型','',
                    '复用原双视角等待网络，仍由原 ResNet-18 提供第二意见。仅在同样的 34,500 张校准图上调门槛。以下是 103,500 幅独立测试结果。','',
                    '|笔数参照|对照|蒸馏|变化与逐图配对 95% 区间（百分点）|对照笔数|蒸馏笔数|','|---|---:|---:|---:|---:|---:|']
            for k,r in read(FOLDER/'wait.json').items():
                a,b,c=r['base'],r['kd'],r['paired']
                assert c['old']==a['acc'] and c['new']==b['acc']
                assert a['correct']==read(REF.parent/'wait.json')['base'][k]['correct']
                lines.append(f"|{k}|{a['acc']:.2%}|{b['acc']:.2%}|{c['delta']*100:+.3f} [{c['lo']*100:+.3f}, {c['hi']*100:+.3f}]|{a['mean']:.3f}|{b['mean']:.3f}|")
    else:lines+=['','尚在运行，验证子集成绩不能当作测试成绩。']
    lines+=['','## 复现','',
        '从已有 fastdata、long50/runs、runs/aug29/base 的课程训练目录运行。最后一步还依赖原 runs/stroke29/wait 和 runs/aug29/wait.json、wait_thresholds.json。','',
        '```sh','python -m study.kd30_teacher','python -m study.kd30','python -m study.kd30_wait','```','',
        '本机保留 student/val.npz、student/test.npz 时，可使用 python course345/study/kd30_sync.py --offline 核对已同步的逐笔预测。']
    put(DEST/'README.md','\n'.join(lines)+'\n')
    print(time.ctime(),len(kd),'epochs',done,flush=True)

def sync(client):
    raw=client.run_remote('cd '+SRC+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+CMD+'\nPY',timeout=60)
    files=json.loads(gzip.decompress(base64.b64decode(raw.strip().splitlines()[-1])))
    for name,s in files.items():
        path=DEST/name
        assert DEST.resolve() in path.resolve().parents
        put(path,s)
    for n in ('kd30.log','kd30_teacher.log'):
        if 'Traceback' in files.get(n,''):
            print(files[n][-850:],flush=True)
            return True
    done='student/manifest.json' in files
    if done:
        meta=read(FOLDER/'manifest.json')
        for f in ('model.pt','val.npz','test.npz'):
            p=FOLDER/f
            if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==meta[f]:continue
            tmp=p.with_suffix('.part')
            client.download_file(SRC+'/student/'+f,tmp,timeout=300)
            assert hashlib.sha256(tmp.read_bytes()).hexdigest()==meta[f]
            tmp.replace(p)
    render(done)
    return done and 'student/wait.json' in files

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--client',type=Path);p.add_argument('--offline',action='store_true')
    p.add_argument('--watch',type=int,default=0)
    a=p.parse_args()
    if a.offline:render(True)
    else:
        sys.path.insert(0,str(a.client.resolve().parent))
        import l40s_exec
        end=time.monotonic()+a.watch
        while True:
            try:
                if sync(l40s_exec):break
            except Exception as e:
                print(repr(e)[:180],flush=True)
                if not a.watch:raise
            if time.monotonic()>=end:break
            time.sleep(75)
