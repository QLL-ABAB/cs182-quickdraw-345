"""Local checked import and readable comparison of the paired extension."""
import argparse,sys,hashlib,time,json,base64,gzip
from pathlib import Path
from fast_sync import put,REMOTE,BASE
OUT=BASE/'outputs'/'aug29'
MIX=OUT.parent/'aug29_fusion'
SRC=REMOTE+'/runs/aug29'
ARMS={'original':'第 50 轮','base':'继续训练','geometry':'几何与抽点','ink':'几何、抽点与局部扰动'}
CMD="""
import base64,json,gzip
from pathlib import Path
records={}
for pat in ('*.log','*.json','*/*.log','*/*.json','*/history.jsonl'):
    for p in Path('.').glob(pat):
        records[str(p)]=p.read_text(errors='replace')
print(base64.b64encode(gzip.compress(json.dumps(records).encode())).decode())
"""
def read(p):return json.loads(p.read_text(encoding='utf8'))
def pct(r):return f"{r*100:.2f}%"
def effect(q):return f"{q['delta']*100:+.2f} [{q['lo']*100:+.2f}, {q['hi']*100:+.2f}]"
def verify(path,h):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==h
def fetch(client,src,p,h):
    if verify(p,h):return
    tmp=p.with_suffix('.partial')
    client.download_file(src,tmp,timeout=240)
    if not verify(tmp,h):raise ValueError(p.name)
    tmp.replace(p)
def report():
    names=list(ARMS)[1:]
    histories={a:[json.loads(s) for s in (OUT/a/'history.jsonl').read_text().splitlines() if s.endswith('}')]
               if (OUT/a/'history.jsonl').is_file() else [] for a in names}
    for group in zip(*histories.values()):
        assert len({x['prefix_signature'] for x in group})==1
        assert group[1]['deleted']==group[2]['deleted']
    text=['# 在线数据增强 · 课程 345 类','',time.strftime('%Y-%m-%d %H:%M:%S %Z'),'',
          '三组从同一坐标 Transformer 及其优化器第 50 轮状态出发。每组增加 16 轮，共 772.8 万次训练输入。原始训练画仍为 48.3 万张。每组使用相同顺序的画与可见笔数。','',
          '## 训练进度','',
          '每轮在 10,350 张固定验证图上检查。各行可能处于不同轮次。','',
          '|组别|轮次|已追加训练次数|抽掉的点占比|完整图|最多三笔|','|---|---:|---:|---:|---:|---:|']
    for a,h in histories.items():
        if h:
            r=h[-1]
            frac=sum(x['deleted'] for x in h)/sum(x['points'] for x in h)
            text.append(f"|{ARMS[a]}|{r['epoch']}/66|{sum(x['train_n'] for x in h):,}|{pct(frac)}|{pct(r['full'])}|{pct(r['k3'])}|")
    text+=['','## 同轮全量验证 · 103,500 张','',
           '|轮次|组别|完整图|最多三笔|','|---:|---|---:|---:|']
    for e in (51,54,58,62):
        p=OUT/f'validation{e}.json'
        if p.exists():
            d=read(p)
            for a in names:
                r=d['base_vs_original' if a=='base' else a+'_vs_base']
                text.append(f"|{e}|{ARMS[a]}|{pct(r['full']['new'])}|{pct(r['k3']['new'])}|")
    text+=['','## 独立测试 · 103,500 张','',
           '三模型融合按坐标、ResNet、ViT 的 4∶4∶2 权重，只有坐标模型变化。置信度列按固定三笔对应的平均笔数校准。','',
           '|分类器|训练方案|完整图|最多三笔|置信度停止|实际平均笔数|','|---|---|---:|---:|---:|---:|']
    count=0
    for label,root,old in [('坐标',OUT,'l40s_128_long/transformer'),('融合',MIX,'fuse29_full/trv')]:
        for a in ARMS:
            p=(OUT.parent/old if a=='original' else root/a)/'results.json'
            if not p.exists():continue
            d=read(p)
            q=next(x for x in d['policies'] if x['rule']=='confidence' and x['k']==3)
            curve={str(x['k']):x for x in d['curves']}
            for r in (curve['full'],curve['3'],q):assert abs(r['acc']*103500-r['correct'])<1e-6
            text.append(f"|{label}|{ARMS[a]}|{pct(curve['full']['acc'])}|{pct(curve['3']['acc'])}|{pct(q['acc'])}|{q['mean']:.3f}|")
            count+=1
    if (OUT/'paired.json').exists():
        data=read(OUT/'paired.json')
        text+=['','## 坐标模型的逐张差异','',
               '后者减前者，单位为百分点。方括号是按同一批原画配对计算的近似 95% 区间。','',
               '|比较|完整图变化|最多三笔变化|','|---|---:|---:|']
        for key,d in data.items():
            b,a=key.split('_vs_')
            text.append(f"|{ARMS[a]} → {ARMS[b]}|{effect(d['fixedfull'])}|{effect(d['fixed3'])}|")
    if (OUT/'wait.json').exists():
        waiting=read(OUT/'wait.json')
        text+=['','## 沿用双模型等待网络','',
               '只有坐标模型报类别。等待网络与图像模型固定，仅在原验证画上重新校准停止门槛。','',
               '|组别|三笔参照准确率|平均笔数|五笔参照准确率|平均笔数|','|---|---:|---:|---:|---:|']
        for a in ARMS:
            t=waiting[a]
            text.append(f"|{ARMS[a]}|{pct(t['3']['acc'])}|{t['3']['mean']:.3f}|{pct(t['5']['acc'])}|{t['5']['mean']:.3f}|")
    if (OUT/'stress.json').exists():
        s=read(OUT/'stress.json')
        text+=['','## 第一笔受扰动时，最多看三笔 · 10,350 张','',
               '同一批画，每幅八个候选。共同定向由旧坐标模型选一个供所有组使用，分别定向为每组从八个候选中另选最难的一个。','',
               '|组别|原图|随机|共同定向|分别定向|','|---|---:|---:|---:|---:|']
        for a in ARMS:
            text.append('|'+ARMS[a]+'|'+'|'.join(pct(s['models'][a][q]['k3']['acc']) for q in ['clean','random','shared','own'])+'|')
    text+=['','[方法、来源与复跑](../../docs/aug29.md) · [分类器结果总表](../stroke29/测试汇总.md)']
    put(OUT/'增强结果.md','\n'.join(text)+'\n')
    print(time.ctime(),[len(h) for h in histories.values()],count,'test rows',flush=True)
    return count==8 and all((OUT/f).exists() for f in ('stress.json','checks.json','paired.json','wait.json')) and (MIX/'compare.json').exists()

def sync(client):
    result=client.run_remote('cd '+SRC+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+CMD+'\nPY',timeout=80)
    files=json.loads(gzip.decompress(base64.b64decode(result.strip().splitlines()[-1])))
    for key,s in files.items():
        p=OUT/key
        if OUT.resolve() not in p.resolve().parents:raise ValueError(key)
        put(p,s)
    done=report()
    init=read(OUT/'base/config.json')
    fetch(client,REMOTE+'/long50/runs/transformer/state.pt',OUT/'initial50.pt',init['optimizer_start_sha256'])
    for a in list(ARMS)[1:]:
        path=OUT/a
        if (path/'frozen.json').exists():
            fetch(client,SRC+'/'+a+'/model.pt',path/'model.pt',read(path/'frozen.json')['sha256'])
    return done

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
            if sync(l40s_exec):break
        except Exception as e:
            print(time.ctime(),repr(e)[:125],flush=True)
            if not a.watch:raise
        if time.monotonic()>=deadline:break
        time.sleep(45)
