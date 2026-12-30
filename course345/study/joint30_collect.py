"""Copy compact outputs only. Independently reconstruct each early/full decision."""
from pathlib import Path
import numpy as np
import argparse,sys,time,base64,json,gzip,hashlib,csv
from fast_sync import put,REMOTE,BASE

OUT=BASE/'outputs/joint30'
SRC=REMOTE+'/runs/joint30'
ARMS={'late':'概率等权','logits':'分数等权','learned':'学习联合特征','route':'学习动态权重'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def collect(client):
    script="""
from pathlib import Path
import base64,gzip,json,hashlib
meta,binfiles={},{}
for pat in ('*.json','*.log','*/*.json','*/*.jsonl','*/test.npz','*/val.npz','*/model.pt','*/wait*.pt','*/wait_decisions.npz'):
    for f in Path('.').glob(pat):
        if f.suffix not in ('.npz','.pt'):
            meta[str(f)]=f.read_text(errors='replace')
        elif (f.parent/('wait.json' if f.name.startswith('wait') else 'results.json' if f.name=='test.npz' else 'validation.json')).exists():
            binfiles[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
print(base64.b64encode(gzip.compress(json.dumps([meta,binfiles]).encode())).decode())
"""
    msg=client.run_remote('cd '+SRC+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+script+"\nPY",timeout=120)
    meta,files=json.loads(gzip.decompress(base64.b64decode(msg.strip().splitlines()[-1])))
    for k,s in meta.items():
        p=OUT/k
        assert OUT.resolve() in p.resolve().parents
        put(p,s)
    for k,h in files.items():
        p=OUT/k
        assert OUT.resolve() in p.resolve().parents
        if p.exists() and sha(p)==h:continue
        tmp=p.with_suffix('.partial')
        client.download_file(SRC+'/'+k,tmp,timeout=180)
        if sha(tmp)!=h:raise ValueError(k)
        tmp.replace(p)
        print('verified',k,flush=True)
    put(OUT/'cache_hashes.json',json.dumps(files,indent=2))
    for k in ('joint30_cache.log','joint30.log','joint30_route.log','joint30_e2e.log','joint30_wait.log'):
        print(time.ctime(),meta.get(k,'').strip().split('\n')[-1][:220],flush=True)
    if any('Traceback (' in v for k,v in meta.items() if k.endswith('.log')):raise RuntimeError('check remote logs')
    return all((a+'/test.npz') in files and (a+'/wait_decisions.npz') in files for a in ARMS)

def analyze():
    parents=read(OUT/'learned/config.json')['source']
    for p,source in zip([OUT.parent/'aug29/base',OUT.parent/'l40s_128_long/resnet18'],parents):
        assert sha(p/'model.pt')==source['sha256']
    manifest=read(OUT/'cache_hashes.json')
    assert all(sha(OUT/k)==h for k,h in manifest.items())
    rows=[]; raw={};ids={}
    for split in ['val','test']:
        for name in ARMS:
            path=OUT/name
            meta=read(path/('validation.json' if split=='val' else 'results.json'))
            frozen=read(path/'frozen.json')
            if 'sha256' in frozen:assert sha(path/'model.pt')==frozen['sha256']
            with np.load(path/(split+'.npz')) as z:
                key,y,n,top,prob=[z[k] for k in ['ids','y','n','top','prob']]
            assert len(key)==len(np.unique(key))==103500
            assert np.all(np.bincount(y)==300) and n.min()>=1
            assert top.shape==prob.shape==(n.sum(),5)
            assert np.all(np.isfinite(prob)) and np.all(np.diff(prob,axis=1)<=0)
            if name=='late':ids[split]=(key,y,n)
            assert all(np.array_equal(arr,expected) for arr,expected in zip((key,y,n),ids[split]))
            end=n.cumsum()-1; start=end-n+1
            assert [r['q'] for r in meta['policies']]==[r['q'] for r in frozen['thresholds']]
            for r in meta['curves']+meta['policies']:
                rule=r.get('rule','fixed')
                k=r['k']
                if rule=='fixed':
                    index=end if k=='full' else start+np.minimum(n,k)-1
                else:
                    assert rule=='confidence'
                    hit=prob[:,0]>=r['q'];hit[end]=True
                    index=np.minimum.reduceat(np.where(hit,np.arange(len(hit)),len(hit)),start)
                t=index-start+1
                a=top[index,0]==y
                assert a.sum()==r['correct'] and a.mean()==r['acc'] and t.mean()==r['mean']
                assert np.any(top[index]==y[:,None],axis=1).mean()==r['top5']
                raw[split,name,rule,k]=a
                rows.append(dict(name=name,split=split,rule=rule,k=k,n=len(a),acc=a.mean(),correct=a.sum(),mean=t.mean(),top5=r['top5']))
    assert not np.intersect1d(ids['val'][0],ids['test'][0]).size
    with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    picked={}
    for method in ('learned','route'):
        hist=[json.loads(x) for x in (OUT/method/'history.jsonl').read_text().splitlines()]
        chosen=read(OUT/method/'chosen.json')
        assert len(hist)==6 and max(hist,key=lambda h:h['objective'])==chosen
        assert read(OUT/(method+'/config.json'))['source']==parents
        picked[method]=chosen['epoch']
    text=['# 学习坐标和图像的联合特征是否优于直接平均？','',
          '前四组均固定两个分类主干，坐标 Transformer 使用 66 轮续训对照，ResNet-18 使用 50 轮、128×128 输入。两者始终读取同一幅画的相同进度。','',
          '坐标模型在分类前输出 384 个数，图像模型输出 512 个数。分别归一化后拼成 896 个数，用一个 512 单元的隐藏层学习 345 类分数修正量和一项模型权重。坐标权重限制在 0.2 到 0.8 之间，图像权重取其余部分。原两模型输出层保留且冻结。','',
          '动态权重对照只看已画笔数、两模型前两名的分数和差距、是否一致及交叉支持程度。10 个特征进入一个有 24 个隐藏单元的小网络，输出坐标模型权重与分数缩放系数。另有 314 个可学习参数。','',
          f"训练集每幅画取完整图，对至少两笔的画再取一个未完成进度，共 {hist[0]['train_n']:,} 个输入。训练 6 轮，以验证集完整图和最多三笔准确率的均值选轮。联合特征第 {picked['learned']} 轮，动态权重第 {picked['route']} 轮。置信度门槛只根据验证集平均笔数确定。",'',
          '|集合|融合方式|首笔|最多三笔|完整图|置信度停止|平均笔数|','|---|---|---:|---:|---:|---:|---:|']
    for split,desc in [('val','验证'),('test','测试')]:
        for name,label in ARMS.items():
            d={(r['rule'],r['k']):r for r in rows if r['name']==name and r['split']==split}
            line=[f"{d['fixed',k]['acc']:.2%}" for k in [1,3,'full']]
            c=d['confidence',3]
            text.append(f"|{desc}|{label}|"+'|'.join(line)+f"|{c['acc']:.2%}|{c['mean']:.3f}|")
    text+=['','置信度停止采用最多三笔为参照，单图可超过三笔。概率等权为两个模型各自将分数转为概率后取均值。分数等权先平均原始分类分数，再转为概率。','',
           '## 在同批 103,500 张测试图上的变化','',
           '以学习方法减对照，单位为百分点。括号为逐张配对的近似 95% 区间，仅反映抽样波动。','']
    heads=['learned','route']
    if 'e2e' in ARMS:
        heads.append('e2e')
        hist=[json.loads(x) for x in (OUT/'e2e/history.jsonl').read_text().splitlines()]
        chosen=read(OUT/'e2e/chosen.json')
        assert len(hist)==2 and max(hist,key=lambda h:h['objective'])==chosen
        assert read(OUT/'e2e/config.json')['head_sha256']==sha(OUT/'learned/model.pt')
        text+=['',f"联合微调是额外组，从验证选出的特征头起步，同时更新坐标编码器、图像编码器和联合特征头，固定原始线性输出层和批归一化统计量。两分支对同一可见进度施加同角度旋转。按 10,350 张固定验证画的最多三笔及完整图准确率均值，在两轮中选用第 {chosen['epoch']} 轮。该组改变了主干权重与训练量，不能只归因于融合头。前四组用保存的半精度特征和单精度头推理，联合微调组整网混合精度推理，临界预测可能受数值舍入影响。",'']
    for learned in heads:
        for name in (['late','logits','learned'] if learned=='e2e' else ['late','logits']):
            for rule,k,title in [('fixed',3,'最多三笔'),('fixed','full','完整图'),('confidence',3,'置信度停止')]:
                diff=100*(raw['test',learned,rule,k].astype(float)-raw['test',name,rule,k])
                delta=diff.mean(); width=1.96*diff.std(ddof=1)/len(diff)**.5
                text.append(f"- {ARMS[learned]}相对{ARMS[name]}，{title}变化 {delta:+.3f}（{delta-width:+.3f}，{delta+width:+.3f}），答对数量变化 {round(diff.sum()/100):+d} 张。")
    trows=[]
    for ref in ['fuse29_full/tr','aug29_fusion/base','aug29_fusion/geometry']:
        cache=OUT.parent/ref/'test.npz'
        if not cache.exists():continue
        with np.load(cache) as z:
            assert all(np.array_equal(z[k],v) for k,v in zip(('ids','y','n'),ids['test']))
            yy,nn,cc=z['y'],z['n'],z['top'][:,0]
        for k in [1,2,3,5,'full']:
            ix=nn.cumsum()-1 if k=='full' else nn.cumsum()-nn+np.minimum(nn,k)-1
            anchor=cc[ix]==yy
            for arm in ARMS:
                yhat=raw['test',arm,'fixed',k]
                diff=100*(yhat.astype(float)-anchor)
                delta=diff.mean(); width=1.96*diff.std(ddof=1)/len(diff)**.5
                trows.append(dict(arm=arm,ref=ref,budget=k,n=len(ix),reference=anchor.mean(),acc=yhat.mean(),
                    delta_pp=delta,low_pp=delta-width,high_pp=delta+width,correct_change=round(diff.sum()/100)))
    if trows:
        with (OUT/'historical.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=trows[0].keys());w.writeheader();w.writerows(trows)
        text+=['','## 与上一轮主模型比较','',
               '对照为加入第 50 轮 ViT、使用几何增强坐标模型的三路融合。此处只比较分类效果，不将差异归因于融合方式。完整原始记录见 historical.csv。','',
               '|方法|最多三笔变化（百分点）|完整图变化（百分点）|','|---|---:|---:|']
        for arm,name in ARMS.items():
            tr={r['budget']:r['delta_pp'] for r in trows if r['ref']=='aug29_fusion/geometry' and r['arm']==arm}
            if tr:text.append(f"|{name}|{tr[3]:+.3f}|{tr['full']:+.3f}|")
    if all((OUT/a/'wait_decisions.npz').exists() for a in ARMS):
        text+=['','## 多等一笔的预期收益','',
               '每个融合方法单独训练三次相同结构的等待网络。它仅看自己的当前前五名概率、已画笔数和与上一步相比的变化，实际有 10 个输入。验证集内 69,000 张训练等待网络，另 34,500 张校准等待门槛和这里的置信度门槛。上文置信度使用全验证集选门槛，数值可能有微小差异。','',
               '|方法|最多三笔|置信度|笔数|等待价值（三次均值）|笔数|','|---|---:|---:|---:|---:|---:|']
        wall=[]
        for method,label in ARMS.items():
            p=OUT/method
            stats=read(p/'wait.json');fr=read(p/'wait_frozen.json')
            assert fr['inputs']==10 and fr['fit']==69000 and fr['cal']==34500
            for key,h in fr['sha256'].items():assert sha(p/(key+'.pt'))==h
            n=ids['test'][2];start=n.cumsum()-n
            with np.load(p/'test.npz') as z:top=z['top'];y=z['y']
            with np.load(p/'wait_decisions.npz') as z:
                assert np.array_equal(z['ids'],ids['test'][0])
                for k,row in stats.items():
                    for m in ['confidence','wait42','wait73','wait91']:
                        t=z[f'{m}_{k}']
                        assert np.all((t>=1)&(t<=n))
                        chosen=top[start+t-1]
                        hit=chosen[:,0]==y
                        assert hit.mean()==row[m]['acc'] and hit.sum()==row[m]['correct']
                        assert np.any(chosen==y[:,None],axis=1).mean()==row[m]['top5'] and t.mean()==row[m]['mean']
                    for key in ('acc','mean','top5'):
                        assert np.mean([row[m][key] for m in fr['sha256']])==row['wait_mean'][key]
                    for m in ['fixed','confidence','wait42','wait73','wait91','wait_mean']:
                        wall.append(dict(name=method,k=k,method=m,acc=row[m]['acc'],mean=row[m]['mean'],top5=row[m]['top5']))
            d=stats['3']
            text.append(f"|{label}|{d['fixed']['acc']:.2%}|{d['confidence']['acc']:.2%}|{d['confidence']['mean']:.3f}|{d['wait_mean']['acc']:.2%}|{d['wait_mean']['mean']:.3f}|")
        with (OUT/'waiting.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=wall[0].keys());w.writeheader();w.writerows(wall)
    ext='再运行 `python -m study.joint30_e2e` 进行两轮联合微调。' if 'e2e' in ARMS else ''
    text+=['','## 复算','',
           '训练机工作目录依次运行 `python -m study.joint30_cache`、`python -m study.joint30` 和 `python -m study.joint30_route`。'+ext+'用 `python -m study.joint30_wait` 训练等待网络。本地同步后，保留每组 val.npz、test.npz 和 wait_decisions.npz 即可运行 `python course345/study/joint30_collect.py` 独立复核。交接包如略去预测缓存，则需先重跑。另见[等待价值逐图比较](等待价值配对.md)。']
    put(OUT/'README.md','\n'.join(text)+'\n')
    print('verified',len(rows),'rows')
    print('\n'.join(text[10:18]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--client',type=Path);p.add_argument('--watch',type=int,default=0)
    p.add_argument('--e2e',action='store_true')
    a=p.parse_args()
    if a.e2e or (OUT/'e2e/results.json').exists():ARMS['e2e']='联合微调'
    if a.client:
        sys.path.insert(0,str(a.client.resolve().parent))
        import l40s_exec
        end=time.monotonic()+a.watch
        while True:
            try:
                if collect(l40s_exec):break
            except Exception as exc:
                print(type(exc).__name__,flush=True)
                if not a.watch or isinstance(exc,RuntimeError): raise
            if time.monotonic()>=end:sys.exit(1)
            time.sleep(45)
    analyze()
