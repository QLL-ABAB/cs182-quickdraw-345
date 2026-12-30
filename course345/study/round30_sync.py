"""Fetch and audit decision records. Client remains local, archive contains no connection details."""
import sys,time,json,hashlib,base64,gzip,csv,argparse
from pathlib import Path
import numpy as np
from fast_sync import BASE,REMOTE,put

O=BASE/'outputs'
D=O/'round30'
additional={'addvit30':'课程集扩展 + 栅格 ViT','addmatched30':'课程集扩展 + 仅换初始化 Tiny','addall30':'课程集扩展及联合微调 + 五种预训练','addtiny30':'课程集扩展 + Tiny','addbase30':'课程集扩展 + Base','addr5030':'课程集扩展 + ResNet-50','addboth30':'课程集扩展 + 三种预训练','addjoint30':'课程集扩展及联合微调 + 三种预训练'}
modules=[*additional,'extraimage30','imagevit30','addition30','purejoint30','pure30','near30','neighbors30','geoctrl30','look30','trials30','done30','shape30','geo30','geoflip30','geox30','repeat30','trail30','phase30','round30','tri30','mean30','stack30','mirror30','flip30','wide30','all30','transfer30','final30','policy30','seq30','dr30','mix30']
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
    report()
    since=time.monotonic()
    conn=None
    try:
      for f,h in sorted(blobs.items(),key=lambda pair:(pair[0].endswith('test.npz'),pair[0]=='transfer30/model.pt',pair[0].endswith('decisions.npz'))):
        p=O/f
        assert O.resolve() in p.resolve().parents
        if p.exists() and digest(p)==h:continue
        part=p.with_suffix('.partial')
        if conn is None:
            conn=client._connect_direct(timeout=25)
            sftp=conn.open_sftp()
            sftp.get_channel().settimeout(45)
        print('Fetching',f,flush=True)
        sftp.get(REMOTE+'/runs/'+f,str(part),max_concurrent_prefetch_requests=32)
        assert digest(part)==h
        part.replace(p)
        if time.monotonic()-since>35:
            report()
            since=time.monotonic()
    finally:
        if conn is not None:conn.close()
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

names={'aug29_fusion/geometry':'原三模型几何增强','aug29/geometry':'坐标几何增强对照','aug29/base':'坐标续训对照','phase30/e58':'先只看完整图 8 轮','phase30/e66':'再混合前缀 8 轮','joint30/late':'双模型概率平均','joint30/logits':'双模型原始得分平均','joint30/learned':'特征融合','joint30/route':'自适应门控','joint30/e2e':'双路联合微调','kd30/student':'完整图蒸馏至前缀','sx30/tiny':'预训练笔画 Tiny','sx30/matched':'预训练 Tiny 仅换初始化','sx30/base':'预训练笔画 Base','tri30':'三模型学习融合','mean30':'七模型前五概率等权','stack30':'七模型学习融合','geoctrl30':'七模型无几何（等宽对照）','geo30':'七模型可见几何','geoflip30':'镜像与可见几何','geox30':'扩展集成与可见几何','repeat30':'七模型重复当前（等宽对照）','trail30':'七模型加入上一笔','flip30':'七模型加镜像','wide30':'再加蒸馏、分段与特征融合','near30':'七模型加训练集检索','pure30':'课程集扩展融合','purejoint30':'课程集扩展融合加联合微调','all30':'再加两种预训练笔画模型','transfer30':'预训练图像 ResNet-50','imagevit30':'预训练图像 DeiT-Tiny','seq30':'扩展坐标模型','final30':'再加预训练 ResNet50','mix30':'扩展集成与上一笔'}
def report():
    names.update(additional)
    external={*additional,'imagevit30','sx30/matched','sx30/tiny','sx30/base','transfer30','all30','geox30','final30','mix30'}
    table=['# CS182 · 345 类实验跟踪','',time.strftime('本地核对时间 %Y-%m-%d %H:%M:%S'),'',
        '完整测试集 103,500 张。提前识别采用最多三笔与自主停止，后两列括号内为平均笔数。仅完成全部评测后才列入，训练进度另见下方。','',
        '|方法|完整图|一笔|最多三笔|置信度停止|等待价值|','|---|---:|---:|---:|---:|---:|']
    checked={};ref=None
    for k in external:names[k]=names[k].removeprefix('【外部】')
    table.insert(4,'主实验仅使用 ePan 345 类。另存的预训练对照使用通用图像初始权重，与主实验分开记录。')
    table.insert(5,'')
    image_table=[*table[:3],'本文件包含外部图像权重，仅供核查迁移效果。未加载外部 QuickDraw 预训练模型。','',*table[-2:]]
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
        (image_table if key in external else table).append(s)
    table+=['','## 只评画完时的专用分类器','','仅用于已知画完的整图，不能代替提前识别。模型和轮次在验证集确定。','','|方法|分类依据|完整图|正确张数|相对原融合（百分点）|','|---|---|---:|---:|---:|']
    image_table.extend(table[-6:])
    for a in ['done30','shape30']:
        for b,desc in [('seven','七模型'),('flips','增加镜像'),('near30','七模型加检索'),('pure30','课程集扩展融合'),('purejoint30','课程集扩展加联合微调'),('extended','外部预训练混合组'),*additional.items()]:
            root=O/a/b
            if not (root/'decisions.npz').exists():continue
            d=read(root/'results.json')
            m=read(root/'frozen.json')
            assert digest(root/'model.pt')==m['sha256'] and m['selected']==d['selected']
            with np.load(root/'decisions.npz') as z:
                assert len(np.unique(z['ids']))==103500 and z['old'].sum()==85119
                if ref is not None:assert np.array_equal(z['ids'],ref)
                for k,v in d['results'].items():
                    h=z[k]==z['y']
                    assert h.sum()==v['correct'] and h.mean()==v['acc']
                    checked[a+'/'+b+'/'+k]=1
                    title={'single':'当前得分','history':'当前与上笔' if a=='done30' else '最近三次变化','with_geometry':'最近三次变化及形状统计'}[k]
                    if d['selected']==k:title+='（验证选中）'
                    (image_table if b=="extended" or b in additional else table).append(f"|{desc}|{title}|{h.mean():.2%}|{h.sum():,}|{(h.mean()-z['old'].mean())*100:+.3f}|")
    table+=['','## 自主等待 · 三次重训均值','','固定分类器，等待网络宽度相同。未提供类别统计时对应输入置零。仅在训练原画统计每个类别画到第 t 笔的比例。各格报告准确率与平均已看笔数。','',
        '|分类器|参照笔数|只看预测|加入笔数分布|考虑连续等待|相对只看预测的变化及 95% 区间（百分点）|','|---|---:|---:|---:|---:|---:|']
    image_table.extend(table[-6:])
    for key in ['tri30','stack30','flip30','wide30','near30','pure30','purejoint30','final30',*additional]:
        f=O/'trials30'/key
        if not (f/'decisions.npz').exists() or not (O/key/'test.npz').exists():continue
        d=read(f/'results.json')
        assert digest(f/'model.pt')==read(f/'frozen.json')['sha256']
        with np.load(O/key/'test.npz') as z,np.load(f/'decisions.npz') as j:
            assert np.array_equal(z['ids'],j['ids'])
            n,y,c=z['n'],z['y'],z['top'][:,0]
            for k,r in d.items():
                vals=[];hit={}
                for m in ['without','single','roll']:
                    t=np.stack([j[str(seed)+'_'+k+'_'+m] for seed in (42,73,91)])
                    assert ((t>=1)&(t<=n)).all()
                    h=c[n.cumsum()-n+t-1]==y
                    hit[m]=h.mean(0)
                    for i,seed in enumerate((42,73,91)):
                        assert h[i].sum()==r[str(seed)][m]['correct']
                    assert np.isclose(h.mean(),r['average'][m]['acc'])
                    vals.append(f'{h.mean():.2%} ({t.mean():.3f})')
                effect=hit['roll']-hit['without']
                delta=100*effect.mean();half=196*effect.std(ddof=1)/np.sqrt(len(y))
                assert np.isclose(delta,r['roll_minus_without']['delta']*100)
                (image_table if key in external else table).append('|'+names[key]+'|'+k+'|'+'|'.join(vals)+f'|{delta:+.2f} [{delta-half:+.2f}, {delta+half:+.2f}]|')
        checked['trials30/'+key]=36
    table+=['','区间按原画配对，三次训练的结果先在每张画内取均值。重训的是停止网络，未重训分类器。','',
       '## 阶段检查','']
    image_table.extend(table[-5:])
    for f in ['phase30/history.json','kd30/student/history.jsonl','sx30/tiny/history.jsonl','sx30/base/history.jsonl','transfer30/history.json','imagevit30/history.json','sx30/matched/history.jsonl','seq30/history.json']:
        p=O/f
        if not p.exists() or not p.stat().st_size:continue
        v=read(p)[-1] if p.suffix=='.json' else json.loads(p.read_text().strip().splitlines()[-1])
        if 'k3' in v and 'full' in v:(image_table if f.startswith(('sx30','transfer30','imagevit30')) else table).append(f"- {f.split('/history')[0]} 第 {v['epoch']} 轮，验证子集完整图 {v['full']:.2%}、最多三笔 {v['k3']:.2%}。")
    table+=['','本机按逐图输出复算（含另列对照）共 '+str(sum(checked.values()))+' 组结果。三笔参照的固定策略实际平均看 2.566 笔。不同模型的计算量未对齐。','',
        '七模型分支用每类 150 张验证画训练融合网络、80 张训练停止网络、70 张定阈值。原始类别预测取自课程集上训练的坐标、图像和笔画模型。镜像分支增加翻转后的输入，属于额外计算。','',
        '补充实验是在已看过早期测试汇总后追加的探索，不将最高数值视作新盲测，也不能据此宣称刷新文献纪录。']
    image_table.extend(['','## 增加预训练分支，能多认对多少张？','','以同名课程集扩展模型为基准，有联合微调的两行使用联合微调版基准。每组重新在验证集训练融合与停止网络，终图分类与相应基准用相同的候选重排方法，各自用验证集选配置。括号为按原画配对的 95% 区间，单位为百分点。自主停止报告三次平均，参照最多三笔。','',
       '|新增分支|终图专用准确率|终图变化|最多三笔变化|自主停止变化|平均笔数变化|','|---|---:|---:|---:|---:|---:|'])
    def scores(key,method):
        path=O/method/key
        mode=read(path/'results.json')['selected']
        with np.load(path/'decisions.npz') as a,np.load(O/key/'test.npz') as z,np.load(O/'trials30'/key/'decisions.npz') as j:
            assert np.array_equal(a['ids'],z['ids']) and np.array_equal(z['ids'],j['ids'])
            assert np.array_equal(a['y'],z['y'])
            n=z['n'];start=n.cumsum()-n;pred=z['top'][:,0];y=z['y']
            t=np.stack([j[str(seed)+'_3_roll'] for seed in (42,73,91)])
            return a['ids'],(a[mode]==y)*1.,(pred[start+np.minimum(n,3)-1]==y)*1.,(pred[start+t-1]==y).mean(0),t.mean()
    def change(x):
        v=x.mean()*100;h=196*x.std(ddof=1)/len(x)**.5
        return f'{v:+.2f} [{v-h:+.2f}, {v+h:+.2f}]'
    for method in ['shape30','done30']:
      if method=='done30':
        image_table.extend(['','### 另一组终图对照 · 当前与上笔','','仅换终图分类器。在线列与上表使用同一组预测。','',*image_table[image_table.index('|新增分支|终图专用准确率|终图变化|最多三笔变化|自主停止变化|平均笔数变化|'):][:2]])
      else:image_table[-2:-2]=['### 终图对照 · 历史概率与几何统计','']
      for key,title in additional.items():
        base='purejoint30' if key in ('addjoint30','addall30') else 'pure30'
        try:old=scores(base,method);new=scores(key,method)
        except FileNotFoundError:continue
        assert np.array_equal(old[0],new[0])
        image_table.append('|'+title+f'|{new[1].mean():.2%}|'+ '|'.join(change(new[i]-old[i]) for i in [1,2,3])+f'|{new[4]-old[4]:+.4f}|')
    image_table[0]='# 另列 · 使用外部图像预训练权重的对照'
    put(D/'预训练对照.md','\n'.join(image_table)+'\n')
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
            if all((O/j/k/'decisions.npz').exists() and (O/k/'test.npz').exists() for k in additional for j in ['trials30','done30','shape30']) and (O/'mix30/results.json').exists() and (O/'mix30/test.npz').exists() and (O/'all30/test.npz').exists() and (O/'geox30/test.npz').exists() and (O/'shape30/extended/decisions.npz').exists() and (O/'trials30/final30/decisions.npz').exists() and (O/'trials30/purejoint30/decisions.npz').exists():break
        except Exception as e:
            print(time.ctime(),repr(e)[:250],flush=True)
            if not a.watch:raise
        if time.monotonic()>=until:break
        time.sleep(75)
