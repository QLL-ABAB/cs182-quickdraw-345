"""Fetch only this batch's logs, metrics and completed model weights via the L40S project client."""
import argparse,sys,os,time,base64,json,gzip,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
DEST=BASE/'outputs'/'l40s_dec28'
REMOTE='~/cs182_work'
NAMES=['resnet18','densenet','convnext','vit','gru','transformer']
LABELS=['ResNet-18','DenseNet-BC','ConvNeXt 小型','ViT','GRU','Transformer']
COLLECT="""
import json,base64,gzip,datetime
from pathlib import Path
result={}
for pattern in ['*.log','*/*.log','*/history.jsonl','*/results.json','*/frozen.json','*/order_val.json']:
    for f in Path('runs').glob(pattern):
        if f.stat().st_size<1000000:result[f.relative_to('runs').as_posix()]=f.read_text(errors='replace')
print(base64.b64encode(gzip.compress(json.dumps(result).encode())).decode())
"""

def put(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(text,encoding='utf8')
    tmp.replace(path)

def sync(client,weights):
    raw=client.run_remote("cd "+REMOTE+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+COLLECT+"\nPY",timeout=60)
    files=json.loads(gzip.decompress(base64.b64decode(raw.strip().splitlines()[-1])))
    for key,text in files.items():
        path=DEST/key
        if DEST.resolve() not in path.resolve().parents:raise ValueError(key)
        put(path,text)
    report=['# Quick, Draw! · L40S 六模型实验','',time.strftime('本机同步时间 %Y-%m-%d %H:%M:%S %Z'),'',
      '训练 483,000 张。每轮检查固定的 10,350 张验证图。训练结束后才用完整验证集选门槛、测试集报分。空白表示该项尚未回传。','',
      '| 输入 | 模型 | 已完成轮数 | 验证最多三笔 | 验证完整图 | 测试最多三笔 | 测试完整图 | 置信度早停测试准确率 / 平均笔数（三笔参照） |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    done=0
    for i,m in enumerate(NAMES):
        hist=files.get(m+'/history.jsonl','').strip().splitlines()
        val=json.loads(hist[-1]) if hist else {}
        fields=['栅格图' if i<4 else '坐标序列',LABELS[i],str(val.get('epoch',0))+'/16']
        fields+=['{:.2%}'.format(val[k]) if val else '—' for k in ('k3','full')]
        if m+'/results.json' in files:
            r=json.loads(files[m+'/results.json'])
            a=next(p for p in r['policies'] if p['rule']=='confidence' and p['k']==3)
            fields+=['{:.2%}'.format(r['curves'][j]['acc']) for j in (2,-1)]
            fields.append('{:.2%} / {:.3f}'.format(a['acc'],a['mean']))
            done+=1
        else:fields+=['—']*3
        report.append('| '+' | '.join(fields)+' |')
    for m in ('gru','transformer'):
        if m+'/order_val.json' in files:
            report+=['','### '+m+' 笔序敏感性（验证集，仅至少两笔的画）']
            for k,x in json.loads(files[m+'/order_val.json']).items():
                report+=['- '+('最多三笔' if k=='3' else '完整图')+'，共 '+str(x['n'])+' 张。原顺序 {:.2%}，倒序 {:.2%}。'.format(x['normal'],x['reversed'])]
    for lane in ('coords','images'):
        report+=['','## '+('坐标任务' if lane=='coords' else '栅格任务'),'','```',*files.get(lane+'.log','').splitlines()[-6:],'```']
    report+=['','远程目录 `'+REMOTE+'`。各模型目录下 history.jsonl 记录训练，results.json 记录最终测试，frozen.json 记录验证集确定的阈值。']
    put(DEST/'进度.md','\n'.join(report)+'\n')
    print('\n'.join(report[:13]),flush=True)
    if weights:
        for m in NAMES:
            if m+'/frozen.json' not in files:continue
            path=DEST/m/'model.pt'
            expected=json.loads(files[m+'/frozen.json'])['sha256']
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==expected:continue
            tmp=path.with_suffix('.partial')
            client.download_file(REMOTE+'/runs/'+m+'/model.pt',tmp,timeout=300)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:raise ValueError('weight checksum')
            tmp.replace(path)
    return done==len(NAMES)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--client',type=Path,required=True)
    p.add_argument('--watch',type=int,default=0,help='maximum seconds')
    p.add_argument('--weights',action='store_true')
    a=p.parse_args()
    sys.path.insert(0,str(a.client.resolve().parent))
    import l40s_exec
    end=time.monotonic()+a.watch
    while True:
        try:
            if sync(l40s_exec,a.weights):break
        except Exception as e:
            print(time.ctime(),type(e).__name__,flush=True)
            if not a.watch:raise
        if time.monotonic()>=end:break
        time.sleep(90)

