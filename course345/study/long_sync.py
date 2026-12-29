"""Snapshot the extended L40S run, without touching the 16-epoch records."""
import argparse,base64,sys,gzip,json,os,time,hashlib,csv
from pathlib import Path
from fast_sync import BASE, NAMES, LABELS, REMOTE, put
from summarize_long import export
DEST=BASE/'outputs'/'l40s_128_long'
ALPHA=BASE/'outputs'/'l40s_dec28'
ROOT=REMOTE+'/long50'
CMD="""
import json,base64,gzip
from pathlib import Path
d={}
for pat in ('*.log','*/*.log','*/history.jsonl','*/results*.json','*/initial.json','*/frozen*.json','*/order_val.json','*/pairs*.json'):
    for p in Path('runs').glob(pat):
        s=p.read_text(errors='replace')
        if p.name=='train.log':s=''.join(s.splitlines(keepends=True)[-22:])
        d[p.relative_to('runs').as_posix()]=s
print(base64.b64encode(gzip.compress(json.dumps(d).encode())).decode())
"""

def history(s):
    return {r['epoch']:r for r in (json.loads(x) for x in s.splitlines() if x.strip().endswith('}'))}
def change(x,y):
    return f'{(x-y)*100:+.2f}'
def pct(x):
    return f'{x*100:.2f}%'
def save(files):
    for key,txt in files.items():
        path=DEST/key
        if DEST.resolve() not in path.resolve().parents: raise ValueError(key)
        put(path,txt)
    now=time.strftime('%Y-%m-%d %H:%M:%S %Z')
    md=['# 延长训练与 128×128 对照','',now,'',
        '前 16 轮沿用原模型。第 17 轮起，图像模型分为 128×128 主实验与原尺寸对照（小 CNN 为 32×32，其他模型为 64×64）。坐标模型直接读点。续训学习率为 0.00003。','',
        '## 小 CNN 在同一台 L40S 上复测 · 103,500 张测试图','',
        '两次均使用 32×32 输入。区间覆盖 0 时，现有数据不能确认变化方向。下方另列历史成绩，因计算精度等差异，末位可能不同。','',
        '|模型|轮次|16 轮完整图|续训完整图|变化及 95% 区间（百分点）|16 轮最多三笔|续训最多三笔|变化（百分点）|',
        '|---|---|---:|---:|---|---:|---:|---:|']
    for k in (20,50):
        for m,label in [('gray','灰度'),('order','笔序'),('aug','增强'),('ensemble','三者集成')]:
            f=f'small_{m}_32/results_paired{k}.json'
            if f not in files:continue
            r=json.loads(files[f])
            a,b=r['full'],r['k3']
            assert a['n']==b['n']==103500
            delta='{:+.2f} [{:+.2f}, {:+.2f}]'.format(a['delta']*100,a['lo']*100,a['hi']*100)
            md.append('| '+' | '.join([label,str(k),pct(a['old']),pct(a['new']),delta,
                       pct(b['old']),pct(b['new']),change(b['new'],b['old'])])+' |')
    md+=['',
        '## 最新验证进度','',
        '每轮取固定的 10,350 张验证图。变化为相对第 16 轮的百分点。模型轮次不齐时请看下方同轮比较。','',
        '|模型|输入|已完成|16 轮完整图|最新完整图|变化|16 轮三笔|最新三笔|变化|','|---|---|---|---:|---:|---:|---:|---:|---:|']
    histories={}
    for i,m in enumerate(NAMES):
        base=history((ALPHA/m/'history.jsonl').read_text())[16]
        for key in ([m,m+'_64'] if i<4 else [m]):
            h=history(files.get(key+'/history.jsonl',''))
            histories[key]=h
            target=20 if key!=m else 50
            n=max(h,default=16)
            row=[LABELS[i],('128×128' if m==key else '64×64') if i<4 else '坐标',f'{n}/{target}']
            for metric in ('full','k3'):
                old=base[metric]
                row.extend([pct(old),pct(h[n][metric]) if h else '—',change(h[n][metric],old) if h else '—'])
            md.append('| '+' | '.join(row)+' |')
    for k in (17,20,32,50):
        if not any(k in v for v in histories.values()):continue
        md+=['',f'## 第 {k} 轮验证对比','',
             '|模型|完整图|比原模型|三笔|比原模型|同轮 64×64 完整图|128 减 64|','|---|---:|---:|---:|---:|---:|---:|']
        for i,m in enumerate(NAMES):
            old=history((ALPHA/m/'history.jsonl').read_text())[16]
            x=histories[m].get(k)
            control=histories.get(m+'_64',{}).get(k)
            if x:
                row=[LABELS[i],pct(x['full']),change(x['full'],old['full']),pct(x['k3']),change(x['k3'],old['k3']),pct(control['full']) if control else '—',change(x['full'],control['full']) if control else '—']
                md.append('| '+' | '.join(row)+' |')
    md+=['','## 最终测试 · 103,500 张','',
      '|模型|第 16 轮完整图|第 50 轮完整图|变化|第 16 轮三笔|第 50 轮三笔|变化|','|---|---:|---:|---:|---:|---:|---:|']
    complete=0
    for m,label in zip(NAMES,LABELS):
        c=json.loads((ALPHA/m/'results.json').read_text())['curves']
        r=files.get(m+'/results.json')
        new=json.loads(r)['curves'] if r else None
        complete+=int(bool(r))
        row=[label]
        for j in (-1,2):
            row.extend([pct(c[j]['acc']),pct(new[j]['acc']) if new else '—',change(new[j]['acc'],c[j]['acc']) if new else '—'])
        md.append('| '+' | '.join(row)+' |')
    orig={r['tag']:r for r in csv.DictReader((BASE/'outputs/curves.csv').open(encoding='utf-8-sig')) if r['k']=='full'}
    small_done=0
    md+=['','## 原版小 CNN · 三个模型与概率平均','',
         '验证为同一批 10,350 张图。初始列统一使用第 16 轮的 32×32 权重在原分辨率下复算。集成只在指定轮次评估。末两列是 103,500 张测试图的完整图结果。','',
         '|模型|尺寸|轮数|初始验证完整图|最新验证完整图|最新验证三笔|初始测试完整图|最新测试完整图|',
         '|---|---|---|---|---|---|---|---|']
    for m,label in [('gray','灰度'),('order','笔序'),('aug','增强'),('ensemble','三者集成')]:
        for side in (32,128):
            folder=f'small_{m}_{side}/'
            h=history(files.get(folder+'history.jsonl',''))
            init=json.loads(files.get(f'small_{m}_32/initial.json','{}'))
            last=h[max(h)] if h else {}
            result=None
            for z in (50,20):
                if folder+f'results{z}.json' in files:
                    result=json.loads(files[folder+f'results{z}.json'])
                    if z==50:small_done+=1
                    break
            row=[label,str(side),str(max(h,default=16))+'/50' if m!='ensemble' else '—',
                 pct(init['full']) if init else '—',pct(last['full']) if last else '—',
                 pct(last['k3']) if last else '—',pct(float(orig[m]['acc'])),
                 pct(result['curves'][-1]['acc'])+'（第 '+str(result['epoch'])+' 轮）' if result else '—']
            md.append('| '+' | '.join(row)+' |')
    md+=['','## 全量验证 · 103,500 张配对复核','',
         '同一张画前后各测一次。变化和约 95% 区间按原图计算，单位为百分点。单次训练，不覆盖随机初始化的差异。','',
         '|模型|轮次|16 轮完整图|续训完整图|变化及区间|三笔变化|同轮 128 减 64（完整图）|',
         '|---|---|---:|---:|---|---:|---:|']
    for k in (17,20,32):
        for m,label in zip(NAMES,LABELS):
            for key in (m,m+'_64'):
                f=key+f'/pairs{k}.json'
                if f not in files:continue
                rec=json.loads(files[f])
                a=rec['vs16']['full']
                row=[label+(' 64' if m!=key else ''),str(k),pct(a['old']),pct(a['new']),
                     '{:+.2f} [{:+.2f}, {:+.2f}]'.format(a['delta']*100,a['lo']*100,a['hi']*100),
                     '{:+.2f}'.format(rec['vs16']['k3']['delta']*100),
                     '{:+.2f}'.format(rec['vs64']['full']['delta']*100) if 'vs64' in rec else '—']
                md.append('| '+' | '.join(row)+' |')
    md+=['','## 小模型同尺寸续训 · 全量验证','',
         '第 16 轮与各续训轮次都用相同 32×32 输入、同一台 L40S、相同推理精度逐图复算。','',
         '|模型|轮次|原完整图|续训完整图|完整图变化及 95% 区间|原三笔|续训三笔|三笔变化|',
         '|---|---|---:|---:|---|---:|---:|---:|']
    for k in [17,20,32,50]:
        for m,label in [('gray','灰度'),('order','笔序'),('aug','增强')]:
            f=f'small_{m}_32/pairs{k}.json'
            if f not in files:continue
            data=json.loads(files[f]); a=data['full']; b=data['k3']
            row=[label,str(k),pct(a['old']),pct(a['new']),
                 '{:+.2f} [{:+.2f}, {:+.2f}]'.format(a['delta']*100,a['lo']*100,a['hi']*100),
                 pct(b['old']),pct(b['new']),'{:+.2f}'.format(b['delta']*100)]
            md.append('| '+' | '.join(row)+' |')
    for lane in ['seq','image','control','small']:
        md+=['','```',*files.get(lane+'.log','').splitlines()[-5:],'```']
    put(DEST/'进度.md','\n'.join(md)+'\n')
    try:
        export()
    except PermissionError:
        print('CSV open locally; retry next snapshot.',flush=True)
    print(now, {k:max(v,default=16) for k,v in histories.items()},flush=True)
    return complete==6 and small_done==8

def sync(client,weights):
    raw=client.run_remote('cd '+ROOT+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+CMD+'\nPY',timeout=70)
    files=json.loads(gzip.decompress(base64.b64decode(raw.strip().splitlines()[-1])))
    done=save(files)
    if weights:
        for t in ('gray','order','aug'):
            for side in (32,128):
                sub=f'small_{t}_{side}'
                path=DEST/sub/'epoch50.pt'
                if sub+'/results50.json' in files and not path.exists():
                    client.download_file(ROOT+'/runs/'+sub+'/epoch50.pt',path,timeout=300)
        for m in NAMES:
            if m+'/frozen.json' not in files:continue
            path=DEST/m/'model.pt'
            expected=json.loads(files[m+'/frozen.json'])['sha256']
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==expected:continue
            tmp=path.with_suffix('.partial')
            client.download_file(ROOT+'/runs/'+m+'/model.pt',tmp,timeout=300)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:raise ValueError('model hash')
            tmp.replace(path)
    return done

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--client',type=Path,required=True)
    p.add_argument('--watch',type=int,default=0)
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
        time.sleep(100)

