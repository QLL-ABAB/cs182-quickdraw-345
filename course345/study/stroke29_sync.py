"""Pull checkpoints only when complete. Remote input paths are fixed to this project."""
import sys,time,json,hashlib,base64,gzip,argparse
from pathlib import Path
from fast_sync import BASE,REMOTE,put

OUT=BASE/'outputs/stroke29'
SRC=REMOTE+'/runs/stroke29'
NAMES={'tiny':'完整 Tiny','no_shape':'去形状','no_location':'去位置','no_order':'去笔序','mixed':'混合前缀 Tiny'}
CMD="""
import base64,gzip,hashlib,json
from pathlib import Path
files={}
sha={}
for p in Path('.').rglob('*'):
    if not p.is_file():continue
    if p.suffix in ('.log','.json','.jsonl','.csv') and p.stat().st_size<2000000:
        files[str(p)]=p.read_text(errors='replace')
    if p.suffix=='.pt' and (p.name in ('one.pt','two.pt','model.pt') or p.parent.name.startswith('control_')) and (p.parent/'frozen.json').exists():
        sha[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
print(base64.b64encode(gzip.compress(json.dumps([files,sha]).encode())).decode())
"""

def report(files,sha):
    def get(name):return json.loads(files[name]) if name in files else {}
    def pct(v):return f'{v*100:.2f}%'
    def per(pair):return f"{pair['delta']*100:+.2f} [{pair['lo']*100:+.2f}, {pair['hi']*100:+.2f}]"
    text=['# 笔画级识别与双模型等待实验','',time.strftime('%Y-%m-%d %H:%M:%S %Z'),'',
          '每轮验证用固定 10,350 张图。最终测试为另外 103,500 张图，最多三笔时短图按终笔计算。横线表示还没有结果。','',
          '|模型|轮数|完整图验证|三笔验证|完整图测试|三笔测试|','|---|---:|---:|---:|---:|---:|']
    for key,label in NAMES.items():
        h=files.get(key+'/history.jsonl','').splitlines()
        record=json.loads(h[-1]) if h else {}
        rows=get(key+'/results.json').get('curves')
        res=[pct(rows[i]['acc']) for i in (-1,2)] if rows else ['—','—']
        vals=[pct(record[k]) for k in ['full','k3']] if h else ['—','—']
        text.append('| '+' | '.join([label,f'{len(h)}/20',*vals,*res])+' |')
    comp=get('comparisons.json')
    if comp:
        text+=['','## 逐图比较','',
               '各版本减完整 Tiny，单位为百分点。区间只反映测试图抽样波动。','',
               '|模型|完整图差及 95% 区间|最多三笔差及 95% 区间|','|---|---:|---:|']
        for key,x in comp.items():
            text.append(f"|{NAMES.get(key,key)}|{per(x['full'])}|{per(x['k3'])}|")
    clean=get('wait/clean.json')
    if clean:
        text+=['','## 固定坐标 Transformer 报答案，只变更停止时机','',
               '表内为测试准确率与平均笔数。单模型等待用坐标预测历史，双模型再看 ResNet 的输出。按画作配对，最后一列为双模型减单模型的百分点差。','',
               '|上限参照|固定|置信度|单模型等待|双模型等待|差及 95% 区间|','|---|---:|---:|---:|---:|---:|']
        for k,d in clean.items():
            text.append('| '+' | '.join([k]+[f"{pct(d[r]['acc'])} / {d[r]['mean']:.3f}" for r in ['fixed','confidence','one','two']]+[per(d['two']['vs_one'])])+' |')
    stress=get('wait/stress.json')
    if stress:
        text+=['','## 相同扰动画的策略比较','',
        '每类 30 张。只改第一笔。定向组由固定三笔的坐标预测选择候选。提前答错的分母是本策略在干净图上原本答对的数量。','',
        '|参照|条件|规则|准确率|平均笔数|提前答错 / 原先正确|比例|','|---|---|---|---:|---:|---:|---:|']
        for k,s in stress.items():
            for cond,c in s.items():
                for r,z in c.items():
                    text.append(f"|{k}|{cond}|{r}|{pct(z['acc'])}|{z['mean']:.3f}|{z['wrong_earlier']} / {z['clean_correct']}|{pct(z['wrong_earlier_rate'])}|")
    for mode,label in [('point','坐标模型'),('trv','三模型融合')]:
        control=get('control_'+mode+'/controls.json')
        if not control: continue
        text+=['','## '+label+'给出答案，等待网络保持同样大小','',
               '三个种子只改变等待网络的初始化和训练顺序。每格为三次测试准确率均值 / 平均笔数。','',
               '|上限参照|自身输出|增加分数|再增加类别一致信息|','|---|---:|---:|---:|']
        for k,row in control.items():
            def avg(arm,m):return sum(row[str(seed)][arm][m] for seed in (42,73,91))/3
            text.append('| '+k+' | '+' | '.join(f"{pct(avg(a,'acc'))} / {avg(a,'mean'):.3f}" for a in ['self','scores','agreement'])+' |')
    matched=get('wait/matched.json')
    if matched:
        text+=['','## 已知扰动类型时，用独立验证图重新对齐平均笔数','',
               '各条件分别调停止阈值。最后两列为双模型减单模型。','',
               '|参照|条件|单模型等待|双模型等待|差及 95% 区间|实际笔数差|','|---|---|---:|---:|---:|---:|']
        for k,row in matched.items():
            for cond,d in row.items():
                text.append(f"|{k}|{cond}|{pct(d['one']['acc'])} / {d['one']['mean']:.3f}|{pct(d['two']['acc'])} / {d['two']['mean']:.3f}|{per(d['two_minus_one'])}|{d['extra_strokes']:+.3f}|")
    text+=['','[方法与复现](../../docs/stroke29.md)']
    put(OUT/'进度.md','\n'.join(text)+'\n')
    put(OUT/'weight_hashes.json',json.dumps(sha,indent=2))
    print(time.ctime(),[len(files.get(key+'/history.jsonl','').splitlines()) for key in NAMES],len(sha),flush=True)

def sync(client,weights):
    raw=client.run_remote("cd "+SRC+" && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+CMD+'\nPY',timeout=80)
    files,sha=json.loads(gzip.decompress(base64.b64decode(raw.strip().splitlines()[-1])))
    for name,s in files.items():
        dest=OUT/name
        if OUT.resolve() not in dest.resolve().parents:raise ValueError(name)
        put(dest,s)
    report(files,sha)
    if weights:
        for rel,h in sha.items():
            dest=OUT/rel
            if OUT.resolve() not in dest.resolve().parents:raise ValueError(rel)
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==h:continue
            tmp=dest.with_suffix('.partial')
            client.download_file(SRC+'/'+rel,tmp,timeout=240)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=h:raise ValueError(rel)
            tmp.replace(dest)
    return all(k+'/results.json' in files for k in NAMES) and all(f in files for f in ('comparisons.json','wait/stress.json','wait/matched.json','control_point/controls.json','control_trv/controls.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--client',type=Path,required=True)
    p.add_argument('--watch',type=int,default=0)
    p.add_argument('--weights',action='store_true')
    a=p.parse_args()
    sys.path.insert(0,str(a.client.resolve().parent))
    import l40s_exec
    until=time.monotonic()+a.watch
    while True:
        try:
            if sync(l40s_exec,a.weights):break
        except Exception as e:
            print(time.ctime(),type(e).__name__,flush=True)
            if not a.watch:raise
        if time.monotonic()>=until:break
        time.sleep(60)
