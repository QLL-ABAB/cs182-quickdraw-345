"""Timing-anchor and paired controls for the third perturbation draw."""
import sys,base64,time,hashlib,json
from pathlib import Path
import numpy as np
from audit32 import interval,put,O,D,REMOTE
R=O/'recover32'
def collect(l):
    cmd="""import json,base64,hashlib
from pathlib import Path
data={}
for p in [*Path('recover32').glob('*_fixed.npz'),Path('recover32/original_frozen.json'),Path('old32/train.log')]:
    b=p.read_bytes();data[str(p)]=[hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode()]
print(json.dumps(data))"""
    raw=l.run_remote("cd "+REMOTE+"/runs && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=100)
    for f,(h,v) in json.loads(raw.strip().splitlines()[-1]).items():
        p=O/f;assert O.resolve() in p.resolve().parents
        b=base64.b64decode(v);assert hashlib.sha256(b).hexdigest()==h
        p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
def run():
    out=['# 与上一轮风险网络相比，改进集中在哪里？','',
    '沿用原始冻结阈值。上轮风险网络是单独拟合的两输出模型，本轮其他调整共用三输出网络。参照时刻和分母使用原等待策略在干净图上的停止时刻和答对集合。','',
    '每格区间为基于同一原画的 95% 配对估计，单位为百分点。各策略的测试平均笔数仍可能有小幅差异。改对、推迟仍错和新增只统计原策略在干净图上答对的样本。','']
    for split,desc in [('new','第三批'),('first','第一批'),('second','第二批')]:
        with np.load(R/(split+'_fixed.npz')) as a,np.load(R/(split+'.npz')) as b:
            assert all(np.array_equal(a[k],b[k]) for k in ('ids','n','y','hard'))
            out+=['## '+desc,'','|参照|策略|受扰准确率（笔）|相对原等待准确率|提前误判率|相对原等待误判率|改对 / 推迟仍错 / 新增|','|---|---|---:|---:|---:|---:|---:|']
            for k in (3,2,5):
                hit=b[f'{k}_wait_clean_h'];ref=b[f'{k}_wait_clean_t']
                for key,name in [('wait','原等待'),('prior','上轮风险网络'),('harm','本轮提前误判风险'),('repair','可纠正性'),('net','可纠正性减去改错风险')]:
                    h,t=a[f'{k}_{key}_targeted_h'],a[f'{k}_{key}_targeted_t']
                    assert (t>=1).all() and (t<=a['n']).all()
                    wrong=hit&~h&(t<ref)
                    if key!='prior':assert np.array_equal(h,b[f'{k}_{key}_targeted_h']) and np.array_equal(t,b[f'{k}_{key}_targeted_t'])
                    if key=='wait':old=h;prev=wrong;old_t=t
                    assert np.array_equal(h[t==old_t],old[t==old_t])
                    out.append(f'|{k}|{name}|{h.mean():.2%} ({t.mean():.3f})|{interval(h,old)}|{wrong.sum()}/{hit.sum()} ({wrong[hit].mean():.2%})|{interval(wrong[hit],prev[hit])}|{(prev&h).sum()} / {(prev&~h&(t>=ref)).sum()} / {(~prev&wrong).sum()}|')
                    if key=='prior':prior=(h,wrong[hit])
                    if key=='net' and split=='new':
                        print(k,'vs prior',interval(h,prior[0]),interval(wrong[hit],prior[1]))
                        if k==3:
                            lines=['第三批三笔参照下，相对上一轮风险网络，受扰准确率差为 '+interval(h,prior[0])+' 个百分点，提前误判率差为 '+interval(wrong[hit],prior[1])+' 个百分点。']
                if split=='new':
                    u=b[f'{k}_net_targeted_t'];r=b[f'{k}_net_targeted_h']
                    baseline=hit&~b[f'{k}_wait_targeted_h']&(b[f'{k}_wait_targeted_t']<ref)
                    print(k,'original threshold',int((baseline&r).sum()),int((baseline&~r&(u>=ref)).sum()),int((~baseline&hit&~r&(u<ref)).sum()))
            out.append('')
    put(D/'上轮风险对照.md','\n'.join(out+lines)+'\n')
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    run()