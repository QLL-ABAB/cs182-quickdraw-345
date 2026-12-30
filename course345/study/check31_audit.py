"""Independent recomputation of clean-time anchor and eight-candidate selection."""
import sys,json,time,hashlib
import numpy as np
from fast_sync import BASE,REMOTE,put
from pathlib import Path
D=BASE/'outputs';R=D/'check31'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sync(l):
    src=REMOTE+'/runs/check31'
    payload=l.run_remote("cd "+src+" && sha256sum plan.json */decisions.npz */results.json */replay.json",timeout=30)
    conn=l._connect_direct(timeout=20)
    try:
        c=conn.open_sftp();c.get_channel().settimeout(40)
        for line in payload.splitlines():
            h,f=line.split()
            p=R/f;assert R.resolve() in p.resolve().parents
            if p.exists() and sha(p)==h:continue
            p.parent.mkdir(exist_ok=True,parents=True)
            tmp=p.with_suffix('.tmp')
            c.get(src+'/'+f,str(tmp),max_concurrent_prefetch_requests=32)
            assert sha(tmp)==h
            tmp.replace(p)
    finally:conn.close()
def check():
    frozen=json.loads((R/'plan.json').read_text())['sha256']
    assert frozen==sha(D/'risk31/model.pt')
    with np.load(D/'risk31/decisions.npz') as z:seen=z['ids']
    out=['# 第二组 10,350 张图 · 固定原等待策略的干净答对集合和答题时刻','',
        '不重复第一组扰动画。先冻结风险网络与停止阈值，再切换测试原画。每类 30 张，首笔连续最多 8 个点，每坐标加减相同幅度。统计原本会答对、改后提前并答错的比例。所有策略使用同一张改动后的图。区间为测试图配对 95% 估计。原等待与加风险代表同一个坐标模型分类，改变停止时机。','']
    for case,label in [('targeted','每个幅度独立选八个中最难的改动'),('common8','沿用 ±8 的候选编号，只改变位移'),('random','固定第一个随机候选')]:
        out+=['## '+label,'','|位移|参照|原等待提前错|加风险提前错|差值与区间（百分点）|普通错误风险提前错|原等待准确率 → 加风险|平均笔数|改对 / 推迟仍错 / 新增提前错|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for amp in [8,4,12]:
            d=R/str(amp)
            if not (d/'results.json').exists() or not (d/'decisions.npz').exists():continue
            a=json.loads((d/'results.json').read_text())
            with np.load(d/'decisions.npz') as z:cache=dict(z)
            if amp==8:ids=cache['ids'];sel=cache['hard']
            assert len(np.unique(ids))==10350 and (np.bincount(cache['y'])==30).all()
            assert np.array_equal(ids,cache['ids']) and not np.intersect1d(ids,seen).size
            assert np.array_equal(sel,cache['common8']) and np.all((cache['hard']>=1)&(cache['hard']<=8))
            for k in ('2','3','5'):
                def read(rule,cond):
                    key=k+'_fixed_'+rule+'_'+cond
                    h,t=cache[key+'_hit'],cache[key+'_t'];r=a[k][rule][cond]
                    assert (t>=1).all() and (t<=cache['n']).all()
                    assert h.mean()==r['accuracy'] and t.mean()==r['mean']
                    return h,t
                c,s=read('two','clean')
                h,t=read('two',case)
                g,u=read('risk',case);z,r=read('error',case)
                assert np.array_equal(h[t==u],g[t==u])
                past=c&~h&(t<s);now=c&~g&(u<s);other=c&~z&(r<s)
                dlt=(now*1.-past)[c]
                delta=100*dlt.mean();half=196*dlt.std(ddof=1)/len(dlt)**.5
                line=f'|±{amp}|{k}|{past.sum()}/{c.sum()} ({past[c].mean():.2%})|{now.sum()}/{c.sum()} ({now[c].mean():.2%})|{delta:+.2f} [{delta-half:+.2f}, {delta+half:+.2f}]|{other[c].mean():.2%}|{h.mean():.2%} → {g.mean():.2%}|{t.mean():.3f} → {u.mean():.3f}|{(past&g).sum()} / {(past&~g&(u>=s)).sum()} / {(~past&now).sum()}|'
                out.append(line)
                if case=='targeted' and amp==8:print(line,flush=True)
        out+=['']
    put(D/'round31/换图复核.md','\n'.join(out)+'\n')
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        for _ in range(36):
            try:
                sync(l40s_exec);check()
                if all((R/str(amp)/'results.json').is_file() for amp in (4,8,12)):break
            except Exception as e:print(time.ctime(),repr(e),flush=True)
            time.sleep(35)
    else:check()