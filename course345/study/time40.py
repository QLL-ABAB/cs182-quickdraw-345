"""Exact batch budget for a stronger margin baseline, plus an independent check of the time control."""
from elapsed40_sync import *
from budget39_sync import batches,play,pair
from cost40 import D as U
def verify():
    for name,h in read(U/'manifest.json').items():assert digest(U/name)==h
    cfg=read(U/'frozen.json')
    for tag in ('calibration','validation','clean','third','second'):
        d=inputs(tag)
        with np.load(U/(tag+'.npz')) as z:
            assert np.array_equal(z['ids'],d['ids'])
            for key,p in cfg['chosen'].items():
                if 'schedule' in p:
                    threshold=np.asarray(p['schedule'])[np.minimum(d['step'],8)]
                    submitted=d['wait'].astype(float)>=threshold
                else:
                    w=d['wait'].astype(float)
                    submitted=(w-p['beta']*(w-2*d['risk'])+p['alpha']*d['step'])>=p['q']
                submitted[d['end']]=True
                j=np.flatnonzero(submitted)
                assert np.array_equal(j[np.searchsorted(j,d['start'])]-d['start']+1,z[key])
                if tag=='calibration':
                    assert abs(z[key].sum()-np.minimum(3,d['n']).sum())<=.005*len(d['n'])
                    if key=='clock':
                        assert all((z['old']>t).sum()==(z['clock']>t).sum() for t in range(1,9))
    print('validated all cost controls')
def main():
    verify()
    plans=read(D/'frozen.json')['plans']['3']['policies']
    order=['gap','conf','linear','log','wait','risk','mix']
    out=['# 相同总笔数下，分差法加上已看笔数能追回多少？','',
         '单图校准得到的分数原样用于批量实验。每组 64 张，先各看一笔，再按当前分数从小到大依次给下一笔，每花一笔重新决定。总共 164 笔，尾组按人数调整。所有策略、所有版本每组支出完全相同。统计区间按组配对。','',
         '只看验证画，先检查各规则花掉的追加机会。下一笔仍错表示上一笔错且追加后也错，和保持正确分开。各方法选择的画本身不同，因此下表只描述分配结果。','',
         '验证组|分配方法|已看|给出追加次数|纠正 %|改错 %|仍错 %|净纠正 %','---|---|---|---|---|---|---|---']
    results=[]
    for tag,title in [('calibration','干净验证'),('validation','编辑验证'),('clean','干净测试'),('third','第三组编辑'),('second','第二组编辑')]:
        d=inputs(tag);n=d['n'];k=1 if tag in ('clean','calibration') else 9
        ix,g=batches(len(n),k);ts={};h={};j=int(k==9)
        panel=lambda z:z.reshape(-1,k)[:,j:]
        check=np.load(O/'budget39'/(tag+'_decisions.npz'))
        for key in order:
            val=score(d,plans[key])
            t=play(n,d['start'],ix,val)[2.5625]
            if key in ('gap','wait','conf','risk'):assert np.array_equal(t,check[key+'_2.5625'])
            ts[key]=t;h[key]=panel(d['cross'][d['start']+t-1]==d['y']).mean(1)
            if tag in ('calibration','validation') and key in ('gap','linear','wait'):
                hit=d['cross']==np.repeat(d['y'],n)
                for stroke in range(1,7):
                    idx=d['start'][(t>stroke)&((np.arange(len(n))%k)>=j)]+stroke-1
                    if len(idx)==0:continue
                    a,b=hit[idx],hit[idx+1];plus=(~a&b).mean();minus=(a&~b).mean()
                    out.append(f'{title}|{NAMES[key]}|{stroke}|{len(idx)}|{100*plus:.2f}|{100*minus:.2f}|{100*(~a&~b).mean():.2f}|{100*(plus-minus):.2f}')
        check.close()
        assert len(set(panel(x).sum() for x in ts.values()))==1
        results+=['','## '+title,'','分配规则|平均笔数|准确率 %|五笔以上占比 %|相对普通等待的百分点差 [95%]','---|---|---|---|---']
        for key in order:
            t=panel(ts[key])
            results.append(f'{NAMES[key]}|{t.mean():.5f}|{100*h[key].mean():.3f}|{100*(t>=5).mean():.2f}|{pair(h[key],h["wait"],g)}')
        np.savez_compressed(D/(tag+'_batch.npz'),ids=d['ids'],**ts)
    put(T/'分差与笔数.md','\n'.join(out+results)+'\n')
    print('verified all equal budgets')
if __name__=='__main__':main()
