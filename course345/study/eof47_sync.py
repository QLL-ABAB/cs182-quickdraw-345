"""Independently verify external same-project scores. Separate next-read failure
from hypothetical zero-delay end signal. Keep the original time on every example."""
from audit32 import O,read,put,digest,np,interval
from pathlib import Path
from fetch45 import fetch
import json,sys
A=O/'external47';D=O/'eof47';W=O/'roll43';R=O/'round47';R.mkdir(exist_ok=True,parents=True)
def audit(tag):
    report=read(A/(tag+'_report.json'));lock=read(A/'lock.json')
    assert digest(A/'lock.json')==report['lock_sha'] and digest(A/'input_val.json')==lock['val_input']
    for file in A.glob('*.py'):assert digest(file)==lock['weights'][file.name]
    f=A/('replay_'+tag+'.npz')
    z=dict(np.load(f))
    ids,n,y=(z[k] for k in ('ids','n','y'))
    assert len(ids)==len(np.unique(ids))==report['n']
    with np.load(O/'finish46'/(tag+'_out.npz')) as ref:
        order=ref['ids'].argsort();i=order[np.searchsorted(ref['ids'][order],ids)]
        for k in ('ids','n','y'):assert np.array_equal(z[k],ref[k][i])
    for k,rec in report['metrics'].items():
        assert z[k].shape==(len(y),5) and (np.diff(np.sort(z[k],axis=1),axis=1)>0).all()
        h=z[k]==y[:,None]
        assert int(h[:,0].sum())==rec['top1'] and int(h.sum())==rec['top5']
        assert abs(h[:,:3].mean(0)@np.array([1,.5,1/3])-rec['map3'])<1e-10
    assert report['primary']==lock['selected']=='plus'
    if tag=='val':assert max(lock['options'],key=lambda k:report['metrics'][k]['top1'])=='plus'
    orig=z['old'][:,0]==y;new=z['plus'][:,0]==y;p=report['paired']['plus_vs_old']
    assert (orig&~new).sum()==p['lost'] and (~orig&new).sum()==p['gained']
    return z
def verify(tag,z):
    k='cal' if tag=='val' else 'test'
    rec=read(D/('frozen.json' if tag=='val' else 'results.json'))
    assert digest(D/(k+'.npz'))==rec['sha'] and rec['script']==digest(Path(__file__).with_name('eof47.py'))
    assert rec['wait']==digest(W/'frozen.json') and rec['source']==digest(A/'lock.json')
    assert rec['replay']==digest(A/('replay_'+tag+'.npz'))
    eof=dict(np.load(D/(k+'.npz')))
    assert digest(W/(k+'.npz'))==read(W/'results.json')['files'][k+'.npz']
    w=dict(np.load(W/(k+'.npz')))
    ids,n,y=(w[a] for a in ('ids','n','y'))
    order=z['ids'].argsort();i=order[np.searchsorted(z['ids'][order],ids)]
    for a in ('ids','n','y'):assert np.array_equal(z[a][i],w[a]) and np.array_equal(eof[a],w[a])
    expert=z['plus'][i,0,None];start=n.cumsum()-n
    f=read(W/'frozen.json');stats=f['stats'] if k=='cal' else read(W/'results.json')['stats']
    methods={};out=dict(ids=ids,n=n,y=y,expert=expert[:,0])
    for b in [2,3,5]:
        for arm in ['fixed','future',f['choices'][str(b)]]:
            key=f'{arm}_{b}'
            if arm=='fixed':
                t=np.minimum(n,b)[:,None];ask=n[:,None]<b
            else:
                keys=[f'{arm}_{s}_{b}' for s in f['seeds']]
                t=np.stack([w[c] for c in keys],1);ask=np.stack([eof[c] for c in keys],1)
            assert ((t<=n[:,None])&(t>=1)).all()
            p=w['new'][start[:,None]+t-1]
            base=p==y[:,None];end=t==n[:,None]
            assert (end|~ask).all() and ask.dtype==bool
            if arm!='fixed':assert np.array_equal(np.stack([base.sum(0),t.sum(0)],1),[stats[c] for c in keys])
            alt=np.where(ask,expert,p);hit=alt==y[:,None]
            assert (alt[~ask]==p[~ask]).all()
            signal=np.where(end,expert,p)==y[:,None]
            out.update({key+'_t':t,key+'_ask':ask,key+'_base':p,key+'_out':alt})
            methods[key]=dict(cost=t.mean(1),raw=base.mean(1),hit=hit.mean(1),signal=signal.mean(1),calls=ask.mean(1),end=end.mean(1),
                gain=(~base&hit).sum(0),lost=(base&~hit).sum(0))
    np.savez_compressed(D/(k+'_audit.npz'),**out)
    return methods,out
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        fetch(l40s_exec,'eof47',D,['train.log','cal.npz','test.npz','frozen.json','results.json'])
    v=audit('val');z=audit('test')
    assert not np.intersect1d(v['ids'],z['ids']).size
    prev,before=verify('val',v);tab,out=verify('test',z)
    assert not np.intersect1d(before['ids'],out['ids']).size
    rows=['# 只在请求下一笔却发现画完时，交给完整图模型','',
       '## 先核对完整图来源','',
       '本次发现同一课程项目的另一条实验线 runs/top1_qd47。此处只读核验该线已保存的分数、候选和锁定记录，未独立重训。其输出仅适用于画完的图，含通用图像预训练。该线从 69,000 张验证画学习组合，在其余 34,500 张验证画中按准确率从四个方案选出 plus。它等权融合 clean_base 和 all 的分数。后者显式输入笔数、形状及分类分数。clean 路径列出 39 个模型目录，不能把目录数直接当作一次预测的前向次数。','',
       '逐图核对课程划分、类别、笔数、最终前五名与原始分数。MAP@3 是前三名中真类名次倒数的平均，未命中记零。old 指该线保存的前一版 transfer。','',
       '方案|验证答对|测试答对|测试 Top-1 %|测试 Top-5 %|MAP@3|相对 old（点）','---|---|---|---|---|---|---']
    y=z['y'];old=z['old'][:,0]==y
    for key in ['old','clean_base','plus','diverse','expanded']:
        h=z[key]==y[:,None];hv=v[key][:,0]==v['y']
        rows.append(f"{key}|{hv.sum()}|{h[:,0].sum()}|{h[:,0].mean()*100:.5f}|{h.any(1).mean()*100:.4f}|{h[:,:3].mean(0)@np.array([1,.5,1/3]):.6f}|{interval(h[:,0],old)}")
    rows+=['','相对同线 old，plus 改对 617 张、新错 611 张，净增 6 张，区间包含零。没有证据说差异稳定。','',
       '## 什么情况下才允许换答案','',
       '在线按原 25 路模型逐笔预测。某一步若决定交卷，立即返回原答案，哪怕恰好是末笔。只有决定继续、却收到输入结束事件时才调用 plus。固定上限 K 也只在实际笔数严格少于 K 时调用。观察笔数逐图不变，但额外请求和推断增加延迟。若应用没有结束事件，就只能使用原规则。末列是另一种协议，假设最后一笔到达时同步附有结束标记。','',
       '沿用原实验 24,150 张校准图和 103,500 张测试图，三种初始化各自回放后按原画平均。fixed 是固定上限，future 是原续看策略，另外三种为第 43 轮按验证选出的等待模型。区间按原画配对，无多重校正。没有用测试结果重新选择阈值。','',
       '规则|平均笔数|请求落空占比 %|验证换后 %|原准确率 %|请求落空才换 %|提升（点）|假设末笔带标记 %','---|---|---|---|---|---|---|---']
    for k,a in tab.items():
        rows.append(f"{k}|{a['cost'].mean():.5f}|{a['calls'].mean()*100:.3f}|{prev[k]['hit'].mean()*100:.4f}|{a['raw'].mean()*100:.4f}|{a['hit'].mean()*100:.4f}|{interval(a['hit'],a['raw'])}|{a['signal'].mean()*100:.4f}")
    rows+=['','## 请求落空才换时，每次初始化的净变化','',
        '规则|改对张数|新增错误张数|与同档固定规则换后的差（点）|相对固定多看笔数','---|---|---|---|---']
    for k,a in tab.items():
        base=tab['fixed_'+k[-1]]
        rows.append(f"{k}|{a['gain'].tolist()}|{a['lost'].tolist()}|{interval(a['hit'],base['hit'])}|{(a['cost']-base['cost']).mean():+.5f}")
    rows+=['','## 三笔档正反例','',
        '原续看第一种子，按原始顺序各列三张。类别从 0 编号。只换答案，不追加已观察笔数。','',
        '原画 ID|真类|实际笔数|原答案|换后答案','---|---|---|---|---']
    p=out['future_3_base'][:,0];q=out['future_3_out'][:,0];y=out['y']
    for mask in [(p!=y)&(q==y),(p==y)&(q!=y)]:
        for i in np.flatnonzero(mask)[:3]:
            assert out['future_3_ask'][i,0] and out['n'][i]==out['future_3_t'][i,0]
            rows.append(f"{out['ids'][i]}|{y[i]}|{out['n'][i]}|{p[i]}|{q[i]}")
    rows+=['','实验为既有测试集上的探索性复核。模型训练和选型在此前已完成。仅评估同等已观察笔数，未实测部署时的端到端耗时。']
    put(R/'请求下一笔而画已结束.md','\n'.join(rows)+'\n')
    print('\n'.join(r for r in rows if r.startswith(('plus|','future_3|','ratio_3|','fixed_3|','old|'))))
if __name__=='__main__':main()
