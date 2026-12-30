"""Audit every class at its own stopping time and cross the two factors."""
from sync39 import *
R=O/'round48';R.mkdir(exist_ok=True,parents=True)
def sync(name):
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,name)
    root=O/name
    for f,s in read(root/'manifest.json').items():assert digest(root/f)==s
    frozen=read(root/'frozen.json');res=read(root/'results.json')
    assert digest(Path(__file__).with_name(name+'.py'))==frozen['code']
    return root,frozen,res
def score(u,j):
    return u[j].mean(1)
def verifyvote():
    D,f,res=sync('vote48');meta=read(D/'trained.json')
    assert meta['code']==f['code'] and len(set(meta['sources']))==39
    for name,cfg in meta['models'].items():assert digest(D/(name+'.pt'))==cfg['sha']
    rows=['# 逐笔识别，增加模型和上一笔信息有帮助吗？','',
        '全程不给输入结束标记。按 345 类各 150、80、70 张划分原验证集，用于训练分类组合、学习等待、校准并选型。测试每类 300 张。原组合为 25 路逐笔模型，含通用图像预训练。新方法直接读取可见前缀上各网络的前五名，按此时总分取最多十个候选。训练时真类不在候选中的前缀不参与分类损失，测试分母保留全部。','',
        '每个候选用相同两层网络打分（48、16 个隐藏单元），两次初始化平均。base25 和 base39 只用当前预测。history 另给每个模型上一笔对同一类的支持。same 输入同一模型对同一类前后概率平方根之差。sorted 则在两笔分别将各模型的支持排序后相减，去掉谁增谁减的信息。第一笔的前值用自身。每组训练八轮、批量 2,048，AdamW 初始学习率 0.004，第六和第八轮乘 0.25。','',
        f"保留原 future 策略的每张画交卷时刻。{meta['truncated']} 张截短验证输入更换编号与类别后，新特征仍逐元素一致。这里验证的是缓存之后的处理，不替代对各原始模型输入的检查。验证按三笔档交卷准确率选中 {f['selected']}。",'',
        '方法|训练中有真类的前缀|单组训练秒数|第一笔 %|最多三笔 %|完整图 %|验证交卷 %|测试交卷 %|相对旧方案（点）','---|---|---|---|---|---|---|---|---']
    stats={}
    diagnostics=[]
    for split,rec in [('cal',f),('test',res)]:
        assert digest(D/(split+'.npz'))==rec['digest']
        with np.load(D/(split+'.npz')) as z, np.load(O/'roll43'/(split+'.npz')) as p:
            assert all(np.array_equal(z[k],p[k]) for k in ['ids','y','n']) and np.array_equal(z['old'],p['new'])
            n,y=z['n'],z['y'];start=n.cumsum()-n
            t=np.arange(n.sum())-np.repeat(start,n)+1
            at={k:np.stack([p[f'future_{s}_{k}'] for s in (42,73,91)],1) for k in ['2','3','5']}
            if split=='cal':ids=z['ids']
            else:assert not np.intersect1d(ids,z['ids']).size
            tab={}
            for key,metric in rec['stats'].items():
                a=z[key] if key=='old' else z[key][:,0]
                if key!='old':
                    prob=z[key+'_p'];assert np.isfinite(prob).all() and (np.diff(prob,axis=1)<=0).all()
                hit=a==np.repeat(y,n)
                row=dict(first=hit[start],full=hit[start+n-1],fixed=hit[start+np.minimum(n,3)-1],mean=np.add.reduceat(hit.astype(int),start)/n)
                for k,v in at.items():row[k]=score(hit,start[:,None]+v-1)
                for k,x in row.items():assert abs(x.mean()-metric[k])<1e-9
                row['ok']=hit;tab[key]=row
            stats[split]=tab
            j=start[:,None]+at['3']-1
            for label,mask in [('第一笔',t==1),('第二笔',t==2),('第三笔',t==3),('第四笔及后',t>=4),('原策略实际交卷',j.ravel())]:
                a=tab['old']['ok'][mask];b=tab['base39']['ok'][mask]
                diagnostics.append(f"{split}|{label}|{len(a)}|{a.mean()*100:.3f}|{b.mean()*100:.3f}|{(~a&b).sum()}|{(a&~b).sum()}")
    assert max(stats['cal'],key=lambda k:stats['cal'][k]['3'].mean())==f['selected']
    for key,a in tab.items():
        z=meta['models'].get(key)
        cost=f"{z['seconds']:.1f}" if z else '—';covered=f"{z['covered']} / {z['samples']}" if z else '—'
        rows.append(f"{key}|{covered}|{cost}|{a['first'].mean()*100:.4f}|{a['fixed'].mean()*100:.4f}|{a['full'].mean()*100:.4f}|{stats['cal'][key]['3'].mean()*100:.4f}|{a['3'].mean()*100:.4f}|{interval(a['3'],tab['old']['3'])}")
    rows+=['',f"最多三笔实际 {np.minimum(n,3).mean():.5f} 笔，完整图 {n.mean():.5f} 笔，三笔档等待 {at['3'].mean():.5f} 笔。same 对 sorted 的交卷差 {interval(tab['same']['3'],tab['sorted']['3'])} 点，对 base39 为 {interval(tab['same']['3'],tab['base39']['3'])} 点。",'',
        '## 为什么整批前缀和实际交卷会给出不同印象？','',
        '逐笔行只考虑确实画到该笔的样本。一幅画可有多行。实际交卷行每种等待初始化各取一次，三次合计，不能把这些决策当成独立原画。表中逐笔支持 39 路的样本和等待策略实际选中的样本可能不同。','',
        '划分|时刻|次数|原组合 %|base39 %|改对|改错','---|---|---|---|---|---|---']+diagnostics
    rows+=['',f"复用分类缓存，两线程 CPU 训练 {meta['seconds']:.1f} 秒，验证 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。未包含上游网络推断。"]
    put(R/'同一交卷时刻的逐笔预测.md','\n'.join(rows)+'\n')
    print('\n'.join(a for a in rows if a.startswith(('old|','base39|','same|','test|'))))
if __name__=='__main__':verifyvote()
