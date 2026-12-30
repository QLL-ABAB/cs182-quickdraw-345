"""Account for every saved or introduced premature error, with immutable clean reference."""
from audit32 import O,put,np,interval,read,digest
D=O/'blend35';DOC=O/'round37'
def load(arm,tag):
    f=D/arm/(tag+'.npz')
    assert digest(f)==read(D/'verified.json')[f.relative_to(D).as_posix()]
    with np.load(f) as z:return {k:v.reshape(-1,9) for k,v in z.items()}
def run():
    out=['# 风险项减少了多少错误，多少只是推迟交卷？','',
         '固定同一增强坐标模型与图像模型，图像占 25%。普通等待和加风险等待在同一笔的答案完全相同，只比较交卷时刻。每画有八个首笔 ±8 编辑。沿用上一轮的固定参照，即几何增强组仅坐标普通等待在原图答对的画及对应时刻。提前错指比参照更早交卷且答错。','',
         '按原画统计时，任一版本提前错就算一张。一个原画从有提前错变为无提前错后，检查它原来提前错的所有版本。全部改对、全部仍错但不再更早、两种情况都有，三者互斥。单个版本的统计另列，不能当作彼此独立的原画。']
    for tag,title in [('validation','验证选择组'),('third','第三批，主复核'),('second','第二批，重复复核')]:
        z=load('focus',tag);base=load('clean',tag)
        for k in ('ids','n','y'):assert np.array_equal(base[k],z[k])
        assert (z['ids']==z['ids'][:,0,None]).all()
        y=z['y'][:,1:]
        anchor=base['point_wait_p'][:,0]==base['y'][:,0];ref=base['point_wait_t'][:,0,None]
        u=z['quarter_wait_t'][:,1:];v=z['quarter_risk_t'][:,1:]
        p=z['quarter_wait_p'][:,1:];q=z['quarter_risk_p'][:,1:]
        a=p==y;b=q==y
        assert np.array_equal(p[u==v],q[u==v])
        bef=anchor[:,None]&(u<ref)&~a;aft=anchor[:,None]&(v<ref)&~b
        prev=bef.any(1);now=aft.any(1);saved=prev&~now;added=~prev&now
        allfixed=saved&~(bef&~b).any(1)
        onlydelay=saved&~(bef&b).any(1)
        mixed=saved&~allfixed&~onlydelay
        assert saved.sum()==allfixed.sum()+onlydelay.sum()+mixed.sum()
        assert ((v>=ref)|~(bef&~b&~aft)).all()
        assert prev.sum()-now.sum()==saved.sum()-added.sum()
        out+=['','## '+title,'',
        f'{len(anchor):,} 张原画，共同参照答对 {anchor.sum():,} 张。至少一个编辑提前错从 {prev.sum()} 张（{prev.sum()/anchor.sum():.2%}）降至 {now.sum()} 张（{now.sum()/anchor.sum():.2%}），配对差 {interval(now[anchor],prev[anchor])} 个百分点。','',
        '|原画变化|张数|','|---|---:|',f'|消除全部提前错|{saved.sum()}|',f'|其中原提前错版本全部改对|{allfixed.sum()}|',f'|其中全部仍答错，只有时间改变|{onlydelay.sum()}|',f'|其中部分改对，部分推迟|{mixed.sum()}|',f'|新增至少一个提前错|{added.sum()}|',f'|两种策略都有提前错|{(prev&now).sum()}|','',
        f'按编辑版本统计，消失的 {(bef&~aft).sum():,} 次提前错中，{(bef&b).sum():,} 次改对，{(bef&~b&~aft).sum():,} 次仅延迟。另新增 {(~bef&aft).sum():,} 次提前错。','',
        '|相对普通等待|编辑次数|答错变答对|答对变答错|笔数变化合计|','|---|---:|---:|---:|---:|']
        for txt,mask in [('更早',v<u),('不变',v==u),('更晚',v>u),('全部',np.ones_like(a))]:
            out.append(f'|{txt}|{mask.sum():,}|{(mask&~a&b).sum():,}|{(mask&a&~b).sum():,}|{(v-u)[mask].sum():+,}|')
        out+=['',f'每个版本平均笔数 {u.mean():.4f} 到 {v.mean():.4f}，平均准确率 {a.mean():.3%} 到 {b.mean():.3%}。按原画配对的准确率差 {interval(b.mean(1),a.mean(1))} 个百分点。','',
              '下面只统计截至第 k 笔已交卷的编辑。漏掉的正确答案指该版本本可在末笔答对，实际已经答错。分母是截至该笔已交卷的编辑版本，各策略选择的画可能不同，不表示因果效应。','',
              '|截至第几笔|普通等待已交卷|其中漏掉正确答案|加风险已交卷|其中漏掉正确答案|','|---|---:|---:|---:|---:|']
        full=z['quarter_full'][:,1:]==y
        for k in (1,2,3,5,9999):
            line=f"|{k if k<9999 else '全部'}|"
            for times,hit in [(u,a),(v,b)]:
                keep=times<=k;lost=full&~hit&keep
                line+=f' {keep.sum():,}|{lost.sum():,} ({lost.sum()/keep.sum():.2%})|'
            out.append(line)
        if tag!='validation':
            out+=['','每类取符合条件的第一条记录，类别为课程整数编号。','']
            for text,mask in [('纠错',allfixed[:,None]&bef),('仍错但不再早',onlydelay[:,None]&bef),('新增提前错',added[:,None]&aft)]:
                rows,cols=np.where(mask)
                if len(rows):
                    i,j=rows[0],cols[0]
                    out.append(f"- {text}，画 {z['ids'][i,0]} 编辑 {j+1}，真值 {y[i,j]}，参照第 {ref[i,0]} 笔。普通等待第 {u[i,j]} 笔答 {p[i,j]}，加风险第 {v[i,j]} 笔答 {q[i,j]}。")
    out+=['','末笔漏答指标参考 [Ringel 等，ICML 2024](https://proceedings.mlr.press/v235/ringel24a.html) 的累计停止时间准确率差距。这里只做描述性审计，未实施论文的风险控制检验，没有给出理论保证。']
    put(DOC/'提前错去向.md','\n'.join(out)+'\n')
if __name__=='__main__':run()
