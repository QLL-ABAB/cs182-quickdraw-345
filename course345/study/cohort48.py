"""Use the saved original request, never the actual length, to access a terminal expert."""
from audit32 import O,read,digest,put,interval,np
R=O/'round48'
def main():
    rows=['# 三笔档的净损失集中在哪里？','',
      '旧 25 路等待模型与每次请求完全固定。分别用原分类组合和新 39 路逐笔分类器作答。两者都不输入未来笔画。根据上一轮已核准的请求记录，事后拆开主动交卷和请求下一笔却没有下一笔。主动交卷即使恰在末笔，也不能访问终图模型。','',
      '计数是三次等待初始化的决策总和，同一张原画最多出现三次。改对、改错分别指用新逐笔分类器替代旧逐笔分类器导致的变化。','',
      '划分|条件|交卷次数|原答案 %|39 路答案 %|改对|改错|净变化','---|---|---|---|---|---|---|---']
    dual=[];examples=[]
    for split in ['cal','test']:
        z=np.load(O/'vote48'/(split+'.npz'))
        u=np.load(O/'eof47'/(split+'_audit.npz'))
        with np.load(O/'eof47'/(split+'.npz')) as ref:
            assert np.array_equal(u['future_3_ask'],np.stack([ref[f'future_{s}_3'] for s in (42,73,91)],1))
        assert all(np.array_equal(z[k],u[k]) for k in ('ids','n','y'))
        n=z['n'];s=n.cumsum()-n;y=z['y'][:,None]
        t=u['future_3_t'];asked=u['future_3_ask'];end=t==n[:,None]
        j=s[:,None]+t-1;old=z['old'][j];new=z['base39'][:,0][j];a=old==y;b=new==y
        assert (asked<=end).all() and np.array_equal(old,u['future_3_base'])
        d=0
        for label,m in [('主动交卷，仍有笔画',~end),('主动交卷，恰好末笔',end&~asked),('要求继续但画已结束',asked),('所有主动交卷',~asked),('全部',np.ones_like(end))]:
            f=(~a&b&m).sum();g=(a&~b&m).sum()
            if label not in ['所有主动交卷','全部']:d+=f-g
            rows.append(f"{split}|{label}|{m.sum()}|{100*a[m].mean():.4f}|{100*b[m].mean():.4f}|{f}|{g}|{f-g:+d}")
        assert d==int(b.sum())-int(a.sum())
        for title,mask in [('无结束提示',np.zeros_like(asked)),('请求落空才用 plus',asked)]:
            f=np.where(mask,u['expert'][:,None],old);g=np.where(mask,u['expert'][:,None],new)
            if mask.any():assert np.array_equal(f,u['future_3_out'])
            h=(f==y).mean(1);k=(g==y).mean(1)
            dual.append(f"{split}|{title}|{100*h.mean():.4f}|{100*k.mean():.4f}|{interval(k,h)}|{t.mean():.5f}")
        if split=='test':
            for flag in [asked,~asked]:
                for a0,b0 in [(a,b),(b,a)]:
                    for i in np.flatnonzero((flag&a0&~b0)[:,0])[:2]:
                        flaglabel='请求落空' if asked[i,0] else '主动交卷'
                        examples.append(f"{z['ids'][i]}|{flaglabel}|{t[i,0]}|{y[i,0]}|{old[i,0]}|{new[i,0]}")
    rows+=['','## 两种在线规则都使用相同的结束处理','',
     '只在无法取得下一笔时让两组调用同一个 plus，这些样本的分类差异因此按构造归零。剩余差值反映的是主动交卷时的分类差别。不能说这证明 39 路更强。区间按原画配对，三个种子先在每张图上取平均。','',
     '划分|处理|原组合 %|新组合 %|新减旧（点）|平均笔数','---|---|---|---|---|---']+dual+['',
     '## 逐图正反例','',
     '第一种子，各方向按数据顺序取两例，编号从零开始。','',
     '原画 ID|类型|笔数|真类|原答案|新答案','---|---|---|---|---|---']+examples
    put(R/'主动交卷与请求落空.md','\n'.join(rows)+'\n')
    print('\n'.join(r for r in rows if r.startswith('test|')))
if __name__=='__main__':main()