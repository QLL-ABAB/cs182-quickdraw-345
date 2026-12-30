"""End expert swap at the exact same requests. Diagnostic only."""
from audit32 import O,read,put,np,interval
D=O/'eof47'
def table(split):
    tag='cal' if split=='val' else 'test'
    e=dict(np.load(D/(tag+'_audit.npz')))
    def align(path,which):
        with np.load(O/path) as z:
            order=z['ids'].argsort();ix=order[np.searchsorted(z['ids'][order],e['ids'])]
            for k in ('ids','n','y'):assert np.array_equal(z[k][ix],e[k])
            return which(z)[ix]
    out={}
    out['单坐标网络']=align('path45/iid/'+split+'.npz',lambda z:z['top'][z['n'].cumsum()-1,0])
    out['六路图像投票']=align('committee44/'+split+'.npz',lambda z:z['stable'][z['n'].cumsum()-1])
    out['原 23 路']=align('increment40/'+split+'.npz',lambda z:z['rank'][:,0])
    out['23 路加差分']=align('finish46/'+split+'_out.npz',lambda z:z['base'])
    out['transfer']=align('external47/replay_'+split+'.npz',lambda z:z['old'][:,0])
    out['plus']=e['expert']
    rows={}
    for k in ('future_2','future_3','future_5','fixed_3','ratio_3'):
        y=e['y'][:,None];base=e[k+'_base'];ask=e[k+'_ask']
        assert (e[k+'_t'][ask]==np.broadcast_to(e['n'][:,None],base.shape)[ask]).all()
        arr={'原答案':base}
        for name,p in out.items():arr[name]=np.where(ask,p[:,None],base)
        rows[k]={}
        for name,p in arr.items():
            hit=p==y
            assert np.array_equal(p[~ask],base[~ask])
            rows[k][name]=dict(score=hit.mean(1),eligible=hit[ask].mean(),calls=ask.mean(),steps=e[k+'_t'].mean())
    return rows
def main():
    v=table('val');t=table('test')
    rows=['# 请求落空后的增益来自哪里？','',
      '在同一逐笔分类器、同一组下一笔请求和相同交卷时刻下，只改变收到结束通知后采用哪个模型。原答案不依赖通知。其他方案在未收到结束通知时输出原答案。额外模型带来计算开销，专家间存在共享，没有直接按目录数估算延迟。此表是事后拆分，不据此重选模型。','',
      '规则|结束后采用|验证 %|全部测试 %|仅请求落空样本 %|占比 %|已看笔数|较原答案差（点）|plus 减此项（点）','---|---|---|---|---|---|---|---|---']
    for key,tab in t.items():
        for k,x in tab.items():
            rows.append(f"{key}|{k}|{100*v[key][k]['score'].mean():.4f}|{100*x['score'].mean():.4f}|{100*x['eligible']:.3f}|{100*x['calls']:.3f}|{x['steps']:.5f}|{interval(x['score'],tab['原答案']['score'])}|{interval(tab['plus']['score'],x['score'])}")
    rows+=['','按原画配对，三种初始化先逐画平均，固定三笔仅一次。单坐标网络是从零训练的 cons32/focus，六路图像为含通用图像预训练的 ResNet-50。完整图模型不能用于尚有下一笔时的自主作答。']
    put(O/'round47'/'请求落空后换哪个模型.md','\n'.join(rows)+'\n')
    print('\n'.join(a for a in rows if a.startswith('future_3|')))
if __name__=='__main__':main()