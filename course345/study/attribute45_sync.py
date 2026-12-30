from fetch45 import fetch,O,np,Path,sys,read,digest
D=O/'attribute45'
def ci(x):
    x=x.reshape(-1,8).mean(1)*100
    a=x.mean();d=1.96*x.std(ddof=1)/np.sqrt(len(x))
    return f'{a:+.2f} [{a-d:+.2f}, {a+d:+.2f}]'
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec as l
        fetch(l,'attribute45',D,['data.npz','verified.json','train.log'])
    info=read(D/'verified.json')
    assert info['sha']==digest(D/'data.npz') and info['script']==digest(Path(__file__).with_name('attribute45.py'))
    data=dict(np.load(D/'data.npz'))
    n=data['n'];y=data['y'];ids=data['ids']
    assert len(n)==93150 and np.unique(ids).size==10350 and (ids.reshape(-1,9)==ids[::9,None]).all()
    start=np.cumsum(n)-n
    for key,tag in [('00','iid'),('11','cluster')]:
        with np.load(O/'order44'/(tag+'.npz')) as z:
            for item in ['ids','n','y']:assert np.array_equal(z[item],data[item])
            assert np.array_equal(z['latest'],data[key])
            for k in '235':assert np.array_equal(z[k+'_paired_t'],data[key+k])
    def hit(model,t):
        assert (t>=1).all() and (t<=n).all()
        return (data[model][start+t-1]==y).reshape(-1,9)[:,1:].astype(float)
    def split(a,b,c,d):
        s=((c-a)+(d-b))/2
        return ci(s)+'|'+ci(d-a-s)
    rows=['# 同样的位移，哪个模型更在意排列？','',
      '第四组 10,350 张原画，每张 8 对首笔扰动。以下均为方向聚集减随机排列，正值表示聚集后更准。逐图先平均八对差值再计算均值和近似 95% 区间，单位为百分点。此分析在观察第四组结果后提出，只解释这组现象。','',
      '## 分别使用单个专家','',
      '观察方式|模型|随机 %|聚集 %|差值','---|---|---|---|---']
    for label,t in [('最多三笔',np.minimum(n,3)),('完整图',n)]:
        for name,model in [('坐标 Transformer','coord'),('图像 ResNet-18','raster')]:
            a,b=[hit(model+i,t) for i in '01']
            rows.append(f'{label}|{name}|{a.mean()*100:.3f}|{b.mean()*100:.3f}|{ci(b-a)}')
    rows+=['','## 两个专家合用时','',
      '每个专家保留前五类，坐标占 75%，图像占 25%。只交换一个专家的逐笔预测，重算分类和停止时间。先换坐标和先换图像各计算一次，取两种顺序下的平均增量。再把同一总变化按分类与停笔时间分解。两套分解各自加总为总差值，不能四列相加。','',
      '方式|准确率总差|换坐标|换图像|仅换答案序列|仅换停笔时间|实际笔数差','---|---|---|---|---|---|---']
    for key,label in [('fixed','最多三笔'),('full','完整图'),('2','两笔档'),('3','三笔档'),('5','五笔档')]:
        def t(m):
            if key=='fixed':return np.minimum(n,3)
            if key=='full':return n
            return data[m+key]
        a,b,c,d=[hit(m,t(m)) for m in ('00','01','10','11')]
        x,z=t('00'),t('11')
        shift=(z-x).reshape(-1,9)[:,1:].mean()
        rows.append(f"{label}|{ci(d-a)}|{split(a,b,c,d)}|{split(a,hit('00',z),hit('11',x),d)}|{shift:+.4f}")
    rows+=['','各档沿用冻结的等待价值与提前误判风险策略。交换后的中间组合混用两种输入，仅用于离线诊断，实际部署不会拿到另一版本。区间未做多重比较校正。',f"CPU 回放耗时 {info['seconds']:.1f} 秒。"]
    (O/'round45'/'位移顺序与两个专家.md').write_text('\n'.join(rows)+'\n',encoding='utf8')
    print('\n'.join(x for x in rows if '|' in x and not x.startswith('---')))
if __name__=='__main__':main()