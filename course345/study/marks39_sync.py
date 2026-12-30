"""Recompute top-two contests and validation choice from per-drawing logits."""
from sync39 import *
D=O/'marks39'
names=dict(count='仅笔数',shape='全画统计',random='全画与随机两笔',edges='全画与首末笔',end='全画与末笔')
def main():
    f,res=verified('marks39');out=['# 首末笔的画法能帮助强模型区分前两名吗？','',
        '完整图专用。用 483,000 张课程训练画分别训练五个等宽小网络。统计全画的笔数、点数、纵横比、路径长、近闭合和近直线比例等，另加单笔长度占比、方向、位置和范围。随机对照从同一张画无放回抽两笔，只有一笔时重复。输入空位填零。模型为两层各 96 个隐藏单元，使用 SiLU 激活，训练 12 轮。几何网络从零训练，原 23 路专家含通用图像预训练。','',
        '每个网络先独立做 345 类预测，再把它给原模型第二名和第一名的分数差按验证均方根缩放并截断到正负 3，加到原对数分差上。只按验证集中两类之一为真且原差距不超过 2 的二选一对数损失选权重和方案，允许为零。准确率分母为全部 103,500 张测试画。主比较另固定强度 0.10。','',
        '特征|独立分类 %|验证权重|验证组合正确|测试组合 %|改对 / 改错|对原组合差（百分点）[95%]','---|---|---|---|---|---|---']
    for tag in ('val','test'):
        with np.load(O/'rival36'/(tag+'_features.npz')) as z:d=dict(z)
        with np.load(D/(tag+'.npz')) as z:v=dict(z)
        assert np.array_equal(d['ids'],v['ids'])
        gap=np.log(d['p'][:,0].clip(1e-10))-np.log(d['p'][:,1].clip(1e-10))
        h=d['y']==d['first'];alt=d['y']==d['second']
        pool=(h|alt)&(gap<=2)&(d['p'][:,1]>0)
        if tag=='val':val=d['ids'];cnt=h.sum()
        else:
            assert not np.intersect1d(val,d['ids']).size and h.sum()==88031
            out.append(f'原组合|—|0|{cnt}|{100*h.mean():.4f}|0 / 0|—')
        fixed={};sel={};ind={}
        for k,title in names.items():
            cfg=f['cfg'][k];score=v[k];z=np.clip(score/cfg['norm'],-3,3)
            ind[k]=v[k+'_top']==d['y']
            if tag=='val':
                assert abs(np.sqrt(np.mean(score[pool]**2))-cfg['norm'])<1e-6
                losses=[float(np.logaddexp(0,np.where(h[pool],w*z[pool]-gap[pool],gap[pool]-w*z[pool])).mean()) for w in f['grid']]
                assert np.allclose(cfg['loss'],losses) and cfg['w']==f['grid'][np.argmin(losses)]
            pred=lambda w:np.where((w*z>gap)&(d['p'][:,1]>0),alt,h)
            fixed[k]=pred(.10);p=sel[k]=pred(cfg['w'])
            ref=cfg if tag=='val' else res['stats'][k]
            assert (p.sum(),fixed[k].sum(),ind[k].sum())==(ref['count'],ref['fixed'],ref['standalone'])
            if tag=='test':out.append(f"{title}|{100*ind[k].mean():.3f}|{cfg['w']}|{cfg['count']}|{100*p.mean():.4f}|{(p&~h).sum()} / {(h&~p).sum()}|{interval(p,h)}")
    assert f['winner']==min(names,key=lambda k:min(f['cfg'][k]['loss']))
    out+=['',f"验证选中「{names[f['winner']]}」，测试净变化 {int(sel[f['winner']].sum())-int(h.sum()):+d} 张。首末笔相对随机两笔，独立分类差 {interval(ind['edges'],ind['random'])} 个百分点，与原模型合用、固定强度 0.10 时差 {interval(fixed['edges'],fixed['random'])} 个百分点。", '',
         f"提取训练验证特征并训练 {f['seconds']:.1f} 秒，测试 {res['seconds']:.1f} 秒。不含原模型成本。"]
    put(O/'round39'/'首末笔.md','\n'.join(out)+'\n');print('marks verified',len(h))
if __name__=='__main__':main()
