"""Audit the risk transfer study on the PC."""
from price44_sync import *
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'proxy44')
    data,f,r=audit('proxy44')
    for tag,d in data.items():
        with np.load(O/'price44'/(tag+'.npz')) as z:
            for k,name in [('2','mid'),('3','dear'),('5','cheap')]:
                for who,what in [('prior','risk3'),('paired','risk'+k),('fake','fake'+k),('plain','none')]:
                    assert np.array_equal(d[k+'_'+who]['t'].ravel(),z[f'{k}_{name}_{what}_t'])
    lines=['# 训练停止策略时，真的需要看改过的画吗？','',
      '同一坐标与图像组合，只改变停止。沿用上一个实验验证选中的等待价格，两笔档 0.075、三笔档 0.15、五笔档 0.025。三种初始化的分数求均值。三档都按各自固定上限的实际平均笔数校准。','',
      '- paired 使用改图训练并预测相对该预算下的原画是否更早且错。clean 把每一份改图替换为自己的原图，按原图当前答错但以后会答对制作监督。同样的 6,900 张训练原画、每张 8 个位置、同样顺序、种子、训练步数，原图重复不会增加独立信息。','- prior 统一用三笔风险模型，mass 按新旧正例总数之比缩放。fake 在真类、笔次和当前已错相同的前缀中打乱标签。plain 不加风险。','- cleanrate 与 editrate 用预测的当前错误概率乘以一张按笔次查的表，前者只用原图训练的错误预测，后者取三笔改图模型的错误预测。表是干净训练画在该笔尚有后续时，参照策略会继续等待且最终答对的比例。只查已看笔次，不用真实总长。','- pace 对齐相同档位 paired 在干净校准集逐笔交卷人数，不参与选择。在干净校准成本差小于 0.005 笔、干净和编辑验证准确率各落后不超过 0.25 点、编辑多看不超过 0.02 笔的候选中，优先选九版全对数最多者。','',
      '## 原图训练参照与验证选型','',
      '档位|改图正例|原图正例（含重复）|笔次 1 至 5 的查表值 %|验证选中','---|---|---|---|---']
    for k,info in f['meta'].items():
        assert f['choices'][k]==max(f['eligible'][k],key=lambda a:(data['validation'][a]['robust'].sum(),data['validation'][a]['edited'].mean()))
        lines.append(f"{k}|{info['paired']}|{info['nonzero']}|"+' / '.join(f'{100*v:.1f}' for v in info['rate'][1:6])+f"|{f['choices'][k]}")
    lines+=['','## 测试集原图','',
      '方法|验证九版全对数|测试准确率 %|平均笔数|相对 paired 的百分点差','---|---|---|---|---']
    for k in f['calibration']:
        if k.endswith('_pace'):continue
        row=data['clean'][k];base=data['clean'][k[0]+'_paired']
        lines.append(f"{k}|{data['validation'][k]['robust'].sum()}|{pct(row['hit'])}|{row['steps'].mean():.5f}|{interval(row['hit'],base['hit'])}")
    lines+=['','首笔最多改八个连续点，每幅包含原画和八个版本。同一批原画与编辑用于所有方法。九版全对按所有原画计，提前错指至少一个编辑让策略更早且答错，单列按自身原图答对者计。差值只在双方原图都对者上计算提前错，并另列其中双方原图交卷时刻相同的结果。按原画配对，变化为百分点与近似 95% 区间，未校正多重比较。同一测试画已多次使用。']
    for tag,title in [('third','第三组 ±8'),('second','第二组 ±8'),('4','±4'),('12','±12')]:
        d=data[tag]
        ks=[k for k in f['calibration'] if not k.endswith('_pace')]
        lines+=['','## '+title,'']+describe(d,ks)+['','比较|九版全对差|改图准确率差|共同答对数|提前错差|编辑后笔数差|同时交卷数|同时交卷的提前错差','---|---|---|---|---|---|---|---']
        for k in ('5','3','2'):
            for suffix in ('','_pace'):
                for ctrl in ['clean','mass','fake','cleanrate','editrate','plain']:
                    if k=='3' and ctrl=='mass':continue
                    lines.append(pair(d,k+'_paired'+suffix,k+'_'+ctrl+suffix))
    lines+=['','## 正反例','',
      '第三组、五笔档、原图同时交卷且都正确。取文件顺序中各方向前三个改前同时判断正确、改后只有一方更早且错而另一方正确的案例。类别从零编号。','',
      '原画 ID|类别|原图笔数|编辑编号|paired 编辑笔数和回答|clean 编辑笔数和回答','---|---|---|---|---|---']
    a=data['third']['5_paired'];b=data['third']['5_clean']
    for x,y in [(a,b),(b,a)]:
        ok=x['bad']&(y['p'][:,1:]==y['y'][:,None])
        for i in np.flatnonzero(x['hit']&y['hit']&(x['steps']==y['steps'])&ok.any(1))[:3]:
            j=1+np.flatnonzero(ok[i])[0]
            lines.append(f"{x['ids'][i]}|{x['y'][i]}|{x['steps'][i]}|{j}|{a['t'][i,j]} 笔答 {a['p'][i,j]}|{b['t'][i,j]} 笔答 {b['p'][i,j]}")
    lines+=['',f"两个 CPU 线程训练与验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。"]
    put(R/'原图与改图训练.md','\n'.join(lines)+'\n')
    print('verified',f['choices'])
if __name__=='__main__':main()
