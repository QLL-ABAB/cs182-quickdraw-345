"""Recompute every decision index. Same clean stopping time is an additional diagnostic."""
from joint42_sync import *
R=O/'round44'
def pair(d,k,ref):
    x,y=d[k],d[ref]
    common=x['hit']&y['hit']&(x['steps']==y['steps'])
    return diff(d,k,ref)+f"|{common.sum()}|{interval(x['early'][common],y['early'][common])}"
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec,'price44')
    data,f,r=audit('price44')
    for tag,d in data.items():
        with np.load(O/'joint42'/(tag+'.npz')) as z:
            for k,prior in [('3_one_none','one'),('3_one_risk3','one_harm'),('3_one_fake3','one_shuffle'),('3_mid_none','future'),('3_mid_risk3','future_harm')]:
                assert np.array_equal(z[prior+'_t'],d[k]['t'].ravel())
    cs=data['calibration'];vs=data['validation'];te=data['clean'];choices=f['choices']
    meta=f['meta'];risk=meta['risks']
    lines=['# 等待成本改变，提前错的定义也要跟着变吗？','',
    '本轮固定两个从零训练的识别模型。坐标 Transformer 占 75%，ResNet-18 占 25%，每一笔的类别对所有策略完全相同。只有交卷时间能变。训练、验证、测试均使用课程画。结果不能直接推到 25 路在线模型。','',
    '用验证集内互不相交的 69,000 张画训练等待模型，6,900 张制作风险训练对，24,150 张设定阈值，3,450 张验证抗扰效果。按原画分组，三种初始化先平均分数再停止。阈值按固定上限对应的实际平均笔数校准。终笔必须作答。','',
    '- one 估计再等一笔的正确率变化。cheap、mid、dear 在另一半训练画上学会交卷，再给本半画模拟多等一笔及之后可能的继续观察。监督是交卷正误变化减去第一笔以后每多看一笔的费用，分别用 0.025、0.075、0.15。部署只看当前与过去的预测。','- none 不加风险。risk 后的数字表示制作风险标签时模拟的预算。原画在该档会答对，改图此时若交卷会更早且答错，标记为风险。每个风险网络同时学习当前是否答错。将等待收益与风险相加，超过阈值就再等。fake 只在同类、同笔次、当前已错的训练前缀内随机打乱风险监督。','- pace 是附加对照。把每一笔在干净校准集尚未交卷的人数尽量对齐 one 加 risk3，校准到第 12 笔，之后回退到单阈值。它不参与选型。每幅图部署时不读取其他人的状态。','',
    '训练标签参照|原图平均笔数|原图答对数 / 6,900|提前错正例数|在当前错误中占比','---|---|---|---|---']
    for k,v in risk.items():
        lines.append(f"{k} 笔档|{v['steps']:.4f}|{v['correct']}|{v['positives']}|{100*v['positives']/meta['errors']:.2f}%")
    lines+=['','候选需满足干净校准笔数误差小于 0.005。相对同档 one 加 risk3，干净校准准确率与编辑验证准确率各最多下降 0.25 点，编辑后多看不超过 0.02 笔。在合格组中优先选原图和八个编辑全对的原画数量，平局再看编辑准确率。主比较预先定为五笔档 cheap 下的 risk5 相对 risk3、fake5，以及相对 mid 加 risk5。','',
         '## 干净原画与验证选择','',
         '方案|验证干净 %|验证九版全对数|干净测试 %|平均笔数|相对同档 one 加 risk3 的准确率差（百分点）','---|---|---|---|---|---']
    for k in ['2','3','5']:
        ref=k+'_one_risk3'
        allowed=f['eligible'][k]
        assert choices[k]==max(allowed,key=lambda a:(vs[a]['robust'].sum(),vs[a]['edited'].mean()))
        with np.load(O/'price44/clean.npz') as z:
            fixed=np.minimum(z['n'],int(k));ok=z['latest'][z['n'].cumsum()-z['n']+fixed-1]==z['y']
            lines.append(f"固定 {k} 笔|—|—|{pct(ok)}|{fixed.mean():.5f}|—")
        for key in f['calibration']:
            if not key.startswith(k+'_') or key.endswith('_pace'):continue
            t=te[key];mark='（选中）' if choices[k]==key else '（未入围）' if key not in allowed else ''
            lines.append(f"{key}{mark}|{pct(cs[key]['hit'])}|{vs[key]['robust'].sum()}|{pct(t['hit'])}|{t['steps'].mean():.5f}|{interval(t['hit'],te[ref]['hit'])}")
    lines+=['',f"完整图准确率 {pct(te['full']['hit'])}%，平均 {te['full']['steps'].mean():.5f} 笔。",'',
      '每个原画固定八个首笔编辑，每次改最多八个连续点。相同原画、编辑、答案顺序逐项复核。每组 10,350 张，正负 8 的两组互不重叠，正负 4 与 12 采用同一批图。九版全对以全部原画为分母。提前错指至少一次改动导致更早且答错。单列以自身原图正确为分母，配对差只看双方原图都正确，另查双方原图还同时交卷的子集。均按原画配对，差为百分点及近似 95% 区间，未做多重校正。编辑后的平均成本以实测为准。']
    pairs=[(choices[k],k+'_one_risk3') for k in choices]
    pairs += [('5_cheap_risk5','5_cheap_risk3'),('5_cheap_risk5','5_cheap_fake5'),('5_cheap_risk5','5_mid_risk5'),('5_cheap_risk5','5_cheap_none'),('2_mid_risk2','2_mid_fake2'),('2_mid_risk2','2_mid_risk3'),('3_dear_risk3','3_dear_fake3')]
    pairs=list(dict.fromkeys((a,b) for a,b in pairs if a!=b))
    for tag,title in [('third','第三组 ±8'),('second','第二组 ±8'),('4','±4'),('12','±12')]:
        d=data[tag]
        lines+=['','## '+title,'']+describe(d,list(dict.fromkeys(k for pp in pairs for k in pp)))+['','比较|九版全对差|改图准确率差|共同答对数|提前错差|编辑后笔数差|同时交卷数|同时交卷的提前错差','---|---|---|---|---|---|---|---']
        for suffix in ('','_pace'):
            for a,b in pairs:lines.append(pair(d,a+suffix,b+suffix))
    lines+=['','## 反例','',
    '第三组按文件顺序，双方原图答对且同一笔交卷，编辑后一个提前答错，一个答对。类别从零开始。','',
    '原画 ID|真类|原图交卷|编辑编号|risk5 笔数与回答|risk3 笔数与回答','---|---|---|---|---|---']
    a=data['third']['5_cheap_risk5'];b=data['third']['5_cheap_risk3']
    for x,y in [(a,b),(b,a)]:
        ok=x['bad']&(y['p'][:,1:]==y['y'][:,None])
        for i in np.flatnonzero(x['hit']&y['hit']&(x['steps']==y['steps'])&ok.any(1))[:3]:
            j=1+np.flatnonzero(ok[i])[0]
            lines.append(f"{x['ids'][i]}|{x['y'][i]}|{x['steps'][i]}|{j}|{a['t'][i,j]} 笔答 {a['p'][i,j]}|{b['t'][i,j]} 笔答 {b['p'][i,j]}")
    lines+=['',f"复用 L40S 主机两路逐笔预测，两个 CPU 线程，模型训练和验证 {f['seconds']:.1f} 秒，测试 {r['seconds']:.1f} 秒。所有逐图记录已回传并独立核算。"]
    put(R/'等待成本与风险标签.md','\n'.join(lines)+'\n')
    print('verified',choices)
if __name__=='__main__':main()
