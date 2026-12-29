"""Create a matched checkpoint summary from downloaded same-split counts."""
import csv,json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'outputs'/'l40s_128_long'
labels={'gray':'原灰度 CNN','order':'原笔序 CNN','aug':'原增强 CNN','resnet18':'ResNet-18',
        'densenet':'DenseNet-BC','convnext':'ConvNeXt','vit':'ViT','gru':'GRU','transformer':'Transformer'}

def small_tests():
    with (root.parent/'curves.csv').open(encoding='utf-8-sig') as f:
        original={(r['tag'],r['k']):r for r in csv.DictReader(f)}
    rows=[]
    for epoch in (20,50):
        for side in (32,128):
            for tag in ('gray','order','aug','ensemble'):
                path=root/f'small_{tag}_{side}'/f'results{epoch}.json'
                if not path.exists():continue
                result=json.loads(path.read_text(encoding='utf8'))
                assert (result['name'],result['epoch'],result['side'])==(tag,epoch,side)
                for r in result['curves']:
                    k=str(r['k'])
                    ref=original[tag,k]
                    assert r['total']==103500 and abs(float(ref['mean'])-r['mean'])<1e-7
                    assert abs(r['acc']*r['total']-r['correct'])<1e-6
                    delta=r['correct']-int(ref['correct'])
                    rows.append([labels.get(tag,'三者集成'),32,16,side,epoch,
                        '完整图' if k=='full' else k,r['total'],f"{r['mean']:.4f}",
                        f"{float(ref['acc'])*100:.4f}",f"{r['acc']*100:.4f}",
                        f"{delta*100/r['total']:+.4f}",delta])
    if rows:
        tmp=root/'小模型测试.tmp'
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['模型','基准尺寸','基准轮数','新尺寸','新轮数','最多笔数','测试原图数','实际平均笔数','基准准确率(%)','新准确率(%)','差(百分点)','净多答对'])
            w.writerows(rows)
        tmp.replace(root/'小模型测试.csv')

def export():
    small_tests()
    rows=[]
    for f in sorted(root.glob('*/pairs*.json')):
        name=f.parent.name
        if name.startswith('small_'):
            m=name.split('_')[1]
            size=ref='32'
        else:
            m=name.split('_')[0]
            ref='坐标' if m in ('transformer','gru') else '64'
            size='128' if name==m and ref=='64' else ref
        record=json.loads(f.read_text(encoding='utf8'))
        k=int(f.stem[5:])
        for comp,baseline in [('vs16',record.get('vs16',record)),('vs64',record.get('vs64'))]:
            if not baseline:continue
            for metric in ['full','k3']:
                q=baseline[metric]
                assert q['n']==103500
                assert abs((q['new']-q['old'])*q['n']-q['gained']+q['lost'])<1e-6
                rows.append([labels[m],ref,16 if comp=='vs16' else k,size,k,
                             '完整图' if metric=='full' else '最多三笔',q['n'],
                             *[f"{100*q[t]:.4f}" for t in ('old','new','delta','lo','hi')],
                             q['gained'],q['lost'],q['gained']-q['lost']])
    tmp=root/'同图配对.tmp'
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['模型','基准尺寸','基准轮数','新尺寸','新轮数','输入进度','验证原图数','基准准确率(%)','新准确率(%)','差(百分点)','95%下界(百分点)','95%上界(百分点)','错变对','对变错','净多答对'])
        w.writerows(rows)
    tmp.replace(root/'同图配对.csv')
    print(len(rows),'verified rows')
if __name__=='__main__':export()

