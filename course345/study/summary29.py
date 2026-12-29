"""Build a checked comparison across classifiers and stopping policies from JSON."""
from pathlib import Path
import json,csv,argparse,hashlib,io
from fast_sync import BASE,put
ROOT=BASE/'outputs'
STAGE=ROOT/'stroke29'
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def pct(x):return f"{100*x:.2f}%"
def gap(x):return f"{100*x:+.2f}"
def main(strict=False):
    models=[]
    for name,tag in [('坐标 Transformer','transformer'),('坐标 GRU','gru'),('ResNet-18','resnet18'),
                     ('DenseNet-BC','densenet'),('ConvNeXt','convnext'),('ViT','vit')]:
        models.append((name,50,ROOT/'l40s_128_long'/tag,'results.json'))
    for name,tag in [('灰度','gray'),('笔序','order'),('增强','aug'),('集成','ensemble')]:
        for size in (32,128):
            models.append((f'小 CNN {name} {size}px',50,ROOT/'l40s_128_long'/f'small_{tag}_{size}','results50.json'))
    for key,title in [('tr','坐标 + ResNet'),('trv','坐标 + ResNet + ViT')]:
        models.append((title,50,ROOT/'fuse29_full'/key,'results.json'))
    models.append(('GRU 赋权 + CNN',16,ROOT/'hybrid29','results.json'))
    for key,title in [('tiny','Tiny 完整'),('no_shape','Tiny 去形状'),('no_location','Tiny 去位置'),
                      ('no_order','Tiny 去笔序'),('mixed','Tiny 混合前缀')]:
        models.append((title,20,STAGE/key,'results.json'))
    more=[(f'{tag} · {label}',66,ROOT/sub/key,'results.json')
          for sub,tag in [('aug29','坐标'),('aug29_fusion','融合')]
          for key,label in [('base','续训对照'),('geometry','几何与抽点'),('ink','加局部扰动')]]
    if all((p/f).exists() for _,_,p,f in more):
        models.extend(more)
    lines=['# 345 类测试汇总','',
        '仅列实际完成的测试，按方案分组。每个模型使用相同的 103,500 张测试画。每组 50 轮图像大模型从 64×64 训练 16 轮后切到 128×128。标有 128px 的小 CNN 前 16 轮为 32×32。融合不另训练分类器，轮数指组成模型的训练轮数。','',
        '|分类模型|轮数|第一笔|最多三笔|完整图|置信度停止|平均笔数|','|---|---:|---:|---:|---:|---:|---:|']
    f=io.StringIO(newline='')
    w=csv.writer(f)
    w.writerow(['分类器','轮数','停止规则','参照上限','实际平均笔数','正确张数','测试张数','第一名正确率(%)','原始记录'])
    pending=[]
    for name,epoch,folder,filename in models:
        file=folder/filename
        if not file.exists():
            pending.append(name)
            continue
        result=read(file)
        curves=result['curves']
        assert [r['k'] for r in curves]==[*range(1,16),'full']
        assert abs(curves[2]['mean']-2.566183574879227)<1e-7
        assert abs(curves[-1]['mean']-4.9430144927536235)<1e-7
        for row in curves+result['policies']:
            assert abs(row['acc']*103500-row['correct'])<1e-6
            w.writerow([name,epoch,row.get('rule','fixed'),row['k'],f"{row['mean']:.6f}",row['correct'],
                      103500,f"{row['acc']*100:.6f}",file.relative_to(ROOT).as_posix()])
        q=next(r for r in result['policies'] if r['k']==3 and r['rule']=='confidence')
        vals=[pct(curves[i]['acc']) for i in (0,2,-1)]
        lines.append('| '+' | '.join([name,str(epoch),*vals,pct(q['acc']),f"{q['mean']:.3f}"])+' |')
    if pending:lines+=['','未回传最终测试的组别为 '+'、'.join(pending)+'。']
    if strict:
        assert not pending,pending
        assert read(ROOT/'hybrid29/audit.json')['verified']
        assert (ROOT/'fuse29_full/compare.json').exists()
        assert len(read(STAGE/'comparisons.json'))==6
        assert len(read(STAGE/'weight_hashes.json'))==25
        for path,h in read(STAGE/'weight_hashes.json').items():
            assert hashlib.sha256((STAGE/path).read_bytes()).hexdigest()==h
    lines+=['','## 固定最终答题模型，改变停止依据','',
        '以最多看三笔为成本参照。各格为等待网络三次训练的测试准确率均值和实际平均笔数，模型与图画保持不变。只看自身和参考其他分数的网络使用相同输入宽度，隐藏了不允许看见的列。','',
        '|谁报答案|只用自身分数及历史|增加其他分数|再增加类别一致性|','|---|---:|---:|---:|']
    for key,name in [('point','坐标 Transformer'),('trv','三模型融合')]:
        file=STAGE/('control_'+key)/'controls.json'
        if not file.exists():
            assert not strict
            continue
        row=read(file)['3']
        vals=[]
        for arm in ['self','scores','agreement']:
            seeds=[row[s][arm] for s in ('42','73','91')]
            assert all(abs(r['acc']*103500-r['correct'])<1e-6 for r in seeds)
            vals.append(f"{pct(sum(r['acc'] for r in seeds)/3)} / {sum(r['mean'] for r in seeds)/3:.3f}")
        lines.append('| '+' | '.join([name,*vals])+' |')
    lines+=['','[同画配对及扰动结果](进度.md) · [输入、训练与口径](../../docs/stroke29.md) · [全部笔数的精确计数](对照总表.csv)',
            '', '另见[第 51 至 66 轮数据增强](../aug29/增强结果.md)。融合行的 66 轮仅指坐标模型，两个图像模型保持第 50 轮权重。']
    put(STAGE/'测试汇总.md','\n'.join(lines)+'\n')
    put(STAGE/'对照总表.csv','\ufeff'+f.getvalue())
    print(len(models)-len(pending),'verified model rows',len(pending),'pending')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--strict',action='store_true')
    main(p.parse_args().strict)
