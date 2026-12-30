from fetch45 import fetch,O,REMOTE,digest,read,np,sys,Path
from audit32 import put,interval
D=O/'path46';R=O/'round46';R.mkdir(exist_ok=True,parents=True)
ARMS=['iid','grouped','mix','short','long']
def sync(l):
    base='cd '+REMOTE+'/runs/path46 && '
    fn=l.run_remote(base+'ls -1',timeout=50).split()
    files=['plan.json','verified.json','check.log','iid_cal.npz','iid_iid.npz','iid_cluster.npz']
    files+=list(set(['frozen.json','results.json'])&set(fn))
    for k in ARMS:
        if k+'_checked.json' not in fn:continue
        files.append(k+'_checked.json')
        if k!='iid':files.append(k+'.json')
        files.extend([k+'_'+j+'.npz' for j in ('cal','test','iid','cluster')])
    fetch(l,'path46',D,sorted(set(files)))
    put(D/'queue.log',l.run_remote(base+'tail -n 50 queue.log',timeout=50))
def get(arm,tag):
    z=dict(np.load(D/(arm+'_'+tag+'.npz')))
    n,y,l=z['n'],z['y'],z['latest'];start=n.cumsum()-n
    if tag in ['iid','cluster']:
        g=9
        with np.load(O/'order44'/(tag+'.npz')) as ref:
            for name in ('ids','n','y'):assert np.array_equal(z[name],ref[name])
            if arm=='iid':
                for name in ['latest']+[f'{k}_{r}_t' for k in [2,3,5] for r in ['paired','plain']]:
                    assert np.array_equal(z[name],ref[name])
    else:
        g=1
        if tag=='test':
            with np.load(O/'path45'/arm/'test.npz') as ref:
                for name in ('ids','n','y'):assert np.array_equal(z[name],ref[name])
                assert np.array_equal(z['solo'],ref['top'][:,0])
    assert (z['ids'].reshape(-1,g)==z['ids'][::g,None]).all() and np.unique(z['ids']).size==len(n)//g
    rows={}
    for key in ['full','fixed3','solo3','soloFull']+[k[:-2] for k in z if k.endswith('_t')]:
        t=n if key in ('full','soloFull') else np.minimum(n,3) if key in ('fixed3','solo3') else z[key+'_t']
        assert ((t>0)&(t<=n)).all()
        p=z['solo'] if key.startswith('solo') else l
        ok=(p[start+t-1]==y).reshape(-1,g);t=t.reshape(-1,g)
        d=dict(hit=ok[:,0],cost=t[:,0])
        if g==9:d.update(edit=ok[:,1:].mean(1),spent=t[:,1:].mean(1),robust=ok.all(1),early=(~ok[:,1:]&(t[:,1:]<t[:,:1])).any(1))
        rows[key]=d
    return rows
def main():
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        sync(l40s_exec)
    assert digest(Path(__file__).with_name('path46.py'))==read(D/'plan.json')['script']
    got=[k for k in ARMS if (D/(k+'_checked.json')).exists()]
    for k in got:
        for file,val in read(D/(k+'_checked.json'))['files'].items():assert digest(D/file)==val
    get('iid','cal')
    data={tag:{k:get(k,tag) for k in sorted(set(['iid']+got))} for tag in ('iid','cluster')}
    print('baseline replay verified. New pipeline complete:',got)
    if not got:return
    lines=['# 换掉坐标分类器后，同一等待规则还能起作用吗？','',
      '仅替换坐标网络，保留图像 ResNet-18、75∶25 融合及已学的等待和风险模型。默认用每组 24,150 张干净校准画重定阈值。reference 使用原阈值，plain 为普通等待，paired 同时预测提前错误风险。solo 是坐标网络单独识别。以下测试不用于选模型。','',
      '## 干净测试集','',
      '训练组|规则|准确率 %|笔数|相对随机组（百分点）','---|---|---|---|---']
    clean={k:get(k,'test') for k in got}
    for k in got:
        for key,row in clean[k].items():
            lines.append(f"{k}|{key}|{100*row['hit'].mean():.3f}|{row['cost'].mean():.5f}|{interval(row['hit'],clean['iid'][key]['hit'])}")
    for tag,tab in data.items():
        lines+=['','## '+tag,'','第四组原画，各图八次首笔编辑。提前错为八次中至少一次比原画更早且答错。只在原画共同答对者中比较。区间按原画配对。','',
        '比较|规则|编辑准确率差（点）|编辑笔数差|九版全对差（点）|共同正确|提前错差（点）','---|---|---|---|---|---|---']
        for a,b in [('short','long')]+[(k,'iid') for k in got if k!='iid']:
            if a not in got or b not in got:continue
            for key,x in tab[a].items():
                y=tab[b][key];keep=x['hit']&y['hit']
                lines.append(f"{a} 减 {b}|{key}|{interval(x['edit'],y['edit'])}|{(x['spent']-y['spent']).mean():+.4f}|{interval(x['robust'],y['robust'])}|{keep.sum()}|{interval(x['early'][keep],y['early'][keep])}")
    put(R/'重新训练后的第四组回放.md','\n'.join(lines)+'\n')
if __name__=='__main__':main()
