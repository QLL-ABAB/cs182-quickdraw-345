"""Sync and audit the complete-drawing specialist dropout comparison."""
import json,sys,hashlib,base64
from pathlib import Path
from audit32 import O,REMOTE,put,read,digest,interval,np
D=O/'pairdrop33'
def collect(l):
    hashes={p.relative_to(D).as_posix():digest(p) for p in D.rglob('*') if p.is_file()}
    cmd="""from pathlib import Path
import json,hashlib,base64
data={}
for p in Path('.').rglob('*'):
    if p.name not in ['train.log','model.pt','decisions.npz','results.json','frozen.json']:continue
    b=p.read_bytes(); h=hashlib.sha256(b).hexdigest()
    if KNOWN.get(str(p))!=h:data[str(p)]=[h,base64.b64encode(b).decode()]
print(json.dumps(data))""".replace('KNOWN',repr(hashes))
    raw=l.run_remote("cd "+REMOTE+"/runs/pairdrop33 && /root/miniconda3/envs/sim311/bin/python - <<'PY'\n"+cmd+"\nPY",timeout=150)
    for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
        dest=D/f; assert D.resolve() in dest.resolve().parents
        payload=base64.b64decode(b);assert hashlib.sha256(payload).hexdigest()==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.incoming');tmp.write_bytes(payload);tmp.replace(dest)
        hashes[f]=h
    put(D/'manifest.json',json.dumps({f:h for f,h in hashes.items() if f!='manifest.json'},indent=2))
def report():
    out=['# 同时遮住容易犯相同错误的两路预测，有帮助吗？','',
        '冻结图像与坐标分类器，只重新训练完整图的融合网络。训练阶段，一半概率同时遮住两路的当前与前一步分数。随机配对与同错配对让每一路被遮住的概率相等，推理时全部可见。只对完整图使用，不能据此推断逐笔识别表现。','',
        '借鉴 [ModDrop](https://arxiv.org/abs/1501.00102) 的随机缺失训练。这里用 69,000 张融合训练画上两路同时猜成相同错类的次数，除以两路各自错误次数的几何平均数，优先配对相似的两路，末三路循环配对。其余 34,500 张验证画选择轮次和配置。三个种子平均，每次最多 22 轮。混合指与已固定的历史融合网络等权平均。各组均使用相同的 103,500 张测试画。','',
        '首要比较为混合后同错配对减随机配对。区间为按原图配对的近似 95% 区间，单位为百分点。复用的课程测试集只用于复核冻结的比较。']
    for name in ['mgray32','mgroup32']:
        f=D/name;fr=read(f/'frozen.json');res=read(f/'results.json')
        assert digest(f/'model.pt')==fr['sha256']
        v=fr['validation'];sel=fr['selected']
        assert sel==max(v,key=v.get)==res['selected']
        m=len(fr['sources']);p=np.array(fr['partners']);i=np.arange(m)
        assert np.array_equal(np.sort(p),i) and (p!=i).all()
        sim=np.asarray(fr['similarities'])
        old=O/'expert31'/name
        with np.load(old/'decisions.npz') as prior,np.load(f/'decisions.npz') as z:
            for k in ('y','ids'):assert np.array_equal(prior[k],z[k])
            y=z['y'];assert len(np.unique(z['ids']))==len(y)==103500
            assert np.array_equal(prior[read(old/'frozen.json')['selected']],z['prior'])
            assert np.array_equal(z['mix_none'],prior['blend_specialist'])
            correct={k:z[k]==y for k in v}
            out+=['',f'## {m} 路预测 · {name}','',f'配对相似度均值 {sim[i,p].mean():.3f}，所有不同路组合均值 {sim[~np.eye(m,dtype=bool)].mean():.3f}。未遮蔽混合与历史运行逐图一致。','',
                '|策略|验证|测试|答对张数|相对同类未遮蔽的变化|','|---|---:|---:|---:|---:|']
            for k,h in correct.items():
                assert abs(h.mean()-res['results'][k]['new'])<1e-10
                prefix='mix_' if k.startswith('mix_') else ''
                label=('混合 · ' if prefix else '')+{'none':'未遮蔽','random':'随机配对','correlated':'同错配对'}[k[len(prefix):]]
                out.append(f'|{label}{"（验证选中）" if k==sel else ""}|{v[k]:.3%}|{h.mean():.3%}|{h.sum()}|{interval(h,correct[prefix+"none"])}|')
            a=correct['mix_correlated'];b=correct['mix_random']
            text=f'首要差值 {interval(a,b)}，多认对 {(a&~b).sum()} 张，同时少认对 {(b&~a).sum()} 张。'
            out+=['',text]
            print(name,sel,text)
    put(O/'round33'/'专家遮蔽.md','\n'.join(out)+'\n')
if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).parent));import l40s_exec
        collect(l40s_exec)
    report()
