"""Rebuild continuous scores from saved QD48 checkpoints in inference mode.
Original branches and frozen expert weights are read-only. Never uses any QD49 model."""
from pathlib import Path
import sys,numpy as np,torch
W=Path(__file__).resolve().parent
sys.path.insert(0,str(Path('runs/top1_qd48').resolve()))
import qd48_ablate as ab
import qd47_rank as q,qd47_more as more
@torch.no_grad()
def run(split):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    key='neither';cfg=ab.read(ab.OUT/'lock.json')
    assert all(ab.sha(ab.OUT/k)==v for k,v in cfg['weights'].items() if k.startswith(key))
    paths=q.A;arm=cfg['config']['arms'][key]
    assert arm==ab.plan(paths,ab.read(ab.BASE/'lock.json')['paths']['clean'],ab.read(q.E/'frozen.json')['paths'])[key]
    assert not any(paths[i].startswith(('runs/hybrid29','runs/sx30','runs/stroke29')) for i in arm['keep'])
    prior,ids,n,y,rows,stream=ab.inputs(split,paths)
    raw,votes=ab.collect(n,stream(arm['keep']),arm)
    del votes
    d={k:torch.from_numpy(v) for k,v in dict(raw,ids=ids,y=y).items()}
    # Load, never fit. For q.run the 'test' tag selects inference mode for either split.
    selected=list(map(Path,arm['experts']))
    a=q.ex.lasttwo(selected,split)
    assert all(np.array_equal(d[k],v) for k,v in zip(('ids','y','n'),a))
    pack=q.ex.data(a)
    j=torch.as_tensor(rows,device='cuda');spec=0
    for seed in (0,42,73,91):
        net=q.ex.Specialist(len(selected)*2,True) if seed else q.ex.s.Rank(len(selected)*2)
        net.load_state_dict(torch.load(ab.OUT/f'{key}_spec_{seed}.pt',map_location='cpu',weights_only=True))
        spec=spec+q.ex.scores(net.cuda().eval(),pack,j)*(.5 if not seed else 1/6)
    del pack,net,a
    def frozen(name,features,transition=False):
        try:
            q.W=ab.OUT
            return q.run(key+"_"+name,d,features,'test',rows,transition)
        finally:q.W=ab.BASE
    trans=frozen('transition',q.tr.inputs(d),True)
    v,aux,ctx=q.router(d,split)
    aux,extra=ab.mask_dense(arm,aux,more.detail(split,d))
    route=frozen('route',(v,aux,ctx))
    rich=torch.cat([aux,*more.prior(split,d),extra],2)
    full=frozen('rich',(v,rich,ctx))
    ref=.75*spec+.25*trans
    end=n.cumsum()-1
    if arm['delta']:
        with np.load(ab.BASE/f'rotation_{split}.npz') as z,np.load(Path(paths[18])/f'{split}.npz') as b:
            assert np.array_equal(z['ids'],ids) and np.array_equal(b['ids'],ids)
            diff=z['prob'][rows].astype('f')
            diff[np.arange(len(rows))[:,None],b['top'][end[rows]]]-=b['prob'][end[rows]].astype('f')
        ref+=.5*diff
    score=.25*(ref+route)+.5*full
    with np.load(ab.OUT/f'replay_{split}.npz') as mirror:
        assert np.array_equal(ids[rows],mirror['ids']) and np.array_equal(score.argmax(1),mirror[key][:,0])
    print('matched',split,len(rows),flush=True)
    np.savez(W/f'base_{split}.npz',ids=ids[rows],y=y[rows],s=score,route=route.astype('f2'),rich=full.astype('f2'))
if __name__=='__main__':
    for k in ('val','test'):
        if not (W/f'base_{k}.npz').exists():run(k)