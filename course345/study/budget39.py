"""Baseline score export for exact-budget simulation. No test-specific calibration."""
from study import rule37 as r
from study.retain38 import a,h,m,torch,np,Path,read,sha,write,stress,time,sys
import shutil
D=Path('runs/budget39');D.mkdir(exist_ok=True,parents=True)
def one(raw,tag):
    data=h.build(raw)
    with np.load(Path('runs/retain38')/(tag+'.npz')) as z:
        assert np.array_equal(data[3],z['ids']) and np.array_equal(data[2],z['latest'])
    scores=r.rules(raw,data)
    scores['wait'],scores['risk']=a.score(data[1],*h.old()[:2])
    np.savez_compressed(D/(tag+'.npz'),ids=data[3],**scores)
if __name__=='__main__':
    torch.set_num_threads(2);begin=time.time()
    if not (D/'frozen.json').exists():
        from study.retain38 import parts
        *_,cal,v=parts()
        one(cal,'calibration');one(v,'validation')
        shutil.copyfile(h.B/'quarter.pt',D/'model.pt')
        write(dict(sha=sha(D/'model.pt'),seconds=time.time()-begin,group=64,seed=3939,
           budget=[2.0,2.5625,3.0],primary='at 2.5625 clean choose max clean validation; compare selected vs one and gap, ratio_raw vs one. For edits compare ratio_raw vs one on same eight edits. No use of future lengths to set total budget.'),D/'frozen.json')
        print('locked',flush=True)
    if '--val' not in sys.argv and not (D/'results.json').exists():
        for tag in ('clean','third','second'):
            one(m.clean('test') if tag=='clean' else stress(tag),tag)
            print(tag,flush=True)
        write(dict(seconds=time.time()-begin,files={p.name:sha(p) for p in D.glob('*.npz')}),D/'results.json')
