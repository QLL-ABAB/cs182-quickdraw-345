"""Run the aligned policy study after the independent GPU queue finishes caching.
All coordinate arms use the same screen scores and optimization schedule."""
from study import amp35 as m
from study.amp35 import Path,torch,np,time,sys,read,write,sha
ROOT=Path('runs/blend35');CACHE=Path('runs/blend34')
ARMS=('clean','js','focus')
m.ARMS=('point','quarter','half','persist')
original=m.clean
def run():
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True,parents=True)
    if not (ROOT/'plan.json').exists():
        write(dict(primary='On third group, focus + quarter vs clean + quarter; all nine correct and earlier wrong. Compare stability gate to quarter separately. Clean ordinary wait is the common reference. No winner picked by test.',arms=ARMS,answers=m.ARMS),ROOT/'plan.json')
    for _ in range(400):
        if (CACHE/'ready.json').is_file():break
        time.sleep(75)
    else:raise TimeoutError('no cached output; resume when GPU is available')
    manifest=read(CACHE/'ready.json')
    assert all(sha(CACHE/k)==h for k,h in manifest.items())
    def cached(tag):
        with np.load(CACHE/(tag+'_'+arm+'.npz')) as z:return tuple(z[k] for k in ('ids','n','y','top','prob'))
    m.cache=cached
    for arm in ARMS:
        m.D=ROOT/arm;m.D.mkdir(exist_ok=True,parents=True);m.MODEL=Path('runs/cons32')/arm
        assert sha(m.MODEL/'model.pt')==read(m.MODEL/'frozen.json')['sha256']
        if not (m.D/'frozen.json').exists():m.train()
    # All three arms and weights frozen before any stress test is scored.
    hashes={a:sha(ROOT/a/'frozen.json') for a in ARMS}
    if not (ROOT/'frozen.json').exists():write(hashes,ROOT/'frozen.json')
    assert hashes==read(ROOT/'frozen.json')
    for arm in ARMS:
        m.D=ROOT/arm;m.MODEL=Path('runs/cons32')/arm
        f=read(m.D/'frozen.json')
        for k,h in f['sha256'].items():assert sha(m.D/(k+'.pt'))==h
        nets={k:m.a.load(m.D/(k+'.pt')) for k in m.ARMS}
        if (m.D/'results.json').exists():continue
        results={}
        for tag in ('clean','third','second'):
            data=original('test') if tag=='clean' else cached(tag)
            assert not np.intersect1d(data[0],cached('val')[0]).size
            out=m.infer(m.make(data),nets)
            if tag=='clean':ids=out['ids']
            else:assert np.isin(out['ids'],ids).all()
            results[tag]=m.assess(out,1 if tag=='clean' else 9)
            tmp=m.D/(tag+'.part.npz')
            np.savez_compressed(tmp,**out);tmp.replace(m.D/(tag+'.npz'))
            print(time.ctime(),arm,tag,results[tag]['quarter_risk'],flush=True)
        write(results,m.D/'results.json')
    write({str(f.relative_to(ROOT)):sha(f) for f in ROOT.glob('*/*.npz')},ROOT/'verified.json')
    print('done',time.ctime(),flush=True)
if __name__=='__main__':run()
