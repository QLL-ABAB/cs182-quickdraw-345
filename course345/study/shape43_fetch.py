from audit32 import O,REMOTE,digest,read,sys,Path
sys.path.insert(0,str(Path(sys.argv[1]).parent))
import l40s_exec as l
D=O/'shape43';D.mkdir(exist_ok=True,parents=True)
for tag in sys.argv[2:]:
    assert tag in ('train','val','test')
    for ext in ('json','npz'):
        p=D/(tag+'.'+ext)
        if ext=='npz' and p.exists() and digest(p)==read(p.with_suffix('.json'))['sha']:continue
        tmp=p.with_suffix('.partial')
        l.download_file(REMOTE+'/runs/shape43/'+p.name,tmp,timeout=180)
        if ext=='npz':assert digest(tmp)==read(p.with_suffix('.json'))['sha']
        tmp.replace(p)
    print('verified',tag)
