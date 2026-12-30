"""Course-only route. Explicit allowlist. No ImageNet branches or external checkpoints."""
from study import stack30 as s, shape30, done30, trials30
from study.trail30 import mirrors
import sys,time,torch,numpy as np
from pathlib import Path
R=Path('runs')
allowed={'neighbors30','phase30/e66','phase30/e58','joint30/learned','joint30/logits','joint30/e2e','kd30/student',
         'mirror30/resnet18','mirror30/transformer','mirror30/gru','mirror30/vit'}
def go(name,extra,stats):
    assert set(extra)<=allowed
    assert s.src==[R/'aug29/geometry',s.L/'resnet18',s.L/'vit',s.L/'densenet',s.L/'gru',s.L/'convnext',R/'stroke29/mixed']
    out=R/name
    for _ in range(960):
        if all((R/x/'test.npz').is_file() and (R/x/'val.npz').is_file() and
               (x.startswith('mirror') or x=='neighbors30' or (R/x/'results.json').is_file()) for x in extra):break
        time.sleep(20)
    else:raise TimeoutError(name)
    print(name,extra,flush=True)
    if not (out/'results.json').exists():
        sys.argv=['stack30',str(out)]+[str(R/x) for x in extra];s.main()
    if not (R/'done30'/name/'results.json').exists():done30.run(name,extra)
    if not (R/'shape30'/name/'results.json').exists():shape30.run(name,extra,*stats)
    if not (R/'trials30'/name/'results.json').exists():trials30.run(name)
    print(time.ctime(),name,'done',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.07)
    stats=shape30.train_stats()
    go('near30',['neighbors30'],stats)
    plus=mirrors+['neighbors30','phase30/e58','phase30/e66','kd30/student','joint30/learned','joint30/logits']
    go('pure30',plus,stats)
    go('purejoint30',plus+['joint30/e2e'],stats)