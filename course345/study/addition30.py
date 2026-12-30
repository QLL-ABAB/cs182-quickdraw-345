"""Matched input-addition experiments. Retrain the same ranker and stopping head per arm."""
import time,sys,torch,traceback
from pathlib import Path
from study import stack30,shape30,trials30
from study.trail30 import mirrors
R=Path('runs')
core=mirrors+['neighbors30','phase30/e58','phase30/e66','kd30/student','joint30/learned','joint30/logits']
arms={'addtiny30':['sx30/tiny'],'addbase30':['sx30/base'],'addr5030':['transfer30'],
      'addboth30':['sx30/tiny','sx30/base','transfer30'],
      'addjoint30':['joint30/e2e','sx30/tiny','sx30/base','transfer30']}
def run(key,extra,stats):
    o=R/key
    if not (o/'results.json').exists():
        sys.argv=['stack30',str(o)]+[str(R/x) for x in extra]
        stack30.main()
    if not (R/'shape30'/key/'results.json').exists():shape30.run(key,extra,*stats)
    if not (R/'trials30'/key/'results.json').exists():trials30.run(key)
def ready(x):
    return all((R/x/v).is_file() for v in ('results.json','test.npz','val.npz'))
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.081)
    stats=shape30.train_stats()
    until=time.time()+6*3600
    attempts={k:0 for k in arms}
    while time.time()<until:
        pending=[k for k in arms if not (R/'trials30'/k/'results.json').exists()]
        if not pending:break
        for k in pending:
            if attempts[k]>=3 or not all(map(ready,arms[k])):continue
            print(time.ctime(),k,'start',arms[k],flush=True)
            try:
                run(k,core+arms[k],stats)
                print(time.ctime(),k,'done',flush=True)
            except Exception:
                traceback.print_exc()
                attempts[k]+=1
        time.sleep(30)
    for k in arms:assert (R/'trials30'/k/'results.json').exists(),k