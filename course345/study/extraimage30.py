"""Complete matching two-step head and measure the raster transformer, without touching other run folders."""
import time,traceback,torch
from study import addition30 as a,done30
from study.addition30 import R
new={'addvit30':['imagevit30'],'addmatched30':['sx30/matched'],
     'addall30':['joint30/e2e','sx30/tiny','sx30/base','transfer30','imagevit30','sx30/matched']}
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.080)
    stats=a.shape30.train_stats()
    until=time.time()+6*3600
    arms={**a.arms,**new}
    tries={k:0 for k in arms}
    while time.time()<until:
        pending=[k for k in arms if not (R/'done30'/k/'results.json').exists()]
        if not pending:break
        for key in pending:
            if tries[key]>=3 or not all(map(a.ready,arms[key])):continue
            try:
                print(time.ctime(),key,'start',flush=True)
                if key in new:a.run(key,a.core+arms[key],stats)
                done30.run(key,a.core+arms[key])
                print(time.ctime(),key,'done',flush=True)
            except Exception:
                traceback.print_exc()
                tries[key]+=1
        time.sleep(30)
    for key in arms:assert (R/'done30'/key/'results.json').exists(),key