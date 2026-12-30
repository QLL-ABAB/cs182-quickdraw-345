"""Matched replacement of the single ImageNet ResNet-50 in the 23-stream course ensemble.
Do not call multiple variants of these models independent backbones.
"""
from pathlib import Path
import time,json,sys,torch,traceback
from study import stack30,done30,expert31,trials30
from study.aug29 import checksum
from study.fast_eval import write
R=Path('runs')
folder=R/'mix32'
plans={'mgray32':['gray'],'mnew32':['latest'],'mprior32':['previous'],'mgroup32':['gray','latest','previous']}
def run(key,changes,init):
    updated=[]
    for p in init:
        if p==R/'transfer30':
            updated.extend([R/'ink32'/a for a in changes])
        else:updated.append(p)
    assert len(updated)==len(init)-1+len(changes)
    assert updated[:len(stack30.src)]==stack30.src
    plus=[str(x.relative_to(R)) for x in updated[len(stack30.src):]]
    for a in changes:
        f=R/'ink32'/a
        assert checksum(f/'model.pt')==json.loads((f/'frozen.json').read_text())['sha256']
    t=time.time()
    if not (R/'done30'/key/'results.json').exists():done30.run(key,plus)
    if not (R/'expert31'/key/'results.json').exists():expert31.run(key)
    if not (R/key/'results.json').exists():
        sys.argv=['stack30',str(R/key)]+list(map(str,updated[len(stack30.src):]))
        stack30.main()
    if not (R/'trials30'/key/'results.json').exists():trials30.run(key)
    print('completed',key,round(time.time()-t,1),flush=True)
def main():
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.155)
    init=[Path(x) for x in json.loads((R/'done30/addall30/frozen.json').read_text())['paths']]
    assert len(init)==23 and init.count(R/'transfer30')==1
    folder.mkdir(exist_ok=True,parents=True)
    write(dict(sources=list(map(str,init)),arms=plans,control='mgray32',primary='mnew32 minus mgray32',ordering='mnew32 minus mprior32',
          exploratory='mgroup32 adds two extra networks',selection='Full classifier selected using 34500 validation cases per arm. Compare all arms; no selection on test.'),folder/'plan.json')
    for _ in range(780):
        if all((R/'ink32'/a/'results.json').is_file() for a in plans['mgroup32']):break
        time.sleep(20)
    else:raise TimeoutError
    sig=[[v['signature'] for v in json.loads((R/'ink32'/a/'history.json').read_text())] for a in plans['mgroup32']]
    assert len(sig[0])==4 and sig[0]==sig[1]==sig[2]
    for key,changes in plans.items():
        for attempt in range(3):
            try:run(key,changes,init);break
            except Exception:
                traceback.print_exc()
                time.sleep(45)
    assert all((R/'trials30'/k/'results.json').is_file() for k in plans)
    print('done',flush=True)
if __name__=='__main__':main()