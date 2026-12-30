"""One GPU job at a time; start only after consecutive low load samples."""
from pathlib import Path
import subprocess as sp,sys,time,shutil,json
D=Path('runs/progress36')
ARMS=('ce','monotone','capped')
def gate():
    until=time.monotonic()+6*3600;streak=0
    while time.monotonic()<until:
        u,mem=map(int,sp.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(','))
        disk=shutil.disk_usage('.').free//2**30
        streak=streak+1 if u<35 and mem<12000 and disk>15 else 0
        print(time.ctime(),u,mem,disk,streak,flush=True)
        if streak==3:return
        time.sleep(15 if streak else 60)
    raise TimeoutError('waited six hours, resume when available')
def run(mode,tag):
    dest=D/tag/('frozen.json' if mode=='train' else 'results.json')
    if dest.exists():return
    gate()
    with (D/(tag+'_'+mode+'.log')).open('a') as f:
        print(time.ctime(),'start',tag,mode,flush=True)
        sp.run([sys.executable,'-u','-m','study.progress36',mode,tag],stdout=f,stderr=sp.STDOUT,check=True)
        assert dest.is_file()
        print(time.ctime(),'done',tag,mode,flush=True)
def main():
    D.mkdir(exist_ok=True,parents=True)
    if not (D/'plan.json').exists():
        (D/'plan.json').write_text(json.dumps(dict(arms=ARMS,epochs=3,seed=3636,primary='capped vs monotone. Mean per-drawing fraction of consecutive prefixes changing correct to wrong, among drawings with >=2 strokes. Also track wrong to correct, full, fixed3, and calibrated confidence accuracy and cost.',selection='sum of full and confidence at three on validation')))
    for tag in ARMS:run('train',tag)
    if not (D/'frozen.json').exists():
        from study.progress36 import validate_arms
        validate_arms()
    for tag in ARMS:run('test',tag)
    print(time.ctime(),'all done',flush=True)
if __name__=='__main__':main()
