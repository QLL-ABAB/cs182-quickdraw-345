"""Serial queue for the weight assignment controls. Use flock outside this script."""
import subprocess as sp,time,sys,shutil,json
from pathlib import Path
D=Path('runs/weight33')
deadline=time.monotonic()+6*3600
def gate():
    count=0
    while count<3:
        if time.monotonic()>deadline:raise TimeoutError("busy; resume with queue")
        raw=sp.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
        load,mem=map(int,raw.strip().split(','))
        disk=shutil.disk_usage('.').free//2**30
        count=count+1 if load<35 and mem<14000 and disk>=15 else 0
        print(time.ctime(),'load',load,'mem',mem,'free_GiB',disk,'streak',count,flush=True)
        if count<3:time.sleep(15 if count else 60)
def job(key,args):
    gate()
    with (D/(key+'.log')).open('a') as f:
        print(time.ctime(),'start',key,flush=True)
        sp.run([sys.executable,'-u']+args,stdout=f,stderr=sp.STDOUT,check=True)
        print(time.ctime(),'finish',key,flush=True)
if __name__=='__main__':
    D.mkdir(exist_ok=True,parents=True)
    (D/'plan.json').write_text(json.dumps(dict(primary='Batch 3, risk at 3, fraction correct on all nine and average edited. Focus minus shuffled early weights. Secondary focus minus all-time flips.',limits='Exploratory reuse of previously reported originals. Single training seed. No adjustment on test.',controls=['cons32/focus','cons32/js'])))
    for a in ('shuffle','alltime'):
        if not (D/a/'results.json').exists():job(a,['-m','study.weight33',a])
        if not (D/a/'comparison.json').exists():
            job(a+'_eval',['-c',"from study import cons32_eval as ce;from pathlib import Path; ce.P=Path('runs/weight33');ce.run('"+a+"')"])
    if not (D/'coverage/verified.json').exists():job('coverage',['-m','study.weight33_coverage'])
    print(time.ctime(),'done',flush=True)
