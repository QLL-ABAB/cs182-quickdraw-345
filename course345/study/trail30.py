"""Compare previous-prefix evidence with an identical-width copy of current evidence."""
from study import stack30
from pathlib import Path
import time,sys,subprocess,torch,numpy as np,json
from study.fast_eval import write
R=Path("runs")
def check():
    n=np.array([3,1,2,4])
    c=np.arange(sum(n))[:,None,None].repeat(5,axis=2)
    p=c*.01
    h,v=stack30.history_input(c,p,n,'history')
    assert h[:,1,0].tolist()==[0,0,1,3,4,4,6,6,7,8]
    # Change an unseen point/class and require all earlier features to be identical.
    for row in range(len(c)):
        alt=c.copy();alt[row:]+=100
        a,b=stack30.history_input(alt,alt*.01,n,'history')
        assert np.array_equal(a[:row],h[:row]) and np.array_equal(b[:row],v[:row])
    write(dict(checked=len(c),same_first=True,no_future=True),R/'policy30/checks.json')
mirrors=['mirror30/'+x for x in ('transformer','gru','resnet18','vit')]
extra=mirrors+['phase30/e58','phase30/e66','kd30/student','joint30/learned','sx30/tiny','sx30/base','transfer30']
plans={'repeat30':('repeat',[]),'trail30':('history',[]),'final30':('single',extra),'mix30':('history',extra)}
if __name__=='__main__':
    if len(sys.argv)>1:
        key=sys.argv[1];mode,plus=plans[key]
        sys.argv=['stack30','runs/'+key]+['runs/'+a for a in plus]
        stack30.main(mode)
    else:
        check()
        for key,(mode,plus) in plans.items():
            d=R/key;d.mkdir(exist_ok=True)
            for _ in range(900):
                if all((R/a/'test.npz').exists() and (R/a/'val.npz').exists() and ('mirror' in a or (R/a/'results.json').exists()) for a in plus):break
                time.sleep(25)
            else:raise TimeoutError(key)
            if (d/'results.json').exists():continue
            for _ in range(2):
                with (d/'train.log').open('a') as f:
                    p=subprocess.run([sys.executable,'-u','-m','study.trail30',key],stdout=f,stderr=subprocess.STDOUT)
                print(time.ctime(),key,p.returncode,flush=True)
                if p.returncode==0:break
                time.sleep(45)