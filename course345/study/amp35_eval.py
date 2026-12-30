"""Serial CPU-only inference with the frozen choice and no GPU allocation."""
import subprocess,sys,time
from study.amp35_cache import D
if __name__=='__main__':
    if not (D/'frozen.json').exists():raise RuntimeError('train first')
    for args in (['study.amp35_cache','4','12'],['study.amp35']):
        print(time.ctime(),args,flush=True)
        subprocess.run([sys.executable,'-u','-m',*args],check=True)
