"""Lossless sparse layout for this run's generated image cache only.
The Linux dig-holes operation changes physical allocation, never logical contents."""
from pathlib import Path
import time,json,subprocess as sp,hashlib,os,fcntl,shutil
D=Path('runs/sparse47');D.mkdir(parents=True,exist_ok=True)
B=Path('long50/small_cache')
def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while block:=f.read(4194304):h.update(block)
    return h.hexdigest()
def check(p):
    assert p.is_file() and not p.is_symlink() and p.resolve().parent==Path.cwd()/'long50/small_cache'
    assert time.time()-p.stat().st_mtime>24*3600 and p.stat().st_nlink==1
    for proc in Path('/proc').glob('[0-9]*'):
        if int(proc.name)==os.getpid():continue
        try:
            assert str(p.resolve()) not in (proc/'maps').read_text()
            for f in (proc/'fd').iterdir():
                try:assert os.readlink(f)!=str(p.resolve())
                except OSError:pass
        except (OSError,UnicodeDecodeError):continue
def pack(name):
    start=time.time();p=B/name
    record=D/(name+'.json')
    if record.exists():return
    check(p)
    with p.open('rb') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s=p.stat();before=hashfile(p)
        check(p)
        assert p.stat().st_mtime_ns==s.st_mtime_ns
        print('start',name,s.st_size,s.st_blocks,before,flush=True)
        sp.run(['fallocate','--dig-holes',str(p)],check=True)
        after=hashfile(p);t=p.stat()
        assert before==after and s.st_ino==t.st_ino and s.st_size==t.st_size
        os.utime(p,ns=(s.st_atime_ns,s.st_mtime_ns))
        info=dict(cache=name,bytes=s.st_size,sha_before=before,sha_after=after,freed=512*(s.st_blocks-t.st_blocks),seconds=time.time()-start)
        record.write_text(json.dumps(info));print(info,flush=True)
if __name__=='__main__':
    for name in ['val.order128','test.order128']:
        if shutil.disk_usage('.').free<22*2**30:pack(name)
