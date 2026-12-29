"""Download just the full-fusion reports and prediction caches over l40s_exec."""
import argparse
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import time


REMOTE='~/cs182_work/long50/runs/fuse29_full'
OUT=Path(__file__).resolve().parents[1]/'outputs'/'fuse29_full'


def atomic(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    temp.write_bytes(payload)
    temp.replace(path)


def pull(client, name, expected):
    package=OUT.parent/('.'+name+'.partial')
    client.download_file(REMOTE+'/'+name,package,timeout=300)
    data=package.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('bad package '+name)
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
        for item in archive:
            path=OUT/item.name
            if not item.isfile() or OUT not in path.resolve().parents:
                raise ValueError(item.name)
            atomic(path,archive.extractfile(item).read())
    package.unlink()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--client',type=Path,required=True)
    p.add_argument('--watch',type=int,default=0)
    args=p.parse_args()
    sys.path.insert(0,str(args.client.resolve().parent))
    import l40s_exec
    end=time.monotonic()+args.watch
    OUT.mkdir(exist_ok=True,parents=True)
    while True:
        try:
            raw=l40s_exec.run_remote('cd '+REMOTE+
                ' && if test -s bundles.sha256; then cat bundles.sha256; else tail -n3 forward.log; fi',
                timeout=60)
            print(time.ctime(),raw.strip(),flush=True)
            if 'prefixes.tgz' in raw:
                for line in raw.splitlines():
                    sha,name=line.strip().split()
                    if name not in ('summary.tgz','prefixes.tgz'):
                        raise ValueError(name)
                    pull(l40s_exec,name,sha)
                    print('retrieved',name,flush=True)
                for line in (OUT/'predictions.sha256').read_text().splitlines():
                    sha,name=line.split()
                    cache=OUT/name
                    assert OUT in cache.resolve().parents
                    assert hashlib.sha256(cache.read_bytes()).hexdigest()==sha
                print('verified all',flush=True)
                return
        except Exception as exc:
            print(type(exc).__name__,flush=True)
            if not args.watch:
                raise
        if time.monotonic()>end:
            raise SystemExit('reports pending')
        time.sleep(35)


if __name__=='__main__':
    main()
