"""Pull the hybrid run's own files from the project L40S using the local client."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from fast_sync import BASE, REMOTE, put

DEST = BASE / 'outputs' / 'hybrid29'
SRC = REMOTE + '/runs/hybrid29'
METRICS = ['train.log','history.jsonl','frozen.json','intervention.json','results.json']


def sync(client, include_cache):
    read = ("import json; from pathlib import Path; print(json.dumps({p:p0.read_text() "
            f"for p in {METRICS!r} if (p0:=Path(p)).is_file()}}))")
    raw = client.run_remote(f'cd {SRC} && /root/miniconda3/envs/sim311/bin/python -c "{read}"', timeout=55)
    files = json.loads(raw.strip().splitlines()[-1])
    for name in METRICS:
        if name in files:
            put(DEST/name,files[name])
    print(files['train.log'].strip().splitlines()[-1])
    if 'results.json' not in files:
        return False
    names = ['model.pt']
    if include_cache:
        names += ['val.npz','test.npz']
    hashes = client.run_remote(f'cd {SRC} && sha256sum ' + ' '.join(names),timeout=45)
    digest = {line.split()[1]:line.split()[0] for line in hashes.strip().splitlines()}
    assert digest['model.pt']==json.loads(files['frozen.json'])['sha256']
    for n in names:
        dest=DEST/n
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest()!=digest[n]:
            temp=dest.with_suffix('.partial')
            client.download_file(SRC+'/'+n,temp,timeout=250)
            if hashlib.sha256(temp.read_bytes()).hexdigest()!=digest[n]:
                raise ValueError(f'{n} download hash mismatch')
            temp.replace(dest)
    put(DEST/'sha256.txt',''.join(f'{digest[n]}  {n}\n' for n in names))
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--client',type=Path,required=True)
    p.add_argument('--cache',action='store_true')
    p.add_argument('--watch',type=int,default=0,help='maximum polling time in seconds')
    args=p.parse_args()
    sys.path.insert(0,str(args.client.resolve().parent))
    import l40s_exec
    until=time.monotonic()+args.watch
    while True:
        try:
            if sync(l40s_exec,args.cache):
                break
        except Exception as exc:
            if not args.watch:
                raise
            print(time.ctime(),type(exc).__name__,flush=True)
        if time.monotonic()>=until:
            break
        time.sleep(55)
