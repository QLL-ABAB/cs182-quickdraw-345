import json, gzip
from hashlib import sha256
from zipfile import ZipFile
import numpy as np
from study.prepare import archive,read_categories,verify_archive,root

if __name__=='__main__':
    verify_archive(archive)
    folds=[]
    with ZipFile(archive) as z:
        for i,name in enumerate(read_categories(archive)):
            data=[json.loads(l) for l in gzip.decompress(z.read(name+'.ndjson.gz')).splitlines()]
            d={int(r['key_id']):r['drawing'] for r in data}
            with np.load(root/'train'/f'{i:03}.npz') as f:
                for k in f['ids']:
                    payload=json.dumps(d[k],separators=(',',':')).encode()
                    folds.append(int.from_bytes(sha256(payload).digest()[:8],'big')%3)
    print('group by identical trajectories',np.bincount(folds))
    np.save(root/'fold.npy',np.array(folds,np.int8))

