"""Build offline review archives. Deliberately omit raw course ZIP, credentials and caches."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import sys,json
project=Path(__file__).resolve().parents[1]
out=project/'outputs'
def collect():
    base=[project/i for i in ('README.md','requirements.txt','data/README.md','quick-draw-345.html','.gitignore')]
    for folder in ['src','tests','study','web','docs','scripts','configs']:
        base.extend(p for p in (project/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.md','.html','.js','.cjs','.css','.toml','.txt') and not set(p.parts)&{'.check','node_modules','__pycache__'})
    base.extend(p for p in out.glob('*') if p.suffix in ['.log','.csv','.json'])
    base.extend((out/'figures').glob('*.pdf'))
    base.extend((out/'figures').glob('*.png'))
    full=base+list((out/'match').glob('*.npz'))
    for pattern in ('*.pt','*.joblib','*.done','geo.npz','hog.npz','decisions_*.npz','robust*.npz','confusion.npz','fold.npy'):
        full.extend(out.glob(pattern))
    return base,full

def package(paths,target):
    manifest=[]
    with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(set(paths)):
            name=p.relative_to(project).as_posix()
            data=p.read_bytes()
            if p.suffix=='.log':data=data.replace(b'~/',b'~/')
            manifest.append(sha256(data).hexdigest()+'  '+name)
            z.writestr('course345/'+name,data)
        z.writestr('course345/SHA256SUMS.txt','\n'.join(manifest)+'\n')
    with ZipFile(target) as z:
        assert z.testzip() is None
        assert not any('data/raw' in p or p.endswith('.gz') for p in z.namelist())
        assert json.loads(z.read('course345/outputs/results.json'))['n']==103500
        if 'Full' in target.name:
            for p,h in json.loads(z.read('course345/outputs/frozen.json'))['weights'].items():
                assert sha256(z.read('course345/outputs/'+p)).hexdigest()==h
        print(target,len(manifest),target.stat().st_size)

if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir(exist_ok=True,parents=True)
    for files,name in zip(collect(),['Review','Full']):
        package(files,dest/('CS182-345-'+name+'.zip'))

