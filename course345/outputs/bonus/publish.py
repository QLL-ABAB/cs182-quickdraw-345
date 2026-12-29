from pathlib import Path
import os,sys,shutil,json,hashlib,zipfile
import numpy as np
out=Path('outputs/bonus')
sys.path.insert(0,str(Path.cwd()))
from study.bonus_compare import run
from study.bonus_verify import audit
from study.bonus_page import make
paired=out/'paired'
paired.mkdir(exist_ok=True)
a,b=[np.load(out/f'{p}/clean_0.npz') for p in ['cuda','reuse']]
for k in a.files:assert np.array_equal(a[k],b[k])
for e in [8,4]:
 for pos in ['first','critical','last']:
    folder='cuda' if pos=='first' else 'reuse'
    source=out/f'{folder}/{pos}_{e}.npz'
    with np.load(source) as d:assert d['value'].shape==(10350,12,4)
    shutil.copy2(source,paired/source.name)
for p in ['clean_0.npz','runtime.json']:shutil.copy2(out/'reuse'/p,paired/p)
run()
audit()
web=Path('../../html项目/cs182pj/quick-draw-345-bonus.html')
make(web)
assert 'OK' in (out/'all_tests.log').read_text(encoding='utf8')
dest=Path('../../CS182-345/CS182-345-Bonus.zip')
files=[Path(x) for x in ['docs/bonus_plan.md','docs/bonus_review.md','docs/run345.md','web/bonus.template','tests/test_bonus_followup.py','outputs/robust_clean.npz','outputs/decisions_gray.npz','outputs/frozen.json']]
for p in ['study','src']:files+=list(Path(p).rglob('*.py'))
files+=[f for f in paired.glob('*') if f.is_file()]
files+=[out/f for f in ['a.log','pair.log','cap.log','export.log','all_tests.log','cuda.log','reuse.log','ablation.csv','value_bins.json','pair_scores.csv','pair_effects.csv','cap3.csv','cap3_effect.json','audit.json','robust_c.csv','paired_c.csv','clean_0.npz','first_8.npz']]
files += list(out.glob('*.joblib'))
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    z.write(web,web.name)
    for path in files:z.write(path,path.as_posix())
    z.writestr('CHECKSUMS.sha256',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n' for p in files))
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None
 print(len(z.namelist()),dest.stat().st_size)

