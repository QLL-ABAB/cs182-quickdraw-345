import sys,base64,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1]).parent))
import l40s_exec as l
from fast_sync import BASE,REMOTE
call="""from pathlib import Path
import json,hashlib,base64
files={}
for k in ['expert31/addall30','check31','done30/addall30','trials30/addall30']:
    for p in Path(k).rglob('*'):
        if p.name in ['decisions.npz','frozen.json','model.pt','plan.json','results.json','replay.json'] and (p.name=='plan.json' or (p.parent/'results.json').exists()):
            b=p.read_bytes()
            files[str(p)]=[hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode()]
print(json.dumps(files))"""
raw=l.run_remote('cd '+REMOTE+'/runs && /root/miniconda3/envs/sim311/bin/python - <<\'PY\'\n'+call+'\nPY',timeout=140)
for f,(h,b) in json.loads(raw.strip().splitlines()[-1]).items():
    dst=BASE/'outputs'/f
    assert (BASE/'outputs').resolve() in dst.resolve().parents
    data=base64.b64decode(b)
    assert hashlib.sha256(data).hexdigest()==h
    dst.parent.mkdir(parents=True,exist_ok=True)
    part=dst.with_suffix('.pulling')
    part.write_bytes(data)
    part.replace(dst)
    print(f,len(data))
