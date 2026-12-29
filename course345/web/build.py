"""Rebuild the portable HTML from the frozen course run. No network access required."""
import argparse
import base64
import json
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from study.render import raster

def read(path):
    buf=path.read_bytes()
    return json.loads(buf),hashlib.sha256(buf).hexdigest()

def encode(frame):
    ok,buf=cv2.imencode('.png',frame)
    assert ok
    return 'data:image/png;base64,'+base64.b64encode(buf).decode()

def compact(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003C')

def check(d,r):
    assert len(d['names'])==len(set(d['names']))==len(d['classes'])==345
    assert d['n']==103500
    assert set(d['names'])=={a['name'] for a in d['classes']}
    for key in ('gray','order','aug','geo','hog','duplicate','reverse','ensemble'):
        lines=d['curves'][key]
        assert set(range(1,16))|{'full'}=={a['k'] for a in lines}
        assert all(0<=a['acc']<=a['top5']<=1 for a in lines)
    assert any(a['method']=='value' for a in d['policies'])
    assert {a['kind'] for a in d['examples']}>={'early','mistake'}
    for a in d['examples']:
        assert len(a['steps'])==len(a['drawing'])>=a['stop']>=1
        assert all(0<=b['confidence']<=1 for b in a['steps'])
    assert r['n']==r['per_class']*345
    assert r['candidates']==12 and r['cases']
    combos={(a['tag'],a['method'],a['position'],a['eps'],a['attack']) for a in r['rows']}
    assert len(combos)==len(r['rows'])==2*2*3*2*3
    for row in r['rows']:
        assert row['n']==r['n'] and 0<=row['acc']<=1

def build(folder,dest):
    d,rd=read(folder/'results.json')
    r,rr=read(folder/'robust.json')
    check(d,r)
    if (folder/'test_matched.json').exists():
        match,rm=read(folder/'test_matched.json')
        assert len(match)==len({(a['feature'],a['mode'],a['perClass']) for a in match})==12
        assert all(0<=a['acc']<=1 for a in match)
    else:
        match,rm=None,None
    channels=[]
    for a in d['examples']:
        points=[np.array(s,np.float32).T for s in a['drawing']]
        channels.append([[encode(c) for c in raster(points[:j+1])] for j in range(len(points))])
    page=(HERE/'page.html').read_text(encoding='utf8')
    data={'d':d,'r':r,'matched':match,'images':channels,'digest':[rd,rr,rm]}
    for name,s in [('CSS',(HERE/'style.css').read_text(encoding='utf8')),
                   ('JS',(HERE/'app.js').read_text(encoding='utf8')),
                   ('DATA',compact(data))]:
        token='@@'+name+'@@'
        assert page.count(token)==1
        page=page.replace(token,s)
    assert dest.name!='quick-draw-extended.html' and dest.name!='quick-draw-results.html'
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(page,encoding='utf8')
    tmp.replace(dest)
    print(dest,dest.stat().st_size,'bytes')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'outputs')
    p.add_argument('--out',type=Path,default=Path.home()/'Desktop'/'html项目'/'cs182pj'/'quick-draw-345.html')
    args=p.parse_args()
    build(args.data,args.out)

