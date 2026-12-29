"""Produce the standalone companion page outside the project tree."""
from pathlib import Path
import json,csv,sys
from study.prepare import root
out=root/'bonus'
def rows(f):
    with (out/(f+'.csv')).open() as s:
        return list(csv.DictReader(s))
def make(target):
    d={k.split('/')[-1]:rows(k) for k in ['pair_scores','pair_effects','cap3','paired/paired_c','paired/robust_c']}
    assert len(d['pair_scores'])==90 and len(d['pair_effects'])==100
    assert len(d['robust_c'])==108 and len(d['paired_c'])==36
    d['bins']=json.loads((out/'value_bins.json').read_text())
    d['cap']=json.loads((out/'cap3_effect.json').read_text())
    d['audit']=json.loads((out/'paired/audit.json').read_text())
    template=Path('web/bonus.template').read_text(encoding='utf8')
    target.write_text(template.replace('__DATA__',json.dumps(d,ensure_ascii=False)),encoding='utf8')
if __name__=='__main__':make(Path(sys.argv[1]))

