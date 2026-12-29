"""Use the same originally-correct drawings for both policies' early-error rates."""
from study.matched29 import read_models, read, scores, stop, paired, work, write, torch,json,np

def main():
    models=read_models()
    torch.set_num_threads(2)
    data=read('stress')
    cache={name:scores(d,models) for name,d in data.items()}
    qs=json.loads((work/'frozen.json').read_text())['q']
    frozen=json.loads((work/'stress.json').read_text())
    report={}
    for k in ('3','5'):
        states={}
        for cond,(r,s) in cache.items():
            row={}
            for rule in ('one','two'):
                j=stop(r,s[rule],qs[rule][k])
                hit=r.top[j,0]==r.y
                assert abs(float(hit.mean())-frozen[k][cond][rule]['acc'])<1e-12
                row[rule]=hit,j-r.start+1
            states[cond]=row
        common=states['clean']['one'][0]&states['clean']['two'][0]
        result={}
        for cond in ('random','targeted'):
            harm={}
            for key in ('one','two'):
                h,t=states[cond][key]
                h0,t0=states['clean'][key]
                wrong=(t<t0)&(~h)
                assert (wrong&h0).sum()==frozen[k][cond][key]['wrong_earlier']
                harm[key]=wrong[common]
            result[cond]=dict(one=int(harm['one'].sum()),two=int(harm['two'].sum()),
                              **paired(harm['one'],harm['two']))
        report[k]=result
    write(report,work/'shared_correct.json')
    print(json.dumps(report))
if __name__=='__main__':main()
