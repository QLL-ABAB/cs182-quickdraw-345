"""CPU-only truncated probability fusion. Run from cs182_fast345_dec28.

Read original top-five probabilities, never redistribute the missing mass.
No model is refit. Validation selects weights and confidence thresholds once.
"""
import argparse
import json
from pathlib import Path
import numpy as np


MODELS = ("transformer", "resnet18", "vit")


def paired(a, b):
    delta = a.astype(float) - b.astype(float)
    margin = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
    return dict(delta=float(delta.mean()), lo=float(delta.mean()-margin),
                hi=float(delta.mean()+margin), gained=int((a & ~b).sum()),
                lost=int((b & ~a).sum()), n=len(delta))


class Data:
    def __init__(self, source, split):
        models = []
        for name in MODELS:
            with np.load(source / name / (split+'.npz')) as cache:
                ids, n, y, top, p = (cache[k] for k in ('ids','n','y','top','prob'))
            if not models:
                self.ids, self.n, self.y = ids, n, y
                assert len(np.unique(ids)) == len(ids) == 103500
                assert np.all(np.bincount(y) == 300) and len(np.unique(y)) == 345
            else:
                assert all(np.array_equal(x,z) for x,z in zip(
                    (ids,n,y), (self.ids,self.n,self.y)))
            assert top.shape == p.shape == (n.sum(),5)
            assert np.isfinite(p).all() and p.min()>=0 and np.all(p[:,1:]<=p[:,:-1])
            assert np.all(np.diff(np.sort(top,axis=1),axis=1)>0)
            models.append((top,p))
        self.end = n.cumsum()-1
        self.start = self.end-n+1
        self.classes = np.concatenate([a for a,_ in models], axis=1)
        self.scores = []
        self.cutoff = []
        for top,p in models:
            score = np.zeros(self.classes.shape, dtype=np.float32)
            for j in range(5):
                score += (self.classes == top[:,j,None]) * p[:,j,None]
            self.scores.append(score)
            self.cutoff.append(p[:,-1])
        self.rows = np.arange(len(self.classes))

    def fixed(self, k):
        return self.end if k=='full' else np.minimum(self.start+k-1,self.end)

    def stop(self, conf, q):
        hit = conf>=q
        hit[self.end]=True
        return np.minimum.reduceat(np.where(hit,self.rows,len(hit)),self.start)

    def threshold(self, conf, k):
        target = self.fixed(k).sum()
        left, right = 0., 1.
        best = (np.inf,0.)
        for _ in range(24):
            mid = (left+right)/2
            actual = self.stop(conf,mid).sum()
            best = min(best,(abs(int(actual-target)),mid))
            if actual<target:
                left = mid
            else:
                right = mid
        return best[1]

    def predict(self, w, certify=False):
        s = sum(a*b for a,b in zip(self.scores,w) if b)
        # In a single model's replay preserve its own stored order on ties.
        j = (np.full(len(s), 5*w.index(1), dtype=np.int64)
             if 1 in w else s.argmax(1))
        pred, conf = self.classes[self.rows,j], s[self.rows,j]
        cert = None
        if certify:
            # For each competitor, missing probability <= that model's fifth score.
            # Include the possibility of a class absent from every top-five list.
            upper = s
            for a,b,c in zip(self.scores,w,self.cutoff):
                if b:
                    upper += (a==0)*(b*c[:,None])
            upper[self.classes==pred[:,None]] = -1
            unseen = sum(b*c for b,c in zip(w,self.cutoff))
            cert = conf > np.maximum(upper.max(1),unseen)+1.e-6
        return pred,conf,cert

    def grid(self):
        rows = np.r_[self.fixed(3),self.end]
        y = np.tile(self.y,2)
        scores = [a[rows] for a in self.scores]
        classes = self.classes[rows]
        out = []
        for a in range(11):
            for b in range(11-a):
                w = [a/10,b/10,(10-a-b)/10]
                score = sum(x*t for x,t in zip(scores,w) if t)
                match = classes[np.arange(len(y)),score.argmax(1)] == y
                k3,full = np.split(match,2)
                out.append(dict(weights=w,k3=float(k3.mean()),full=float(full.mean()),
                                objective=float(match.mean())))
        return out


def evaluate(data, weights, thresholds):
    output = {}
    reference = {}
    for name,w in weights.items():
        pred,conf,cert = data.predict(w,True)
        hard = {str(k):data.fixed(k) for k in [*range(1,16),'full']}
        idx = {**hard,**{'confidence'+k:data.stop(conf,q) for k,q in thresholds[name].items()}}
        decisions = {k:pred[i]==data.y for k,i in idx.items()}
        if name=='transformer':
            reference = decisions
        table = {}
        for key,i in idx.items():
            correct = decisions[key]
            row = dict(acc=float(correct.mean()),correct=int(correct.sum()),
                       mean=float((i-data.start+1).mean()),total=len(i),
                       certified_class_at_selected_prefix=float(cert[i].mean()),
                       vs_transformer=paired(correct,reference[key]))
            if key.startswith('confidence'):
                row['vs_fixed'] = paired(correct,decisions[key[10:]])
            table[key] = row
        output[name]=table
        print(name, w, {k:round(table[k]['acc']*100,3) for k in
                         ('3','full','confidence3')}, flush=True)
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('long50/runs'))
    p.add_argument('--out',type=Path,default=Path('fuse29'))
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    val = Data(args.source,'val')
    grid = val.grid()
    def best(choices):
        return max(choices,key=lambda x:(x['objective'],x['weights']))['weights']
    weights = dict(transformer=[1,0,0],resnet18=[0,1,0],vit=[0,0,1],
                   tr_equal=[.5,.5,0], tr=best(x for x in grid if x['weights'][2]==0),
                   trv=best(grid))
    thresholds = {}
    for name,w in weights.items():
        conf = val.predict(w)[1]
        thresholds[name] = {str(k):val.threshold(conf,k) for k in (2,3,4,5,7)}
    frozen = dict(models=MODELS,weights=weights,thresholds=thresholds,validation_grid=grid,
                  method='top5 only; missing score set to zero; mean of validation k3 and full',
                  validation=evaluate(val,weights,thresholds))
    (args.out/'frozen.json').write_text(json.dumps(frozen,indent=2,allow_nan=False))
    ids = val.ids
    del val
    test = Data(args.source,'test')
    assert not np.intersect1d(ids,test.ids).size
    result = evaluate(test,weights,thresholds)
    for m in MODELS:
        curves = json.loads((args.source/m/'results.json').read_text())['curves']
        assert all(result[m][str(row['k'])]['correct']==row['correct'] for row in curves)
    (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
