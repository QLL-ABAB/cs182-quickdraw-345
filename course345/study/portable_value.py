"""Export fitted numerical trees without a runtime sklearn dependency."""
import numpy as np
from pathlib import Path
path=Path('outputs/bonus/trees.npz')
class Trees:
    def __init__(self):
        a=np.load(path)
        self.init=a['init'].item()
        self.trees=[a[str(i)] for i in range(len(a.files)-1)]
    def predict(self,x):
        assert np.isfinite(x).all()
        out=np.full(len(x),self.init)
        for feat,threshold,left,right,leaf,val in self.trees:
            j=np.zeros(len(x),dtype=np.int32)
            feature=feat.astype('i')
            rows=np.arange(len(x))
            for _ in range(len(feat)):
                active=leaf[j]==0
                if not active.any():break
                j=np.where(active,np.where(x[rows,feature[j]]<=threshold[j],left[j],right[j]),j).astype('i')
            assert leaf[j].all()
            out+=val[j]
        return out

if __name__=='__main__':
    import joblib
    from study.policy import Stream
    m=joblib.load('outputs/value.joblib')
    trees={}
    for i,(tree,) in enumerate(m._predictors):
        v=tree.nodes
        assert not v['is_categorical'].any()
        trees[str(i)]=np.array([v[k] for k in ['feature_idx','num_threshold','left','right','is_leaf','value']],dtype=float)
    np.savez_compressed(path,init=m._baseline_prediction,**trees)
    s=Stream('test','gray')
    x=s.features()
    z=Trees()
    error=max(np.max(abs(z.predict(a)-m.predict(a))) for a in np.array_split(x,20))
    print('all gray test prefixes',len(x),'max abs error',error)
    assert error<1e-12
