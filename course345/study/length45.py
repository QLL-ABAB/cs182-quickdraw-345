"""Geometry-only audit and candidate assignment, without labels or classifier outputs."""
from study.order44 import stream,Path,sha,read,write,np,time
D=Path('runs/length45');D.mkdir(exist_ok=True,parents=True)
def main():
    start=time.time();src=Path('runs/order44')
    assert read(src/'plan.json')['ids']==sha(src/'chosen.npy')
    selected=np.load(src/'chosen.npy')
    rows=[];marks=[]
    for ordinal,(uid,_,x,l,m) in enumerate(stream(record=marks)):
        line=x[:l[0]].astype(float)
        if ordinal%17==0:orig=line.copy()
        d=line-orig
        assert uid==selected[ordinal//17]
        if ordinal%17:
            assert (np.abs(d).max(1)>0).sum()==m and abs(d).max()==8
            if (ordinal%17)==1:pool=[]
            if (ordinal%17)<=8:pool.append(d.copy())
            else:
                other=pool[ordinal%17-9]
                assert np.array_equal(np.abs(d),np.abs(other))
                assert np.array_equal(np.sort(d[:,0]*64+d[:,1]),np.sort(other[:,0]*64+other[:,1]))
        # First stroke only. No scale of any future point enters this statistic.
        length=np.linalg.norm(np.diff(line,axis=0),axis=1).sum()
        width=np.ptp(line,axis=0)
        rows.append([length,np.linalg.norm(line[-1]-line[0]),width.max(),np.linalg.norm(d[0]),np.linalg.norm(d[-1])])
    assert np.array_equal(np.asarray(marks),np.load(src/'changes.npy'))
    values=np.asarray(rows).reshape(-1,17,5)
    assert len(values)==len(selected)
    np.savez_compressed(D/'length.npz',ids=selected,values=values)
    write(dict(sha=sha(D/'length.npz'),seconds=time.time()-start,script=sha(Path(__file__))),D/'verified.json')
    print('geometry checked',values.shape,flush=True)
if __name__=='__main__':main()
