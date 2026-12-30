"""Read case labels from the provided class list and validate original IDs in the course archive."""
import gzip,json,zipfile
from audit32 import O,put,np
def main():
    with np.load(O/'retain38'/'third.npz') as z:d=dict(z)
    arc=zipfile.ZipFile(O.parent/'data/raw/01-quickdraw-345.zip')
    names=arc.read('categories.txt').decode('utf-8-sig').splitlines()
    assert len(names)==345
    y=d['y'];n=d['n'];t=d['global_wait_t'];idx=n.cumsum()-n+t-1
    c=d['latest'][idx];h=d['cross'][idx]
    out=['# 同一时刻，保留上一笔答案的正反例','',
        '第三组，每张原图有八个首笔改动版本。编辑序号从 1 开始。每类情形选仍未画完时交卷的前四个不同类别。该筛选只用于展示。','',
        '变化|原画 ID|版本|交卷笔 / 总笔|真实类|当前答案|保留的上笔答案|未改原图停笔及答案','---|---|---|---|---|---|---|---']
    for label,ok in [('改对',(c!=y)&(h==y)),('改错',(c==y)&(h!=y))]:
        seen=set()
        for i in np.flatnonzero(ok&(t<n)):
            j=i-i%9
            if i==j or y[i] in seen:continue
            word=names[y[i]];key=d['ids'][i]
            assert t[i]>1 and h[i]==d['latest'][idx[i]-1]
            with gzip.GzipFile(fileobj=arc.open(word+'.ndjson.gz')) as f:
                hit=next(json.loads(s) for s in f if str(key).encode() in s)
            assert int(hit['key_id'])==key and hit['word']==word and len(hit['drawing'])==n[i]
            out.append(f'{label}|{key}|{i%9}|{t[i]} / {n[i]}|{word}|{names[c[i]]}|{names[h[i]]}|{t[j]} {names[c[j]]}')
            seen.add(y[i])
            if len(seen)==4:break
        assert len(seen)==4
    put(O/'round38'/'正反例.md','\n'.join(out)+'\n')
if __name__=='__main__':main()
