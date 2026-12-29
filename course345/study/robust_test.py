"""Synthetic CPU checks only. python -m unittest study.robust_test"""
import json
import unittest
from multiprocessing.pool import ThreadPool
from unittest.mock import patch
import numpy as np
from study import robust as r


def fake(images,nets):
    # Deterministic toy classifier for testing, independent of real model/data.
    image = images[:,0].astype(float)
    logits = np.stack([image[:,::4,:].sum((1,2)), image[:,:,::4].sum((1,2)),
                       image[:,1::4,:].sum((1,2))],1)/400.
    for i,tag in enumerate(r.TAGS):
        p = np.exp(np.roll(logits,i,1)-logits.max(1,keepdims=True))
        yield tag,(p/p.sum(1,keepdims=True)).astype(np.float32)


class TestRobust(unittest.TestCase):
    def test_replay(self):
        p = np.array([[.5,.5],[.8,.2],[.1,.9],[.3,.7],[.3,.7],[.2,.8],[.7,.3]])
        b = np.array([0,3,4,7])
        y = np.array([0,0,1])
        np.testing.assert_array_equal(r.replay(p,b,y,'confidence',.5)[:,:2],[[1,0],[1,1],[1,1]])
        np.testing.assert_array_equal(r.replay(p,b,y,'stable',.6)[:,:2],[[2,0],[1,1],[2,1]])
        np.testing.assert_array_equal(r.replay(p,b,y,'stable',.99)[:,:2],[[3,1],[1,1],[3,0]])

    def test_search(self):
        a = np.array([[[2,1,1.,.01],[3,0,1.,.0],[1,1,.7,.2],[1,1,.8,.1]]])
        # Two premature errors. First one minimizes the true probability.
        self.assertEqual(r.choose(a,np.array([0]),np.array([[3]]))[0],0)
        self.assertEqual(r.choose(a,np.array([0]),np.array([[2]]))[0],3)
        np.testing.assert_array_equal(r.bootstrap(np.ones(18)),[1.,1.])

    def test_full_rerender_matches_suffix_replay(self):
        rng = np.random.default_rng(155)
        n = np.array([1,2,3,5,6,3,4])
        drawings = [[rng.integers(0,256,size=(rng.integers(1,15),2)).astype('f')
                     for _ in range(count)] for count in n]
        b,y = r.offsets(n),np.arange(len(n))%3
        images = np.stack([r.raster(d[:t])[:1] for d in drawings for t in range(1,len(d)+1)])
        clean = dict(fake(images,None))
        pos,m = r.positions(clean['gray'],b,drawings)
        q = {(tag,method):.65 for tag in r.TAGS for method in r.METHODS}
        bases = {(tag,h):r.replay(clean[tag],b,y,h,v) for (tag,h),v in q.items()}
        report = dict(rows=[],cases=[],comparisons=[])
        with ThreadPool(2) as pool,patch.object(r,'forward',fake):
            for loc,j in pos.items():
                a = r.candidates(pool,drawings,y,b,j,m,8,2,None,clean,q,bases)
                for i,d in enumerate(drawings):
                    for k in range(r.TRIALS):
                        z = r.edit(d,i,j[i],m[i],8,k)
                        shift = np.abs(np.concatenate(z)-np.concatenate(d))
                        self.assertEqual((shift==8).sum(),2*m[i])
                        self.assertEqual(np.count_nonzero(shift),2*m[i])
                        x = np.stack([r.raster(z[:t])[:1] for t in range(1,len(z)+1)])
                        for tag,p in fake(x,None):
                            for h in r.METHODS:
                                expected = r.replay(p,np.array([0,n[i]]),y[i:i+1],h,.65)
                                np.testing.assert_allclose(expected[0],a[tag,h][i,k])
                r.describe(report,a,drawings,list(map(str,range(len(n)))),['a','b','c'],
                           y,loc,j,m,8,q,bases)
        self.assertEqual(len(report['rows']),36)
        self.assertEqual(len(report['comparisons']),12)
        json.dumps(report,allow_nan=False)


if __name__ == '__main__':
    unittest.main()
