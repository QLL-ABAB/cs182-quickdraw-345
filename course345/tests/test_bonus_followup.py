import unittest
import numpy as np
from study.policy import Stream
from study.bonus_a import targets
from study.bonus_pair import two_step
from study.bonus_c import summarize
from study.robust import choose

def toy():
    s=Stream.__new__(Stream)
    s.n=np.array([1,5,2])
    s.start=np.array([0,1,6]);s.last=np.array([0,5,7])
    s.index=np.arange(8);s.t=np.array([1,1,2,3,4,5,1,2])
    s.y=np.array([0,1,0]);s.pred=np.array([0,0,1,0,1,1,1,0])
    s.conf=np.arange(8)/10;s.entropy=s.margin=s.conf
    s.same=(s.t>1)&(s.pred==np.roll(s.pred,1))
    return s

class Bonus(unittest.TestCase):
    def test_labels(self):
        mask,y,w=targets(toy())
        np.testing.assert_array_equal(np.flatnonzero(mask),[1,2,3,4,6])
        np.testing.assert_array_equal(y,[1,-1,1,0,1])
        np.testing.assert_array_equal(w,[1,0,1,0,1])
        np.testing.assert_array_equal(two_step(toy()),[0,0,.5,0,1])
    def test_no_future_or_previous_drawing(self):
        s=toy();x=s.features()
        s.conf[4:]=0
        np.testing.assert_array_equal(x[:4],s.features()[:4])
        np.testing.assert_array_equal(x[s.start,5],1)
        np.testing.assert_allclose(x[s.start,6],x[s.start,1])
    def test_query_order(self):
        a=np.array([[[2,0,.6,.6],[1,1,.51,.49],[2,1,.99,.01]]])
        np.testing.assert_array_equal(choose(a,np.array([0]),np.array([[2,0,.8,.8]])),[1])
    def test_policy_replay(self):
        class R:
            def predict(self,x):return np.where(x[:,0]==1,.3,.1)
        p=np.array([[.95,.05],[.7,.3],[.55,.45],[.1,.9]])
        v=summarize(p,np.array([0,1,4]),np.array([0,1]),R(),dict(value=.1,confidence=.6))
        np.testing.assert_array_equal(v['value'][:,:2],[[1,0],[2,0]])
        np.testing.assert_array_equal(v['confidence'][:,:2],[[1,0],[1,0]])
        np.testing.assert_array_equal(v['fixed'][:,:2],[[1,0],[3,1]])

if __name__=='__main__':unittest.main()
