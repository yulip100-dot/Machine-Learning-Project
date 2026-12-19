import unittest
import numpy as np
from run import features

class TestCM(unittest.TestCase):
    def test_ordered_pair(self):
        data=np.frombuffer(bytes.fromhex('0100000002000000'*2+'0200000001000000'),dtype='<u8')
        x,y=features(data,128,42)
        self.assertEqual(sorted(y.tolist()),[1,2])
        self.assertEqual(x.shape,(2,8))
        self.assertTrue(np.all(x[:,-1]>=y))
    def test_collision(self):
        x,y=features(np.array([1,1,3,5],dtype='<u8'),1,42)
        self.assertTrue((x[:,:4]==4).all())
        self.assertTrue((x[:,4:7]==0).all())

class TestRouting(unittest.TestCase):
    def test_fallback_and_bounds(self):
        from routing import optimize
        y=np.array([1,5,3])
        s=np.array([2,5,8])
        lo=np.array([-2.,4.,3.])
        hi=np.array([8.,7.,12.])
        p=np.array([.1,.9,.5])
        part=(y,s,lo,hi,p,{'M4_PSML':np.where(p>.5,hi,lo)})
        _,r=optimize(part,part)
        self.assertEqual(r[0]['gamma'],.5)
        np.testing.assert_equal(part[-1]['M8_adaptive_bound'],y)

    def test_select_blend(self):
        from routing import select
        a=np.array([5.])
        g,_=select((a,a+2,a-2,a+2,np.array([.5]),{}))
        self.assertEqual(g,.55)
