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
