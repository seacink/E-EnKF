import unittest
import numpy as np
from eenkf.data import calendar
from eenkf.esmd import decompose
from eenkf.features import screen,design
from eenkf.fusion import entropy_weights,enkf_fuse
from eenkf.metrics import scores

class CoreTests(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual(len(calendar(2013,2022,'monthly')),120)
        self.assertEqual(len(calendar(2013,2022,'ten_day')),360)
    def test_reconstruct(self):
        t=np.arange(360); x=np.sin(t/3)+np.cos(t/20)+t/100
        c,_,_=decompose(x,dict(curves=2,k_min=3,k_max=6,epsilon_fraction=.001,residual_extrema=4,max_modes=24))
        np.testing.assert_allclose(c.sum(axis=1),x,atol=1e-10)
    def test_pacf_training(self):
        r=np.random.default_rng(1);x=r.normal(size=200)
        a=screen(x,150,20);x[150:]=1000; b=screen(x,150,20)
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_allclose(a[1],b[1])
    def test_lags(self):
        x=np.arange(30.);i,s,y=design(x,[1,4],3)
        np.testing.assert_array_equal(s[0],[[3,0],[4,1],[5,2]])
        np.testing.assert_array_equal(y,x[i]);self.assertTrue(np.all(s<i[:,None,None]))
    def test_entropy(self):
        w,_=entropy_weights(np.column_stack([np.arange(20),np.ones(20),np.arange(20)**2,np.arange(20)**3]))
        self.assertAlmostEqual(w.sum(),1);self.assertEqual(w[1],0)
    def test_enkf_equations(self):
        a=np.arange(1.,21.); f=np.c_[a+.2*np.sin(a),a+2,a-1,a+3];tr=np.arange(20)<12
        y,r,D,s,d,e,u=enkf_fuse(f,a[tr],tr,1)
        self.assertEqual(r,0); self.assertAlmostEqual(D,np.var((f[:,0]-a)[tr],ddof=1))
        x=f[:,1:];np.testing.assert_allclose(d['P'],np.var(x,axis=1,ddof=1));np.testing.assert_allclose(d['R'],np.var(e,axis=1,ddof=1))
        np.testing.assert_allclose(u,x+d['gain'][:,None]*(f[:,0,None]+e-x));np.testing.assert_allclose(y,u.mean(axis=1))
    def test_zero_spread(self):
        a=np.arange(1.,21.); f=np.tile(a[:,None],(1,4));tr=np.arange(20)<12
        y,*_=enkf_fuse(f,a[tr],tr,1);np.testing.assert_allclose(y,a)
    def test_metrics(self):
        a=np.arange(1.,10.); s=scores(a,a);self.assertEqual(s['NSE'],1);self.assertEqual(s['RMSE'],0);self.assertAlmostEqual(s['R2'],1)
        self.assertAlmostEqual(scores(a,2*a)['R2'],1);self.assertLess(scores(a,2*a)['NSE'],1)
if __name__=='__main__':unittest.main()
