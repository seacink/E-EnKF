"""Sections 2.2.3-2.2.4: fixed entropy and stochastic EnKF forecast fusion."""
import numpy as np
from scipy.special import xlogy
from .metrics import scores

def entropy_weights(training_forecasts):
    """Eq. (4). Manuscript does not specify E_i estimator; use min-max
    normalized prediction columns and normalized Shannon entropy.
    Constant columns receive maximum entropy; all-constant -> equal weights.
    """
    a=np.asarray(training_forecasts,float); span=np.ptp(a,axis=0)
    b=np.divide(a-a.min(axis=0),span,out=np.zeros_like(a),where=span>0)
    s=b.sum(axis=0); prob=np.divide(b,s,out=np.zeros_like(b),where=s>0)
    entropy=np.where(s>0,-np.sum(xlogy(prob,prob),axis=0)/np.log(len(a)),1.)
    d=np.clip(1-entropy,0,1); w=d/d.sum() if d.sum()>0 else np.full(a.shape[1],1/a.shape[1])
    return w,entropy

def enkf_fuse(forecasts, obs_train, train_mask, seed):
    """Scalar runoff state, H=1, N=3. Each time step uses the 3 base predictions
    as X_k; no recursive state transition beyond the base forecasting models.
    Reference selected once by in-sample training NSE (tie: column order).
    D = training residual sample variance; R_k is sample variance of random
    perturbations (Eq. 15), not D itself. No target observations at update.
    """
    f=np.asarray(forecasts,float); obs_train=np.asarray(obs_train,float)
    if f.ndim!=2 or f.shape[1]!=4 or train_mask.sum()!=len(obs_train): raise ValueError('Expected four members and aligned training targets')
    score=np.array([scores(obs_train,f[train_mask,j])['NSE'] for j in range(4)])
    if not np.isfinite(score).all(): raise ValueError('Reference NSE undefined')
    ref=int(np.argmax(score)); z=f[:,ref]; x=np.delete(f,ref,axis=1)
    D=float(np.var(z[train_mask]-obs_train,ddof=1)); rng=np.random.default_rng(seed)
    eps=rng.normal(0,np.sqrt(D),size=x.shape); p=np.var(x,axis=1,ddof=1); r=np.var(eps,axis=1,ddof=1)
    gain=np.divide(p,p+r,out=np.zeros_like(p),where=(p+r)>0)
    updated=x+gain[:,None]*(z[:,None]+eps-x)
    diag={'P':p,'R':r,'gain':gain,'reference':z,'prior_mean':x.mean(axis=1),'updated_mean':updated.mean(axis=1)}
    return updated.mean(axis=1),ref,D,score,diag,eps,updated
