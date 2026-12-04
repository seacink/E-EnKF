"""Section 2.2.2: training-only PACF and one-step lagged predictors."""
import numpy as np
from statsmodels.tsa.stattools import pacf

def screen(x, ntrain, maxlag):
    tr=np.asarray(x[:ntrain],float)
    if maxlag>=ntrain//2: raise ValueError('Insufficient training samples for PACF')
    if np.std(tr)==0: a=np.r_[1.,np.zeros(maxlag)]
    else: a=pacf(tr,nlags=maxlag,method='ywm')  # unadjusted Yule-Walker, configurable choice documented
    threshold=1.96/np.sqrt(ntrain)
    lags=np.flatnonzero(np.abs(a[1:])>threshold)+1
    return (lags if len(lags) else np.array([1])), a[1:], threshold

def design(x,lags,steps):
    """LSTM receives a sequence of lag-feature vectors; other learners use last vector.
    All learners share target indices and use strictly earlier component values.
    """
    lags=np.asarray(lags,int)
    if min(lags)<1 or steps<1: raise ValueError('Lags and steps must be positive')
    idx=np.arange(max(lags)+steps-1,len(x))
    offsets=np.arange(steps-1,-1,-1)
    seq=x[idx[:,None,None]-offsets[None,:,None]-lags[None,None,:]]
    return idx,seq,x[idx]
