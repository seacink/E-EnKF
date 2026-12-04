"""Section 2.2.1, Eqs. (1)-(3): midpoint-based ESMD.
Unspecified choices are exposed in config; this is not the original experiment code.
"""
import numpy as np
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline

def extrema(x):
    return np.sort(np.r_[find_peaks(x)[0], find_peaks(-x)[0]])

def internal_mean(x, p):
    e = extrema(x)
    if len(e) < 3:
        return None
    t = np.arange(len(x), dtype=float)
    a = (e[:-1] + e[1:]) / 2
    b = (x[e[:-1]] + x[e[1:]]) / 2
    # Boundary midpoint values: linear extrapolation of nearest internal midpoints.
    left = b[0] + (t[0]-a[0])*(b[1]-b[0])/(a[1]-a[0])
    right = b[-1] + (t[-1]-a[-1])*(b[-1]-b[-2])/(a[-1]-a[-2])
    curves = []
    for j in range(p):
        xx = np.r_[t[0], a[j::p], t[-1]]
        yy = np.r_[left, b[j::p], right]
        if len(xx) < 4: curves.append(np.interp(t, xx, yy))
        else: curves.append(CubicSpline(xx, yy, bc_type='natural')(t))
    return np.mean(curves, axis=0)

def sift(x, k, cfg, eps):
    res = x.copy(); modes = []; stop = 'residual_extrema'
    for _ in range(cfg['max_modes']):
        if len(extrema(res)) <= cfg['residual_extrema']: break
        h = res.copy()
        for _ in range(k):
            mean = internal_mean(h, cfg['curves'])
            if mean is None: break
            h -= mean
            if np.max(np.abs(mean)) <= eps: break
        if not np.isfinite(h).all(): raise FloatingPointError('Nonfinite ESMD component')
        if np.linalg.norm(h) <= np.finfo(float).eps * max(1., np.linalg.norm(res)):
            stop = 'negligible_mode'; break
        if np.allclose(h, res, rtol=1e-12, atol=eps*1e-6):
            stop = 'no_sifting_progress'; break
        modes.append(h); res = res - h
    else: stop = 'max_modes_safety_cap'
    return np.column_stack([*modes, res]), stop

def decompose(x, cfg):
    x = np.asarray(x, float)
    if x.ndim != 1 or len(x)<4 or not np.isfinite(x).all(): raise ValueError('Invalid ESMD input')
    if cfg['curves']<1 or cfg['residual_extrema']<2 or cfg['max_modes']<1 or not 1<=cfg['k_min']<=cfg['k_max'] or cfg['epsilon_fraction']<0: raise ValueError('Invalid ESMD settings')
    sd = np.std(x); eps = cfg['epsilon_fraction'] * sd
    scan = []
    if sd == 0:
        return x[:,None], [{'K':cfg['k_min'],'G':0.,'IMFs':0,'stop':'constant'}], cfg['k_min']
    for k in range(cfg['k_min'],cfg['k_max']+1):
        c, stop = sift(x,k,cfg,eps)
        scan.append({'K':k,'G':float(np.std(x-c[:,-1])/sd),'IMFs':c.shape[1]-1,'stop':stop})
    # Prefer completed decompositions; fail rather than silently optimize a truncated scan.
    eligible = [s for s in scan if s['stop']=='residual_extrema']
    if not eligible: raise RuntimeError('No ESMD candidate satisfied residual threshold; inspect settings')
    k0 = min(eligible,key=lambda s:(s['G'],s['K']))['K']
    c,_ = sift(x,k0,cfg,eps)
    return c,scan,k0
