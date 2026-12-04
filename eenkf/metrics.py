"""Section 2.2.5, Eqs. (18)-(22). R2 is squared Pearson correlation."""
import numpy as np

def scores(obs,pred):
    a,b=np.asarray(obs,float),np.asarray(pred,float)
    if a.shape!=b.shape or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Invalid paired observations')
    e=b-a; mse=np.mean(e**2); var=np.var(a)
    nse=1-mse/var if var>0 else np.nan
    return {'NSE':float(nse),'RMSE':float(np.sqrt(mse)), 'MAPE':float(np.mean(np.abs(e/a))*100) if np.all(a!=0) else np.nan,'MAE':float(np.mean(np.abs(e))), 'R2':float(np.corrcoef(a,b)[0,1]**2) if np.std(a)>0 and np.std(b)>0 else np.nan,'Grade':'A' if nse>.9 else 'B' if nse>=.7 else 'C' if nse>=.5 else 'Below C' if np.isfinite(nse) else 'Undefined'}
