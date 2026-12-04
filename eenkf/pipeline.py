"""Complete manuscript protocol: all 12 models for one station/resolution."""
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from .data import load_series
from .esmd import decompose
from .features import screen,design
from .learners import predict_four,NAMES
from .fusion import entropy_weights,enkf_fuse
from .metrics import scores

ORDER = [*NAMES,'S-Entropy','S-EnKF', *['ESMD-'+m for m in NAMES],'E-Entropy','E-EnKF']

def run_task(root,out,station,scale,cfg,synthetic=False):
    dates,q,ntrain=load_series(root,station,scale)
    dest=Path(out)/f'{station}_{scale}'; dest.mkdir(parents=True,exist_ok=True)
    # Section 4.4: retrospective full-record decomposition before the split.
    c,scan,k0=decompose(q,cfg['esmd']); labels=[f'IMF{i+1}' for i in range(c.shape[1]-1)]+['RES']
    pd.DataFrame(c,columns=labels,index=dates).rename_axis('date').to_csv(dest/'components.csv')
    pd.DataFrame(scan).to_csv(dest/'esmd_scan.csv',index=False)
    err=float(np.max(np.abs(c.sum(axis=1)-q)))
    if not np.allclose(c.sum(axis=1),q,atol=1e-10,rtol=1e-12): raise ArithmeticError('Reconstruction failed')
    maxlag=20 if scale=='monthly' else 60
    records=[]; parts={}; trainlogs={}
    for j,(name,x) in enumerate([('Runoff',q),*zip(labels,c.T)]):
        lags,a,threshold=screen(x,ntrain,maxlag)
        for lag,v in enumerate(a,1): records.append({'component':name,'lag':lag,'PACF':v,'threshold':threshold,'selected':lag in lags})
        idx,seq,y=design(x,lags,cfg['learners']['steps']); tr=idx<ntrain
        pred,log=predict_four(seq,y,tr,cfg['learners'],cfg['seed']+j)
        trainlogs[name]={'lags':lags.tolist(),**log}
        parts[name]=pd.DataFrame(pred,index=idx,columns=NAMES)
    pd.DataFrame(records).to_csv(dest/'pacf.csv',index=False)
    ix=parts['Runoff'].index
    for part in parts.values(): ix=ix.intersection(part.index)
    ix=ix.to_numpy(); tr=ix<ntrain
    if len(ix[~tr])!=len(q)-ntrain: raise ValueError('Incomplete testing period')
    raw=parts['Runoff'].loc[ix].to_numpy(); hybrid=sum(parts[k].loc[ix].to_numpy() for k in labels)
    cp=pd.concat({k:parts[k].loc[ix] for k in labels},axis=1)
    cp.columns=['__'.join(k) for k in cp.columns]; cp.index=dates[ix]; cp.rename_axis('date').to_csv(dest/'component_forecasts.csv')
    f={}; meta={}
    for kind,mat in [('S',raw),('E',hybrid)]:
        for j,name in enumerate(NAMES): f[name if kind=='S' else 'ESMD-'+name]=mat[:,j]
        w,e=entropy_weights(mat[tr]); f[kind+'-Entropy']=mat@w
        fused,ref,D,s,diag,eps,updated=enkf_fuse(mat,q[ix[tr]],tr,cfg['seed']+(100 if kind=='S' else 200))
        f[kind+'-EnKF']=fused
        meta[kind]={'reference':NAMES[ref],'members':[m for m in NAMES if m!=NAMES[ref]],'training_NSE':dict(zip(NAMES,s.tolist())), 'D':D,'entropy':dict(zip(NAMES,e.tolist())),'weights':dict(zip(NAMES,w.tolist()))}
        frame=pd.DataFrame(diag,index=dates[ix]);
        for j in range(3): frame[f'epsilon_{j+1}']=eps[:,j]; frame[f'updated_{j+1}']=updated[:,j]
        frame.rename_axis('date').to_csv(dest/f'{kind}_enkf_diagnostics.csv')
    forecast=pd.DataFrame({'Observed':q[ix],**{m:f[m] for m in ORDER}},index=dates[ix]); forecast.index.name='date'
    forecast.insert(0,'partition',np.where(tr,'train','test'))
    forecast.to_csv(dest/'forecasts.csv')
    rows=[{'station':station,'resolution':scale,'model':m,'n_test':int((~tr).sum()),**scores(q[ix[~tr]],f[m][~tr])} for m in ORDER]
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
    p=Path(root)/f'{station}_{scale}.csv'
    audit={'station':station,'resolution':scale,'synthetic':synthetic,'input_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'full_record_ESMD':True,'n_train':ntrain,'n_train_aligned':int(tr.sum()),'n_test':int((~tr).sum()),'IMFs':len(labels)-1,'K0':k0,'max_reconstruction_error':err,'models':trainlogs,'fusion':meta,'config':cfg}
    (dest/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return rows
