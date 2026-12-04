"""Data behind discussion Figs. 13-15; no hard-coded published performance."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew
from eenkf.data import START,SCALES,load_series

def analyse(data,results,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];season=[];stats=[];within=[]
    for st in START:
        for sc in SCALES:
            d=Path(results)/f'{st}_{sc}'/'components.csv'
            if not d.exists():continue
            c=pd.read_csv(d).drop(columns='date');vs=c.var(ddof=0);den=vs.sum()
            for name in c:
                x=c[name].to_numpy();f=np.fft.rfftfreq(len(x),d=1 if sc=='monthly' else 1/3);pow=np.abs(np.fft.rfft(x-x.mean()))**2;pow[0]=0;centroid=np.sum(f*pow)/pow.sum() if pow.sum()>0 else np.nan
                rows.append({'station':st,'resolution':sc,'component':name,'centroid_period_months':1/centroid if centroid>0 else np.nan,'variance_share_percent':100*vs[name]/den if den>0 else np.nan})
        dates,x,_=load_series(data,st,'monthly');df=pd.DataFrame({'date':dates,'q':x});df=df[df.date.dt.year>=1959];q=df.q;stats.append({'station':st,'CV':q.std(ddof=0)/q.mean(),'moment_skewness':skew(q,bias=True)})
        for m,g in df.groupby(df.date.dt.month):season.append({'station':st,'month':m,'q25':g.q.quantile(.25)/q.mean(),'median':g.q.median()/q.mean(),'q75':g.q.quantile(.75)/q.mean()})
        dates,x,_=load_series(data,st,'ten_day');df=pd.DataFrame({'date':dates,'q':x});df=df[df.date.dt.year>=1959].copy();df['dev2']=(df.q-df.groupby(df.date.dt.to_period('M')).q.transform('mean'))**2
        for m,g in df.groupby(df.date.dt.month):within.append({'station':st,'month':m,'normalised_RMS':np.sqrt(g.dev2.mean())/df.q.mean()})
    for name,records in [('spectral_components',rows),('seasonal_profiles',season),('station_statistics',stats),('within_month_variability',within)]:pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
    met=pd.read_csv(Path(results)/'all_metrics.csv');p=met.pivot(index=['station','resolution'],columns='model',values='NSE');pd.DataFrame({'ESMD_ELM_minus_ELM':p['ESMD-ELM']-p['ELM'],'E_EnKF_minus_E_Entropy':p['E-EnKF']-p['E-Entropy']}).to_csv(out/'model_contrasts.csv');p=met.pivot(index=['station','model'],columns='resolution',values='NSE');(p['ten_day']-p['monthly']).rename('NSE_difference').to_csv(out/'resolution_contrasts.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args();analyse(a.data,a.results,a.out)
