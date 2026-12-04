"""Generate diagnostic figures from a completed run (not precomputed paper figures)."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from eenkf.data import START,SCALES

REP=['ELM','ESMD-ELM','S-EnKF','E-Entropy','E-EnKF']

def plots(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((root/'run_manifest.json').read_text()); mark='SYNTHETIC SOFTWARE TEST — NOT STUDY DATA' if meta['synthetic'] else 'Retrospective evaluation (full-record ESMD)'
    def save(fig,name):
        fig.suptitle(mark,fontsize=10);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(out/(name+'.png'),dpi=170);plt.close(fig)
    for sc in SCALES:
        fig,ax=plt.subplots(4,1,figsize=(10,8),sharex=True)
        fs,axs=plt.subplots(2,2,figsize=(8,7))
        fv,axv=plt.subplots(2,2,figsize=(9,7))
        for j,st in enumerate(START):
            d=root/f'{st}_{sc}'
            if not (d/'forecasts.csv').exists(): continue
            a=pd.read_csv(d/'forecasts.csv',parse_dates=['date']); a=a[a.partition=='test']; b=a if sc=='monthly' else a[a.date.dt.year>=2018]
            ax[j].plot(b.date,b.Observed,label='Observed input',lw=1.5);ax[j].fill_between(b.date,.8*b.Observed,1.2*b.Observed,alpha=.14)
            for m in REP:ax[j].plot(b.date,b[m],label=m,lw=.75)
            ax[j].set_ylabel(f'{st}\nQ (m³/s)');ax[j].grid(alpha=.2)
            s=axs.flat[j]; lo=min(a[['Observed',*REP]].min());hi=max(a[['Observed',*REP]].max());s.plot([lo,hi],[lo,hi],':',lw=.8)
            for m in REP:s.scatter(a.Observed,a[m],s=5,alpha=.45,label=m)
            s.set(title=st,xlabel='Observed input (m³/s)',ylabel='Prediction (m³/s)')
            v=axv.flat[j];v.violinplot([a[m] for m in ['Observed',*REP]],showmedians=True,showmeans=True);v.set_xticks(range(1,7),['Input',*REP],rotation=25,ha='right');v.set_title(st);v.set_ylabel('Q (m³/s)')
        ax[0].legend(ncol=3,fontsize=7);axs.flat[0].legend(fontsize=7);save(fig,sc+'_hydrographs');save(fs,sc+'_scatter');save(fv,sc+'_distribution')
    metrics=pd.read_csv(root/'all_metrics.csv')
    for sc in SCALES:
        sub=metrics[metrics.resolution==sc];
        if sub.empty:continue
        pivot=sub.pivot(index='model',columns='station',values='NSE'); fig,ax=plt.subplots(figsize=(10,4.5));pivot.plot.bar(ax=ax);ax.set_ylabel('NSE');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8);save(fig,sc+'_NSE')
    # Component and PACF diagnostics corresponding to Figs. 3 and 4.
    for d in sorted(root.glob('*_*')):
        if not (d/'components.csv').exists():continue
        c=pd.read_csv(d/'components.csv',parse_dates=['date']);names=c.columns[1:];fig,ax=plt.subplots(len(names),1,figsize=(9,1.15*len(names)),sharex=True,squeeze=False)
        for i,n in enumerate(names):ax[i,0].plot(c.date,c[n],lw=.6);ax[i,0].set_ylabel(n,fontsize=8)
        save(fig,d.name+'_components')
        p=pd.read_csv(d/'pacf.csv');order=p.component.unique();v=p.pivot(index='component',columns='lag',values='PACF').loc[order];fig,ax=plt.subplots(figsize=(9,3.6));im=ax.imshow(v,aspect='auto',vmin=-1,vmax=1,cmap='RdBu');ax.set_yticks(range(len(order)),order);ax.set_xlabel('Lag');ax.set_xticks(np.arange(0,len(v.columns),5),v.columns[::5]);sel=p[p.selected];ax.scatter(sel.lag-1,[list(order).index(k) for k in sel.component],s=3,c='black');fig.colorbar(im,ax=ax,label='PACF');save(fig,d.name+'_PACF')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args();plots(a.results,a.out)
