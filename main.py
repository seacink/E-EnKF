#!/usr/bin/env python3
"""E-EnKF experiment runner. Run from repository root."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(var,'1')
import argparse,json,platform
from pathlib import Path
import pandas as pd
from importlib.metadata import version
from eenkf.data import START,SCALES
from eenkf.pipeline import run_task

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,help='Directory of station_resolution.csv files')
    p.add_argument('--out',required=True,help='New output directory')
    p.add_argument('--config',default='config/default.json')
    p.add_argument('--station',choices=['all',*START],default='all')
    p.add_argument('--resolution',choices=['all',*SCALES],default='all')
    p.add_argument('--synthetic',action='store_true',help='Mark synthetic example data explicitly')
    args=p.parse_args(); cfg=json.loads(Path(args.config).read_text()); out=Path(args.out)
    if (Path(args.data)/'SYNTHETIC_DATA.txt').exists() and not args.synthetic: p.error('Synthetic example requires --synthetic')
    if out.exists() and any(out.iterdir()): p.error('Output directory must be empty; avoid mixing runs')
    out.mkdir(parents=True,exist_ok=True)
    print('Retrospective full-record decomposition (Section 4.4); not operational validation.',flush=True)
    meta={'python':platform.python_version(),'platform':platform.platform(),'packages':{m:version(m) for m in ['numpy','pandas','scipy','scikit-learn','statsmodels','torch','matplotlib']},'synthetic':args.synthetic,'config':cfg}
    (out/'run_manifest.json').write_text(json.dumps(meta,indent=2))
    allrows=[]
    for st in START if args.station=='all' else [args.station]:
        for sc in SCALES if args.resolution=='all' else [args.resolution]:
            print(f'Running {st}, {sc}',flush=True)
            allrows.extend(run_task(args.data,out,st,sc,cfg,args.synthetic))
    pd.DataFrame(allrows).to_csv(out/'all_metrics.csv',index=False)
    print(f'Finished {len(allrows)} station-resolution-model evaluations.',flush=True)
if __name__=='__main__': main()
