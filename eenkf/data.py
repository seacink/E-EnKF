"""Table 1: station-specific chronological partitions and CSV validation."""
from pathlib import Path
import numpy as np
import pandas as pd

START = {'Maqu':1959, 'Tangnaihai':1956, 'Hongqi':1955, 'Xiangtang':1950}
SCALES = ('monthly', 'ten_day')

def calendar(start, end, scale):
    months = pd.date_range(f'{start}-01-01', f'{end}-12-01', freq='MS')
    if scale == 'monthly': return months
    if scale == 'ten_day':
        return pd.DatetimeIndex([d + pd.Timedelta(days=i) for d in months for i in (0,10,20)])
    raise ValueError('Unknown resolution')

def load_series(root, station, scale):
    """Dates label period starts (monthly day 1; ten-day days 1, 11, 21)."""
    path = Path(root) / f'{station}_{scale}.csv'
    df = pd.read_csv(path)
    if not {'date','runoff'}.issubset(df.columns):
        raise ValueError(f'{path}: expected date,runoff columns')
    dates = pd.DatetimeIndex(pd.to_datetime(df.date, format='%Y-%m-%d', errors='raise'))
    expected = calendar(START[station], 2022, scale)
    if not dates.equals(expected):
        raise ValueError(f'{path}: dates must exactly match Table 1, sorted, no missing or duplicate periods; expected {len(expected)} rows')
    values = pd.to_numeric(df.runoff, errors='raise').to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f'{path}: runoff must be finite and nonnegative (m3/s)')
    ntrain = int((dates.year <= 2012).sum())
    return dates, values, ntrain
