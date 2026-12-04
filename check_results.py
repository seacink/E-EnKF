#!/usr/bin/env python3
"""Audit local run outputs: metrics, decomposition, fixed weights and EnKF equations.

This checks numerical consistency, not reproduction of manuscript results.
No data are bundled, and this script does not alter any files.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from eenkf.pipeline import ORDER
from eenkf.learners import NAMES
from eenkf.data import START, SCALES, calendar
from eenkf.metrics import scores


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8, equal_nan=True)


def audit_task(folder):
    meta = json.loads((folder / 'audit.json').read_text())
    f = pd.read_csv(folder / 'forecasts.csv', parse_dates=['date'])
    if f.date.duplicated().any() or not f.date.is_monotonic_increasing:
        raise ValueError('Forecast dates must be unique and increasing')
    test = f.loc[f.partition.eq('test')]
    train = f.partition.eq('train').to_numpy()
    expected = calendar(2013, 2022, meta['resolution'])
    if not pd.DatetimeIndex(test.date).equals(expected):
        raise ValueError('Testing dates differ from Table 1')
    if not np.array_equal(train, f.date.dt.year.le(2012).to_numpy()):
        raise ValueError('Incorrect chronological split')
    metrics = pd.read_csv(folder / 'metrics.csv').set_index('model')
    if set(metrics.index) != set(ORDER) or not metrics.index.is_unique:
        raise ValueError('Missing or duplicate model metrics')
    for name in ORDER:
        row = scores(test.Observed.to_numpy(), test[name].to_numpy())
        for field in ('NSE', 'RMSE', 'MAPE', 'MAE', 'R2'):
            assert_close(metrics.loc[name, field], row[field])
        if metrics.loc[name, 'Grade'] != row['Grade'] or metrics.loc[name, 'n_test'] != len(test):
            raise ValueError(f'Grade or sample count mismatch: {name}')
    components = pd.read_csv(folder / 'components.csv', parse_dates=['date']).set_index('date')
    assert_close(components.loc[f.date].sum(axis=1), f.Observed)
    cp = pd.read_csv(folder / 'component_forecasts.csv', parse_dates=['date']).set_index('date').loc[f.date]
    for name in NAMES:
        cols = [c for c in cp.columns if c.endswith('__' + name)]
        if len(cols) != len(components.columns):
            raise ValueError('Component forecast columns incomplete')
        assert_close(cp[cols].sum(axis=1), f['ESMD-' + name])
    for kind in ('S', 'E'):
        cols = [name if kind == 'S' else 'ESMD-' + name for name in NAMES]
        mat = f[cols].to_numpy()
        fusion = meta['fusion'][kind]
        weights = np.array([fusion['weights'][name] for name in NAMES])
        assert_close(weights.sum(), 1.)
        if np.any(weights < 0):
            raise ValueError('Negative entropy weight')
        assert_close(mat @ weights, f[kind + '-Entropy'])
        ref = NAMES.index(fusion['reference'])
        observed = f.Observed.to_numpy()
        train_scores = [scores(observed[train], mat[train, j])['NSE'] for j in range(4)]
        if ref != int(np.argmax(train_scores)):
            raise ValueError('Reference selection is inconsistent with training NSE')
        z = mat[:, ref]
        x = np.delete(mat, ref, axis=1)
        assert_close(fusion['D'], np.var(z[train] - observed[train], ddof=1))
        diag = pd.read_csv(folder / f'{kind}_enkf_diagnostics.csv', parse_dates=['date']).set_index('date').loc[f.date]
        eps = diag[[f'epsilon_{i}' for i in range(1, 4)]].to_numpy()
        updated = diag[[f'updated_{i}' for i in range(1, 4)]].to_numpy()
        p, r = np.var(x, axis=1, ddof=1), np.var(eps, axis=1, ddof=1)
        gain = np.divide(p, p+r, out=np.zeros_like(p), where=p+r > 0)
        assert_close(diag.P, p)
        assert_close(diag.R, r)
        assert_close(diag.gain, gain)
        assert_close(diag.reference, z)
        assert_close(updated, x + gain[:, None] * (z[:, None] + eps - x))
        assert_close(updated.mean(axis=1), f[kind + '-EnKF'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    folders = [args.results / f'{st}_{sc}' for st in START for sc in SCALES]
    folders = [folder for folder in folders if folder.is_dir()]
    if not folders:
        parser.error('No station-resolution output directories found')
    failures = 0
    for folder in folders:
        try:
            audit_task(folder)
            print(f'PASS {folder.name}')
        except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
            failures += 1
            print(f'FAIL {folder.name}: {exc}')
    print(f'{len(folders)-failures}/{len(folders)} task audits passed; not a manuscript reproduction test.')
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
