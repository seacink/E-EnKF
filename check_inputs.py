#!/usr/bin/env python3
"""Validate private runoff input files against Table 1; never write or modify input data."""
import argparse
from eenkf.data import START, SCALES, load_series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--station', choices=['all', *START], default='all')
    parser.add_argument('--resolution', choices=['all', *SCALES], default='all')
    args = parser.parse_args()
    failures = 0
    for station in START if args.station == 'all' else [args.station]:
        for scale in SCALES if args.resolution == 'all' else [args.resolution]:
            try:
                dates, q, ntrain = load_series(args.data, station, scale)
                print(f'PASS {station}/{scale}: {ntrain} training and {len(q)-ntrain} testing records')
            except (OSError, ValueError, KeyError) as exc:
                failures += 1
                print(f'FAIL {station}/{scale}: {exc}')
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
