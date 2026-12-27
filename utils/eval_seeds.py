"""Aggregate multi-seed test predictions: mean ± std of RMSE/MAPE plus high-flow RMSE.

Reads ext_results/<station>/<model>/seed<seed>_{pred,true}_raws.npy written by Exp_Main.test().

Metrics (raw flow space, after DAN truncation to a multiple of 100 windows):
  rmse_3d, mape_3d, rmse_4h, mape_4h : same definition as compute_metrics_dan, but unrounded.
      MAPE = mean(|pred - true| / (true + 1)), the +1 offset of DAN (sklearn MAPE on true+1,
      pred+1). Zero observed flow therefore gives denominator 1, i.e. absolute error in cfs.
      Reported as a fraction (0.05 = 5%).
  rmse_q95, rmse_q99 : RMSE pooled over all forecast points whose observed flow exceeds the
      95th / 99th percentile of observed test flow. Values below ZERO_TOL count as zero flow,
      so for intermittent stations where Q95 == 0 the Q95 set is "all non-zero flow".

Usage: python utils/eval_seeds.py [--seeds 2021 2022 2023 2024 2025] [--out results/seed_robustness.csv]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.metrics_dan import truncate_to_dan, _metric_per_window

STATIONS = ['Ross', 'Saratoga', 'UpperPen', 'SFC']
ZERO_TOL = 1e-3
WINDOW = 288
SHORT = 16


def windowed(pred, true, length):
    n = len(pred) // WINDOW
    rmse, mape = [], []
    for i in range(n):
        s = i * WINDOW
        _, _, r, m = _metric_per_window(pred[s:s + length], true[s:s + length])
        rmse.append(r)
        mape.append(m)
    return np.mean(rmse), np.mean(mape)


def high_flow_rmse(pred, true, q):
    thr = max(np.quantile(true, q), ZERO_TOL)
    sel = true > thr
    return np.sqrt(np.mean((pred[sel] - true[sel]) ** 2)), thr, sel.mean()


def evaluate(pred_raws, true_raws):
    pred, true = truncate_to_dan(pred_raws, true_raws, WINDOW)
    out = {}
    out['rmse_3d'], out['mape_3d'] = windowed(pred, true, WINDOW)
    out['rmse_4h'], out['mape_4h'] = windowed(pred, true, SHORT)
    out['rmse_q95'], out['thr_q95'], out['frac_q95'] = high_flow_rmse(pred, true, 0.95)
    out['rmse_q99'], out['thr_q99'], out['frac_q99'] = high_flow_rmse(pred, true, 0.99)
    out['zero_frac'] = np.mean(np.abs(true) < ZERO_TOL)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[2021, 2022, 2023, 2024, 2025])
    parser.add_argument('--model', default='dozerformer_Linear')
    parser.add_argument('--out', default='results/seed_robustness.csv')
    args = parser.parse_args()

    metrics = ['rmse_3d', 'mape_3d', 'rmse_4h', 'mape_4h', 'rmse_q95', 'rmse_q99']
    rows, summary = [], {}
    for st in STATIONS:
        per_seed = []
        for seed in args.seeds:
            base = os.path.join('ext_results', st, args.model, f'seed{seed}_')
            if not os.path.exists(base + 'pred_raws.npy'):
                print(f'[missing] {st} seed {seed}')
                continue
            r = evaluate(np.load(base + 'pred_raws.npy'), np.load(base + 'true_raws.npy'))
            r.update(station=st, seed=seed)
            per_seed.append(r)
            rows.append(r)
        if per_seed:
            summary[st] = per_seed

    print('\nPer seed:')
    print('station  seed  ' + '  '.join(f'{m:>9}' for m in metrics))
    for r in rows:
        print(f"{r['station']:8} {r['seed']}  " + '  '.join(f'{r[m]:9.4f}' for m in metrics))

    print('\nHigh-flow thresholds (observed test flow, cfs):')
    for st, rs in summary.items():
        r = rs[0]
        print(f"{st:8} zero-flow {100 * r['zero_frac']:.1f}% | Q95 thr {r['thr_q95']:.3f} "
              f"({100 * r['frac_q95']:.2f}% of points) | Q99 thr {r['thr_q99']:.3f} "
              f"({100 * r['frac_q99']:.2f}% of points)")

    print('\nMean ± std over seeds (sample std, ddof=1):')
    for st, rs in summary.items():
        cells = []
        for m in metrics:
            v = np.array([r[m] for r in rs])
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            dec = 4 if m.startswith('mape') else 3
            cells.append(f'{m}={v.mean():.{dec}f}±{sd:.{dec}f}')
        print(f'{st:8} (n={len(rs)}) ' + '  '.join(cells))

    print('\nLaTeX cells (RMSE | MAPE | RMSE>Q95 | RMSE>Q99):')
    for st, rs in summary.items():
        def cell(m, dec):
            v = np.array([r[m] for r in rs])
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            return f'{v.mean():.{dec}f} $\\pm$ {sd:.{dec}f}'
        print(f"{st}: {cell('rmse_3d', 2)} & {cell('mape_3d', 4)} & {cell('rmse_q95', 2)} & {cell('rmse_q99', 2)}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    keys = ['station', 'seed'] + metrics + ['thr_q95', 'frac_q95', 'thr_q99', 'frac_q99', 'zero_frac']
    with open(args.out, 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(str(r[k]) for k in keys) + '\n')
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
