"""
diag_signal_map.py - where each plane delivers track-like signal.

The tag-and-probe efficiency of `diag_plane_efficiency.py` is measured only
where a probe exists, and a probe exists only where two OTHER planes already
fired. Its channel distribution is therefore shaped by the tags, not by the
probe plane, and about six channels per plane carry most of the probes. That
says nothing about the rest of the plane.

This measures the rest of the plane directly and without any track: the
fraction of events in which a channel carries an amplitude large enough to
belong to a real particle rather than to a baseline. No tag, no prediction, no
selection beyond the good-run list, so the full width is sampled evenly.

The two measurements answer different halves of the same question and are meant
to be used together: the tag-and-probe fixes the LEVEL of a plane's efficiency,
this map fixes its SHAPE across the channels.

Run:
    python analysis/diag_signal_map.py --config config/settings.yaml \
        --sample 300000 --big 2000
"""
import os
import sys
import io as _io
import csv
import argparse
import contextlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader, preprocessing
from src.geometry import default_detector

_DET = default_detector()
X_IDX = _DET.plane_indices('X', 'bottom_up')
Y_IDX = _DET.plane_indices('Y', 'bottom_up')
ROW_PROJ = ['X', 'Y', 'X', 'Y', 'X', 'Y', 'X', 'Y']


def main():
    ap = argparse.ArgumentParser(description="Per-channel large-signal map")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--sample', type=int, default=300000)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--big', type=float, default=2000.0,
                    help="amplitude above which a channel is taken to carry a "
                         "real particle rather than a baseline; the measured "
                         "baselines sit at tens of counts and a track cluster "
                         "at about 10^5, so the map is insensitive to this "
                         "over a wide range")
    ap.add_argument('--out', default='output/paper_plots')
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    expected = cfg['geometry'].get('expected_channels', {})
    exclude = set(data_cfg.get('exclude_files', []) or [])
    nch = [int(expected.get(f'row_{i+1}', 72)) for i in range(8)]
    cnt = [np.zeros(nch[i]) for i in range(8)]
    n = seen = 0

    for ev in data_loader.iter_all_events(data_cfg['raw_dir'], years=data_cfg.get('years')):
        if ev.get('source_file') in exclude:
            continue
        seen += 1
        if (seen - 1) % args.stride != 0:
            continue
        n += 1
        with contextlib.redirect_stdout(_io.StringIO()):
            X_layers, _, Y_layers, _ = preprocessing.unify_layers(ev['arrays'], expected)
        for layers, idxs in ((X_layers, X_IDX), (Y_layers, Y_IDX)):
            for layer, idx in zip(layers, idxs):
                a = np.asarray(layer, dtype=np.float64)
                k = min(len(a), nch[idx])
                cnt[idx][:k] += (a[:k] >= args.big)
        if n >= args.sample:
            break

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'signal_map.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['plane', 'proj', 'channel', 'n_events', 'n_big', 'rate',
                    'rate_over_plane_median'])
        for p in range(8):
            r = cnt[p] / n
            med = np.median(r[r > 0]) if (r > 0).any() else 1.0
            for c in range(nch[p]):
                w.writerow([p + 1, ROW_PROJ[p], c, n, int(cnt[p][c]),
                            f"{r[c]:.5f}", f"{r[c] / med:.4f}" if med > 0 else ''])

    print(f"\nEvents used: {n} (examined {seen}); threshold {args.big:g} ADC")
    print(f"Written: {path}\n")
    print("===== PASTE-BLOCK SIGNAL-MAP v1 START =====")
    print(f"{'pl':>3} {'pr':>3} {'Nch':>4} {'median rate':>12} {'live':>6} "
          f"{'weak':>6} {'dead':>6}   weak/dead region")
    for p in range(8):
        r = cnt[p] / n
        med = np.median(r[r > 0]) if (r > 0).any() else 0.0
        live = int((r >= 0.5 * med).sum())
        weak = int(((r < 0.5 * med) & (r > 0.05 * med)).sum())
        dead = int((r <= 0.05 * med).sum())
        bad = np.where(r < 0.5 * med)[0]
        rng = ''
        if bad.size:
            runs, start = [], bad[0]
            for i in range(1, len(bad)):
                if bad[i] != bad[i - 1] + 1:
                    runs.append((start, bad[i - 1])); start = bad[i]
            runs.append((start, bad[-1]))
            rng = ' '.join(f"{a}-{b}" if b > a else f"{a}" for a, b in runs[:4])
        print(f"{p+1:>3} {ROW_PROJ[p]:>3} {nch[p]:>4} {med:>12.4f} {live:>6} "
              f"{weak:>6} {dead:>6}   {rng}")
    print("===== PASTE-BLOCK SIGNAL-MAP v1 END =====")


if __name__ == '__main__':
    main()
