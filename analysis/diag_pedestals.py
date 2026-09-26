"""
diag_pedestals.py - a per-channel pedestal from the data themselves.

The pipeline calls a channel active when its amplitude reaches a single global
threshold of a few ADC counts. That assumes every channel reads zero in the
absence of signal. It does not: a number of channels sit at a non-zero
baseline, and one at a baseline of 36 counts is "active" in every event, so it
contributes to the plane occupancy of Section 4.1 whether or not a particle
crossed the plane.

The pedestal of a channel is estimated as the median of its amplitude over all
events. That is robust as long as the channel carries real signal in fewer than
half the events, which holds everywhere in this instrument by a wide margin:
the busiest channel of the deep planes fires with genuine signal in about a
tenth of the events. The estimate needs no dedicated pedestal run.

Output: a CSV of plane, channel, pedestal, and the amplitude quantiles behind
it, for use with diag_channel_profile.py --pedestal.

Run:
    python analysis/diag_pedestals.py --config config/settings.yaml --out output/paper_plots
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
NBINS = 512          # amplitudes 0..510 in unit bins, plus one overflow bin


def quantile_from_hist(h, q):
    """The q-th quantile of a distribution held as a unit-bin histogram."""
    total = h.sum()
    if total == 0:
        return 0.0
    c = np.cumsum(h)
    return float(np.searchsorted(c, q * total))


def main():
    ap = argparse.ArgumentParser(description="Per-channel pedestals")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--sample', type=int, default=300000)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--out', default='output/paper_plots')
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    expected = cfg['geometry'].get('expected_channels', {})
    exclude = set(data_cfg.get('exclude_files', []) or [])
    nch = [int(expected.get(f'row_{i+1}', 72)) for i in range(8)]
    hist = [np.zeros((nch[i], NBINS), dtype=np.int64) for i in range(8)]
    n = seen = 0

    for ev in data_loader.iter_all_events(data_cfg['raw_dir'], years=data_cfg.get('years')):
        if ev.get('source_file') in exclude:
            continue
        seen += 1
        if (seen - 1) % args.stride != 0:
            continue
        with contextlib.redirect_stdout(_io.StringIO()):
            X_layers, _, Y_layers, _ = preprocessing.unify_layers(ev['arrays'], expected)
        n += 1
        for layers, idxs in ((X_layers, X_IDX), (Y_layers, Y_IDX)):
            for layer, idx in zip(layers, idxs):
                a = np.asarray(layer)
                k = min(len(a), nch[idx])
                b = np.clip(a[:k].astype(np.int64), 0, NBINS - 1)
                hist[idx][np.arange(k), b] += 1
        if n >= args.sample:
            break

    if n == 0:
        raise SystemExit("No events; check raw_dir, years and exclude_files.")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'pedestals.csv')
    rows = [('plane', 'proj', 'channel', 'pedestal', 'q25', 'q75', 'frac_at_or_below_pedestal')]
    summary = []
    for i in range(8):
        peds = []
        for c in range(nch[i]):
            h = hist[i][c]
            p = quantile_from_hist(h, 0.50)
            q25 = quantile_from_hist(h, 0.25)
            q75 = quantile_from_hist(h, 0.75)
            below = float(h[:int(p) + 1].sum() / max(h.sum(), 1))
            peds.append(p)
            rows.append((i + 1, ROW_PROJ[i], c, f"{p:.0f}", f"{q25:.0f}",
                         f"{q75:.0f}", f"{below:.4f}"))
        peds = np.array(peds)
        summary.append((i + 1, ROW_PROJ[i], nch[i], peds))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(rows)

    print(f"\nEvents used: {n} (examined {seen}); stride {args.stride}")
    print(f"Written: {path}\n")
    print("===== PASTE-BLOCK PEDESTALS v1 START =====")
    print(f"{'pl':>3} {'pr':>3} {'Nch':>4} {'median':>7} {'mean':>7} {'max':>6} "
          f"{'n>5':>5} {'n>20':>5}  worst channels (channel:pedestal)")
    for (p, proj, k, peds) in summary:
        order = np.argsort(peds)[::-1][:5]
        worst = " ".join(f"{int(c)}:{int(peds[c])}" for c in order if peds[c] > 0)
        print(f"{p:>3} {proj:>3} {k:>4} {np.median(peds):>7.0f} {peds.mean():>7.1f} "
              f"{peds.max():>6.0f} {(peds > 5).sum():>5} {(peds > 20).sum():>5}  {worst}")
    print("===== PASTE-BLOCK PEDESTALS v1 END =====")


if __name__ == '__main__':
    main()
