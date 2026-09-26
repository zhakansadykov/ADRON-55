"""
diag_clipping.py - the second readout range, and what ignoring it costs.

The raw records carry more than one sensitivity range for some sections. The
reader keeps only the high-sensitivity rows, and a referee asked why. This
measures the answer instead of asserting it:

  * which sections have a second range at all;
  * how often the high range reaches the 4095-count ceiling of the digitizer,
    separately for the gamma block, the hadron block and the scintillator;
  * what the low range reads in the cells where the high one is clipped;
  * and, because the lateral profile of Section 4.2 is an amplitude sum over
    events, what that profile looks like with the clipped events removed.

Run:
    python analysis/diag_clipping.py --config config/settings.yaml --limit 60000
"""
import os
import sys
import io
import argparse
import contextlib
import collections

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader, preprocessing
from analysis.fig_transverse import layer_profile, width_metrics, X_IDX, Y_IDX, GAMMA_IDX

CEILING = 4095
RMAX, NBINS, PEDESTAL, WINDOW_CH, MIN_ROW_E = 1440.0, 12, 30.0, 5, 100.0


def per_file(args, data_cfg):
    """Gamma-block clipping run by run, straight from the raw text."""
    import glob
    import csv as _csv
    files = []
    for year in (data_cfg.get('years') or []):
        files += sorted(glob.glob(os.path.join(data_cfg['raw_dir'], str(year), '*.dat')))
    files = files[args.file_from:args.file_to]
    print(f"files: {len(files)}")
    rows = []
    for path in files:
        cur, cells, clip, rec, nev = {}, 0, 0, 0, 0
        for line in open(path, errors='ignore'):
            if line.startswith('|EVENT'):
                cur = {}
                nev += 1
                continue
            if ': ' not in line or 'sensitivity' not in line:
                continue
            p = line.split(': ')
            if len(p) < 3:
                continue
            name, lab = p[0].strip(), p[1].strip()
            if not name.endswith('_g'):
                continue
            try:
                a = np.array([int(x) for x in p[2].split()], dtype=np.int64)
            except ValueError:
                continue
            cur[(name, lab)] = a
            if (name, 'high sensitivity') in cur and (name, 'low sensitivity') in cur:
                h = cur.pop((name, 'high sensitivity'))
                l = cur.pop((name, 'low sensitivity'))
                if len(h) != len(l):
                    continue
                m = h >= CEILING
                cells += h.size
                clip += int(m.sum())
                rec += int((l[m] > 1000).sum())
        rows.append({'source_file': os.path.basename(path), 'n_events': nev,
                     'gamma_cells': cells, 'clipped': clip,
                     'clipped_frac': round(clip / cells, 6) if cells else 0.0,
                     'low_above_1000': rec})
    rows.sort(key=lambda r: -r['clipped_frac'])
    print(f"\n{'file':>22} {'events':>8} {'clipped frac':>13} {'clipped cells':>14} {'low>1000':>9}")
    for r in rows[:12]:
        print(f"{r['source_file']:>22} {r['n_events']:>8,} {r['clipped_frac']:>13.5f} "
              f"{r['clipped']:>14,} {r['low_above_1000']:>9,}")
    tot_c = sum(r['clipped'] for r in rows)
    tot_n = sum(r['gamma_cells'] for r in rows)
    print(f"\nover these files: {tot_c:,} of {tot_n:,} gamma cells clipped ({tot_c/max(1,tot_n):.5f})")
    top = rows[0]
    print(f"the worst run alone carries {top['clipped']/max(1,tot_c):.3f} of them")
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
            w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Written: {args.csv}")


def main():
    ap = argparse.ArgumentParser(description="Second readout range and clipping")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--limit', type=int, default=60000, help="events to process")
    ap.add_argument('--skip', type=int, default=0)
    ap.add_argument('--good-runs-only', action='store_true',
                    help="drop the files listed as bad runs in the configuration, "
                         "which is the sample Sections 4.1 and 4.2 are measured on")
    ap.add_argument('--npz', default=None,
                    help="write the accumulated profiles so that several calls can be summed")
    ap.add_argument('--per-file', action='store_true',
                    help="skip the profile work and report the gamma-block clipping rate "
                         "run by run, over every raw file")
    ap.add_argument('--file-from', type=int, default=0)
    ap.add_argument('--file-to', type=int, default=10000)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--min-total-energy', type=float, default=None,
                    help="trigger-equivalent cut; taken from the configuration when absent")
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    if args.per_file:
        return per_file(args, data_cfg)
    expected = cfg['geometry'].get('expected_channels', {})
    cw = cfg['geometry']['channel_width']
    ped_trig = cfg['filters'].get('hit_threshold', 5)
    trigger = (args.min_total_energy if args.min_total_energy is not None
               else cfg['filters'].get('min_total_energy', 500))
    r_edges = np.linspace(0, RMAX, NBINS + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

    # raw-row bookkeeping, before the assembly throws the second range away
    cells = collections.Counter()
    clipped = collections.Counter()
    low_at_clip = []
    ratio = []
    # lateral profiles, all events and clipped-free events
    acc = {(sel, blk): np.zeros(NBINS) for sel in ('all', 'clean') for blk in ('gamma', 'hadron')}
    n_used = n_clip = seen = 0
    exclude = set(data_cfg.get('exclude_files', []) or []) if args.good_runs_only else set()
    if exclude:
        print(f"excluding {len(exclude)} bad-run files")

    for ev in data_loader.iter_all_events(data_cfg['raw_dir'], years=data_cfg.get('years')):
        if ev.get('source_file') in exclude:
            continue
        seen += 1
        if seen <= args.skip:
            continue
        raw = ev.get('raw_rows') or {}
        # data_loader keeps only the high-sensitivity arrays, so the raw lines are
        # re-read here from the event's own text
        lows, highs = {}, {}
        for line in ev.get('lines', []):
            if ': ' not in line or 'sensitivity' not in line:
                continue
            p = line.split(': ')
            if len(p) < 3:
                continue
            name, lab = p[0].strip(), p[1].strip()
            try:
                a = np.array([int(x) for x in p[2].split()], dtype=np.int64)
            except ValueError:
                continue
            blk = 'scinti' if name == 'scinti' else ('gamma' if name.endswith('_g') else 'hadron')
            cells[(blk, lab)] += a.size
            clipped[(blk, lab)] += int((a >= CEILING).sum())
            if lab == 'high sensitivity':
                highs[name] = a
            elif lab == 'low sensitivity':
                lows[name] = a          # 'midi sensitivity' belongs to the
                                        # scintillator, which is a different
                                        # detector and is not paired here
        for name, hi in highs.items():
            lo = lows.get(name)
            if lo is None or len(lo) != len(hi):
                continue
            for i in np.where(hi >= CEILING)[0]:
                low_at_clip.append(int(lo[i]))
            # the ratio between the two ranges, where both are on scale
            both = (hi > 200) & (hi < CEILING) & (lo > 0)
            if both.any():
                ratio.extend((hi[both] / lo[both]).tolist())

        gamma_clipped = any((a >= CEILING).any() for nm, a in highs.items()
                            if nm.endswith('_g'))

        with contextlib.redirect_stdout(io.StringIO()):
            X_layers, _, Y_layers, _ = preprocessing.unify_layers(ev['arrays'], expected)
        tot = 0.0
        for layer in list(X_layers) + list(Y_layers):
            a = np.asarray(layer, dtype=np.float64)
            tot += float(a[a >= ped_trig].sum())
        if tot >= trigger:
            n_used += 1
            if gamma_clipped:
                n_clip += 1
            for layers, idxs in ((X_layers, X_IDX), (Y_layers, Y_IDX)):
                for layer, idx in zip(layers, idxs):
                    prof = layer_profile(layer, cw, r_edges, PEDESTAL, WINDOW_CH, MIN_ROW_E)
                    if prof is None:
                        continue
                    blk = 'gamma' if idx in GAMMA_IDX else 'hadron'
                    acc[('all', blk)] += prof
                    if not gamma_clipped:
                        acc[('clean', blk)] += prof
        if seen >= args.skip + args.limit:
            break

    print(f"events read: {seen:,}; above the trigger-equivalent cut: {n_used:,}; "
          f"with a clipped gamma channel: {n_clip:,} ({n_clip / max(1, n_used):.4f})\n")

    print(f"{'block':>8} {'range':>18} {'cells':>12} {'at 4095':>10} {'fraction':>10}")
    for k in sorted(cells):
        print(f"{k[0]:>8} {k[1]:>18} {cells[k]:>12,} {clipped[k]:>10,} {clipped[k]/cells[k]:>10.5f}")

    if low_at_clip:
        lo = np.array(low_at_clip)
        print(f"\nwhere the gamma high range is clipped ({len(lo):,} cells), the low range reads: "
              f"median {np.median(lo):.0f}, above 100 in {np.mean(lo > 100):.4f} of them, "
              f"above 1000 in {np.mean(lo > 1000):.4f}, max {lo.max()}")
    if ratio:
        r = np.array(ratio)
        print(f"high/low ratio where both are on scale ({len(r):,} cells): median {np.median(r):.0f}, "
              f"16-84 percentile [{np.percentile(r, 16):.0f}, {np.percentile(r, 84):.0f}]")

    if args.npz:
        os.makedirs(os.path.dirname(os.path.abspath(args.npz)), exist_ok=True)
        np.savez(args.npz, counts=np.array([seen, n_used, n_clip]),
                 **{f"{sel}_{blk}": acc[(sel, blk)] for sel in ('all', 'clean')
                    for blk in ('gamma', 'hadron')},
                 cells=np.array([cells[k] for k in sorted(cells)], dtype=float),
                 clipped=np.array([clipped[k] for k in sorted(cells)], dtype=float),
                 keys=np.array([f"{k[0]}|{k[1]}" for k in sorted(cells)]))
        print(f"Written: {args.npz}")

    print(f"\n{'block':>8} {'selection':>12} {'sum ADC':>14} {'RMS (m)':>9} {'R90 (m)':>9}")
    for blk in ('gamma', 'hadron'):
        for sel in ('all', 'clean'):
            p = acc[(sel, blk)]
            rms, r90 = width_metrics(r_centers, p)
            print(f"{blk:>8} {sel:>12} {p.sum():>14,.0f} {rms/1000:>9.3f} {r90/1000:>9.3f}")


if __name__ == '__main__':
    main()
