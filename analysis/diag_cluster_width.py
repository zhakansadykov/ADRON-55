"""
diag_cluster_width.py - how wide are the measured clusters, and what does that
do to the reconstructed slope.

Why it exists. The toy Monte Carlo (analysis/toymc_acceptance.py) writes ONE
channel per crossed plane, so every simulated centroid is an integer and the
per-plane coordinate resolution is the pitch over sqrt(12) = 34.6 mm. The data
use the amplitude-weighted centroid of a contiguous run of channels, which is
finer whenever the run is longer than one channel. If the real clusters are
wide, the two differ in angular resolution, and every comparison of angular
distributions between data and model is biased by that difference alone.

This script measures, on single 3D tracks, the cluster size and centroid in
every plane and the slope that comes out of them.

Run:
    python analysis/diag_cluster_width.py --config config/settings.yaml \
        --limit 40000 --min-rows 6 --csv output/paper_plots/cluster_width.csv
"""
import os
import sys
import argparse
import contextlib
import io
import csv as _csv
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader, preprocessing, event_quality, tracker
from src.preprocessing import channel_to_mm
from src.tracker import get_layer_height

QUALITY_ORDER = {'EXCELLENT': 4, 'GOOD': 3, 'POOR': 2, 'NOISE': 1, 'NOT_ANALYZED': 0}
X_ROWS = (2, 4, 6)
Y_ROWS = (3, 5, 7)


def _decode(x):
    return x.decode() if isinstance(x, (bytes, bytearray)) else str(x)


def load_target_ids(catalog_path, min_quality):
    import h5py
    thr = QUALITY_ORDER.get(min_quality, 3)
    targets = set()
    with h5py.File(catalog_path, 'r') as hf:
        meta = hf['metadata']
        ids = meta['event_id'][:]
        status = meta['filter_status'][:]
        qcls = meta['quality_class'][:] if 'quality_class' in meta else None
        for i in range(len(ids)):
            if _decode(status[i]) != 'passed':
                continue
            q = _decode(qcls[i]) if qcls is not None else 'NOT_ANALYZED'
            if QUALITY_ORDER.get(q, 0) >= thr:
                targets.add(int(ids[i]))
    return targets


def main():
    ap = argparse.ArgumentParser(description="Cluster size and centroid on single tracks")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--min-quality', default='GOOD', choices=list(QUALITY_ORDER.keys()))
    ap.add_argument('--limit', type=int, default=40000)
    ap.add_argument('--skip', type=int, default=0,
                    help="skip this many selected events before starting; with --limit "
                         "it splits one pass over the data into calls short enough to "
                         "finish inside the shell time limit")
    ap.add_argument('--min-rows', type=int, default=6)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--core', type=int, default=3,
                    help="half-width, in channels, of the core window around the peak "
                         "channel used for the core centroid")
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    catalog = os.path.join(data_cfg['processed_dir'], data_cfg['catalog_file'])
    targets = load_target_ids(catalog, args.min_quality)
    print(f"To process: {len(targets)} events (limit {args.limit})")

    rows = []
    size_hist = defaultdict(lambda: defaultdict(int))   # (n_rows, layer) -> size -> count
    done = 0

    for ev in data_loader.iter_all_events(data_cfg['raw_dir'], years=data_cfg.get('years')):
        if ev['global_id'] not in targets:
            continue
        done += 1
        if done <= args.skip:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            X_layers, _, Y_layers, _ = preprocessing.unify_layers(
                ev['arrays'], cfg['geometry'].get('expected_channels', {}))
            stats = data_loader.compute_event_stats(ev, hit_threshold=cfg['filters']['hit_threshold'])
            report = event_quality.analyze_event(
                ev['global_id'], ev['event_time'], X_layers, Y_layers, stats, cfg)
            res = tracker.reconstruct_3d(report, cfg)

        t3d = res['tracks_3d']
        if len(t3d) == 1:
            t = t3d[0]
            n_rows = len(set(w[2] for w in t.hits_weights))
            if n_rows < args.min_rows:
                continue
            # the clusters that made this track, by plane
            xt = [q for q in report.tracks if q.track_id == t.x_track_id and q.projection == 'X']
            yt = [q for q in report.tracks if q.track_id == t.y_track_id and q.projection == 'Y']
            if not xt or not yt:
                continue
            hits = {}
            for h in list(xt[0].hits) + list(yt[0].hits):
                hits[h.layer_idx] = h
            for li, h in hits.items():
                size_hist[(n_rows, li)][h.size] += 1
            rec = {'event_id': ev['global_id'], 'n_rows': n_rows,
                   'slope_x': t.slope_x, 'slope_y': t.slope_y,
                   'zenith_deg': t.zenith_deg, 'azimuth_deg': t.azimuth_deg,
                   'energy': t.energy}
            zz, cen_mm, peak_mm, core_mm = {}, {}, {}, {}
            for li in X_ROWS + Y_ROWS:
                h = hits.get(li)
                rec[f'size_{li}'] = h.size if h else 0
                rec[f'cen_{li}'] = round(h.centroid, 4) if h else ''
                rec[f'amp_{li}'] = round(h.total_amplitude, 1) if h else ''
                if h is None:
                    rec[f'peak_{li}'] = ''
                    rec[f'core_{li}'] = ''
                    rec[f'fcore_{li}'] = ''
                    continue
                ch = np.asarray(h.channels, dtype=float)
                am = np.asarray(h.amplitudes, dtype=float)
                kpk = int(np.argmax(am))
                peak = float(ch[kpk])
                sel = np.abs(ch - peak) <= args.core
                core = float((ch[sel] * am[sel]).sum() / am[sel].sum()) if am[sel].sum() > 0 else peak
                rec[f'peak_{li}'] = peak
                rec[f'core_{li}'] = round(core, 4)
                rec[f'fcore_{li}'] = round(float(am[sel].sum() / am.sum()), 4) if am.sum() > 0 else ''
                zz[li] = get_layer_height(li, cfg)
                cen_mm[li] = channel_to_mm(h.centroid, li, cfg)
                peak_mm[li] = channel_to_mm(peak, li, cfg)
                core_mm[li] = channel_to_mm(core, li, cfg)
            for proj, ROWS in (('x', X_ROWS), ('y', Y_ROWS)):
                for tag, dd in (('cen', cen_mm), ('peak', peak_mm), ('core', core_mm)):
                    ls = [li for li in ROWS if li in dd]
                    if len(ls) >= 2:
                        k = float(np.polyfit([zz[li] for li in ls], [dd[li] for li in ls], 1)[0])
                    else:
                        k = float('nan')
                    rec[f's{proj}_{tag}'] = round(k, 6)
            rows.append(rec)
        if done >= args.skip + args.limit:
            break

    print(f"\nProcessed: {done} | tracks kept: {len(rows)}\n")

    print("Cluster size distribution per plane, split by the number of planes on the track")
    print(f"{'n_rows':>6} {'plane':>6} {'proj':>5} {'n':>7} " + " ".join(f"{('sz'+str(s)):>7}" for s in range(1, 5)) + f" {'med':>6} {'mean':>7}")
    for key in sorted(size_hist):
        nr, li = key
        d = size_hist[key]
        n = sum(d.values())
        mean = sum(s * c for s, c in d.items()) / n
        vals = sorted(s for s, c in d.items() for _ in range(c))
        med = vals[len(vals) // 2]
        proj = 'X' if li in X_ROWS else 'Y'
        fr = " ".join(f"{d.get(s,0)/n:>7.3f}" for s in range(1, 5))
        print(f"{nr:>6} {li+1:>6} {proj:>5} {n:>7} {fr} {med:>6} {mean:>7.2f}")

    if rows:
        import collections
        nr_arr = np.array([r['n_rows'] for r in rows])
        sx_a = np.array([r['slope_x'] for r in rows]); sy_a = np.array([r['slope_y'] for r in rows])
        print()
        for nr in sorted(set(nr_arr)):
            m = nr_arr == nr
            print(f"  n_rows={nr}  N={m.sum():6d}  |sx|<0.01 {np.mean(np.abs(sx_a[m])<0.01):.3f}  |sy|<0.01 {np.mean(np.abs(sy_a[m])<0.01):.3f}")
        sel = [r for r in rows if r['n_rows'] >= 6]
        if not sel:
            sel = rows
        print(f"\n--- tracks with n_rows>=6 (N={len(sel)}) ---")
        sx = np.array([r['slope_x'] for r in sel])
        sy = np.array([r['slope_y'] for r in sel])
        allx = np.array([[r[f'size_{li}'] for li in X_ROWS] for r in sel])
        ally = np.array([[r[f'size_{li}'] for li in Y_ROWS] for r in sel])
        singx = (allx == 1).all(axis=1)
        singy = (ally == 1).all(axis=1)
        print(f"\nX projection: all three clusters single-channel in {singx.mean():.3f} of tracks")
        print(f"Y projection: all three clusters single-channel in {singy.mean():.3f} of tracks")
        for lab, m in [("all", np.ones(len(sx), bool)),
                       ("X all single", singx), ("X any wide", ~singx)]:
            if m.sum() < 10:
                continue
            print(f"  |sx|<0.01 among {lab:14s} (N={m.sum():6d}): {np.mean(np.abs(sx[m])<0.01):.3f}")
        for lab, m in [("all", np.ones(len(sy), bool)),
                       ("Y all single", singy), ("Y any wide", ~singy)]:
            if m.sum() < 10:
                continue
            print(f"  |sy|<0.01 among {lab:14s} (N={m.sum():6d}): {np.mean(np.abs(sy[m])<0.01):.3f}")

    if args.csv and rows:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        keys = list(rows[0].keys())
        with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
            w = _csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWritten: {args.csv}")


if __name__ == '__main__':
    main()
