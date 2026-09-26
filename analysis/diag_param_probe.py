"""
diag_param_probe.py - one line of output per configuration.

Reviewer 3 asked how the numbers in the parameter table were chosen. The quality
score can be re-scanned offline (diag_quality_scan.py), but the tracking
parameters change the reconstruction itself, so each value needs its own pass.
This runs one, over a fixed set of events, and prints what a referee needs to
compare: how many events are graded GOOD or above, how many give a clean 3+3
track, and that sample's mean slopes, flatness and harmonics.

Run one config per call and compare the lines:
    python analysis/diag_param_probe.py --config config/settings.yaml --limit 45000
    python analysis/diag_param_probe.py --config .../settings_win5.yaml --limit 45000
"""
import os
import sys
import io
import argparse
import contextlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader, preprocessing, event_quality, tracker
from analysis.diag_quality_scan import passed_ids

AZ_BINS = 36


def main():
    ap = argparse.ArgumentParser(description="One configuration, one summary line")
    ap.add_argument('--config', required=True)
    ap.add_argument('--limit', type=int, default=45000)
    ap.add_argument('--stride', type=int, default=1,
                    help="take every k-th event so that the probe spans both seasons "
                         "instead of the first weeks only")
    ap.add_argument('--label', default=None)
    ap.add_argument('--append', default=None, help="append the summary line to this CSV")
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    catalog = os.path.join(data_cfg['processed_dir'], data_cfg['catalog_file'])
    targets = passed_ids(catalog)

    n_good = n_any = n_clean = done = 0
    az, sx, sy = [], [], []
    for ev in data_loader.iter_all_events(data_cfg['raw_dir'], years=data_cfg.get('years')):
        if ev['global_id'] not in targets:
            continue
        done += 1
        if args.stride > 1 and (done % args.stride):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            X_layers, _, Y_layers, _ = preprocessing.unify_layers(
                ev['arrays'], cfg['geometry'].get('expected_channels', {}))
            stats = data_loader.compute_event_stats(
                ev, hit_threshold=cfg['filters']['hit_threshold'])
            report = event_quality.analyze_event(
                ev['global_id'], ev['event_time'], X_layers, Y_layers, stats, cfg)
            res = tracker.reconstruct_3d(report, cfg)
        if report.quality_class not in ('GOOD', 'EXCELLENT'):
            if done >= args.limit * args.stride:
                break
            continue
        n_good += 1
        t3d = res['tracks_3d']
        if t3d:
            n_any += 1
        if len(t3d) == 1:
            t = t3d[0]
            if len(set(w[2] for w in t.hits_weights)) >= 6:
                n_clean += 1
                az.append(t.azimuth_deg); sx.append(t.slope_x); sy.append(t.slope_y)
        if done >= args.limit * args.stride:
            break

    az = np.array(az); sx = np.array(sx); sy = np.array(sy)
    lab = args.label or os.path.basename(args.config).replace('settings_', '').replace('.yaml', '')
    if len(az) >= 30:
        counts, _ = np.histogram(az % 360, bins=AZ_BINS, range=(0, 360))
        e = counts.mean()
        chi2 = float(((counts - e) ** 2 / e).sum() / (AZ_BINS - 1))
        phi = np.radians((np.arange(AZ_BINS) + 0.5) * (360.0 / AZ_BINS))
        h = {}
        for k in (1, 2):
            c = (2.0 / AZ_BINS) * np.sum(counts * np.cos(k * phi))
            s = (2.0 / AZ_BINS) * np.sum(counts * np.sin(k * phi))
            h[k] = (float(np.hypot(c, s) / e), float(np.degrees(np.arctan2(s, c)) / k % (360 // k)))
    else:
        chi2 = float('nan'); h = {1: (float('nan'),) * 2, 2: (float('nan'),) * 2}
    line = (f"{lab:>10} {done:>7} {n_good:>7} {n_any:>7} {n_clean:>6} {chi2:>8.2f} "
            f"{np.mean(sx) if len(sx) else float('nan'):>+8.4f} "
            f"{np.mean(sy) if len(sy) else float('nan'):>+8.4f} "
            f"{h[1][0]:>7.3f} {h[2][0]:>7.3f}")
    print(f"{'config':>10} {'seen':>7} {'good+':>7} {'trk':>7} {'clean':>6} {'chi2/ndf':>8} "
          f"{'<sx>':>8} {'<sy>':>8} {'A1/a0':>7} {'A2/a0':>7}")
    print(line)
    if args.append:
        new = not os.path.exists(args.append)
        with open(args.append, 'a', encoding='utf-8') as fh:
            if new:
                fh.write("config,seen,good_plus,with_track,clean,chi2ndf,sx,sy,A1,A2\n")
            fh.write(f"{lab},{done},{n_good},{n_any},{n_clean},{chi2:.4f},"
                     f"{np.mean(sx) if len(sx) else float('nan'):.5f},"
                     f"{np.mean(sy) if len(sy) else float('nan'):.5f},"
                     f"{h[1][0]:.4f},{h[2][0]:.4f}\n")
        print(f"appended to {args.append}")


if __name__ == '__main__':
    main()
