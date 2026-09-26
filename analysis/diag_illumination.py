"""
diag_illumination.py - what the clean 3+3 sample looks like once the events
whose planes are lit from edge to edge are separated out.

Background. diag_cluster_width.py measures, for every single reconstructed
track, the size of the cluster in each plane. In the clean 3+3 sample the
median X cluster spans all 48 channels of the plane and the amplitude within
three channels of the peak is only 1.1-1.4 times what a perfectly uniform
illumination would give, so those planes carry no core at all. The
amplitude-weighted centroid of such a plane is its geometric centre whatever
the direction of the incident particle, and three such centroids fit a line of
nearly zero slope, which pins the azimuth to a detector axis.

This script quantifies that: it splits the clean sample by how many planes were
fully illuminated and reports, for each class, the azimuthal flatness and the
harmonics with the same estimators the paper uses.

Run:
    python analysis/diag_illumination.py \
        --angular output/paper_plots/angular_sample.csv \
        --clusters output/paper_plots/cluster_width.csv \
        --out output/paper_plots
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.fig_angular_summary import (
    AZ_BINS, chi2_uniform, azimuth_harmonics, harmonic_fit_chi2, bootstrap_harmonics)

X_ROWS = (2, 4, 6)
Y_ROWS = (3, 5, 7)
NCH = {2: 48, 4: 48, 6: 48, 3: 72, 5: 72, 7: 72}
# a plane counts as fully illuminated when its cluster reaches both edges;
# two channels of slack absorb a single dead channel at an edge
SLACK = 2


def classify(d):
    """Per-plane illumination flags and their per-event combinations."""
    full = {}
    for li in X_ROWS + Y_ROWS:
        sz = pd.to_numeric(d[f'size_{li}'], errors='coerce').fillna(0)
        full[li] = (sz >= NCH[li] - SLACK).values
    d = d.copy()
    d['n_full_x'] = sum(full[li].astype(int) for li in X_ROWS)
    d['n_full_y'] = sum(full[li].astype(int) for li in Y_ROWS)
    d['x_full'] = d['n_full_x'] == 3
    d['y_full'] = d['n_full_y'] == 3
    d['any_full'] = (d['n_full_x'] + d['n_full_y']) > 0
    # fraction of the amplitude within +-3 channels of the peak, divided by the
    # value a perfectly uniform illumination of the same width would give
    for li in X_ROWS + Y_ROWS:
        sz = pd.to_numeric(d[f'size_{li}'], errors='coerce')
        fc = pd.to_numeric(d[f'fcore_{li}'], errors='coerce')
        d[f'peakiness_{li}'] = fc / (np.minimum(7.0, sz) / sz)
    return d


def harmonics(az, nboot):
    az = np.asarray(az, float)
    counts, _ = np.histogram(az, bins=AZ_BINS, range=(0, 360))
    h = azimuth_harmonics(counts, AZ_BINS)
    fit_chi2, _, _ = harmonic_fit_chi2(counts, h['coef'], AZ_BINS)
    b = bootstrap_harmonics(az, nboot=nboot)
    # fourth harmonic, same least-squares construction as the first two
    centers = (np.arange(AZ_BINS) + 0.5) * (360.0 / AZ_BINS)
    p = np.radians(centers)
    M = np.column_stack([np.ones_like(p), np.cos(4 * p), np.sin(4 * p)])
    c4 = np.linalg.lstsq(M, counts, rcond=None)[0]
    A4 = float(np.hypot(c4[1], c4[2]))
    phi4 = float(np.degrees(np.arctan2(c4[2], c4[1])) / 4.0 % 90.0)
    return {
        'N': len(az),
        'chi2_uniform': chi2_uniform(az)[0],
        'A1_a0': h['A1'] / h['a0'], 'phi1': h['phi1'],
        'A2_a0': h['A2'] / h['a0'], 'phi2': h['phi2'],
        'A4_a0': A4 / c4[0] if c4[0] > 0 else float('nan'), 'phi4': phi4,
        'dA1': b['dA1_a0'], 'dA2': b['dA2_a0'],
        'dphi1': b['dphi1'], 'dphi2': b['dphi2'],
        'harmfit_chi2ndf': fit_chi2,
    }


def main():
    ap = argparse.ArgumentParser(description="Illumination classes of the clean sample")
    ap.add_argument('--angular', default='output/paper_plots/angular_sample.csv')
    ap.add_argument('--clusters', default='output/paper_plots/cluster_width.csv')
    ap.add_argument('--out', default=None, help="directory for the summary CSV")
    ap.add_argument('--nboot', type=int, default=2000)
    args = ap.parse_args()

    ang = pd.read_csv(args.angular)
    clu = pd.read_csv(args.clusters)
    clu = clu[clu['n_rows'] >= 6]
    d = ang.merge(clu.drop(columns=[c for c in ('zenith_deg', 'azimuth_deg') if c in clu.columns]),
                  on='event_id', how='inner')
    print(f"angular sample {len(ang)} | cluster file, 3+3 rows {len(clu)} | matched {len(d)}")
    if len(d) < 0.9 * len(ang):
        print("WARNING: the two files do not describe the same sample")
    d = classify(d)

    print("\nHow many planes are lit from edge to edge, per event")
    print(f"  X planes full: " + ", ".join(f"{k}: {v}" for k, v in
          sorted(d['n_full_x'].value_counts().items())))
    print(f"  Y planes full: " + ", ".join(f"{k}: {v}" for k, v in
          sorted(d['n_full_y'].value_counts().items())))

    print("\nPeakiness (amplitude within +-3 channels of the peak, in units of the")
    print("uniform-illumination value; 1.0 means no core at all), median per plane")
    print(f"  {'plane':>6} {'proj':>5} {'all':>7} {'full':>7} {'not full':>9}")
    for li in X_ROWS + Y_ROWS:
        pk = d[f'peakiness_{li}']
        sz = pd.to_numeric(d[f'size_{li}'], errors='coerce').fillna(0)
        m = (sz >= NCH[li] - SLACK).values
        print(f"  {li+1:>6} {('X' if li in X_ROWS else 'Y'):>5} {pk.median():>7.2f} "
              f"{pk[m].median():>7.2f} {pk[~m].median():>9.2f}")

    classes = [
        ('clean 3+3, all', np.ones(len(d), bool)),
        ('all three X planes full', d['x_full'].values),
        ('not all three X full', ~d['x_full'].values),
        ('no plane full at all', ~d['any_full'].values),
    ]
    rows = []
    print(f"\n{'class':>26} {'N':>5} {'chi2/ndf':>9} {'A1/a0':>14} {'A2/a0':>14} {'A4/a0':>12} {'med theta':>10}")
    for lab, m in classes:
        if m.sum() < 40:
            print(f"{lab:>26} {m.sum():>5}   (too few events)")
            continue
        t = d[m]
        r = harmonics(t['azimuth_deg'].values, args.nboot)
        r['class'] = lab
        r['median_zenith_deg'] = float(t['zenith_deg'].median())
        rows.append(r)
        print(f"{lab:>26} {r['N']:>5} {r['chi2_uniform']:>9.2f} "
              f"{r['A1_a0']:>6.3f}+-{r['dA1']:<5.3f}@{r['phi1']:>3.0f} "
              f"{r['A2_a0']:>6.3f}+-{r['dA2']:<5.3f}@{r['phi2']:>3.0f} "
              f"{r['A4_a0']:>7.3f}@{r['phi4']:>3.0f} {r['median_zenith_deg']:>10.1f}")

    # how the near-zero slopes distribute over the classes
    t = np.tan(np.radians(d['zenith_deg'].values))
    a = np.radians(d['azimuth_deg'].values)
    sx, sy = -t * np.cos(a), -t * np.sin(a)
    near = (np.abs(sx) < 0.01) | (np.abs(sy) < 0.01)
    axis = np.abs(((d['azimuth_deg'].values + 45) % 90) - 45) < 5
    print(f"\nreconstructed slope compatible with zero in one projection: {near.sum()} "
          f"events ({near.mean():.3f}); all three X planes full in {d['x_full'].values[near].mean():.3f} of them")
    print(f"azimuth within 5 deg of a detector axis: {axis.sum()} events ({axis.mean():.3f}, "
          f"uniform expectation 0.111); all three X planes full in {d['x_full'].values[axis].mean():.3f} of them")

    if args.out and rows:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, 'illumination_classes.csv')
        cols = ['class', 'N', 'chi2_uniform', 'A1_a0', 'dA1', 'phi1', 'dphi1',
                'A2_a0', 'dA2', 'phi2', 'dphi2', 'A4_a0', 'phi4',
                'harmfit_chi2ndf', 'median_zenith_deg']
        pd.DataFrame(rows)[cols].to_csv(path, index=False)
        print(f"\nWritten: {path}")
        # the per-event flag, so the figure script can redraw the split
        flag = os.path.join(args.out, 'illumination_flags.csv')
        d[['event_id', 'n_full_x', 'n_full_y', 'x_full', 'y_full', 'any_full']].to_csv(flag, index=False)
        print(f"Written: {flag}")


if __name__ == '__main__':
    main()
