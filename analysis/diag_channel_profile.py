"""
diag_channel_profile.py - where each plane is illuminated, and how its
occupancy and its cluster yield depend on the thresholds.

Three questions are answered in one pass over the raw data.

1. Per-channel hit profile of every plane. The track-based alignment of
   Section 3.4 removes a per-plane offset whose size differs strongly between
   the projections; the profile shows directly which channels of a plane
   actually see signal, and therefore where the effective centre of the plane
   lies relative to the nominal N/2 that Eq. (3) assumes.

2. Plane occupancy as a function of the hit threshold. The per-projection
   efficiency offset (X planes more often active than Y planes) is quoted at a
   threshold of 5 ADC counts. If it were an artefact of low-level noise it
   would weaken as the threshold rises; this measures whether it does.

3. Cluster yield at the analysis settings, per plane, so that the fraction of
   events in which a plane yields a usable cluster can be compared like for
   like with its occupancy.

Run:
    python analysis/diag_channel_profile.py --config config/settings.yaml \
        --sample 300000 --stride 1 --out output/paper_plots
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
from src.event_quality import find_clusters_in_layer
from src.geometry import default_detector

_DET = default_detector()
X_IDX = _DET.plane_indices('X', 'bottom_up')
Y_IDX = _DET.plane_indices('Y', 'bottom_up')
ROW_PROJ = ['X', 'Y', 'X', 'Y', 'X', 'Y', 'X', 'Y']


def main():
    ap = argparse.ArgumentParser(description="Per-channel profile and threshold dependence")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--sample', type=int, default=300000)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--thresholds', default='5,10,15,20,30')
    ap.add_argument('--out', default='output/paper_plots')
    ap.add_argument('--pedestal', default=None,
                    help="CSV from diag_pedestals.py. Each channel's pedestal is "
                         "subtracted before the threshold is applied, so that "
                         "'the plane carries signal' means signal above that "
                         "channel's own baseline rather than above zero.")
    ap.add_argument('--mask', default=None,
                    help="CSV of plane,channel entries to ignore (a noise map). "
                         "Masked channels take no part in the occupancy, the "
                         "cluster finding or the profile, so the effect of a few "
                         "permanently active channels on the plane occupancy can "
                         "be measured rather than assumed.")
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    expected = cfg['geometry'].get('expected_channels', {})
    eq = cfg.get('event_quality', {})
    clu_thr = float(eq.get('hit_threshold', 30))
    clu_min_size = int(eq.get('min_cluster_size', 1))
    clu_min_amp = float(eq.get('min_cluster_amplitude', 50))
    trigger = cfg['filters'].get('min_total_energy', 500)
    exclude = set(data_cfg.get('exclude_files', []) or [])
    thresholds = [float(t) for t in args.thresholds.split(',')]

    nch = [int(expected.get(f'row_{i+1}', 72)) for i in range(8)]
    masked = [np.zeros(nch[i], dtype=bool) for i in range(8)]
    ped = [np.zeros(nch[i]) for i in range(8)]
    if args.pedestal:
        with open(args.pedestal, newline='', encoding='utf-8') as fh:
            for r in csv.DictReader(fh):
                pi, ci = int(r['plane']) - 1, int(r['channel'])
                if 0 <= pi < 8 and 0 <= ci < nch[pi]:
                    ped[pi][ci] = float(r['pedestal'])
        print("non-zero pedestals per plane: "
              + ", ".join(f"{i+1}:{int((v > 0).sum())}" for i, v in enumerate(ped)))
    if args.mask:
        with open(args.mask, newline='', encoding='utf-8') as fh:
            for r in csv.DictReader(fh):
                pi, ci = int(r['plane']) - 1, int(r['channel'])
                if 0 <= pi < 8 and 0 <= ci < nch[pi]:
                    masked[pi][ci] = True
        print("masked channels per plane: "
              + ", ".join(f"{i+1}:{int(m.sum())}" for i, m in enumerate(masked)))
    hits = [np.zeros(nch[i]) for i in range(8)]      # events with this channel above 5
    amps = [np.zeros(nch[i]) for i in range(8)]      # summed amplitude per channel
    occ = {t: np.zeros(8) for t in thresholds}       # events with the plane active
    clus = np.zeros(8)                               # events with a usable cluster
    n = seen = excluded = below = 0

    for ev in data_loader.iter_all_events(data_cfg['raw_dir'], years=data_cfg.get('years')):
        if ev.get('source_file') in exclude:
            excluded += 1
            continue
        seen += 1
        if (seen - 1) % args.stride != 0:
            continue
        with contextlib.redirect_stdout(_io.StringIO()):
            X_layers, _, Y_layers, _ = preprocessing.unify_layers(ev['arrays'], expected)
        planes = [None] * 8
        for layers, idxs in ((X_layers, X_IDX), (Y_layers, Y_IDX)):
            for layer, idx in zip(layers, idxs):
                a_ = np.asarray(layer, dtype=np.float64)
                if args.pedestal:
                    k_ = min(len(a_), nch[idx])
                    a_ = a_.copy()
                    a_[:k_] = np.maximum(a_[:k_] - ped[idx][:k_], 0.0)
                if args.mask:
                    k_ = min(len(a_), nch[idx])
                    a_ = a_.copy()
                    a_[:k_][masked[idx][:k_]] = 0.0
                planes[idx] = a_
        if sum(float(p[p >= 5].sum()) for p in planes) < trigger:
            below += 1
            continue
        n += 1
        for i, a in enumerate(planes):
            m5 = a >= 5
            k = min(len(a), nch[i])
            hits[i][:k] += m5[:k]
            amps[i][:k] += np.where(m5, a, 0.0)[:k]
            for t in thresholds:
                if np.any(a >= t):
                    occ[t][i] += 1
            cl = find_clusters_in_layer(a, i, ROW_PROJ[i], hit_threshold=clu_thr,
                                        min_cluster_size=clu_min_size,
                                        min_cluster_amplitude=clu_min_amp)
            if cl:
                clus[i] += 1
        if n >= args.sample:
            break

    if n == 0:
        raise SystemExit("No events; check raw_dir, years and exclude_files.")

    os.makedirs(args.out, exist_ok=True)
    prof_path = os.path.join(args.out, 'channel_profile.csv')
    with open(prof_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['plane', 'proj', 'channel', 'hit_fraction', 'mean_amp_when_hit'])
        for i in range(8):
            for c in range(nch[i]):
                h = hits[i][c] / n
                w.writerow([i + 1, ROW_PROJ[i], c, f"{h:.5f}",
                            f"{amps[i][c] / hits[i][c]:.1f}" if hits[i][c] > 0 else ''])

    sum_path = os.path.join(args.out, 'channel_profile_summary.csv')
    with open(sum_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['plane', 'proj', 'n_channels', 'n_events', 'centroid_ch',
                    'nominal_centre_ch', 'centroid_minus_nominal_ch',
                    'centroid_minus_nominal_mm', 'live_lo_ch', 'live_hi_ch',
                    'n_dead_ch'] + [f'occ_thr{int(t)}' for t in thresholds]
                   + ['cluster_yield'])
        for i in range(8):
            h = hits[i] / n
            ch = np.arange(nch[i])
            centroid = float((h * ch).sum() / h.sum()) if h.sum() > 0 else float('nan')
            live = np.where(h > 0.02 * h.max())[0]        # a channel that sees anything
            lo, hi = (int(live[0]), int(live[-1])) if live.size else (-1, -1)
            dead = int(nch[i] - live.size)
            nominal = nch[i] / 2.0
            w.writerow([i + 1, ROW_PROJ[i], nch[i], n, f"{centroid:.2f}",
                        f"{nominal:.1f}", f"{centroid - nominal:.2f}",
                        f"{(centroid - nominal) * 120:.1f}", lo, hi, dead]
                       + [f"{occ[t][i] / n:.5f}" for t in thresholds]
                       + [f"{clus[i] / n:.5f}"])

    P = print
    P(f"\nEvents used: {n} (examined {seen}, excluded by good-run {excluded}, "
      f"below trigger {below}); stride {args.stride}")
    P(f"Written: {prof_path}\n         {sum_path}\n")
    P("===== PASTE-BLOCK CHANNEL-PROFILE v1 START =====")
    P(f"{'pl':>3} {'pr':>3} {'Nch':>4} {'centroid':>9} {'nominal':>8} "
      f"{'shift_ch':>9} {'shift_mm':>9} {'live':>10} {'dead':>5} "
      + " ".join(f"{'occ' + str(int(t)):>8}" for t in thresholds) + f" {'cluster':>8}")
    for i in range(8):
        h = hits[i] / n
        ch = np.arange(nch[i])
        centroid = float((h * ch).sum() / h.sum())
        live = np.where(h > 0.02 * h.max())[0]
        lo, hi = (int(live[0]), int(live[-1])) if live.size else (-1, -1)
        nominal = nch[i] / 2.0
        P(f"{i+1:>3} {ROW_PROJ[i]:>3} {nch[i]:>4} {centroid:>9.2f} {nominal:>8.1f} "
          f"{centroid - nominal:>9.2f} {(centroid - nominal) * 120:>9.1f} "
          f"{str(lo) + '-' + str(hi):>10} {nch[i] - live.size:>5} "
          + " ".join(f"{occ[t][i] / n:>8.4f}" for t in thresholds)
          + f" {clus[i] / n:>8.4f}")
    P("===== PASTE-BLOCK CHANNEL-PROFILE v1 END =====")


if __name__ == '__main__':
    main()
