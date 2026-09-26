"""
diag_plane_efficiency.py - plane efficiency measured with tag and probe.

The cluster yield of `diag_channel_profile.py` is the fraction of ALL events in
which a plane produces a cluster. That is not what a simulation needs and not
what a referee means by reconstruction efficiency: it mixes "a particle crossed
and the plane registered" with "nothing crossed". What is needed is the
conditional probability that a plane registers GIVEN that a track went through
it.

That is measurable without any simulation. Each projection of the hadron block
has three planes. To probe one of them, the track is defined by the other two:
if both carry exactly one cluster, the straight line through them predicts a
position in the probe plane. The probe counts in the denominator only when that
prediction falls inside its channel range, so geometry is not charged as
inefficiency; it counts in the numerator when a cluster sits within the search
window of the prediction.

The probe plane takes no part in defining the track, so the measurement is not
circular. Requiring a single cluster in each tag plane selects clean, track-like
events, which is the population the efficiency is wanted for.

Output: per plane and per channel, the efficiency and the counts behind it.

Run:
    python analysis/diag_plane_efficiency.py --config config/settings.yaml \
        --sample 300000 --window 3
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


def _offset(cfg, plane_idx):
    align = cfg['geometry'].get('row_alignment_mm', {}) or {}
    return float(align.get(plane_idx, align.get(str(plane_idx), 0.0)))
X_IDX = _DET.plane_indices('X', 'bottom_up')
Y_IDX = _DET.plane_indices('Y', 'bottom_up')
ROW_PROJ = ['X', 'Y', 'X', 'Y', 'X', 'Y', 'X', 'Y']
HADRON = {'X': [2, 4, 6], 'Y': [3, 5, 7]}


def main():
    ap = argparse.ArgumentParser(description="Plane efficiency by tag and probe")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--sample', type=int, default=300000)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--min-tag-amp', type=float, default=2000.0,
                    help="minimum summed amplitude of each tag cluster. Without "
                         "it the measurement is dominated by pairs of "
                         "permanently active channels: in the X projection the "
                         "pair (plane 3 channel 14, plane 7 channel 0) alone "
                         "supplies 55 percent of the probes, with cluster "
                         "amplitudes of 269 and 240 counts against about 10^5 "
                         "for a real track.")
    ap.add_argument('--sideband', type=float, default=20.0,
                    help="displacement, in channels, of the control window. A "
                         "cluster unrelated to the track is as likely to fall "
                         "in the displaced window as in the real one, so the "
                         "displaced count measures the accidental rate and the "
                         "efficiency is the difference.")
    ap.add_argument('--windows', default='2,3,5,8,12',
                    help="half-windows around the prediction, in channels; the "
                         "efficiency must plateau in this scan, otherwise the "
                         "window and not the plane is what is being measured")
    ap.add_argument('--out', default='output/paper_plots')
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    expected = cfg['geometry'].get('expected_channels', {})
    heights = [float(h) for h in cfg['geometry']['heights']]
    eq = cfg.get('event_quality', {})
    clu = dict(hit_threshold=float(eq.get('hit_threshold', 30)),
               min_cluster_size=int(eq.get('min_cluster_size', 1)),
               min_cluster_amplitude=float(eq.get('min_cluster_amplitude', 50)))
    exclude = set(data_cfg.get('exclude_files', []) or [])
    nch = [int(expected.get(f'row_{i+1}', 72)) for i in range(8)]
    pitch = float(cfg['geometry']['channel_width'])

    windows = [float(x) for x in args.windows.split(',')]
    wref = windows[len(windows) // 2]          # the window the per-channel table uses
    num = {p: np.zeros(nch[p]) for p in range(8)}
    den = {p: np.zeros(nch[p]) for p in range(8)}
    scan = {w: {p: [0, 0, 0] for p in range(8)} for w in windows}
    side = {p: np.zeros(nch[p]) for p in range(8)}
    # signed residual of the nearest cluster to the prediction, in channels.
    # A plane whose positions are right shows a peak at zero; a peak elsewhere
    # is a displacement, and no peak at all means the plane carries no usable
    # position information for this kind of track.
    RES_HALF = 36
    resid = {p: np.zeros(2 * RES_HALF + 1) for p in range(8)}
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
        planes = [None] * 8
        for layers, idxs in ((X_layers, X_IDX), (Y_layers, Y_IDX)):
            for layer, idx in zip(layers, idxs):
                planes[idx] = np.asarray(layer, dtype=np.float64)

        cl = {}
        for p in range(8):
            cl[p] = find_clusters_in_layer(planes[p], p, ROW_PROJ[p], **clu)

        for proj, idxs in HADRON.items():
            for probe in idxs:
                tags = [q for q in idxs if q != probe]
                a, b = tags
                if len(cl[a]) != 1 or len(cl[b]) != 1:
                    continue
                if (cl[a][0].total_amplitude < args.min_tag_amp or
                        cl[b][0].total_amplitude < args.min_tag_amp):
                    continue          # a pair of noisy channels, not a track
                # The line is drawn in MILLIMETRES, through channel_to_mm,
                # so that the per-plane alignment offsets enter the prediction.
                # Drawing it in raw channel numbers would ignore offsets that
                # differ by up to 1.8 channels between planes of one projection
                # and would charge that displacement to the plane as
                # inefficiency.
                xa = preprocessing.channel_to_mm(cl[a][0].centroid, a, cfg)
                xb = preprocessing.channel_to_mm(cl[b][0].centroid, b, cfg)
                za, zb, zp = heights[a], heights[b], heights[probe]
                if za == zb:
                    continue
                xp = xa + (xb - xa) * (zp - za) / (zb - za)
                pred = (xp + _offset(cfg, probe)) / pitch + nch[probe] / 2.0
                k = int(np.floor(pred))
                if k < 0 or k >= nch[probe]:
                    continue                       # outside the plane: geometry
                d_min = min((abs(c.centroid - pred) for c in cl[probe]),
                            default=float('inf'))
                # control: the same window displaced, on whichever side stays
                # inside the plane, to measure how often an unrelated cluster
                # lands in a window of this size
                shifts = [pred + args.sideband, pred - args.sideband]
                shifts = [x for x in shifts if 0 <= x < nch[probe]]
                d_side = min((abs(c.centroid - x) for c in cl[probe]
                              for x in shifts), default=float('inf'))
                for wv in windows:
                    scan[wv][probe][0] += 1
                    if d_min <= wv:
                        scan[wv][probe][1] += 1
                    if shifts and d_side <= wv:
                        scan[wv][probe][2] += 1
                if cl[probe]:
                    r = min((c.centroid - pred for c in cl[probe]),
                            key=lambda v: abs(v))
                    b = int(round(r)) + RES_HALF
                    if 0 <= b < len(resid[probe]):
                        resid[probe][b] += 1
                den[probe][k] += 1
                if d_min <= wref:
                    num[probe][k] += 1
                if shifts and d_side <= wref:
                    side[probe][k] += 1
        if n >= args.sample:
            break

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'plane_efficiency.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['plane', 'proj', 'channel', 'n_probe', 'n_found',
                    'n_sideband', 'efficiency', 'efficiency_corrected'])
        for p in range(8):
            for c in range(nch[p]):
                d, k, sb = den[p][c], num[p][c], side[p][c]
                if d > 0:
                    raw = k / d
                    acc = sb / d
                    corr = (raw - acc) / (1 - acc) if acc < 1 else 0.0
                    w.writerow([p + 1, ROW_PROJ[p], c, int(d), int(k), int(sb),
                                f"{raw:.4f}", f"{max(corr, 0.0):.4f}"])
                else:
                    w.writerow([p + 1, ROW_PROJ[p], c, 0, 0, 0, '', ''])

    print(f"\nEvents used: {n} (examined {seen}); per-channel table at "
          f"+-{wref:g} channels, tag amplitude >= {args.min_tag_amp:g}")
    print(f"Written: {path}\n")
    print("===== PASTE-BLOCK PLANE-EFFICIENCY v1 START =====")
    print(f"{'plane':>5} {'proj':>5} {'probes':>8} {'raw':>8} {'accid.':>8} "
          f"{'corrected':>13}")
    for p in range(8):
        d, k, sb = den[p].sum(), num[p].sum(), side[p].sum()
        if d == 0:
            print(f"{p+1:>5} {ROW_PROJ[p]:>5} {'—':>8} (no probes: not in the hadron block)")
            continue
        raw, acc = k / d, sb / d
        corr = (raw - acc) / (1 - acc) if acc < 1 else 0.0
        se = np.sqrt(max(raw * (1 - raw), 1e-12) / d) / max(1 - acc, 1e-6)
        print(f"{p+1:>5} {ROW_PROJ[p]:>5} {int(d):>8} {raw:>8.4f} {acc:>8.4f} "
              f"{corr:>7.4f}±{se:.4f}")
    print("")
    print("window scan - the efficiency must plateau, or the window is what is measured")
    print(f"{'plane':>5} {'proj':>5} {'probes':>8} " +
          " ".join(f"{'+-' + format(w, 'g'):>8}" for w in windows) + "   (accidental-corrected)")
    for p in range(8):
        if scan[windows[0]][p][0] == 0:
            continue
        d = scan[windows[0]][p][0]
        cells = []
        for w in windows:
            tot, hit, sb = scan[w][p]
            raw, acc = hit / max(tot, 1), sb / max(tot, 1)
            cells.append(f"{((raw - acc) / (1 - acc) if acc < 1 else 0):>8.4f}")
        print(f"{p+1:>5} {ROW_PROJ[p]:>5} {d:>8} " + " ".join(cells))
    print("")
    print("signed residual (nearest cluster minus prediction), channels")
    print(f"{'plane':>5} {'proj':>5} {'peak':>6} {'at':>5} {'in +-1':>8} "
          f"{'in +-3':>8} {'flat level':>11}")
    for p in range(8):
        h = resid[p]
        if h.sum() == 0:
            continue
        tot = h.sum()
        peak = int(np.argmax(h)) - RES_HALF
        c0 = RES_HALF + peak
        n1 = h[max(c0-1,0):c0+2].sum() / tot
        n3 = h[max(c0-3,0):c0+4].sum() / tot
        edges = np.r_[h[:RES_HALF-12], h[RES_HALF+13:]]
        print(f"{p+1:>5} {ROW_PROJ[p]:>5} {h.max()/tot:>6.3f} {peak:>5d} "
              f"{n1:>8.3f} {n3:>8.3f} {edges.mean()/tot:>11.4f}")
    print("===== PASTE-BLOCK PLANE-EFFICIENCY v1 END =====")


if __name__ == '__main__':
    main()
