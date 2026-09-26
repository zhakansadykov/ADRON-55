"""
diag_quality_scan.py - how much of the result depends on the heuristic quality score.

Reviewer 3 asked for the stability of the mean reconstructed slopes, of the
azimuthal harmonics and of the flatness statistic under reasonable variations of
the quality selection. The score is a weighted sum of five sub-scores and a set
of grade thresholds; none of it touches the reconstruction of an event, it only
decides which events are kept. So one pass over the data that records the five
sub-scores together with the reconstructed direction is enough, and every
variation is then arithmetic on that table.

Two modes.

    dump   one pass over every event the integrity filter passed, not only the
           ones the current grade keeps, writing the sub-scores and the
           reconstruction. Split with --skip / --limit if the shell has a time
           limit; concatenate the parts afterwards.

    scan   read the dump, rebuild the score under each variation, and report
           N, <s_x>, <s_y>, A1/a0, A2/a0 and the azimuthal chi2/ndf of the
           resulting clean sample.

Run:
    python analysis/diag_quality_scan.py dump --config config/settings.yaml \
        --limit 45000 --csv output/paper_plots/quality_scan_a.csv
    python analysis/diag_quality_scan.py scan --dump output/paper_plots/quality_scan.csv
"""
import os
import sys
import io
import csv as _csv
import argparse
import contextlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader, preprocessing, event_quality, tracker

X_ROWS = (2, 4, 6)
Y_ROWS = (3, 5, 7)
NCH = {2: 48, 4: 48, 6: 48, 3: 72, 5: 72, 7: 72}
AZ_BINS = 36

# the values every number in the paper was produced with
BASE_W = {'penetration': 0.35, 'track_goodness': 0.25, 'topology': 0.20,
          'cluster_purity': 0.10, 'energy_profile': 0.10}
BASE_T = {'excellent': 85.0, 'good': 65.0, 'poor': 40.0}
ENERGY_CONST = 70.0


def _decode(x):
    return x.decode() if isinstance(x, (bytes, bytearray)) else str(x)


def passed_ids(catalog_path):
    import h5py
    with h5py.File(catalog_path, 'r') as hf:
        meta = hf['metadata']
        ids = meta['event_id'][:]
        status = meta['filter_status'][:]
        return {int(ids[i]) for i in range(len(ids)) if _decode(status[i]) == 'passed'}


# --------------------------------------------------------------------------- dump
def do_dump(args):
    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    catalog = os.path.join(data_cfg['processed_dir'], data_cfg['catalog_file'])
    targets = passed_ids(catalog)
    print(f"events passing the integrity filter: {len(targets)} "
          f"(skip {args.skip}, limit {args.limit})")

    rows, done = [], 0
    for ev in data_loader.iter_all_events(data_cfg['raw_dir'], years=data_cfg.get('years')):
        if ev['global_id'] not in targets:
            continue
        done += 1
        if done <= args.skip:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            X_layers, _, Y_layers, _ = preprocessing.unify_layers(
                ev['arrays'], cfg['geometry'].get('expected_channels', {}))
            stats = data_loader.compute_event_stats(
                ev, hit_threshold=cfg['filters']['hit_threshold'])
            report = event_quality.analyze_event(
                ev['global_id'], ev['event_time'], X_layers, Y_layers, stats, cfg)
            res = tracker.reconstruct_3d(report, cfg)

        # rebuild the five sub-scores from the same quantities the score uses,
        # so that any re-weighting is possible without another pass
        veto_flag = report.veto.any_flag
        tracks = report.tracks
        top = report.topology
        if tracks:
            best = max(tracks, key=lambda t: (t.penetration_depth, -t.chi2_ndf))
            pen = min(100.0, (best.penetration_depth / 4.0) * 100.0)
            c2 = best.chi2_ndf
            if c2 <= 1.0:
                fit = 100.0
            elif c2 <= 3.0:
                fit = 80.0 - (c2 - 1.0) * 10.0
            else:
                fit = max(0.0, 60.0 - (c2 - 3.0) * 20.0)
        else:
            pen, fit, c2 = 0.0, 0.0, float('nan')
        topo = 100.0 if top.n_active_layers >= 6 else (80.0 if top.n_active_layers >= 4 else 50.0)
        pur = min(100.0, (top.n_hits / max(top.n_hits, 50.0)) * 100.0) if top.n_hits > 0 else 0.0

        t3d = res['tracks_3d']
        rec = {
            'event_id': ev['global_id'], 'event_time': ev['event_time'],
            'veto': int(veto_flag), 'no_tracks': int(not tracks),
            'score': round(report.quality_score, 3), 'grade': report.quality_class,
            's_pen': round(pen, 2), 's_fit': round(fit, 2), 's_top': round(topo, 2),
            's_pur': round(pur, 2), 'best_chi2': ('' if c2 != c2 else round(c2, 4)),
            'n_active_layers': top.n_active_layers, 'n_hits': top.n_hits,
            'n_tracks_3d': len(t3d),
        }
        if len(t3d) == 1:
            t = t3d[0]
            n_rows = len(set(w[2] for w in t.hits_weights))
            rec.update({'n_rows': n_rows, 'zenith_deg': round(t.zenith_deg, 4),
                        'azimuth_deg': round(t.azimuth_deg, 4),
                        'slope_x': round(t.slope_x, 6), 'slope_y': round(t.slope_y, 6)})
            sizes = {}
            if n_rows >= 6:
                xt = [q for q in report.tracks if q.track_id == t.x_track_id and q.projection == 'X']
                yt = [q for q in report.tracks if q.track_id == t.y_track_id and q.projection == 'Y']
                if xt and yt:
                    for h in list(xt[0].hits) + list(yt[0].hits):
                        sizes[h.layer_idx] = h.size
            for li in X_ROWS + Y_ROWS:
                rec[f'size_{li}'] = sizes.get(li, 0)
        else:
            rec.update({'n_rows': 0, 'zenith_deg': '', 'azimuth_deg': '',
                        'slope_x': '', 'slope_y': ''})
            for li in X_ROWS + Y_ROWS:
                rec[f'size_{li}'] = 0
        rows.append(rec)
        if done >= args.skip + args.limit:
            break

    print(f"processed {done}, written {len(rows)}")
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Written: {args.csv}")


# --------------------------------------------------------------------------- scan
def rebuild(d, w, thr):
    """Score and grade under weights w and thresholds thr, from the stored sub-scores."""
    score = (d['s_pen'] * w['penetration'] + d['s_fit'] * w['track_goodness']
             + d['s_top'] * w['topology'] + d['s_pur'] * w['cluster_purity']
             + ENERGY_CONST * w['energy_profile'])
    score = np.where(d['no_tracks'] == 1, 20.0, score)
    score = np.where(d['veto'] == 1, 0.0, score)
    grade = np.where(score >= thr['excellent'], 'EXCELLENT',
             np.where(score >= thr['good'], 'GOOD',
              np.where(score >= thr['poor'], 'POOR', 'NOISE')))
    return score, grade


def stats(d, keep):
    """Angular statistics of the clean 3+3 sample inside the kept events."""
    m = keep & (d['n_tracks_3d'] == 1) & (d['n_rows'] >= 6)
    az = d['azimuth_deg'][m]
    az = az[np.isfinite(az)]
    if len(az) < 30:
        return None
    sx, sy = d['slope_x'][m], d['slope_y'][m]
    counts, _ = np.histogram(az % 360, bins=AZ_BINS, range=(0, 360))
    e = counts.mean()
    chi2 = float(((counts - e) ** 2 / e).sum() / (AZ_BINS - 1))
    phi = np.radians((np.arange(AZ_BINS) + 0.5) * (360.0 / AZ_BINS))
    out = {'N_kept': int(keep.sum()), 'N_clean': len(az), 'chi2ndf': chi2,
           'sx': float(np.mean(sx)), 'dsx': float(np.std(sx, ddof=1) / np.sqrt(len(sx))),
           'sy': float(np.mean(sy)), 'dsy': float(np.std(sy, ddof=1) / np.sqrt(len(sy)))}
    for k in (1, 2):
        c = (2.0 / AZ_BINS) * np.sum(counts * np.cos(k * phi))
        s = (2.0 / AZ_BINS) * np.sum(counts * np.sin(k * phi))
        out[f'A{k}'] = float(np.hypot(c, s) / e)
        out[f'p{k}'] = float(np.degrees(np.arctan2(s, c)) / k % (360 // k))
    out['floor'] = 0.056 * np.sqrt(990.0 / len(az))
    return out


def do_scan(args):
    import pandas as pd
    d = pd.read_csv(args.dump)
    for c in ('zenith_deg', 'azimuth_deg', 'slope_x', 'slope_y'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d = {k: d[k].to_numpy() for k in d.columns}
    print(f"dump: {len(d['event_id'])} events")

    variations = [("as published", BASE_W, BASE_T)]
    # grade thresholds moved by +-10 points, and the EXCELLENT-only selection
    for delta in (-10, -5, +5, +10):
        t = dict(BASE_T); t['good'] = BASE_T['good'] + delta
        variations.append((f"GOOD threshold {t['good']:.0f}", BASE_W, t))
    variations.append(("EXCELLENT only", BASE_W, dict(BASE_T, good=BASE_T['excellent'])))
    variations.append(("POOR and above", BASE_W, dict(BASE_T, good=BASE_T['poor'])))
    # each weight taken to zero and renormalized, which is the strongest
    # reasonable variation of a heuristic whose terms are not independent
    for key in BASE_W:
        w = {k: (0.0 if k == key else v) for k, v in BASE_W.items()}
        tot = sum(w.values())
        w = {k: v / tot for k, v in w.items()}
        variations.append((f"weight {key} -> 0", w, BASE_T))
    # equal weights
    variations.append(("all weights equal", {k: 0.2 for k in BASE_W}, BASE_T))

    print(f"\n{'variation':>26} {'kept':>7} {'clean':>6} {'chi2/ndf':>9} "
          f"{'<sx>':>15} {'<sy>':>15} {'A1/a0':>12} {'A2/a0':>12}")
    base = None
    out_rows = []
    for lab, w, thr in variations:
        _, grade = rebuild(d, w, thr)
        keep = np.isin(grade, ['GOOD', 'EXCELLENT'])
        r = stats(d, keep)
        if r is None:
            print(f"{lab:>26}   (too few clean events)")
            continue
        if base is None:
            base = r
        r['variation'] = lab
        out_rows.append(r)
        print(f"{lab:>26} {r['N_kept']:>7} {r['N_clean']:>6} {r['chi2ndf']:>9.2f} "
              f"{r['sx']:>+8.4f}+-{r['dsx']:<5.4f} {r['sy']:>+8.4f}+-{r['dsy']:<5.4f} "
              f"{r['A1']:>7.3f}@{r['p1']:>3.0f} {r['A2']:>7.3f}@{r['p2']:>3.0f}")

    print("\nfor comparison, the illumination cut of Section 4.4 applied to the published selection:")
    _, grade = rebuild(d, BASE_W, BASE_T)
    keep = np.isin(grade, ['GOOD', 'EXCELLENT'])
    lit = np.zeros(len(keep), bool)
    for li in X_ROWS + Y_ROWS:
        lit |= d[f'size_{li}'] >= NCH[li] - 2
    r = stats(d, keep & ~lit)
    if r:
        print(f"{'no plane lit edge to edge':>26} {r['N_kept']:>7} {r['N_clean']:>6} {r['chi2ndf']:>9.2f} "
              f"{r['sx']:>+8.4f}+-{r['dsx']:<5.4f} {r['sy']:>+8.4f}+-{r['dsy']:<5.4f} "
              f"{r['A1']:>7.3f}@{r['p1']:>3.0f} {r['A2']:>7.3f}@{r['p2']:>3.0f}")
        r['variation'] = 'illumination cut, published score'
        out_rows.append(r)

    if args.csv:
        import pandas as pd
        cols = ['variation', 'N_kept', 'N_clean', 'chi2ndf', 'sx', 'dsx', 'sy', 'dsy',
                'A1', 'p1', 'A2', 'p2', 'floor']
        pd.DataFrame(out_rows)[cols].to_csv(args.csv, index=False)
        print(f"\nWritten: {args.csv}")


def main():
    ap = argparse.ArgumentParser(description="Sensitivity to the quality score")
    sub = ap.add_subparsers(dest='mode', required=True)
    d = sub.add_parser('dump')
    d.add_argument('--config', default='config/settings.yaml')
    d.add_argument('--skip', type=int, default=0)
    d.add_argument('--limit', type=int, default=45000)
    d.add_argument('--csv', required=True)
    s = sub.add_parser('scan')
    s.add_argument('--dump', required=True)
    s.add_argument('--csv', default=None)
    args = ap.parse_args()
    (do_dump if args.mode == 'dump' else do_scan)(args)


if __name__ == '__main__':
    main()
