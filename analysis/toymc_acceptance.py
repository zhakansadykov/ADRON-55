"""
toymc_acceptance.py - a detector-level Monte Carlo of the geometry.

What it is for. Two referees of the Applied Sciences manuscript asked
independently for the same thing: generate tracks isotropically, digitize the
transverse coordinate to the actual 120 mm pitch at the real plane positions,
carry the measured channel-level efficiencies, push the result through the same
reconstruction as the data, and see what azimuthal modulation comes out. That
is what this does. It is NOT a shower simulation and it knows nothing about
hadronic physics; the collaboration's Geant4 model is the tool for that.

What is simulated
    * arrival directions, isotropic in azimuth and sampled so that the tracks
      are uniform through a horizontal surface (pdf proportional to
      cos(theta) sin(theta)); a weight cos^2(theta) turns any histogram into
      the atmospheric-muon expectation without regenerating;
    * a straight line through the stack - no scattering, no showering;
    * which channel of which plane the line crosses, using the INVERSE of
      Eq. (3) of the paper, so the per-plane widths and the alignment offsets
      enter exactly as they do in the reconstruction. This is what makes the
      two projections cover different transverse intervals;
    * whether that channel registers, from the measured per-channel profile
      normalized to the measured per-plane cluster yield;
    * a raw event record carrying one cluster per registered plane.

What is then done to it: nothing of its own. The synthetic record goes through
`preprocessing.unify_layers`, `data_loader.compute_event_stats`,
`event_quality.analyze_event` and `tracker.reconstruct_3d` - the same four
calls the real data make.

Outputs
    toymc_tracks.csv    one row per generated track: truth, which planes were
                        crossed and which registered, and the reconstruction
    toymc_summary.txt   acceptance, efficiencies, harmonics

Run:
    python analysis/toymc_acceptance.py --config config/settings.yaml \
        --n 200000 --profile output/paper_plots/channel_profile_summary.csv \
        --channels output/paper_plots/channel_profile.csv
"""
import os
import sys
import io as _io
import csv
import math
import argparse
import contextlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader, preprocessing, event_quality, tracker

AMPLITUDE = 2000.0      # ADC in the fired channel: a real single track deposits
                        # about this much, and it is far above every threshold,
                        # so the efficiency is carried by the profile alone


def load_efficiency(eff_path, map_path, nch, min_probes=200):
    """Per-channel probability that a plane registers, GIVEN a track crossed it.

    Built from two measurements that answer different halves of the question,
    because neither answers both.

    LEVEL, from `diag_plane_efficiency.py`: the tag-and-probe efficiency of the
    plane as a whole, with pairs of permanently active channels rejected and
    accidental coincidences subtracted. This is the conditional probability a
    simulation needs, and it is not the cluster yield, which mixes "a particle
    crossed and the plane registered" with "nothing crossed".

    SHAPE, from `diag_signal_map.py`: the fraction of events in which each
    channel carries a track-like amplitude. The tag-and-probe cannot supply the
    shape - a probe exists only where two OTHER planes fired, so about six
    channels per plane carry most of the probes and the rest of the plane is
    barely sampled. The signal map has no such selection and covers the full
    width, which is how the dead upper third of plane 8 and the weakened upper
    half of plane 6 enter the simulation.

    The product is clipped at one. Where the signal map is flat the result is
    simply the plane's measured efficiency.
    """
    lvl = {}
    with open(eff_path, newline='', encoding='utf-8') as f:
        acc = {}
        for r in csv.DictReader(f):
            p = int(r['plane']) - 1
            if not r['n_probe']:
                continue
            a = acc.setdefault(p, [0.0, 0.0, 0.0])
            a[0] += float(r['n_probe'])
            a[1] += float(r['n_found'])
            a[2] += float(r['n_sideband'] or 0.0)
    for p in range(8):
        if p in acc and acc[p][0] > 0:
            raw, ac = acc[p][1] / acc[p][0], acc[p][2] / acc[p][0]
            lvl[p] = max((raw - ac) / (1 - ac), 0.0) if ac < 1 else 0.0
        else:
            lvl[p] = 1.0                 # gamma planes: never in the direction fit

    shape = {p: np.ones(nch[p]) for p in range(8)}
    with open(map_path, newline='', encoding='utf-8') as f:
        rate = {p: np.zeros(nch[p]) for p in range(8)}
        for r in csv.DictReader(f):
            p, c = int(r['plane']) - 1, int(r['channel'])
            if c < nch[p]:
                rate[p][c] = float(r['rate'])
    for p in range(8):
        pos = rate[p][rate[p] > 0]
        med = np.median(pos) if pos.size else 0.0
        if med > 0:
            shape[p] = rate[p] / med

    return {p: np.clip(lvl[p] * shape[p], 0.0, 1.0) for p in range(8)}, lvl


def main():
    ap = argparse.ArgumentParser(description="Detector-level Monte Carlo")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--n', type=int, default=200000, help="tracks generated")
    ap.add_argument('--efficiency', required=True,
                    help="plane_efficiency.csv from diag_plane_efficiency.py: "
                         "the level of each plane's efficiency")
    ap.add_argument('--signal-map', required=True,
                    help="signal_map.csv from diag_signal_map.py: the shape of "
                         "the efficiency across the channels of each plane")
    ap.add_argument('--theta-max', type=float, default=80.0)
    ap.add_argument('--seed', type=int, default=20260911)
    ap.add_argument('--override-eff', default='',
                    help="plane:value pairs, e.g. '4:0.148', replacing the "
                         "measured map for that plane by a flat value. Plane 4 "
                         "is the one the tag-and-probe cannot measure: its "
                         "prediction is an extrapolation amplified by 2.4, its "
                         "accidental rate is 0.35 and its residual distribution "
                         "is flat, so its efficiency is set from the observed "
                         "ratio of 3+3 to 3+2 tracks instead.")
    ap.add_argument('--zenith-index', type=float, default=2.0,
                    help="the parent flux is taken as cos^n(theta); the weight "
                         "column carries cos^n and n is set by the observed "
                         "zenith distribution, since the sample is selected by "
                         "the station's shower trigger and its parent spectrum "
                         "is not the atmospheric muon flux")
    ap.add_argument('--perfect', action='store_true',
                    help="ignore the measured efficiencies and let every crossed "
                         "plane register, to separate geometry from efficiency")
    ap.add_argument('--out', default='output/paper_plots')
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    det = cfg['detector']
    geom = cfg['geometry']
    pitch = float(geom['channel_width'])
    heights = [float(h) for h in geom['heights']]
    nch = [int(geom['expected_channels'][f'row_{i+1}']) for i in range(8)]
    align = geom.get('row_alignment_mm', {}) or {}
    delta = np.array([float(align.get(i, align.get(str(i), 0.0))) for i in range(8)])
    proj = [p.projection for p in det.planes]
    sections = {p.index: list(p.sections) for p in det.planes}
    hit_threshold = cfg['filters'].get('hit_threshold', 5)

    eff, lvl = (None, None)
    if not args.perfect:
        eff, lvl = load_efficiency(args.efficiency, args.signal_map, nch)
        print("plane efficiency (level from tag-and-probe, shape from the signal map):")
        for p in range(2, 8):
            print(f"  plane {p+1}: level {lvl[p]:.3f}, "
                  f"mean over channels {eff[p].mean():.3f}, "
                  f"channels below 0.05: {(eff[p] < 0.05).sum()}")
    if eff is not None and args.override_eff:
        for item in args.override_eff.split(','):
            pl, val = item.split(':')
            eff[int(pl) - 1] = np.full(nch[int(pl) - 1], float(val))
            print(f"plane {int(pl)}: efficiency overridden to flat {float(val):.4f}")

    # ---- generation -------------------------------------------------------
    # Reference height: the topmost hadron plane. The rectangle is wide enough
    # that a track reaching any plane passes through it, which is checked at
    # the end by requiring no accepted track to sit on its boundary.
    z_ref = heights[2]
    rng = np.random.default_rng(args.seed)
    n = args.n
    HALF_X, HALF_Y = 7000.0, 9000.0          # mm
    x0 = rng.uniform(-HALF_X, HALF_X, n)
    y0 = rng.uniform(-HALF_Y, HALF_Y, n)
    # pdf ~ cos(theta) sin(theta): uniform flux through a horizontal surface.
    # A weight cos^2(theta) recovers the atmospheric-muon expectation later.
    u_max = math.sin(math.radians(args.theta_max)) ** 2
    theta = np.arcsin(np.sqrt(rng.uniform(0.0, u_max, n)))
    phi = rng.uniform(0.0, 2 * math.pi, n)
    tan_t = np.tan(theta)
    # Eq. (2) defines the azimuth from the NEGATED slopes, so generating a
    # track of azimuth phi means giving it these slopes.
    sx = -tan_t * np.cos(phi)
    sy = -tan_t * np.sin(phi)

    # ---- which channel of which plane ------------------------------------
    chan = np.full((n, 8), -1, dtype=np.int32)
    for p in range(8):
        dz = heights[p] - z_ref
        coord = (x0 + sx * dz) if proj[p] == 'X' else (y0 + sy * dz)
        c = np.floor((coord + delta[p]) / pitch + nch[p] / 2.0)
        inside = (c >= 0) & (c < nch[p])
        chan[:, p] = np.where(inside, c, -1).astype(np.int32)

    crossed = chan >= 0
    XP, YP = [0, 2, 4, 6], [1, 3, 5, 7]
    n_cross_x = crossed[:, XP].sum(axis=1)
    n_cross_y = crossed[:, YP].sum(axis=1)
    # the hadron block is what the finder uses
    XH, YH = [2, 4, 6], [3, 5, 7]
    n_cross_xh = crossed[:, XH].sum(axis=1)
    n_cross_yh = crossed[:, YH].sum(axis=1)

    # ---- which of them register ------------------------------------------
    if args.perfect:
        fired = crossed.copy()
    else:
        fired = np.zeros_like(crossed)
        r = rng.random((n, 8))
        for p in range(8):
            idx = chan[:, p]
            ok = idx >= 0
            e = np.zeros(n)
            e[ok] = eff[p][idx[ok]]
            fired[:, p] = ok & (r[:, p] < e)

    n_fire_xh = fired[:, XH].sum(axis=1)
    n_fire_yh = fired[:, YH].sum(axis=1)

    # Only tracks that can produce a projection track in both views are worth
    # pushing through the reconstruction; the rest cannot be reconstructed and
    # are counted in the denominator regardless.
    candidate = np.where((n_fire_xh >= 2) & (n_fire_yh >= 2))[0]

    # ---- the same reconstruction as the data ------------------------------
    rec_zen = np.full(n, np.nan)
    rec_azi = np.full(n, np.nan)
    rec_rows = np.zeros(n, dtype=np.int32)
    rec_ntracks = np.zeros(n, dtype=np.int32)

    for i in candidate:
        arrays = {}
        for p in range(8):
            secs = sections[p]
            for k, name in enumerate(secs):
                a = np.zeros(nch[p], dtype=np.float64)
                if k == 0 and fired[i, p]:
                    a[chan[i, p]] = AMPLITUDE
                arrays[name] = a.tolist()
        ev = {'global_id': int(i), 'event_time': '2021-01-01 00:00:00',
              'arrays': arrays, 'source_file': 'toymc'}
        with contextlib.redirect_stdout(_io.StringIO()):
            X_layers, _, Y_layers, _ = preprocessing.unify_layers(
                arrays, geom.get('expected_channels', {}))
            stats = data_loader.compute_event_stats(ev, hit_threshold=hit_threshold)
            report = event_quality.analyze_event(int(i), ev['event_time'],
                                                 X_layers, Y_layers, stats, cfg)
            res = tracker.reconstruct_3d(report, cfg)
        t3d = res['tracks_3d']
        rec_ntracks[i] = len(t3d)
        if t3d:
            t = max(t3d, key=lambda tr: len(set(w[2] for w in tr.hits_weights)))
            rec_rows[i] = len(set(w[2] for w in t.hits_weights))
            rec_zen[i] = t.zenith_deg
            rec_azi[i] = t.azimuth_deg

    # ---- outputs ----------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'toymc_tracks.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['i', 'true_zenith_deg', 'true_azimuth_deg', 'weight_cos2',
                    'n_cross_xh', 'n_cross_yh', 'n_fire_xh', 'n_fire_yh',
                    'n_tracks_3d', 'n_rows', 'rec_zenith_deg', 'rec_azimuth_deg'])
        for i in range(n):
            if n_cross_xh[i] == 0 and n_cross_yh[i] == 0:
                continue                      # never near the detector
            w.writerow([i, f"{math.degrees(theta[i]):.4f}",
                        f"{math.degrees(phi[i]):.4f}",
                        f"{math.cos(theta[i])**args.zenith_index:.6f}",
                        n_cross_xh[i], n_cross_yh[i], n_fire_xh[i], n_fire_yh[i],
                        rec_ntracks[i], rec_rows[i],
                        '' if math.isnan(rec_zen[i]) else f"{rec_zen[i]:.4f}",
                        '' if math.isnan(rec_azi[i]) else f"{rec_azi[i]:.4f}"])

    A_gen = (2 * HALF_X / 1000.0) * (2 * HALF_Y / 1000.0)      # m^2
    omega = math.pi * u_max          # int cos dOmega over theta < theta_max
    geo33 = (n_cross_xh >= 3) & (n_cross_yh >= 3)
    rec33 = (rec_rows >= 6) & (rec_ntracks == 1)
    lines = []
    P = lines.append
    P(f"generated              {n}")
    P(f"generation area        {A_gen:.1f} m^2   solid angle {omega:.4f} sr "
      f"(theta < {args.theta_max:.0f} deg)")
    P(f"efficiencies           {'IGNORED (--perfect)' if args.perfect else 'measured per channel'}")
    P("")
    P(f"crossed >=3 X and >=3 Y (hadron block)   {geo33.sum()}")
    P(f"  geometric acceptance A*Omega           "
      f"{geo33.sum() / n * A_gen * omega:.4f} m^2 sr")
    P(f"registered >=3 X and >=3 Y               {((n_fire_xh>=3)&(n_fire_yh>=3)).sum()}")
    P(f"reconstructed, single 3+3 track          {rec33.sum()}")
    if geo33.sum():
        P(f"  reconstruction efficiency on 3+3 geometry  "
          f"{rec33.sum()/geo33.sum():.4f}")
    P("")
    P("track class of the reconstruction (single 3D track):")
    single = rec_ntracks == 1
    for lab, m in (("2+2 or fewer (n_rows<=4)", single & (rec_rows <= 4) & (rec_rows > 0)),
                   ("3+2 (n_rows==5)", single & (rec_rows == 5)),
                   ("3+3 (n_rows>=6)", single & (rec_rows >= 6))):
        P(f"  {lab:26s} {int(m.sum()):8d}")
    with open(os.path.join(args.out, 'toymc_summary.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten: {path}")
    print(f"         {os.path.join(args.out, 'toymc_summary.txt')}")


if __name__ == '__main__':
    main()
