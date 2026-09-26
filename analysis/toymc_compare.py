"""
toymc_compare.py - compare the detector-level Monte Carlo with the data.

The parent zenith distribution of the clean sample is not known. The sample is
selected by the station's shower trigger and, as the deposited energies show,
consists of the most energetic events rather than of isolated atmospheric
muons, so the cos^2(theta) muon spectrum is not its expectation. The parent is
therefore taken as cos^n(theta) with a single free index, and n is fixed by one
observable: the median of the reconstructed zenith angle. Everything about the
AZIMUTH is then a prediction, since no weight in theta can produce structure
in phi.

Run:
    python analysis/toymc_compare.py --mc output/paper_plots/toymc_tracks.csv \
        --data output/paper_plots/reco.csv
"""
import argparse
import csv
import math

import numpy as np

AZ_BINS = 36


def harmonics(az, w=None, nbins=AZ_BINS):
    n, _ = np.histogram(az % 360, bins=nbins, range=(0, 360), weights=w)
    nbar = n.mean()
    chi2 = float(((n - nbar) ** 2 / nbar).sum())
    phi = np.deg2rad(np.arange(5, 360, 10))
    out = {'chi2': chi2, 'chi2ndf': chi2 / (nbins - 1), 'a0': nbar}
    for k in (1, 2):
        c = (2 / nbins) * np.sum(n * np.cos(k * phi))
        s = (2 / nbins) * np.sum(n * np.sin(k * phi))
        out[f'A{k}'] = math.hypot(c, s) / nbar
        out[f'p{k}'] = (math.degrees(math.atan2(s, c)) / k) % (360 // k)
    return out


def wmedian(x, w):
    i = np.argsort(x)
    x, w = x[i], w[i]
    c = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(c, 0.5)])


def boot(az, w, nboot=1000, seed=11092026):
    rng = np.random.default_rng(seed)
    a1, a2 = [], []
    idx = np.arange(len(az))
    for _ in range(nboot):
        j = rng.choice(idx, size=len(idx), replace=True)
        h = harmonics(az[j], w[j])
        if h['a0'] > 0:
            a1.append(h['A1']); a2.append(h['A2'])
    return float(np.std(a1, ddof=1)), float(np.std(a2, ddof=1))


def main():
    ap = argparse.ArgumentParser(description="Compare the toy MC with the data")
    ap.add_argument('--mc', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--target-median', type=float, default=None,
                    help="median reconstructed zenith to match; taken from the "
                         "data when not given")
    args = ap.parse_args()

    d = [r for r in csv.DictReader(open(args.data, encoding='utf-8'))
         if r['n_tracks_3d'] == '1' and int(r['n_rows']) >= 6
         and r['zenith_deg'] not in ('', 'nan')]
    d_ze = np.array([float(r['zenith_deg']) for r in d])
    d_az = np.array([float(r['azimuth_deg']) for r in d])

    m = [r for r in csv.DictReader(open(args.mc, encoding='utf-8'))
         if r['rec_azimuth_deg'] and int(r['n_tracks_3d']) == 1
         and int(r['n_rows']) >= 6]
    m_ze = np.array([float(r['rec_zenith_deg']) for r in m])
    m_az = np.array([float(r['rec_azimuth_deg']) for r in m])
    m_tz = np.deg2rad(np.array([float(r['true_zenith_deg']) for r in m]))

    target = args.target_median if args.target_median else float(np.median(d_ze))
    print(f"data:  N = {len(d_ze)},  median zenith {np.median(d_ze):.2f} deg,  "
          f"max {d_ze.max():.1f}")
    print(f"MC:    N = {len(m_ze)},  max {m_ze.max():.1f}\n")

    print("scan of the parent index n in cos^n(theta):")
    print(f"{'n':>6} {'median zenith':>15} {'N_eff':>9}")
    best, bestd = None, 1e9
    for n in np.arange(0.0, 14.01, 0.5):
        w = np.cos(m_tz) ** n
        med = wmedian(m_ze, w)
        neff = w.sum() ** 2 / (w ** 2).sum()
        if n % 2 == 0 or abs(med - target) < 1.0:
            print(f"{n:>6.1f} {med:>15.2f} {neff:>9.0f}")
        if abs(med - target) < bestd:
            best, bestd = n, abs(med - target)
    print(f"\nchosen n = {best:.1f}  (median {wmedian(m_ze, np.cos(m_tz)**best):.2f} "
          f"against {target:.2f} in the data)\n")

    w = np.cos(m_tz) ** best
    hd = harmonics(d_az)
    hm = harmonics(m_az, w)
    neff = w.sum() ** 2 / (w ** 2).sum()
    s1, s2 = boot(m_az, w)
    # the chi2 against uniformity scales with the sample size, so the MC value
    # is put on the data's footing before the two are compared
    scaled = hm['chi2ndf'] * len(d_ze) / neff

    print(f"{'':22s} {'chi2/ndf':>10} {'A1/a0':>18} {'A2/a0':>18}")
    print(f"{'data (N=' + str(len(d_ze)) + ')':22s} {hd['chi2ndf']:>10.2f} "
          f"{hd['A1']:>10.3f}@{hd['p1']:>3.0f}       {hd['A2']:>10.3f}@{hd['p2']:>3.0f}")
    print(f"{'MC (N_eff=' + f'{neff:.0f}' + ')':22s} {hm['chi2ndf']:>10.2f} "
          f"{hm['A1']:>10.3f}@{hm['p1']:>3.0f}       {hm['A2']:>10.3f}@{hm['p2']:>3.0f}")
    print(f"{'MC scaled to data N':22s} {scaled:>10.2f} "
          f"{'+-' + f'{s1:.3f}':>18} {'+-' + f'{s2:.3f}':>18}")
    print()
    print(f"A2 explained by the instrument: {hm['A2'] / hd['A2']:.2f} of the "
          f"observed, axis {hm['p2']:.0f} deg against {hd['p2']:.0f} deg")
    print(f"A1 explained by the instrument: {hm['A1'] / hd['A1']:.2f} of the "
          f"observed, direction {hm['p1']:.0f} deg against {hd['p1']:.0f} deg")

    print("\nzenith, comb: fraction within a tenth of a step of a tooth")
    for lab, z, ww in (("data", d_ze, None), ("MC  ", m_ze, w)):
        sl = np.tan(np.deg2rad(z)) / (120.0 / 830.0)
        dd = np.abs(sl - np.round(sl))
        f = np.average(dd < 0.1, weights=ww)
        print(f"  {lab}: {f:.3f}   (0.200 for a continuous distribution)")


if __name__ == '__main__':
    main()
