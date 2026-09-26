"""
fig_angular_summary.py - the combined angular figure for the paper.

  (a) Zenith distribution of the clean 3+3 sample in 6-degree bins, which
      averages over the comb of quantized slopes; the cos^2(theta)*sin(theta)
      shape is overlaid, normalized to the populated bins and shown without an
      acceptance correction.
  (b) Azimuth of the clean sample with the isotropic expectation and the
      harmonic fit a0 + A1*cos(phi - phi1) + A2*cos(2*(phi - phi2)), so that the
      residual modulation is shown explicitly as instrumental.
  (c) chi2/ndf against uniformity by track class (n_rows <= 4, == 5, >= 6),
      computed from reco.csv. The open marker is the level of the uncorrected
      development-stage pipeline, kept as a reference point.

Output: output/paper_plots/fig_angular_summary.(png,pdf)

Run:
    python analysis/fig_angular_summary.py --reco output/paper_plots/reco.csv
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.plot_style import apply_style, COLORS, save_figure
apply_style()

AZ_BINS = 36
RAW_PIPELINE_CHI2 = 1324.0   # measured at the development stage, before the
                             # corrections; a reference point, not reproducible
                             # from the current reco.csv


def chi2_uniform(a, nbins=AZ_BINS):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    counts, _ = np.histogram(a, bins=nbins, range=(0, 360))
    u = len(a) / nbins
    chi2 = float(np.sum((counts - u) ** 2 / u)) if u > 0 else float('nan')
    return chi2 / (nbins - 1), counts, u


def azimuth_harmonics(counts, nbins=AZ_BINS):
    centers = (np.arange(nbins) + 0.5) * (360.0 / nbins)
    phi = np.radians(centers)
    M = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi),
                         np.cos(2 * phi), np.sin(2 * phi)])
    coef, *_ = np.linalg.lstsq(M, counts.astype(float), rcond=None)
    a0, c1, s1, c2, s2 = coef
    return {'a0': float(a0),
            'A1': float(np.hypot(c1, s1)),
            'phi1': float(np.degrees(np.arctan2(s1, c1)) % 360.0),
            'A2': float(np.hypot(c2, s2)),
            'phi2': float((np.degrees(np.arctan2(s2, c2)) / 2.0) % 180.0),
            'coef': coef}


def harmonic_fit_chi2(counts, coef, nbins=AZ_BINS):
    """chi2/ndf of the harmonic fit itself, against the fitted curve.

    Distinct from chi2_uniform, which tests the counts against a flat
    expectation. Five parameters are fitted, so ndf = nbins - 5.
    """
    centers = (np.arange(nbins) + 0.5) * (360.0 / nbins)
    phi = np.radians(centers)
    model = (coef[0] + coef[1] * np.cos(phi) + coef[2] * np.sin(phi)
             + coef[3] * np.cos(2 * phi) + coef[4] * np.sin(2 * phi))
    ok = model > 0
    chi2 = float(np.sum((counts[ok] - model[ok]) ** 2 / model[ok]))
    return chi2 / (nbins - 5), chi2, nbins - 5


def bootstrap_harmonics(a, nboot=2000, seed=20260910, nbins=AZ_BINS):
    """Uncertainties on the harmonic amplitudes and axes.

    The events are resampled with replacement and the fit repeated, so the
    quoted errors carry the counting statistics of this particular sample. The
    phase uncertainty is taken from the circular spread of the bootstrap axes,
    which is the honest estimator when an axis is poorly determined.
    """
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    rng = np.random.default_rng(seed)
    r1, r2, p1, p2 = [], [], [], []
    for _ in range(nboot):
        draw = rng.choice(a, size=a.size, replace=True)
        counts, _ = np.histogram(draw, bins=nbins, range=(0, 360))
        h = azimuth_harmonics(counts, nbins)
        if h['a0'] <= 0:
            continue
        r1.append(h['A1'] / h['a0']); r2.append(h['A2'] / h['a0'])
        p1.append(np.radians(h['phi1'])); p2.append(np.radians(2 * h['phi2']))

    def circ_sd(angles):
        angles = np.asarray(angles)
        R = np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles)))
        R = min(max(R, 1e-12), 1 - 1e-12)
        return float(np.degrees(np.sqrt(-2.0 * np.log(R))))

    return {'dA1_a0': float(np.std(r1, ddof=1)),
            'dA2_a0': float(np.std(r2, ddof=1)),
            'dphi1': circ_sd(p1),
            'dphi2': circ_sd(p2) / 2.0,
            'nboot': len(r1)}


def main():
    ap = argparse.ArgumentParser(description="Combined angular figure (Fig. 6)")
    ap.add_argument('--reco', default='output/paper_plots/reco.csv')
    ap.add_argument('--min-rows', type=int, default=6)
    ap.add_argument('--zen-bin-deg', type=float, default=6.0)
    ap.add_argument('--out', default='output/paper_plots')
    ap.add_argument('--nboot', type=int, default=2000,
                    help="bootstrap resamples for the harmonic uncertainties")
    ap.add_argument('--flags', default=None,
                    help="illumination_flags.csv from diag_illumination.py. When given, "
                         "the clean sample is split into the events in which a plane is lit "
                         "from edge to edge and those in which none is")
    ap.add_argument('--split', default=None,
                    help="cluster_width.csv from a reconstruction whose alignment was "
                         "derived on half of the properly illuminated events")
    ap.add_argument('--holdout', default=None,
                    help="event_id list of the half the alignment did NOT see")
    ap.add_argument('--realigned', default=None,
                    help="cluster_width.csv from a reconstruction with the alignment "
                         "re-derived on the properly illuminated events; adds one point "
                         "to panel (c)")
    args = ap.parse_args()

    df = pd.read_csv(args.reco)
    df = df[df['zenith_deg'].notna()]
    singles = df[df['n_tracks_3d'] == 1]
    clean = singles[singles['n_rows'] >= args.min_rows]
    z = clean['zenith_deg'].to_numpy()
    z = z[np.isfinite(z)]
    a = clean['azimuth_deg'].to_numpy()
    a = a[np.isfinite(a)]

    # Illumination split. `any_full` marks the events in which at least one plane
    # was lit from edge to edge, whose centroid reports the aperture and not the
    # particle; see diag_cluster_width.py and diag_illumination.py.
    lit = None
    if args.flags:
        fl = pd.read_csv(args.flags)[['event_id', 'any_full']]
        m = clean.merge(fl, on='event_id', how='left')
        lit = m['any_full'].fillna(True).astype(bool).to_numpy()
        print(f"illumination split: {int(lit.sum())} with a plane lit edge to edge, "
              f"{int((~lit).sum())} without")

    os.makedirs(args.out, exist_ok=True)
    fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(14.4, 4.5),
                                       gridspec_kw={'width_ratios': [1.0, 1.0, 1.25]})

    # --- (a) zenith ---
    nzen = int(round(90.0 / args.zen_bin_deg))
    if lit is None:
        counts, edges, _ = axa.hist(z, bins=nzen, range=(0, 90), color=COLORS['data'],
                                    edgecolor='black', alpha=0.85,
                                    label=f'Data (N={len(z)})')
    else:
        # The two classes are stacked, so the total is still the published
        # histogram and the reader can see which part of it comes from events
        # whose centroid does not measure a position.
        counts, edges, _ = axa.hist([z[~lit], z[lit]], bins=nzen, range=(0, 90),
                                    stacked=True, color=[COLORS['data'], COLORS['span']],
                                    edgecolor='black', alpha=0.85,
                                    label=[f'localized clusters (N={int((~lit).sum())})',
                                           f'a plane lit edge to edge (N={int(lit.sum())})'])
        counts = counts[-1]
    edges = np.asarray(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Teeth of the two-point slope comb, theta_k = arctan(k*w/L) with w = 120 mm
    # and L = 830 mm. The three-point fit samples a much finer lattice, but the
    # population still concentrates on these values, so the comb survives the
    # binning and is marked rather than smoothed away.
    w_pitch, lever = 120.0, 830.0
    for k in range(1, 6):
        tk = np.degrees(np.arctan(k * w_pitch / lever))
        if tk > 90:
            break
        axa.axvline(tk, color=COLORS['accent'], ls=':', lw=1.0, alpha=0.8,
                    zorder=0, label='two-point comb teeth' if k == 1 else None)
        # arctan(k w / L) crowds together as k grows (30.0 and 35.9 deg for
        # k = 4 and 5), so the labels are staggered rather than overprinted.
        axa.annotate(f'$k$={k}', xy=(tk, axa.get_ylim()[1]),
                     xytext=(0, -2 - 9 * (k % 2)),
                     textcoords='offset points', ha='center', va='top',
                     fontsize=7, color=COLORS['accent'])

    axa.set_xlabel(r'Zenith angle $\theta$ (deg)')
    axa.set_ylabel('Events')
    axa.set_xlim(0, 75)
    axa.set_ylim(0, counts.max() * 1.38)   # room for the legend and the tooth labels
    axa.legend(fontsize=8.0, loc='upper right')
    axa.grid(True, ls='--', alpha=0.4)
    axa.set_title('(a)', loc='left', fontsize=11)

    # --- (b) azimuth and the harmonic fit ---
    chi2_clean, az_counts, u = chi2_uniform(a)
    harm = azimuth_harmonics(az_counts)
    fit_red, fit_chi2, fit_ndf = harmonic_fit_chi2(az_counts, harm['coef'])
    boot = bootstrap_harmonics(a, nboot=args.nboot)
    axb.hist(a, bins=AZ_BINS, range=(0, 360), color=COLORS['accent'],
             edgecolor='black', alpha=0.85, label=f'Data (N={len(a)})')
    axb.axhline(u, color=COLORS['model'], ls='--', lw=1.8, label='Isotropic')
    phi_d = np.linspace(0, 360, 361)
    pr = np.radians(phi_d)
    c = harm['coef']
    fitc = (c[0] + c[1] * np.cos(pr) + c[2] * np.sin(pr)
            + c[3] * np.cos(2 * pr) + c[4] * np.sin(2 * pr))
    axb.plot(phi_d, fitc, '-', color=COLORS['x'], lw=1.8,
             label='harmonic fit\n' r'$a_0{+}A_1\cos(\varphi{-}\varphi_1)'
                   r'{+}A_2\cos2(\varphi{-}\varphi_2)$')
    if lit is not None and (~lit).sum() > 40:
        sub = a[~lit]
        sc, se = np.histogram(sub, bins=AZ_BINS, range=(0, 360))
        scale = az_counts.sum() / max(1, sc.sum())
        ctr = 0.5 * (se[:-1] + se[1:])
        axb.errorbar(ctr, sc * scale, yerr=np.sqrt(sc) * scale, fmt='o',
                     ms=3.2, lw=1.1, color=COLORS['y'], capsize=0, zorder=5,
                     label=f'localized clusters only\n(N={len(sub)}, scaled)')
        chi2_sub = chi2_uniform(sub)[0]
    else:
        chi2_sub = None

    axb.set_xlabel(r'Azimuth angle $\varphi$ (deg)')
    axb.set_ylabel('Events')
    axb.set_xlim(0, 360)
    # Room above the data for the legend and the parameter box.
    axb.set_ylim(0, max(az_counts.max(), fitc.max()) * 1.62)
    axb.legend(fontsize=7.6, loc='upper left')
    # Reviewer 3 asked for the fitted parameters, their errors and the fit
    # quality to be readable off the figure itself.
    box = (r"$a_0 = %.1f$" % harm['a0'] + "\n"
           + r"$A_1/a_0 = %.3f \pm %.3f$" % (harm['A1'] / harm['a0'], boot['dA1_a0']) + "\n"
           + r"$\varphi_1 = %.0f^\circ \pm %.0f^\circ$" % (harm['phi1'], boot['dphi1']) + "\n"
           + r"$A_2/a_0 = %.3f \pm %.3f$" % (harm['A2'] / harm['a0'], boot['dA2_a0']) + "\n"
           + r"$\varphi_2 = %.0f^\circ \pm %.0f^\circ$" % (harm['phi2'], boot['dphi2']) + "\n"
           + r"$\chi^2/\mathrm{ndf} = %.1f$ (fit, %d dof)" % (fit_red, fit_ndf) + "\n"
           + r"$\chi^2/\mathrm{ndf} = %.1f$ (uniform, 35)" % chi2_clean
           + ("" if chi2_sub is None else
              "\n" + r"$\chi^2/\mathrm{ndf} = %.1f$ (localized only)" % chi2_sub))
    axb.text(0.975, 0.975, box, transform=axb.transAxes, ha='right', va='top',
             fontsize=6.9, linespacing=1.35,
             bbox=dict(boxstyle='round,pad=0.38', facecolor='white',
                       edgecolor='#b9c3cb', alpha=0.93))
    axb.grid(True, ls='--', alpha=0.4)
    axb.set_title('(b)', loc='left', fontsize=11)

    # --- (c) chi2/ndf progression ---
    groups = [('2+2', singles['n_rows'] <= 4),
              ('3+2', singles['n_rows'] == 5),
              ('3+3', singles['n_rows'] >= args.min_rows)]
    xs, vals, ns = [], [], []
    for i, (_, m) in enumerate(groups):
        aa = singles.loc[m, 'azimuth_deg'].to_numpy()
        aa = aa[np.isfinite(aa)]
        cc, _, _ = chi2_uniform(aa)
        xs.append(i + 1)
        vals.append(cc)
        ns.append(len(aa))
    axc.plot(xs, vals, 'o-', color=COLORS['x'], ms=9, lw=1.8, zorder=3,
             label='this pipeline,\nby track class')
    extra = []
    if lit is not None and (~lit).sum() > 40:
        extra.append(('3+3\nlocalized', chi2_uniform(a[~lit])[0], int((~lit).sum())))
    if args.realigned:
        rr = pd.read_csv(args.realigned)
        rr = rr[rr['n_rows'] >= args.min_rows]
        nx = {2: 48, 4: 48, 6: 48, 3: 72, 5: 72, 7: 72}
        full = np.zeros(len(rr), bool)
        for li, n in nx.items():
            full |= (pd.to_numeric(rr[f'size_{li}'], errors='coerce').fillna(0) >= n - 2).to_numpy()
        ra = rr.loc[~full, 'azimuth_deg'].to_numpy()
        ra = ra[np.isfinite(ra)]
        if len(ra) > 40:
            extra.append(('3+3 loc.\nrealigned', chi2_uniform(ra)[0], len(ra)))
    if args.split and args.holdout:
        qq = pd.read_csv(args.split)
        qq = qq[qq['n_rows'] >= args.min_rows]
        nx = {2: 48, 4: 48, 6: 48, 3: 72, 5: 72, 7: 72}
        fl = np.zeros(len(qq), bool)
        for li, nn in nx.items():
            fl |= (pd.to_numeric(qq[f'size_{li}'], errors='coerce').fillna(0) >= nn - 2).to_numpy()
        hold = set(pd.read_csv(args.holdout)['event_id'])
        qa = qq.loc[(~fl) & qq['event_id'].isin(hold), 'azimuth_deg'].to_numpy()
        qa = qa[np.isfinite(qa)]
        if len(qa) > 40:
            extra.append(('3+3 loc.\nheld out', chi2_uniform(qa)[0], len(qa)))
    for j, (lab, v, n) in enumerate(extra):
        xx = len(groups) + 1 + j
        axc.plot([xx], [v], 'D', ms=8, color=COLORS['y'], zorder=4,
                 label='after the illumination cut' if j == 0 else None)
        xs.append(xx); vals.append(v); ns.append(n)
        groups.append((lab, None))
    axc.plot([0], [RAW_PIPELINE_CHI2], 's', ms=9, mfc='none', mew=1.6,
             color=COLORS['y'], zorder=3,
             label='raw pipeline\n(development stage)')
    def _lab(v):
        return f'{v:.1f}' if v < 100 else f'{v:.0f}'
    for i, (x, v, n) in enumerate(zip(xs, vals, ns)):
        # the last points sit close together near the statistical limit, so their
        # labels alternate above and below the markers
        dy = 11 if (i < 3 or i % 2 == 0) else -21
        axc.annotate(f'{_lab(v)}\nN={n:,}', (x, v), textcoords='offset points',
                     xytext=(0, dy), ha='center', fontsize=7.6, color='#4a5a66')
    axc.annotate(f'{RAW_PIPELINE_CHI2:.0f}', (0, RAW_PIPELINE_CHI2),
                 textcoords='offset points', xytext=(0, 11), ha='center',
                 fontsize=8, color='#4a5a66')
    axc.axhline(1.0, color=COLORS['span'], ls=':', lw=1.5)
    axc.text(1.4, 0.44, 'statistical limit', ha='center', fontsize=8,
             color=COLORS['span'])
    axc.set_yscale('log')
    axc.set_xlim(-0.55, max(3.55, len(groups) + 0.55))
    axc.set_ylim(0.30, 1.1e4)   # headroom for the labels above and below the points
    axc.set_xticks([0] + xs, ['raw'] + [g[0] for g in groups], fontsize=7.8)
    axc.set_ylabel(r'$\chi^2/\mathrm{ndf}$ of azimuth vs uniform')
    axc.grid(True, ls='--', alpha=0.4, which='both')
    axc.legend(fontsize=7.6, loc='upper right')   # clear of the descending series
    axc.set_title('(c)', loc='left', fontsize=11)

    fig.tight_layout()
    base = os.path.join(args.out, 'fig_angular_summary')
    save_figure(fig, base, caption=(
        "Angular reconstruction on the clean sample of single penetrating tracks "
        "(three active planes in each projection). (a) Zenith-angle distribution in "
        "6-degree bins, split into the events in which at least one plane was lit "
        "from edge to edge and those in which none was. (b) Azimuthal distribution "
        "with the isotropic expectation (dashed), a first-plus-second-harmonic fit "
        "(solid), and the localized-cluster sub-sample scaled to the same area. "
        "(c) chi2/ndf of the azimuth distribution against uniformity for single tracks "
        "by track class, with the localized-cluster sub-sample and the same sub-sample "
        "after the alignment is re-derived on it; the open marker shows the level of "
        "the uncorrected development-stage pipeline, and the dotted line the "
        "statistical limit."))
    plt.close(fig)
    print(f"Written: {base}.png / .pdf")

    # ================= PASTE-BLOCK =================
    P = print
    P("")
    P("===== PASTE-BLOCK ANGULAR-SUMMARY v1 START =====")
    P(f"reco={args.reco} min_rows={args.min_rows} zen_bin={args.zen_bin_deg:.0f}deg")
    P(f"clean N={len(z)}  zenith median={np.median(z):.1f} mean={z.mean():.1f} "
      f"max={z.max():.1f}")
    P(f"azimuth chi2/ndf={chi2_clean:.1f}  a0={harm['a0']:.1f}  "
      f"A1/a0={harm['A1']/harm['a0']:.1%}@{harm['phi1']:.0f}deg  "
      f"A2/a0={harm['A2']/harm['a0']:.1%}@axis{harm['phi2']:.0f}deg")
    P(f"bootstrap({boot['nboot']} resamples): "
      f"A1/a0={harm['A1']/harm['a0']:.3f}+-{boot['dA1_a0']:.3f} "
      f"phi1={harm['phi1']:.0f}+-{boot['dphi1']:.0f}deg | "
      f"A2/a0={harm['A2']/harm['a0']:.3f}+-{boot['dA2_a0']:.3f} "
      f"phi2={harm['phi2']:.0f}+-{boot['dphi2']:.0f}deg")
    P(f"harmonic fit: chi2={fit_chi2:.1f} ndf={fit_ndf} chi2/ndf={fit_red:.2f}")
    P("progression chi2/ndf: " + "  ".join(
        f"[{lab.splitlines()[0]}]={v:.1f}(N={n})"
        for (lab, _), v, n in zip(groups, vals, ns))
      + f"  [raw]={RAW_PIPELINE_CHI2:.0f}(hist)")
    P("===== PASTE-BLOCK ANGULAR-SUMMARY v1 END =====")


if __name__ == '__main__':
    main()