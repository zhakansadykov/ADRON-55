"""
fig_species.py - the calorimeter's response to single particles of five species.

Reads the output of the independent Geant4 study of the same instrument
(data/simulation/), so that the figure of the paper and the numbers quoted in
its text come from one file and cannot drift apart.

Left panel:  the mean longitudinal profile of each species, normalized to its
             own total over the nine chamber rows.
Right panel: the event-by-event distribution of the total deposited energy,
             which is what decides whether two species can be told apart. The
             three classes separate; the three hadron species do not.

Run:
    python analysis/fig_species.py --sim data/simulation
"""
import os
import sys
import argparse
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.plot_style import apply_style, save_figure
apply_style()

LAYERS = list(range(1, 10))
COLS = [f'E{i}_MeV' for i in range(1, 10)]

# One colour and marker per species, stable between the two panels.
STYLE = {
    'e-':      dict(color='#c0392b', marker='o', label=r'$e^-$'),
    'mu-':     dict(color='#27ae60', marker='s', label=r'$\mu^-$'),
    'proton':  dict(color='#2c3e50', marker='^', label='proton'),
    'neutron': dict(color='#2980b9', marker='v', label='neutron'),
    'alpha':   dict(color='#e67e22', marker='D', label=r'$\alpha$'),
}
ORDER = ['e-', 'mu-', 'proton', 'neutron', 'alpha']


def best_single_cut(x, y):
    """Best accuracy a single threshold on one variable can reach between two samples."""
    lo, hi = (x, y) if x.mean() < y.mean() else (y, x)
    cand = np.unique(np.concatenate([x, y]))
    acc = [((lo <= t).sum() + (hi > t).sum()) / (len(x) + len(y)) for t in cand]
    k = int(np.argmax(acc))
    return acc[k], cand[k]


def main():
    ap = argparse.ArgumentParser(description="Single-particle response (Fig. 6)")
    ap.add_argument('--sim', default='data/simulation')
    ap.add_argument('--out', default='output/paper_plots')
    args = ap.parse_args()

    prof = pd.read_csv(os.path.join(args.sim, 'longitudinal_profiles.csv')).dropna(subset=['particle'])
    ev = pd.read_csv(os.path.join(args.sim, 'response_events.csv'))

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # ---------------- left: normalized longitudinal profile ----------------
    axl.axvspan(0.6, 2.4, color='#c0392b', alpha=0.07, zorder=0)
    axl.text(1.5, 0.60, 'gamma\nblock', ha='center', va='top', fontsize=9,
             color='#8f4038')
    axl.text(6.0, 0.60, 'hadron block', ha='center', va='top', fontsize=9,
             color='#5d6b76')
    axl.axvspan(8.6, 9.4, color='#7f8c8d', alpha=0.10, zorder=0)

    for sp in ORDER:
        row = prof[prof['particle'] == sp]
        if row.empty:
            continue
        y = row[COLS].to_numpy(dtype=float).ravel()
        axl.plot(LAYERS, y / y.sum(), **STYLE[sp])

    axl.set_xlabel('Chamber row')
    axl.set_ylabel('Fraction of the deposit of that species')
    axl.set_xticks(LAYERS)
    axl.set_ylim(-0.03, 0.64)
    axl.legend(loc='upper right', ncol=1, framealpha=0.92)
    axl.text(0.015, 0.965, '(a)', transform=axl.transAxes, va='top', fontweight='bold')

    # ---------------- right: total deposit, event by event ----------------
    # Equal-width bins in log E, plotted as the fraction of that species' events
    # per bin: the areas are then equal and the five curves are comparable in
    # height, which a probability density on a log axis is not.
    bins = np.logspace(np.log10(0.35), np.log10(200.0), 46)
    for sp in ORDER:
        v = ev.loc[ev['particle'] == sp, 'Etotal_MeV'].to_numpy(dtype=float)
        if v.size == 0:
            continue
        st = STYLE[sp]
        axr.hist(v, bins=bins, histtype='step', lw=1.7, color=st['color'],
                 weights=np.full(v.size, 1.0 / v.size), label=st['label'])

    # the two thresholds at which the three classes part company
    for t, txt in ((2.70, 'muon / hadron\n97\u201399 %'),
                   (56.7, 'hadron / $e^-$\n98\u201399 %')):
        axr.axvline(t, color='#7f8c8d', ls=':', lw=1.2, zorder=1)
        axr.annotate(txt, xy=(t, 0.235), ha='center', va='top', fontsize=8.5,
                     color='#5d6b76',
                     bbox=dict(facecolor='white', edgecolor='none', pad=1.2))

    axr.set_xscale('log')
    axr.set_xlim(0.35, 200.0)
    axr.set_ylim(0, 0.25)
    axr.set_xlabel('Total deposited energy per event (MeV)')
    axr.set_ylabel('Fraction of the events of that species')
    axr.legend(loc='upper left', framealpha=0.92, fontsize=9)
    axr.text(0.985, 0.965, '(b)', transform=axr.transAxes, va='top', ha='right',
             fontweight='bold')

    fig.tight_layout()
    save_figure(fig, os.path.join(args.out, 'fig_species'), caption=(
        "Simulated response of the calorimeter to single particles of five species, "
        "1000 Geant4 events each at 100 GeV. (a) mean longitudinal profile "
        "normalized per species; (b) distribution of the total deposited energy "
        "event by event."))
    plt.close(fig)

    # ---------------- the numbers the text of the paper quotes ----------------
    print("\nnormalized profile (%), rows 1-9")
    for sp in ORDER:
        row = prof[prof['particle'] == sp]
        y = row[COLS].to_numpy(dtype=float).ravel()
        f = 100 * y / y.sum()
        print(f"  {sp:8s} " + " ".join(f"{v:5.1f}" for v in f) + f"   total {y.sum():7.2f} MeV")

    print("\ntotal deposit per event (MeV)")
    for sp in ORDER:
        v = ev.loc[ev['particle'] == sp, 'Etotal_MeV'].to_numpy(dtype=float)
        print(f"  {sp:8s} N={v.size:5d}  mean={v.mean():7.2f}  sd={v.std(ddof=1):6.2f}  "
              f"p5={np.percentile(v,5):7.2f}  median={np.median(v):7.2f}  p95={np.percentile(v,95):7.2f}")

    print("\nbest accuracy of a single threshold on the total deposit")
    for a, b in itertools.combinations(ORDER, 2):
        x = ev.loc[ev['particle'] == a, 'Etotal_MeV'].to_numpy(dtype=float)
        y = ev.loc[ev['particle'] == b, 'Etotal_MeV'].to_numpy(dtype=float)
        acc, t = best_single_cut(x, y)
        print(f"  {a:8s} vs {b:8s}  {100*acc:5.1f} %  at {t:7.2f} MeV")


if __name__ == '__main__':
    main()
