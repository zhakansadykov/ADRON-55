"""
make_table_illumination.py - the two tables of the plane-illumination section.

table_illumination.tex   what each plane of the clean sample looks like: how
                         wide the cluster is, how much of the amplitude sits in
                         its core, how far the centroid moves, and how much
                         charge lands on a channel.
table_flatness.tex       azimuthal flatness and harmonics of the clean sample
                         by illumination class, under the published alignment
                         and under one re-derived on the properly illuminated
                         events.

Inputs are the outputs of diag_cluster_width.py (one run per alignment) and the
angular sample of fig_angular.py.

Run:
    python analysis/make_table_illumination.py \
        --angular output/paper_plots/angular_sample.csv \
        --clusters output/paper_plots/cluster_width.csv \
        --clusters-realigned output/paper_plots/cluster_width_realign.csv \
        --out _publish/paper/revision1/applsci-4517642
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.diag_illumination import classify, harmonics, NCH, X_ROWS, Y_ROWS, SLACK

PITCH = 120.0
# published alignment, config/settings.yaml
OFFSET = {2: -323.1, 3: -935.6, 4: -220.9, 5: -888.1, 6: -106.5, 7: -871.2}
LINSLEY_990 = 0.056     # <A/a0> for an isotropic sample of 990 events


def load(angular, clusters):
    ang = pd.read_csv(angular)
    clu = pd.read_csv(clusters)
    clu = clu[clu['n_rows'] >= 6]
    drop = [c for c in ('zenith_deg', 'azimuth_deg') if c in clu.columns]
    return classify(ang.merge(clu.drop(columns=drop), on='event_id', how='inner'))


def table_planes(d, path):
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Plane illumination in the clean 3+3 sample ($N=990$). "
             r"A cluster is a run of adjacent channels above 30~ADC counts, so a median size equal to the "
             r"channel count of the plane means that the whole plane is above threshold. "
             r"\emph{Core} is the fraction of the cluster amplitude within three channels of its peak, "
             r"divided by the value a perfectly uniform illumination of the same width would give; 1.00 means "
             r"no core at all. It is quoted for the planes that are lit edge to edge, the ones the column "
             r"before it counts; the two columns that follow give the same separation explicitly. The centroid spread is the standard deviation of the reconstructed position over "
             r"the sample, quoted separately for the planes that are lit edge to edge and for the rest, and it is "
             r"what the direction fit has to work with. The last two columns give the median amplitude per channel "
             r"inside the cluster.}",
             r"\label{tab:illum}",
             r"\small", r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{ccccccccc}", r"\toprule",
             r"& & & Median & Lit edge & & \multicolumn{2}{c}{Centroid spread (ch)} & Counts/channel \\",
             r"Plane & Proj. & Ch. & size & to edge & Core & lit & not lit & lit / not lit \\",
             r"\midrule"]
    for li in X_ROWS + Y_ROWS:
        proj = 'X' if li in X_ROWS else 'Y'
        sz = pd.to_numeric(d[f'size_{li}'], errors='coerce')
        cen = pd.to_numeric(d[f'cen_{li}'], errors='coerce')
        amp = pd.to_numeric(d[f'amp_{li}'], errors='coerce')
        pk = d[f'peakiness_{li}']
        full = (sz >= NCH[li] - SLACK).values
        per = amp / sz
        lines.append(
            f"{li+1} & {proj} & {NCH[li]} & {sz.median():.0f} & {full.mean():.2f} & {pk[full].median():.2f} & "
            f"{cen[full].std(ddof=1):.1f} & {cen[~full].std(ddof=1):.1f} & "
            f"{per[full].median():.0f} / {per[~full].median():.0f} \\\\")
        if li == X_ROWS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, 'w', encoding='utf-8').write("\n".join(lines) + "\n")
    print(f"Written: {path}")


def flat_rows(d, align_label, nboot):
    rows = []
    for lab, m in (("all", np.ones(len(d), bool)),
                   ("localized", (~d['any_full']).values)):
        if m.sum() < 40:
            continue
        r = harmonics(d['azimuth_deg'].values[m], nboot)
        r['sample'] = lab
        r['alignment'] = align_label
        r['floor'] = LINSLEY_990 * np.sqrt(990.0 / r['N'])
        rows.append(r)
    return rows


def table_flatness(rows, path):
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Azimuthal flatness of the clean 3+3 sample by illumination class. "
             r"$\chi^2/\mathrm{ndf}$ is Eq.~(\ref{eq:chi2}) over $10^\circ$ bins, expectation 1 with standard "
             r"deviation 0.24. The harmonics are the fit of Eq.~(\ref{eq:harm}) with bootstrap uncertainties. "
             r"The last column is the amplitude that counting statistics alone return for an isotropic sample of "
             r"the same size \cite{Linsley}. \emph{Re-derived} alignment means one additive iteration of "
             r"Eq.~(\ref{eq:align}) taken on the properly illuminated events only, after which the whole "
             r"reconstruction was repeated; the sample size changes slightly because the selection itself "
             r"depends on the fit.}",
             r"\label{tab:flatness}",
             r"\small", r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{llccccc}", r"\toprule",
             r"Sample & Alignment & $N$ & $\chi^2/\mathrm{ndf}$ & $A_1/a_0$ & $A_2/a_0$ & Floor \\",
             r"\midrule"]
    for r in rows:
        lines.append(
            f"{r['sample']} & {r['alignment']} & {r['N']} & {r['chi2_uniform']:.2f} & "
            f"${r['A1_a0']:.3f}\\pm{r['dA1']:.3f}$ & ${r['A2_a0']:.3f}\\pm{r['dA2']:.3f}$ & "
            f"{r['floor']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, 'w', encoding='utf-8').write("\n".join(lines) + "\n")
    print(f"Written: {path}")


def main():
    ap = argparse.ArgumentParser(description="Tables of the illumination section")
    ap.add_argument('--angular', default='output/paper_plots/angular_sample.csv')
    ap.add_argument('--clusters', default='output/paper_plots/cluster_width.csv')
    ap.add_argument('--clusters-realigned', default=None)
    ap.add_argument('--clusters-split', default=None,
                    help="cluster_width.csv from a reconstruction whose alignment was "
                         "derived on half of the properly illuminated events; with "
                         "--half-a and --half-b it adds the in-sample and out-of-sample rows")
    ap.add_argument('--half-a', default=None)
    ap.add_argument('--half-b', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--nboot', type=int, default=2000)
    args = ap.parse_args()

    d = load(args.angular, args.clusters)
    print(f"clean sample matched: {len(d)}")
    table_planes(d, os.path.join(args.out, 'table_illumination.tex'))

    rows = flat_rows(d, "published", args.nboot)
    if args.clusters_realigned:
        r = pd.read_csv(args.clusters_realigned)
        r = classify(r[r['n_rows'] >= 6])
        print(f"re-aligned clean sample: {len(r)}")
        rows += flat_rows(r, "re-derived", args.nboot)
    if args.clusters_split and args.half_a and args.half_b:
        q = pd.read_csv(args.clusters_split)
        q = classify(q[q['n_rows'] >= 6])
        q = q[~q['any_full']]
        ha = set(pd.read_csv(args.half_a)['event_id'])
        hb = set(pd.read_csv(args.half_b)['event_id'])
        print(f"split-half reconstruction: {len(q)} properly illuminated")
        for lab, ids in (("localized, fit half", ha), ("localized, held-out", hb)):
            t = q[q['event_id'].isin(ids)]
            if len(t) < 40:
                continue
            rr = harmonics(t['azimuth_deg'].values, args.nboot)
            rr['sample'] = lab
            rr['alignment'] = "half-derived"
            rr['floor'] = LINSLEY_990 * np.sqrt(990.0 / rr['N'])
            rows.append(rr)
    table_flatness(rows, os.path.join(args.out, 'table_flatness.tex'))


if __name__ == '__main__':
    main()
