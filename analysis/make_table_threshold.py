"""
make_table_threshold.py - plane occupancy against the threshold that defines it.

Built from the summary written by diag_channel_profile.py, so the table and the
measurement behind it cannot drift apart.

The occupancy of Table 5 and of Figure 3 counts a plane as active when any of
its channels reaches `filters.hit_threshold`, 5 ADC counts in the released
configuration. That is a different parameter from the clustering threshold of
`event_quality.hit_threshold`, 30 counts, and the occupancy does depend on it.
This table reports the dependence.

Run:
    python analysis/make_table_threshold.py \
        --summary output/paper_plots/channel_profile_summary.csv \
        --geometry output/paper_plots/longitudinal_profile.csv
"""
import os
import csv
import argparse

THRESHOLDS = [5, 10, 15, 20, 30]


def main():
    ap = argparse.ArgumentParser(description="Occupancy against threshold (Table 6)")
    ap.add_argument('--summary', required=True,
                    help="channel_profile_summary.csv from diag_channel_profile.py")
    ap.add_argument('--geometry', required=True,
                    help="longitudinal_profile.csv, for the cumulative depth column")
    ap.add_argument('--out', default='output/paper_plots')
    args = ap.parse_args()

    with open(args.summary, newline='', encoding='utf-8') as f:
        rows = {int(r['plane']): r for r in csv.DictReader(f)}
    with open(args.geometry, newline='', encoding='utf-8') as f:
        depth = {int(r['row']): float(r['depth_lambdaI']) for r in csv.DictReader(f)}
    assert len(rows) == 8 and len(depth) == 8

    n_events = int(rows[1]['n_events'])
    occ5 = {p: float(rows[p][f'occ_thr5']) for p in rows}
    occ30 = {p: float(rows[p][f'occ_thr30']) for p in rows}
    hadron = range(3, 9)
    loss = [100 * (occ5[p] - occ30[p]) for p in hadron]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Plane occupancy on the full good-run sample "
        f"($N={n_events:,}".replace(',', r'\,') + r"$) against the amplitude at "
        r"which a channel is counted as hit, together with the fraction of events "
        r"in which the plane yields a cluster the track finder can use. The first "
        r"column, at the working value of 5~ADC counts, is the occupancy of "
        r"Table~\ref{tab:response} and of Figure~\ref{fig:longitudinal}. The last "
        r"column adds the cluster conditions of Section~3.2, a channel above "
        r"30~counts and a summed amplitude of at least 50, and therefore lies "
        r"a little below the $\geq$30 column. Occupancy is not a "
        r"threshold-independent property of a plane: across the hadron block it "
        f"falls by {min(loss):.1f} to {max(loss):.1f} percentage points between "
        r"5 and 30~counts.}",
        r"\label{tab:threshold}",
        r"\begin{tabular}{ccc" + "c" * len(THRESHOLDS) + r"c}",
        r"\toprule",
        r"Plane & Proj. & $\Sigma\lambda_I$ & "
        + " & ".join(rf"$\geq${t}" for t in THRESHOLDS)
        + r" & Cluster \\",
        r"\midrule",
    ]
    for p in range(1, 9):
        if p == 3:
            lines.append(r"\midrule")
        r = rows[p]
        def _f(v):
            # Table 5 writes an occupancy that rounds to unity as "approx 1";
            # keep the two tables reading the same way.
            return r"$\approx$1" if v > 0.9995 else f"{v:.3f}"
        cells = " & ".join(_f(float(r[f'occ_thr{t}'])) for t in THRESHOLDS)
        lines.append(f"{p} & {r['proj']} & {depth[p]:.2f} & {cells} & "
                     f"{_f(float(r['cluster_yield']))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'table_threshold.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    print(f"Written: {path}\n")
    print("===== PASTE-BLOCK TABLE-THRESHOLD v1 START =====")
    print("\n".join(lines))
    print("===== PASTE-BLOCK TABLE-THRESHOLD v1 END =====")


if __name__ == '__main__':
    main()
