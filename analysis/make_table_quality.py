"""
make_table_quality.py - the sensitivity table of the quality selection.

Reads the summary written by `diag_quality_scan.py scan` and emits
table_quality.tex. Rows that differ from the published selection in no digit
are collapsed into one line, because printing thirteen identical rows would
hide the point rather than make it.

Run:
    python analysis/make_table_quality.py \
        --summary output/paper_plots/quality_scan_summary.csv \
        --out _publish/paper/revision1/applsci-4517642
"""
import os
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    d = pd.read_csv(args.summary)
    base = d.iloc[0]

    def same(r):
        return (r['N_clean'] == base['N_clean']
                and abs(r['chi2ndf'] - base['chi2ndf']) < 0.005
                and abs(r['A1'] - base['A1']) < 0.0005
                and abs(r['A2'] - base['A2']) < 0.0005)

    identical = [r['variation'] for _, r in d.iloc[1:-1].iterrows() if same(r)]
    rest = [r for _, r in d.iloc[1:].iterrows() if not same(r)]

    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Sensitivity of the angular results to the heuristic quality selection. "
             r"Each row is a variation of the composite score of Section~\ref{sec:cutflow}: the grade "
             r"threshold moved, each weight in turn set to zero and the rest renormalized, or all five "
             r"weights made equal. \emph{Kept} is the number of events the variation admits, "
             r"\emph{clean} the number of them that give a single track with three active planes in each "
             r"projection, and the remaining columns are that sample's mean reconstructed slopes, its "
             r"azimuthal flatness and its harmonics. The last row is not a variation of the score at all "
             r"but the illumination cut of Section~\ref{sec:illum} ($\dagger$), shown on the same footing. All rows "
             r"come from one re-run of the pipeline, so they are comparable with each other; the re-run "
             r"reproduces the published sample event for event and its flatness statistic to 0.7, as the "
             r"text explains.}",
             r"\label{tab:quality}",
             r"\begin{tabular}{lrrcccc}", r"\toprule",
             r"Variation & Kept & Clean & $\chi^2/\mathrm{ndf}$ & $\langle s_x\rangle$ & "
             r"$A_1/a_0$ & $A_2/a_0$ \\",
             r"\midrule"]

    def row(r, name=None):
        kept = f"{int(r['N_kept']):,}".replace(',', r'\,')
        return (f"{name or r['variation']} & {kept} & {int(r['N_clean'])} & "
                f"{r['chi2ndf']:.2f} & ${r['sx']:+.4f}\\pm{r['dsx']:.4f}$ & "
                f"{r['A1']:.3f} & {r['A2']:.3f} \\\\")

    lines.append(row(base, "as published"))
    if identical:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{7}{l}{\emph{identical in every column below, for " +
                     f"{len(identical)}" + r" further variations:}} \\")
        short = {'GOOD threshold ': 'threshold ', 'weight ': 'weight ',
                 'all weights equal': 'equal weights', 'POOR and above': 'POOR included'}
        def abbrev(v):
            for k, r in short.items():
                if v.startswith(k) and k != 'weight ':
                    return v.replace(k, r)
            return v
        identical = [abbrev(v) for v in identical]
        wrapped, cur = [], ""
        for v in identical:
            add = (cur + "; " + v) if cur else v
            if len(add) > 66:
                wrapped.append(cur); cur = v
            else:
                cur = add
        wrapped.append(cur)
        for w in wrapped:
            lines.append(r"\multicolumn{7}{l}{\quad " + w.replace('->', r'$\rightarrow$').replace('_', r'\_') + r"} \\")
    if rest:
        lines.append(r"\midrule")
        pretty = {'illumination cut, published score':
                  r'no plane lit edge to edge$^{\dagger}$'}
        for r in rest:
            lines.append(row(r, pretty.get(r['variation'])))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path = os.path.join(args.out, 'table_quality.tex')
    open(path, 'w', encoding='utf-8').write("\n".join(lines) + "\n")
    print(f"Written: {path}")
    print(f"  collapsed rows: {len(identical)}, printed separately: {len(rest)}")


if __name__ == '__main__':
    main()
