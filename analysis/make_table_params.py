"""
make_table_params.py - the sensitivity table of the tracking parameters.

Reads the summary appended by diag_param_probe.py and emits table_params.tex.
Each row is one configuration run over the same fixed set of events, so the
columns are comparable with each other; the absolute values are not comparable
with the full-sample numbers of Section 4.3, because the probe reconstructs every
fourth event of the archive.

Run:
    python analysis/make_table_params.py --scan output/paper_plots/param_scan.csv \
        --out _publish/paper/revision1/applsci-4517642
"""
import os
import argparse
import pandas as pd

LABEL = {
    'baseline': ('as released', ''),
    'win2':  ('search window', '2 channels'),
    'win5':  ('search window', '5 channels'),
    'chi5':  ('3D-fit acceptance', r'$\chi^2_{\mathrm{3D}}<5$'),
    'chi20': ('3D-fit acceptance', r'$\chi^2_{\mathrm{3D}}<20$'),
    'ratio2': ('projection matching', 'energy ratio 2'),
    'ratio6': ('projection matching', 'energy ratio 6'),
    'skip0': ('allowed plane skips', '0'),
    'clus20': ('cluster threshold', '20 ADC counts'),
    'clus50': ('cluster threshold', '50 ADC counts'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scan', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    d = pd.read_csv(args.scan)

    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Sensitivity of the reconstruction to the tracking parameters of "
             r"Table~\ref{tab:params}. Each row is one value of one parameter, everything else held at "
             r"the released configuration, run over the same fixed set of events: every fourth event of "
             r"the archive, 41\,000 reconstructions spanning both seasons. \emph{Good+} is the number of "
             r"events graded GOOD or above, \emph{tracked} the number with at least one three-dimensional "
             r"track, \emph{clean} the number giving a single track with three active planes in each "
             r"projection. The last four columns are that sample's mean slopes and azimuthal statistics. "
             r"The rows are comparable with each other but not with the full-sample numbers of "
             r"Section~4.3, which use four times the statistics.}",
             r"\label{tab:params}"  # placeholder, replaced below
             ]
    lines[-1] = r"\label{tab:paramscan}"
    lines += [r"\begin{tabular}{llrrrccc}", r"\toprule",
              r"Parameter & Value & Good+ & Tracked & Clean & $\chi^2/\mathrm{ndf}$ & "
              r"$\langle s_x\rangle$ & $A_2/a_0$ \\", r"\midrule"]
    for _, r in d.iterrows():
        par, val = LABEL.get(r['config'], (r['config'], ''))
        good = f"{int(r['good_plus']):,}".replace(',', r'\,')
        trk = f"{int(r['with_track']):,}".replace(',', r'\,')
        lines.append(f"{par} & {val} & {good} & {trk} & {int(r['clean'])} & "
                     f"{r['chi2ndf']:.2f} & ${r['sx']:+.3f}$ & {r['A2']:.3f} \\\\")
        if r['config'] == 'baseline':
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path = os.path.join(args.out, 'table_params_scan.tex')
    open(path, 'w', encoding='utf-8').write("\n".join(lines) + "\n")
    print(f"Written: {path}")


if __name__ == '__main__':
    main()
