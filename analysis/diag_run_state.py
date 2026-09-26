"""
diag_run_state.py - the state of the instrument, run by run, straight from the raw text.

The good-run audit of Section 3.6 checks that the readout sections are present
and that the Y-row multiplicity is sane. It does not look at the level of the
signal, and a subset of runs turns out to sit in a completely different state:
the calorimeter channels read enormous values while the 30-counter trigger
carpet reads almost nothing. Those runs pass the audit and then dominate every
amplitude-weighted quantity.

For each raw file this records, per event and then as run-level medians:
  * the summed amplitude of all calorimeter channels above the hit threshold,
  * the number of the 30 scintillation counters with a non-zero amplitude,
  * the fraction of gamma-block cells at the 4095-count digitizer ceiling.

No reconstruction and no assembly: the rows are read as text, so a pass over the
whole archive is fast.

Run:
    python analysis/diag_run_state.py --config config/settings.yaml \
        --file-to 140 --csv output/paper_plots/run_state_a.csv
"""
import os
import sys
import glob
import csv as _csv
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CEILING = 4095


def scan_file(path, hit_threshold):
    dep, mult, gcell, gclip = [], [], 0, 0
    cur_dep = None
    cur_mult = None
    out = []

    def close():
        if cur_dep is not None:
            dep.append(cur_dep)
            mult.append(cur_mult if cur_mult is not None else -1)

    for line in open(path, errors='ignore'):
        if line.startswith('|EVENT'):
            close()
            cur_dep, cur_mult = 0.0, None
            continue
        if cur_dep is None or ': ' not in line or 'sensitivity' not in line:
            continue
        p = line.split(': ')
        if len(p) < 3:
            continue
        name, lab = p[0].strip(), p[1].strip()
        if lab != 'high sensitivity':
            continue
        try:
            a = np.array([int(x) for x in p[2].split()], dtype=np.float64)
        except ValueError:
            continue
        if name == 'scinti':
            cur_mult = int((a > 0).sum())
            continue
        cur_dep += float(a[a >= hit_threshold].sum())
        if name.endswith('_g'):
            gcell += a.size
            gclip += int((a >= CEILING).sum())
    close()
    dep = np.array(dep)
    mult = np.array(mult)
    ok = mult >= 0
    return {
        'source_file': os.path.basename(path),
        'n_events': len(dep),
        'median_calo_adc': float(np.median(dep)) if len(dep) else 0.0,
        'median_carpet_counters': float(np.median(mult[ok])) if ok.any() else -1.0,
        'frac_all30': float(np.mean(mult[ok] == 30)) if ok.any() else -1.0,
        'gamma_clipped_frac': round(gclip / gcell, 6) if gcell else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Run-level state of the instrument")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--file-from', type=int, default=0)
    ap.add_argument('--file-to', type=int, default=10000)
    ap.add_argument('--csv', required=True)
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    data_cfg = cfg['data']
    thr = cfg['filters'].get('hit_threshold', 5)
    files = []
    for year in (data_cfg.get('years') or []):
        files += sorted(glob.glob(os.path.join(data_cfg['raw_dir'], str(year), '*.dat')))
    files = files[args.file_from:args.file_to]
    print(f"files: {len(files)}, hit threshold {thr}")

    rows = [scan_file(f, thr) for f in files]
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Written: {args.csv}")

    d = sorted(rows, key=lambda r: -r['median_calo_adc'])
    print(f"\n{'file':>22} {'events':>7} {'median calo':>13} {'carpet':>7} {'all-30':>7} {'gclip':>7}")
    for r in d[:12]:
        print(f"{r['source_file']:>22} {r['n_events']:>7,} {r['median_calo_adc']:>13,.0f} "
              f"{r['median_carpet_counters']:>7.0f} {r['frac_all30']:>7.3f} {r['gamma_clipped_frac']:>7.4f}")


if __name__ == '__main__':
    main()
