"""
fig_detector.py - a scale cross-section of the ADRON-55 calorimeter.

Drawn entirely from the detector description the pipeline reads, so the figure,
Table 1 and the reconstruction cannot disagree about the instrument. Nothing
here is hand-placed: plane heights, channel counts and absorber thicknesses all
come from config/detectors/adron55.yaml.

Two things the paper relies on are visible at a glance and were previously
only described in words: the two tiers separated by the lead target and the
2.2 m decay gap, and the different transverse extent of the two projections -
48 channels of 120 mm against 72, which is why Eq. (3) centres each plane on
its own width and why the alignment offsets of Table 3 differ so strongly
between X and Y.

Run:
    python analysis/fig_detector.py --config config/settings.yaml
"""
import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.plot_style import apply_style, COLORS, save_figure
apply_style()

CHAMBER_H = 60.0          # chamber height, mm (11 x 6 cm cross-section)
MAT_STYLE = {
    'lead': dict(fc='#9aa7b1', ec='#5d6b76', label='Pb'),
    'iron': dict(fc='#c8cfd5', ec='#8b969e', label='Fe'),
    'air':  dict(fc='#ffffff', ec='#b9c3cb', label='air'),
    'neutron_counters': dict(fc='#ffffff', ec='#b9c3cb', label='n-counters',
                             hatch='///'),
}


def main():
    ap = argparse.ArgumentParser(description="Detector cross-section (Fig. 1)")
    ap.add_argument('--config', default='config/settings.yaml')
    ap.add_argument('--out', default='output/paper_plots')
    args = ap.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    det = cfg['detector']
    # the raw description, for the parts the pipeline does not model
    import yaml as _yaml
    _dpath = getattr(det, 'source_path', None) or cfg['geometry'].get('detector')
    det_raw = _yaml.safe_load(open(_dpath, encoding='utf-8')) if _dpath else {}
    pitch = cfg['geometry']['channel_width']
    heights = cfg['geometry']['heights']
    nch = [cfg['geometry']['expected_channels'][f'row_{i+1}'] for i in range(8)]
    proj = [p.projection for p in det.planes]
    ab = cfg['absorber']

    # cumulative depth above each plane, the quantity of Table 1
    lam = []
    acc = 0.0
    for i in range(8):
        entry = ab['layers'].get(f'before_row_{i+1}')
        for layer in (entry if isinstance(entry, list) else ([entry] if entry else [])):
            acc += float(layer['thickness_mm']) / ab['materials'][layer['material']]['lambda_I_mm']
        lam.append(acc)

    half = [n * pitch / 2000.0 for n in nch]      # half-width in metres
    widest = max(half)

    # The 2.2 m decay gap is longer than the whole hadron block, so a single
    # linear axis spends half the figure on empty air. The vertical axis is
    # therefore broken: each panel is to scale, and the break carries what it
    # replaces.
    fig, (axt, axb) = plt.subplots(
        2, 1, figsize=(7.4, 6.8), sharex=True,
        gridspec_kw=dict(height_ratios=[1.0, 3.15], hspace=0.17))
    TOP = (4125, 4400)
    BOT = (195, 1765)
    axt.set_ylim(*TOP)
    axb.set_ylim(*BOT)
    for ax in (axt, axb):
        ax.set_xlim(-widest - 1.85, widest + 4.80)
        ax.set_yticks([])
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)

    def panel_for(z):
        return [ax for ax, (lo, hi) in ((axt, TOP), (axb, BOT)) if lo <= z <= hi]

    def slab(z0, z1, style):
        """Draw an absorber slab in whichever panel shows it."""
        for ax, (lo, hi) in ((axt, TOP), (axb, BOT)):
            a, b = max(z0, lo), min(z1, hi)
            if b > a:
                ax.add_patch(Rectangle((-widest, a), 2 * widest, b - a, zorder=1,
                                       facecolor=style['fc'], edgecolor=style['ec'],
                                       hatch=style.get('hatch'), lw=0.7))
                if (z1 - z0) >= 38 and (b - a) > 0.45 * (z1 - z0):
                    ax.text(0, 0.5 * (a + b), f"{style['label']} {z1-z0:g} mm",
                            ha='center', va='center', fontsize=7.6,
                            color='#3d4a54', zorder=3,
                            bbox=dict(facecolor='white', edgecolor='none', pad=0.6)
                            if style.get('hatch') else None)

    # --- absorber, stacked downward to rest on the plane it precedes ---
    for i in range(1, 8):
        entry = ab['layers'].get(f'before_row_{i+1}')
        layers = entry if isinstance(entry, list) else ([entry] if entry else [])
        bottom = heights[i] + CHAMBER_H / 2
        thick = [float(l['thickness_mm']) for l in layers]
        z = bottom + sum(thick)
        for layer, t in zip(layers, thick):
            slab(z - t, z, MAT_STYLE[layer['material']])
            z -= t
        gap = (heights[i - 1] - CHAMBER_H / 2) - bottom - sum(thick)
        if gap > 60:                      # not absorber: the neutron counters
            z0 = bottom + sum(thick)
            for ax, (lo, hi) in ((axt, TOP), (axb, BOT)):
                if lo <= z0 <= hi:
                    ax.add_patch(Rectangle((-widest, z0), 2 * widest, gap,
                                           facecolor='none', edgecolor='#b9c3cb',
                                           lw=0.7, hatch='///', zorder=1))
                    ax.text(0, z0 + gap / 2, f"neutron counters {gap:g} mm",
                            ha='center', va='center', fontsize=7.0,
                            color='#6b7780', zorder=3)
    top_entry = ab['layers'].get('before_row_1')
    for layer in ([top_entry] if not isinstance(top_entry, list) else top_entry):
        t = float(layer['thickness_mm'])
        slab(heights[0] + CHAMBER_H / 2, heights[0] + CHAMBER_H / 2 + t,
             MAT_STYLE[layer['material']])

    # --- the eight chamber planes, with the label table on the right ---
    COLS = (0.30, 1.05, 2.30, 3.45, 4.40)     # offsets from `widest`
    for i in range(8):
        c = COLORS['x'] if proj[i] == 'X' else COLORS['y']
        for ax in panel_for(heights[i]):
            ax.add_patch(Rectangle((-half[i], heights[i] - CHAMBER_H / 2),
                                   2 * half[i], CHAMBER_H, facecolor=c,
                                   edgecolor='black', lw=0.6, zorder=4))
            for x, txt, ha in ((COLS[0], f"{i+1}", 'left'),
                               (COLS[1], proj[i], 'left'),
                               (COLS[2], f"{nch[i]} ch", 'right'),
                               (COLS[3], f"{2*half[i]:.2f} m", 'right'),
                               (COLS[4], f"{lam[i]:.2f}", 'right')):
                ax.text(widest + x, heights[i], txt, ha=ha, va='center',
                        fontsize=8.2, color='#2c3e50', zorder=5)
            ax.text(-widest - 0.20, heights[i], f"{heights[i]:.0f}", ha='right',
                    va='center', fontsize=7.6, color='#7f8c8d', zorder=5)

    # --- the ninth plane: installed, never connected, shown for completeness ---
    for pl in (det_raw.get('inactive_planes') or []):
        z9 = float(pl['height_mm'])
        h9 = pl['channels'] * pitch / 2000.0
        up = pl.get('above')
        if up:
            t = float(up['thickness_mm'])
            slab(z9 + CHAMBER_H / 2, z9 + CHAMBER_H / 2 + t, MAT_STYLE[up['material']])
        axb.add_patch(Rectangle((-h9, z9 - CHAMBER_H / 2), 2 * h9, CHAMBER_H,
                                facecolor='#e8ecef', edgecolor='#9aa7b1', lw=0.6,
                                hatch='xx', zorder=4))
        for x, txt, ha in ((COLS[0], f"{pl['number']}", 'left'),
                           (COLS[1], pl['projection'], 'left'),
                           (COLS[2], f"{pl['channels']} ch", 'right'),
                           (COLS[3], f"{2*h9:.2f} m", 'right'),
                           (COLS[4], "--", 'right')):
            axb.text(widest + x, z9, txt, ha=ha, va='center', fontsize=8.2,
                     color='#9aa7b1', zorder=5)
        axb.text(-widest - 0.20, z9, f"{z9:.0f}", ha='right', va='center',
                 fontsize=7.6, color='#b0b8bd', zorder=5)
        axb.text(0, z9, "installed, not connected to the readout", ha='center',
                 va='center', fontsize=7.0, color='#6b7780', zorder=6,
                 bbox=dict(facecolor='white', edgecolor='none', pad=0.8))

    hdr = TOP[1] - 28
    for x, txt, ha in ((COLS[0], "no.", 'left'), (COLS[1], "proj", 'left'),
                       (COLS[2], "ch", 'right'), (COLS[3], "width", 'right'),
                       (COLS[4], r"$\Sigma\lambda_I$", 'right')):
        axt.text(widest + x, hdr, txt, ha=ha, va='center', fontsize=8.0,
                 fontweight='bold', color='#2c3e50')
    axt.text(-widest - 0.20, hdr, "z (mm)", ha='right', va='center',
             fontsize=8.0, fontweight='bold', color='#7f8c8d')

    # --- the two tiers ---
    for ax, lo, hi, name in ((axt, 4165, 4310, 'gamma\nblock'),
                             (axb, 435, 1495, 'hadron block')):
        ax.annotate('', xy=(-widest - 1.02, lo), xytext=(-widest - 1.02, hi),
                    arrowprops=dict(arrowstyle='|-|,widthA=0.4,widthB=0.4',
                                    color='#5d6b76', lw=1.1))
        ax.text(-widest - 1.14, 0.5 * (lo + hi), name, rotation=90, ha='right',
                va='center', fontsize=8.6, color='#3d4a54', linespacing=0.95)

    # --- the break, and what it stands for ---
    d = 0.008
    for ax, ys in ((axt, (0,)), (axb, (1,))):
        for y in ys:
            ax.plot((-d, +d), (y - 2.6 * d, y + 2.6 * d), transform=ax.transAxes,
                    color='k', clip_on=False, lw=0.9)
            ax.plot((1 - d, 1 + d), (y - 2.6 * d, y + 2.6 * d),
                    transform=ax.transAxes, color='k', clip_on=False, lw=0.9)
    axb.text(0.5, 1.055, "220 mm Pb target  \u00b7  2.2 m decay gap  \u00b7  130 mm Pb converter",
             transform=axb.transAxes, ha='center', va='center', fontsize=8.2,
             color='#3d4a54', zorder=8,
             bbox=dict(facecolor='white', edgecolor='none', pad=2.0))

    axb.set_xlabel('Transverse coordinate (m)', fontsize=9.0)
    axb.tick_params(axis='x', labelsize=8.4)
    axb.set_xticks(np.arange(-4, 4.1, 1))
    handles = [Rectangle((0, 0), 1, 1, facecolor=COLORS['x'], edgecolor='black', lw=0.6),
               Rectangle((0, 0), 1, 1, facecolor=COLORS['y'], edgecolor='black', lw=0.6),
               Rectangle((0, 0), 1, 1, **{k: v for k, v in MAT_STYLE['lead'].items() if k != 'label'}),
               Rectangle((0, 0), 1, 1, **{k: v for k, v in MAT_STYLE['iron'].items() if k != 'label'})]
    fig.legend(handles, ['X planes', 'Y planes', 'lead', 'iron'],
               loc='lower center', ncol=4, fontsize=8.4, frameon=False,
               bbox_to_anchor=(0.5, -0.005))

    fig.tight_layout(rect=(0, 0.035, 1, 1))
    base = os.path.join(args.out, 'fig_detector')
    save_figure(fig, base, caption=(
        "Cross-section of the ADRON-55 ionization calorimeter, to scale in both "
        "coordinates. Eight chamber planes alternate between the two projections; "
        "the X planes span 48 channels of 120 mm and the Y planes 72, so the two "
        "projections cover different transverse extents. The gamma block of two "
        "planes is separated from the six hadron-block planes by the 220 mm lead "
        "target, the 2.2 m decay gap, the 130 mm lead converter and the first iron "
        "layer. Cumulative absorber depth above each plane is given in nuclear "
        "interaction lengths."))
    plt.close(fig)
    print(f"Written: {base}.png / .pdf")


if __name__ == '__main__':
    main()
