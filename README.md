# ADRON-55 Reprocessing Pipeline

[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21631377.svg)](https://doi.org/10.5281/zenodo.21631377)

An open, fully scripted reconstruction pipeline for the **ADRON-55** ionization
calorimeter at the Tien Shan high-altitude cosmic-ray station (3340 m a.s.l.,
43.04° N, 76.94° E, Kazakhstan). The pipeline takes the instrument from its raw
per-section data to calibrated three-dimensional tracks and per-plane
detector-response observables.

> **Paper:** *An Open Reprocessing Pipeline and Detector-Response
> Characterization for the ADRON-55 High-Altitude Ionization Calorimeter*
> (Applied Sciences, MDPI, 2026). All figures in the paper are reproducible
> from the raw data using this code.

---

## Overview

A large fraction of recorded triggers are electronic noise, empty events,
electromagnetic flashes, or saturated readouts. The pipeline provides a
transparent cascade that:

1. **assembles** the readout sections of each chamber row into a
   single position profile;
2. **filters and flags** pathological events (veto conditions) and bad
   data-taking runs (good-run selection);
3. **finds clusters and tracks** with a road search confined to the hadron
   block, then matches the two projections into three-dimensional tracks fitted
   with a weighted least-squares line.

The methodological core of the work is three data-driven procedures that proved
necessary for unbiased results:

- correct assembly of the chamber sections, which share one transverse coordinate;
- a channel-to-position calibration with a track-based per-plane alignment;
- an automatic good-run selection that removes runs with inactive readout
  cameras, duplicated files, and misfiled seasons.

### Key results (2021 and 2023 data set)

> These are the numbers of version 1.1.0, the one used for the paper. This branch
> corrects how the raw files are read and how runs and events are selected. The
> corrections are added one at a time and are still being checked; they change the
> numbers below, which will be updated with the next release. See
> [`CHANGELOG.md`](CHANGELOG.md).

| Quantity                              | Value |
| ------------------------------------- | ----- |
| Recorded events                       | 291 358 |
| Flagged by integrity / good-run audit | 47 612 (16.3%) |
| Good-run events                       | 243 746 |
| Pre-selected                          | 164 227 (56.4%) |
| Quality ≥ GOOD                        | 86 433 (29.7%) |
| ≥ 1 three-dimensional track           | 65 609 (22.5%) |
| Clean single 3+3 track sample         | 990 (0.34%) |
| Localized-cluster sub-sample          | 199 of the 990 |
| Azimuthal uniformity χ²/ndf (3+3)     | ≈1.3 × 10³ → 15.8 on 35 dof after calibration |
| … after removing edge-to-edge planes  | 2.0 (same alignment, no refitting) |
| … out of sample, alignment re-derived | 1.18 on 93 held-out events |
| Geometric acceptance (θ < 80°)        | 124 m² sr |

Plane occupancy falls from unity in the gamma block to 0.75 (X planes) and 0.61
(Y planes) at 6.4 nuclear interaction lengths; the transverse profile resolves a
narrower electromagnetic component in the gamma block (RMS 0.64 m against
0.72 m).

**The angular result is limited by how the planes are illuminated, not by the
channel pitch.** In the clean 3+3 sample the median cluster spans the whole
width of its plane in 73–79 % of events and carries no core, so its
amplitude-weighted centroid reports the illuminated aperture rather than the
particle. Removing every event in which any plane is lit from edge to edge takes
the azimuthal flatness statistic from 15.8 to 2.0 without refitting anything.
See `analysis/diag_illumination.py` and `analysis/diag_cluster_width.py`.

---

## The Instrument

The calorimeter is a two-tier, 55 m² coordinate detector with about 1220 g/cm²
of absorber. Its sensitive elements are 3 m long rectangular ionization chambers
(copper waveguide, argon at two atmospheres, 120 mm channel pitch) grouped into
eight crossed planes: odd planes measure **X**, even planes measure **Y**.

| Plane | Projection | Height (mm) | Channels | Block  |
| ----- | ---------- | ----------- | -------- | ------ |
| 1     | X          | 4275        | 50       | Gamma  |
| 2     | Y          | 4200        | 69       | Gamma  |
| 3     | X          | 1460        | 48       | Hadron |
| 4     | Y          | 1300        | 72       | Hadron |
| 5     | X          | 1010        | 48       | Hadron |
| 6     | Y          | 820         | 72       | Hadron |
| 7     | X          | 630         | 48       | Hadron |
| 8     | Y          | 470         | 72       | Hadron |

The gamma block (planes 1–2) is separated from the hadron block by a 220 mm
lead target and a 2.2 m air gap. Because multiple scattering and secondary
production in the lead break the trajectory, **the gamma planes are excluded
from the direction fit**; tracking uses only the six hadron-block planes.

> **Critical detail — sections of one row.** Each row is read out as two or three
> sections. In the hadron block they stand end to end along the chambers, 3 m
> each, so they *share* the transverse coordinate rather than tile it, and the
> section that fired gives the coarse position in the other projection. In the
> gamma block both sections see the same shower. The sections are summed channel
> by channel with aligned indices — not concatenated and not truncated to the
> shortest section. The gamma sections `right_g` and `back_g` are read out in the
> direction opposite to `left_g` and `front_g` and are reversed before the sum.
> Getting this wrong folds or collapses the position measurement and biases every
> downstream result.

---

## Repository Structure

```
.
├── main.py                     # CLI entry point (scan / inspect / visualize / reconstruct)
├── config/
│   ├── settings.yaml           # Local config (not committed)
│   ├── settings.yaml.example   # Template with the published parameter values
│   ├── detectors/
│   │   └── adron55.yaml        # The instrument itself: planes, sections, absorber
│   └── revision/               # Configurations behind Supplementary S1–S2
│       ├── settings_realign.yaml   # Alignment re-derived on localized clusters
│       ├── settings_split.yaml     # Alignment from one half of that sub-sample
│       └── scan_configs/           # One file per tracking-parameter variation
├── src/                        # Pipeline modules
│   ├── geometry.py             # Detector description loader (plane and absorber model)
│   ├── config.py               # Configuration loading and validation
│   ├── data_loader.py          # .dat parsing, HDF5 catalogue, good-run selection
│   ├── preprocessing.py        # Section assembly (combine_overlap), channel to mm
│   ├── event_quality.py        # Veto, clusters, road search, quality scoring
│   ├── tracker.py              # 3D reconstruction (X-Y matching, weighted fit)
│   ├── physics.py              # Alt/Az to RA/Dec (Astropy), absorber depths
│   ├── visualizer.py           # 2D histograms (matplotlib) and 3D (plotly)
│   └── exporter.py             # TXT / JSON / CSV export
├── analysis/                   # Diagnostic and paper-figure scripts
├── tests/                      # Unit tests (pytest)
├── docs/                       # Documentation
├── data/
│   ├── raw/                    # Raw .dat files (not committed — see Zenodo)
│   ├── processed/              # HDF5 catalogue (not committed)
│   └── simulation/             # Geant4 single-particle response (committed, small)
├── output/                     # Figures, HTML, CSV (not committed)
├── logs/                       # Run logs (not committed)
├── CITATION.cff
├── LICENSE                     # BSD 3-Clause
└── README.md
```

---

## Installation

```bash
git clone https://github.com/zhakansadykov/ADRON-55.git
cd ADRON-55
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp config/settings.yaml.example config/settings.yaml   # then edit the paths
```

Dependencies: `numpy`, `scipy`, `pyyaml`, `matplotlib`, `plotly`, `astropy`,
`h5py`, `pandas`, `tqdm`.

The raw data are not part of this repository. Download them from the Zenodo data
record (see [Data and Code Availability](#data-and-code-availability)) and
unpack them so that the files sit in `data/raw/bank0/2021/` and
`data/raw/bank0/2023/`, split by the year encoded in the filename (`YYMMDD.dat`).
**Do not rename the files:** event identifiers are assigned in sorted filename
order, so renaming shifts every `global_id`.

---

## Usage

```bash
# 1. Build the event catalogue (scan + quality + good-run selection)
python main.py scan

# 2. Inspect events
python main.py inspect --ids 0 --stage raw --output terminal
python main.py inspect --ids 10 --stage quality --output json

# 3. Visualize (2D histograms and/or 3D reconstruction)
python main.py visualize --ids 0,1 --type both

# 4. Batch 3D reconstruction to CSV
python main.py reconstruct --min-quality GOOD --save-csv output/reco.csv
```

### Reproducing the paper

```bash
git checkout v1.1.0                                              # the version used for the paper
python main.py scan                                              # event catalogue
python analysis/audit_raw_files.py  --config config/settings.yaml  # integrity audit
python analysis/cutflow.py          --config config/settings.yaml  # Table 4
python analysis/reconstruct_all.py  --config config/settings.yaml --min-quality GOOD
python analysis/paper_plots.py      --reco output/paper_plots/reco.csv
```

A single streaming pass over the roughly 2.9 × 10⁵ events takes about ninety
seconds on a laptop-class machine.

Figures and tables of the revised article and of its Supplementary Material:

```bash
# Figure 1  detector cross-section, drawn from config/detectors/adron55.yaml
python analysis/fig_detector.py        --config config/settings.yaml
# Figures 2-5
python analysis/fig_runs_timeline.py   --config config/settings.yaml
python analysis/fig_longitudinal.py    --config config/settings.yaml
python analysis/fig_transverse.py      --config config/settings.yaml
python analysis/fig_angular.py         --reco output/paper_plots/reco.csv

# Table 1  geometry;  Table 5  response;  Table 6  occupancy against threshold
python analysis/make_table_geometry.py  --config config/settings.yaml
python analysis/make_table_response.py  --config config/settings.yaml
python analysis/make_table_threshold.py --config config/settings.yaml

# Tables 7 and 8  plane illumination and azimuthal flatness
python analysis/diag_cluster_width.py   --config config/settings.yaml --csv output/cluster_width.csv
python analysis/diag_illumination.py    --config config/settings.yaml
python analysis/make_table_illumination.py

# Table S1  sensitivity to the quality selection (one pass, then offline scan)
python analysis/diag_quality_scan.py dump --config config/settings.yaml
python analysis/diag_quality_scan.py scan
python analysis/make_table_quality.py

# Table S2  sensitivity to the tracking parameters
for c in config/revision/scan_configs/*.yaml; do
    python analysis/diag_param_probe.py --config "$c" --stride 4 --append
done
python analysis/make_table_params.py

# Figure 6  simulated response to single particles of five species
python analysis/fig_species.py --sim data/simulation

# Section S3  detector-level Monte Carlo and geometric acceptance
python analysis/diag_plane_efficiency.py --config config/settings.yaml
python analysis/toymc_acceptance.py      --config config/settings.yaml --index 3.5
python analysis/toymc_compare.py
```

The alignment of Section 4.4 is re-derived with
`config/revision/settings_realign.yaml`, and the held-out test of the same
section with `config/revision/settings_split.yaml`; in both cases run
`analysis/diag_residuals.py` to convergence and then `analysis/reconstruct_all.py`
with the resulting configuration.

### Analysis scripts

| Script | Purpose |
| ------ | ------- |
| `analysis/reconstruct_all.py`    | Streaming 3D reconstruction to `reco.csv` (with RA/Dec) |
| `analysis/paper_plots.py`        | Paper figures (zenith, azimuth, χ², sky map) |
| `analysis/cutflow.py`            | Selection cut-flow table (CSV and LaTeX) |
| `analysis/audit_raw_files.py`    | Raw-file integrity audit (duplicates, wrong season) |
| `analysis/diag_runs.py`          | Per-run camera presence, generates the exclusion list |
| `analysis/diag_residuals.py`     | Track-based alignment on 3+3 tracks |
| `analysis/diag_occupancy.py`     | Longitudinal occupancy per plane |
| `analysis/diag_slopes.py`        | Slope distributions and plane participation |
| `analysis/diag_geometry.py`      | Per-plane offset from the mean centroid |
| `analysis/diag_camera_lengths.py`| Measured length of each readout section |
| `analysis/diag_clusters_bottom.py`| Cluster yield per plane against threshold |
| `analysis/diag_track_quality.py` | Track metrics, spurious short-track search |
| `analysis/diag_align_muons.py`   | Alignment cross-check on single muons |
| `analysis/fig_*.py`              | Individual paper figures |
| `analysis/make_table_*.py`       | Geometry and response tables (LaTeX) |

Added for the 2026 revision:

| Script | Purpose |
| ------ | ------- |
| `analysis/fig_detector.py`        | Figure 1, detector cross-section drawn from the detector description |
| `analysis/diag_cluster_width.py`  | Cluster extent, centroid and per-plane slope on single 3D tracks |
| `analysis/diag_illumination.py`   | Illumination classes and the azimuthal harmonics of each (Tables 7, 8) |
| `analysis/diag_plane_efficiency.py`| Per-plane efficiency by tag and probe, with sideband subtraction |
| `analysis/diag_pedestals.py`      | Per-channel pedestals and the dead-channel map |
| `analysis/diag_channel_profile.py`| Per-channel response profile used by the Monte Carlo |
| `analysis/diag_clipping.py`       | Second readout range, clipping rates, lateral profile with and without clipped events |
| `analysis/diag_quality_scan.py`   | `dump` records the five sub-scores; `scan` rebuilds the grade offline (Table S1) |
| `analysis/diag_param_probe.py`    | One summary line per tracking configuration (Table S2) |
| `analysis/diag_run_state.py`      | Per-run calorimeter sum, carpet multiplicity, clipping fraction |
| `analysis/diag_signal_map.py`     | Channel-by-plane signal map |
| `analysis/toymc_acceptance.py`    | Detector-level Monte Carlo: isotropic tracks through the real geometry and measured efficiencies |
| `analysis/toymc_compare.py`       | Compares the simulated and measured angular distributions |
| `analysis/make_table_threshold.py`| Table 6 |
| `analysis/make_table_illumination.py` | Tables 7 and 8 |
| `analysis/make_table_quality.py`  | Table S1 |
| `analysis/make_table_params.py`   | Table S2 |
| `analysis/fig_species.py`         | Figure 6, the simulated single-particle response, from `data/simulation/` |

---

## Known Limitations

- **The alignment offsets and the per-plane response are those of 1.1.0.** They
  have not been re-derived since the reading of the raw files was corrected.
- **The absolute energy scale is not finalized.** The inherited conversion
  factor and an independent estimate from the detector documentation differ by
  three orders of magnitude; the scale must be anchored to the
  minimum-ionizing peak. No energy spectrum is reported until this is resolved.
- **Most reconstructed directions are not measurements of the particle.** In the
  clean 3+3 sample the median cluster spans the full width of its plane in
  73–79 % of events and has no core, so its centroid reports the illuminated
  aperture. Three such centroids are nearly collinear whatever the arrival
  direction, the fitted slope collapses toward zero, and the azimuth is pinned
  to a detector axis. Only 199 of the 990 events have a localized cluster in
  every plane entering the fit, and the azimuth is a usable observable only on
  those. An earlier version of this README attributed the residual second
  harmonic to slope quantization at the 120 mm pitch; the detector-level Monte
  Carlo (`analysis/toymc_acceptance.py`) shows that quantization accounts for
  only 0.043 of a measured 0.245, so that explanation has been withdrawn.
- **Angular resolution is geometry-limited.** Only about 30% of particles reach
  the deepest planes, so most tracks are reconstructed from two points.
- **Plane 4 is anomalous.** Tag and probe does not measure it: its accidental
  rate is 0.35 and its residual distribution is flat. Its efficiency in the
  Monte Carlo is set by hand to the single value (0.147) that reproduces the
  observed 3+3 to 3+2 track ratio; it is the one tuned parameter in the
  simulation.
- **The gamma block clips.** 1.17 % of gamma-block cells sit at the 4095-count
  ceiling, the low-sensitivity row does not recover them, and the 6.25 % of
  events with at least one clipped gamma channel carry 50.1 % of the gamma
  amplitude. The published gamma-block RMS width (0.638 m) is therefore an upper
  limit; without those events it is 0.507 m.
- **The particle classifier is not used.** It was written against an earlier
  plane arrangement and needs revision for hadron-block tracking.
- **Acceptance correction** of the zenith distribution requires the
  collaboration's Geant4 model (Hadr55) and is left for a follow-up study.
- **Azimuth is reported in the detector frame.** The orientation of the
  detector X axis relative to north has not been surveyed, so
  `location.detector_angle_offset` is set to 0 and no rotation is applied.
  The equatorial map therefore carries an unknown constant offset in right
  ascension; the declination coverage is unaffected.

---

## Documentation

- [`docs/EVENT_QUALITY.md`](docs/EVENT_QUALITY.md) — clustering, veto
  conditions, road search, and quality scoring.
- [`docs/3D_RECONSTRUCTION.md`](docs/3D_RECONSTRUCTION.md) — projection
  matching, weighted least-squares fitting, and vertex finding.

The reasoning behind each calibration, and the diagnostics that led to it, are
described in Section 3 of the accompanying paper.

---

## Data and Code Availability

The pipeline is released under the [BSD 3-Clause License](LICENSE) and archived
on Zenodo: **[10.5281/zenodo.21631377](https://doi.org/10.5281/zenodo.21631377)**
(concept DOI, always resolving to the latest version).

The raw event data of the 2021 and 2023 seasons — 263 daily files, 291 358 event
records — are archived as a separate Zenodo record:
**[10.5281/zenodo.21701891](https://doi.org/10.5281/zenodo.21701891)**.

---

## Citation

If you use this pipeline, please cite the accompanying paper and the software
DOI:

> Sadykov, Z.; Argynova, A.; Kantarbayeva, D.; Makhmet, K.; Mukanov, Y.;
> Sadykov, T.; Tautayev, Y.; Umirzakov, A. *An Open Reprocessing Pipeline and
> Detector-Response Characterization for the ADRON-55 High-Altitude Ionization
> Calorimeter.* Appl. Sci. **2026**.

A machine-readable citation is provided in [`CITATION.cff`](CITATION.cff).

---

## Funding

This research was funded by the Science Committee of the Ministry of Science and
Higher Education of the Republic of Kazakhstan, grant number AP23488396.

## Authors

Institute of Physics and Technology, Satbayev University, Almaty, Kazakhstan.
Correspondence: <zhakansadykov@gmail.com>

We thank the staff of the Tien Shan High-Mountain Scientific Station for
operating the HADRON-55 complex and maintaining the raw data archive.
