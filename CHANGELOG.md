# Changelog

All notable changes to the ADRON-55 reprocessing pipeline.

## Unreleased

Work in progress on the branch `v1.2-dev`. It corrects how the raw files are read
and how runs and events are selected; the corrections are added one at a time and
are still being checked. The event counts, the alignment offsets and the per-plane
response of 1.1.0 change with them; the new values will come with the next
release. To reproduce the paper, use the tag `v1.1.0`.

### Corrected

- **Description of the sections.** The hadron-block sections of a plane stand end
  to end along the chambers, not at different depths. The text is corrected in the
  README, the detector description and the docstrings; the sum itself and the
  results do not change.
- **Channels after a −1 marker.** −1 marks a channel without a reading, not the
  end of a section. Version 1.1.0 cut the section at the first one and lost the
  channels after it: 137 live channels of the 864 in the hadron block.
- **The word `None`.** 35 runs write `None` where the others write −1. Version
  1.1.0 dropped such sections, and these runs were listed as having an inactive
  DAQ branch.
- **Direction of `right_g` and `back_g`.** They are read out in the direction
  opposite to `left_g` and `front_g`: the signal centres of the paired sections
  are anticorrelated, r ≈ −0.9. They are now reversed before the sum. Only planes
  1 and 2 are affected; they do not enter the direction fit.

### Not yet re-derived

- The alignment offsets in `config/settings.yaml.example` and the per-plane
  response are still those of 1.1.0.

## 1.1.0 — 2026-09-12

Released with the revised manuscript *An Open Reprocessing Pipeline and
Detector-Response Characterization for the ADRON-55 High-Altitude Ionization
Calorimeter* (Applied Sciences, MDPI).

### Corrected

- **Interaction lengths of the absorber materials.** The configuration carried
  `lambda_I_mm: 170.0` for lead, described in a comment as the nuclear collision
  length; neither the number nor the description was right. Every material now
  uses its tabulated PDG interaction length (lead 175.9 mm, iron 168.0 mm). All
  cumulative depths fall by 0.08 interaction lengths, from 0.18–6.43 to
  0.17–6.36. No reconstructed quantity changes: the depths enter only the depth
  axis and the multiple-scattering weights, which move by 0.1 out of 109.7.
- **The attribution of the residual second azimuthal harmonic.** Version 1.0
  attributed it to slope quantization at the 120 mm channel pitch. The
  detector-level Monte Carlo added here predicts 0.043 against a measured 0.245,
  so that explanation is withdrawn. The residual is produced by the plane
  illumination; see below.

### Added

- `config/detectors/adron55.yaml` — the instrument as its own description:
  planes, readout sections, transverse widths, heights and absorber layers.
  The reconstruction, the geometry table and the detector figure now read the
  same file, so they cannot disagree. Point the configuration at another
  description to process another calorimeter; no code change is required.
- `src/geometry.py`, `src/config.py` — loading and validation of that
  description.
- `analysis/diag_cluster_width.py`, `analysis/diag_illumination.py` — the
  measurement of how each plane is illuminated. In the clean 3+3 sample the
  median cluster spans the whole width of its plane in 73–79 % of events and
  carries no core, so its amplitude-weighted centroid reports the illuminated
  aperture rather than the particle. Removing every event in which any plane is
  lit from edge to edge takes the azimuthal flatness statistic from 15.77 to
  2.00 under the published alignment, with no refitting.
- `analysis/diag_plane_efficiency.py` — per-plane efficiency by tag and probe
  with sideband subtraction. Plane 4 is not measured by the method and the
  script says so rather than returning a number.
- `analysis/toymc_acceptance.py`, `analysis/toymc_compare.py` — a
  detector-level Monte Carlo. Isotropic straight tracks are digitized through
  the inverse of the channel-to-position relation at the real plane positions,
  the measured per-channel efficiencies are applied, and the synthetic records
  pass through the same four reconstruction calls as the data. Geometric
  acceptance 124 m² sr for θ < 80°.
- `analysis/diag_quality_scan.py` — one pass records the five sub-scores next
  to the reconstruction; a second mode rebuilds the grade offline for any
  weights or thresholds.
- `analysis/diag_param_probe.py` and `config/revision/scan_configs/` — one
  configuration per tracking-parameter variation, one summary line each.
- `analysis/diag_clipping.py` — the second readout range, clipping rates and
  the lateral profile with and without clipped events.
- `analysis/diag_pedestals.py`, `analysis/diag_channel_profile.py`,
  `analysis/diag_run_state.py`, `analysis/diag_signal_map.py`.
- `analysis/fig_detector.py` and `analysis/make_table_threshold.py`,
  `make_table_illumination.py`, `make_table_quality.py`,
  `make_table_params.py`.
- `analysis/fig_species.py` and `data/simulation/` — the response of the
  calorimeter to single particles of five species, from an independent Geant4
  study of the same instrument: 1000 events each for protons, neutrons, muons,
  electrons and alphas at 100 GeV, the per-event deposit in all nine chamber
  rows. The script draws the figure of the paper from the released file and
  prints the numbers its text quotes, including the separation a single cut on
  total deposited energy achieves: 97 to 100 % between the electromagnetic,
  hadronic and penetrating classes, and no better than chance within the hadron
  class.
- `config/revision/settings_realign.yaml`, `config/revision/settings_split.yaml`
  — the alignment re-derived on the localized-cluster sub-sample, and on one
  half of it for the held-out test.

### Changed

- The heuristic quality weights and the two constants inside the score are read
  from the configuration (`event_quality.quality_weights`) instead of being
  hard-coded, so the sensitivity scan can be repeated from the released code.
  The default values are unchanged.
- `config/settings.yaml.example` now uses repository-relative paths, points at
  the detector description, and carries the quality-weight block.
- README: the angular section states the illumination limit; the known
  limitations list the plane-4 anomaly and the gamma-block clipping.

## 1.0.1 — 2026-08-11

Converged alignment, paper figures, publication package.

## 1.0 — 2026-07-30

First public release. Zenodo: 10.5281/zenodo.21631377.
