"""Detector description: the instrument, read from a configuration file.

The pipeline used to carry the layout of ADRON-55 inside its modules — the
number of planes, their widths, which readout sections belong to which plane,
which projection each plane measures. That made the code applicable to exactly
one installation. All of it now lives in a YAML file (see
``config/detectors/adron55.yaml``), and this module turns that file into a
:class:`Detector` object plus the derived lookup tables the pipeline needs.

To process a different calorimeter, describe it in its own file and point
``geometry.detector`` in ``config/settings.yaml`` at it. No code change.

The loader is deliberately strict: a malformed description fails at load time
with a message naming the defect, rather than producing plausible-looking
positions from a silently wrong layout.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

__all__ = ['Plane', 'Detector', 'load_detector', 'default_detector',
           'DEFAULT_DETECTOR_PATH', 'DetectorError']

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DETECTOR_PATH = os.path.join(REPO_ROOT, 'config', 'detectors', 'adron55.yaml')

PROJECTIONS = ('X', 'Y')


def _num(value):
    """Keep a YAML number as the type it was written in.

    Heights and the channel pitch flow straight into published tables, so an
    integer in the file stays an integer here rather than turning into 4275.0.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DetectorError(f'expected a number, got {value!r}')
    return value


class DetectorError(ValueError):
    """The detector description is missing, malformed or self-contradictory."""


@dataclass(frozen=True)
class Plane:
    """One active plane of the calorimeter."""

    index: int                      # 0-based; this is `layer_idx` in the code
    number: int                     # 1-based; this is the N of the `row_N` keys
    projection: str                 # 'X' or 'Y'
    height_mm: float                # above the reference level of the installation
    channels: int                   # nominal channel count after section assembly
    sections: Tuple[str, ...]       # raw readout sections, in event-record order
    block: str = ''                 # free-text grouping, e.g. 'gamma' / 'hadron'
    bottom_trigger: bool = False    # counts towards the "signal in the bottom" flag


@dataclass(frozen=True)
class Detector:
    """A complete instrument description."""

    name: str
    channel_pitch_mm: float
    planes: Tuple[Plane, ...]
    absorber: Dict = field(default_factory=dict)
    description: str = ''
    source_path: Optional[str] = None

    # ---- basic derived quantities -------------------------------------------

    @property
    def n_planes(self) -> int:
        return len(self.planes)

    @property
    def heights(self) -> List[float]:
        """Plane heights in mm, indexed by plane index."""
        return [p.height_mm for p in self.planes]

    @property
    def max_channels(self) -> int:
        return max(p.channels for p in self.planes)

    @property
    def width_mm(self) -> float:
        """Transverse extent of the widest plane."""
        return self.max_channels * self.channel_pitch_mm

    # ---- lookup tables ------------------------------------------------------

    @property
    def section_order(self) -> List[str]:
        """Every readout section, in the order sections are stored per event."""
        return [s for p in self.planes for s in p.sections]

    @property
    def section_to_plane_number(self) -> Dict[str, int]:
        """Readout section -> 1-based plane number."""
        return {s: p.number for p in self.planes for s in p.sections}

    @property
    def expected_channels(self) -> Dict[str, int]:
        """``{'row_1': 50, ...}`` — the key form used throughout the pipeline."""
        return {f'row_{p.number}': p.channels for p in self.planes}

    def plane_numbers(self, projection: str, order: str = 'top_down') -> List[int]:
        """1-based plane numbers of one projection.

        ``order='top_down'`` follows the physical stack; ``order='bottom_up'``
        is the order the tracker and the quality stage work in.
        """
        if projection not in PROJECTIONS:
            raise DetectorError(f'unknown projection {projection!r}')
        nums = [p.number for p in self.planes if p.projection == projection]
        if order == 'bottom_up':
            return list(reversed(nums))
        if order != 'top_down':
            raise DetectorError(f'unknown order {order!r}')
        return nums

    def plane_indices(self, projection: str, order: str = 'top_down') -> List[int]:
        return [n - 1 for n in self.plane_numbers(projection, order)]

    @property
    def plane_numbers_by_projection(self) -> Dict[str, set]:
        return {proj: set(self.plane_numbers(proj)) for proj in PROJECTIONS}

    @property
    def bottom_sections(self) -> set:
        """Sections whose signal marks an event as reaching the bottom planes."""
        return {s for p in self.planes if p.bottom_trigger for s in p.sections}

    def plane(self, index: int) -> Plane:
        try:
            return self.planes[index]
        except IndexError:
            raise DetectorError(
                f'plane index {index} out of range for a {self.n_planes}-plane detector')

    # ---- interoperability with the configuration dictionary ------------------

    def geometry_section(self, row_alignment_mm: Optional[Dict] = None) -> Dict:
        """The ``geometry`` block of the configuration, as the modules read it."""
        return {
            'heights': self.heights,
            'channel_width': self.channel_pitch_mm,
            'expected_channels': self.expected_channels,
            'max_channels': self.max_channels,
            'max_camera_size': self.max_channels,
            'detector_size_mm': self.width_mm,
            'row_alignment_mm': dict(row_alignment_mm or {}),
        }

    def absorber_section(self) -> Dict:
        """The ``absorber`` block, keyed ``before_row_N`` as the modules read it."""
        layers = {
            key.replace('before_plane_', 'before_row_'): value
            for key, value in (self.absorber.get('layers') or {}).items()
        }
        return {'materials': self.absorber.get('materials', {}), 'layers': layers}


# --------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------

def _validate(name: str, pitch, planes: Sequence[Plane], absorber: Dict, path: str) -> None:
    where = f'detector description {path}'
    if not planes:
        raise DetectorError(f'{where}: no planes defined')
    if not isinstance(pitch, (int, float)) or pitch <= 0:
        raise DetectorError(f'{where}: channel_pitch_mm must be a positive number, got {pitch!r}')

    for position, plane in enumerate(planes):
        if plane.index != position:
            raise DetectorError(
                f'{where}: planes must be listed top to bottom with contiguous '
                f'indices 0..{len(planes) - 1}; entry {position} has index {plane.index}')
        if plane.number != plane.index + 1:
            raise DetectorError(
                f'{where}: plane {plane.index} has number {plane.number}, expected '
                f'{plane.index + 1} (number is the 1-based form of index)')
        if plane.projection not in PROJECTIONS:
            raise DetectorError(
                f'{where}: plane {plane.number} has projection {plane.projection!r}, '
                f'expected one of {PROJECTIONS}')
        if plane.channels <= 0:
            raise DetectorError(f'{where}: plane {plane.number} has {plane.channels} channels')
        if not plane.sections:
            raise DetectorError(f'{where}: plane {plane.number} lists no readout sections')

    heights = [p.height_mm for p in planes]
    if heights != sorted(heights, reverse=True):
        raise DetectorError(
            f'{where}: heights must decrease from the top plane down, got {heights}. '
            'Plane order carries physical meaning throughout the pipeline.')

    seen: Dict[str, int] = {}
    for plane in planes:
        for section in plane.sections:
            if section in seen:
                raise DetectorError(
                    f'{where}: readout section {section!r} is claimed by both plane '
                    f'{seen[section]} and plane {plane.number}')
            seen[section] = plane.number

    layers = (absorber or {}).get('layers') or {}
    materials = (absorber or {}).get('materials') or {}
    for key, entry in layers.items():
        if not key.startswith('before_plane_'):
            raise DetectorError(
                f'{where}: absorber key {key!r} should be of the form before_plane_N')
        try:
            n = int(key.rsplit('_', 1)[1])
        except ValueError:
            raise DetectorError(f'{where}: absorber key {key!r} has no plane number')
        if not 1 <= n <= len(planes):
            raise DetectorError(
                f'{where}: absorber entry {key!r} refers to plane {n}, but the '
                f'detector has {len(planes)} planes')
        for layer in (entry if isinstance(entry, list) else [entry]):
            material = layer.get('material')
            if material not in materials:
                raise DetectorError(
                    f'{where}: absorber entry {key!r} uses material {material!r}, '
                    f'which is not defined under absorber.materials')


def load_detector(path: str) -> Detector:
    """Read and validate a detector description."""
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise DetectorError(f'detector description not found: {path}')
    with open(path, 'r', encoding='utf-8') as handle:
        raw = yaml.safe_load(handle) or {}

    if 'planes' not in raw:
        raise DetectorError(f'detector description {path}: no "planes" key')

    planes = []
    for entry in raw['planes']:
        try:
            planes.append(Plane(
                index=int(entry['index']),
                number=int(entry['number']),
                projection=str(entry['projection']),
                height_mm=_num(entry['height_mm']),
                channels=int(entry['channels']),
                sections=tuple(entry['sections']),
                block=str(entry.get('block', '')),
                bottom_trigger=bool(entry.get('bottom_trigger', False)),
            ))
        except KeyError as missing:
            raise DetectorError(
                f'detector description {path}: a plane entry is missing {missing}')

    absorber = raw.get('absorber', {}) or {}
    pitch = raw.get('channel_pitch_mm')
    _validate(raw.get('name', ''), pitch, planes, absorber, path)

    return Detector(
        name=str(raw.get('name', os.path.basename(path))),
        channel_pitch_mm=_num(pitch),
        planes=tuple(planes),
        absorber=absorber,
        description=str(raw.get('description', '')),
        source_path=path,
    )


_DEFAULT: Optional[Detector] = None


def default_detector() -> Detector:
    """ADRON-55, loaded once and cached.

    Used only where no detector was passed explicitly, so that the pipeline
    keeps working on this installation without a configuration change.
    """
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = load_detector(DEFAULT_DETECTOR_PATH)
    return _DEFAULT
