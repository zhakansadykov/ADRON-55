"""One place where the configuration is read.

Every entry point — ``main.py`` and each script in ``analysis/`` — used to open
``config/settings.yaml`` with its own ``yaml.safe_load``. That worked only as
long as the file was self-contained. It no longer is: the description of the
instrument lives in its own file so that the pipeline can be pointed at a
different detector, and something has to join the two.

:func:`load_config` is that something. It reads the settings file, loads the
detector named by ``geometry.detector``, and returns a single dictionary in
exactly the shape the modules already expect — ``cfg['geometry']['heights']``,
``cfg['absorber']['layers']['before_row_3']`` and the rest are unchanged. The
loaded :class:`~src.geometry.Detector` is also attached as ``cfg['detector']``
for code that would rather ask the object than dig through the dictionary.

A settings file that still carries an inline ``geometry`` block keeps working:
if no ``geometry.detector`` key is present, the file is returned as it stands.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import yaml

from src.geometry import Detector, DetectorError, load_detector

__all__ = ['load_config', 'DEFAULT_CONFIG_PATH']

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join('config', 'settings.yaml')


def _resolve(path: str, relative_to: str) -> str:
    """Resolve a detector path: absolute, or relative to the settings file,
    or relative to the repository root."""
    if os.path.isabs(path):
        return path
    beside = os.path.join(os.path.dirname(os.path.abspath(relative_to)), path)
    if os.path.exists(beside):
        return beside
    return os.path.join(REPO_ROOT, path)


def load_config(path: str = DEFAULT_CONFIG_PATH,
                detector: Optional[Detector] = None) -> Dict:
    """Read a settings file and merge in the detector description.

    Args:
        path: the settings file, e.g. ``config/settings.yaml``.
        detector: use this instrument instead of the one the file names.
            Handy for tests and for reprocessing one data set under two
            geometries.

    Returns:
        The configuration dictionary, with ``geometry`` and ``absorber``
        filled in from the detector and the detector itself under
        ``'detector'``.
    """
    with open(path, 'r', encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle) or {}

    geometry = cfg.get('geometry') or {}
    named = geometry.get('detector')

    if detector is None:
        if not named:
            # A self-contained settings file from before the split. Nothing to
            # merge; the modules read it exactly as they always did.
            return cfg
        detector = load_detector(_resolve(named, path))

    inline = {k: v for k, v in geometry.items()
              if k not in ('detector', 'row_alignment_mm')}
    if inline:
        raise DetectorError(
            f'{path}: the geometry block names a detector file and also sets '
            f'{sorted(inline)}. Those describe the instrument and belong in the '
            f'detector description, not in the settings file — otherwise two '
            f'files disagree about the same detector and nothing says which wins.')

    cfg['geometry'] = detector.geometry_section(geometry.get('row_alignment_mm'))
    cfg['absorber'] = detector.absorber_section()
    cfg['detector'] = detector
    return cfg
