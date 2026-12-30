import numpy as np
import logging

from src.geometry import Detector, default_detector

logger = logging.getLogger(__name__)


def prepare_array(arr, target_len):
    """Return the section as floats, with the -1 markers read as empty channels.

    The raw format writes -1 for a channel that gave no reading. Twelve channels
    carry it in every event, most of them in the middle of a section, and any
    channel may carry it occasionally. It does not mark the end of the data: the
    channels after it hold signal and must keep their index.
    """
    arr = np.array(arr, dtype=np.float64)
    arr[arr < 0] = 0.0
    # Padding is applied later, in combine_overlap
    return arr


def pad_to_expected(data, expected_len):
    """Pad the array with zeros, or truncate it, to the expected length."""
    if len(data) < expected_len:
        return np.pad(data, (0, expected_len - len(data)), 
                     mode='constant', constant_values=0)
    return data[:expected_len]


def combine_overlap(cameras_data, expected_len):
    """Sum the sections of one plane, aligned BY ARRAY INDEX (overlap).

    Per the detector channel map, element[0] of every hadron-block section of a
    plane maps to the same transverse position (right_1[0]<->middle_1[0]<->
    left_1[0]), so the sections are combined WITHOUT reversal. In the gamma block
    right_g and back_g are read out in the opposite direction; unify_layers turns
    them round before calling this function. Each section is padded with zeros,
    or truncated, to expected_len; it is never truncated to the length of the
    shortest section.
    A particle crosses one hadron-block section of a plane, so at each transverse
    position usually only one term is non-zero.
    """
    total = np.zeros(expected_len, dtype=np.float64)
    for arr in cameras_data:
        total = total + pad_to_expected(np.asarray(arr, dtype=np.float64), expected_len)
    return total


def unify_layers(arrays_dict, expected_channels, detector: Detector = None):
    """Assemble the raw sections into the X and Y planes (index-aligned overlap).

    In the hadron block the sections of a plane stand end to end along the
    chambers, 3 m each, so channel i lies at the same transverse position in all
    of them. The section that fired gives the coarse position of the particle in
    the other projection. In the gamma block both sections of a plane see the
    same shower. Assembly is therefore a sum of the sections aligned by array
    index, WITHOUT truncation to the shortest one. Only right_g and back_g are
    reversed first: they are read out in the direction opposite to left_g and
    front_g. Absent sections contribute zeros.

    Which sections make up which plane, and which projection each plane
    measures, comes from the detector description rather than from this
    function, so that another instrument needs a new description and no code.

    Args:
        arrays_dict: the raw sections of one event, keyed by section name.
        expected_channels: ``{'row_N': channels}``, the nominal width of each
            assembled plane. Kept as an explicit argument because the alignment
            studies vary it independently of the detector description.
        detector: the instrument. Defaults to ADRON-55.

    Returns:
        ``(X_layers, X_idx, Y_layers, Y_idx)`` - the planes of each projection
        ordered BOTTOM TO TOP, with their 0-based plane indices.
    """
    detector = detector or default_detector()

    prepared = {}
    for name in detector.section_order:
        if name in arrays_dict:
            prepared[name] = prepare_array(arrays_dict[name], detector.max_channels)
            if name in ('right_g', 'back_g'):
                prepared[name] = prepared[name][::-1]
        else:
            prepared[name] = np.zeros(0, dtype=np.float64)
            logger.debug(f"Section '{name}' absent from the event; filled with zeros.")

    assembled = {
        plane.number: combine_overlap(
            [prepared[name] for name in plane.sections],
            expected_channels[f'row_{plane.number}'],
        )
        for plane in detector.planes
    }

    # Planes for the track finder, ordered BOTTOM TO TOP, with their
    # plane indices (0 = top .. n-1 = bottom)
    X_idx = detector.plane_indices('X', 'bottom_up')
    Y_idx = detector.plane_indices('Y', 'bottom_up')
    X_layers = [assembled[i + 1] for i in X_idx]
    Y_layers = [assembled[i + 1] for i in Y_idx]
    return X_layers, X_idx, Y_layers, Y_idx

def channel_to_mm(centroid: float, layer_idx: int, cfg: dict) -> float:
    """
    Convert a channel position (a centroid within its own plane) to millimetres
    relative to the detector axis, applying the data-driven plane alignment.

    The plane is centred by its own width, and the measured plane offset
    (row_alignment_mm) is subtracted. That offset follows from a physical
    constraint: for an azimuthally symmetric cosmic-ray flux the mean track
    position in a plane coincides with its geometric centre. Removing it
    eliminates the large per-plane displacements (dead regions, mechanical
    misalignment) that would otherwise impose a fixed tilt and bias the azimuth.
    """
    geom = cfg['geometry']
    cw = geom['channel_width']
    expected = geom.get('expected_channels', {})
    n_ch = expected.get(f'row_{layer_idx + 1}', geom.get('max_channels', 72))
    base = (centroid - n_ch / 2.0) * cw

    # Plane alignment offset (YAML keys may be int or str)
    align = geom.get('row_alignment_mm', {}) or {}
    offset = align.get(layer_idx, align.get(str(layer_idx), 0.0))
    return base - offset
