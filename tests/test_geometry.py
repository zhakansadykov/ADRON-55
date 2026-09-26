"""Unit tests for src/geometry.py and src/config.py.

The point of the detector description is that the layout can be changed without
touching the code. These tests check both halves of that claim: that the
shipped description reproduces the ADRON-55 layout exactly, and that a
different, smaller instrument flows through the same code paths.

Run with: pytest tests/test_geometry.py -v
"""
import os
import textwrap

import pytest

from src import preprocessing
from src.config import load_config
from src.geometry import (DEFAULT_DETECTOR_PATH, DetectorError, default_detector,
                          load_detector)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# The layout as it was written into the modules before it moved to a file.
# Kept here verbatim so that a change to the description that alters ADRON-55
# fails loudly rather than silently reprocessing the published data set under a
# different geometry.
ADRON55_HEIGHTS = [4275, 4200, 1460, 1300, 1010, 820, 630, 470]
ADRON55_EXPECTED_CHANNELS = {
    'row_1': 50, 'row_2': 69, 'row_3': 48, 'row_4': 72,
    'row_5': 48, 'row_6': 72, 'row_7': 48, 'row_8': 72,
}
ADRON55_SECTION_ORDER = [
    'right_g', 'left_g', 'front_g', 'back_g',
    'right_1', 'middle_1', 'left_1', 'front_1', 'back_1',
    'right_2', 'middle_2', 'left_2', 'front_2', 'back_2',
    'right_3', 'middle_3', 'left_3', 'front_3', 'back_3',
]
ADRON55_SECTION_TO_PLANE = {
    'left_g': 1, 'right_g': 1, 'front_g': 2, 'back_g': 2,
    'left_1': 3, 'middle_1': 3, 'right_1': 3, 'front_1': 4, 'back_1': 4,
    'left_2': 5, 'middle_2': 5, 'right_2': 5, 'front_2': 6, 'back_2': 6,
    'left_3': 7, 'middle_3': 7, 'right_3': 7, 'front_3': 8, 'back_3': 8,
}


class TestShippedDetector:
    """The description in config/detectors/adron55.yaml is ADRON-55."""

    def test_loads(self):
        d = load_detector(DEFAULT_DETECTOR_PATH)
        assert d.name == 'ADRON-55'
        assert d.n_planes == 8
        assert d.channel_pitch_mm == 120

    def test_heights(self):
        assert default_detector().heights == ADRON55_HEIGHTS

    def test_expected_channels(self):
        assert default_detector().expected_channels == ADRON55_EXPECTED_CHANNELS

    def test_section_order_is_the_event_record_order(self):
        assert default_detector().section_order == ADRON55_SECTION_ORDER

    def test_section_to_plane(self):
        assert default_detector().section_to_plane_number == ADRON55_SECTION_TO_PLANE

    def test_projection_split(self):
        d = default_detector()
        assert d.plane_numbers('X') == [1, 3, 5, 7]
        assert d.plane_numbers('Y') == [2, 4, 6, 8]

    def test_bottom_up_order_matches_the_tracker(self):
        d = default_detector()
        assert d.plane_indices('X', 'bottom_up') == [6, 4, 2, 0]
        assert d.plane_indices('Y', 'bottom_up') == [7, 5, 3, 1]

    def test_bottom_sections(self):
        assert default_detector().bottom_sections == {
            'left_3', 'middle_3', 'right_3', 'front_3', 'back_3'}

    def test_width(self):
        d = default_detector()
        assert d.max_channels == 72
        assert d.width_mm == 8640


class TestConfigMerge:
    """load_config joins the settings and the detector into one dictionary."""

    def test_geometry_block_is_filled_in(self):
        cfg = load_config(os.path.join(REPO, 'config', 'settings.yaml.example'))
        assert cfg['geometry']['heights'] == ADRON55_HEIGHTS
        assert cfg['geometry']['expected_channels'] == ADRON55_EXPECTED_CHANNELS
        assert cfg['geometry']['channel_width'] == 120

    def test_alignment_offsets_stay_in_the_settings_file(self):
        """They belong to a data set, not to the instrument."""
        cfg = load_config(os.path.join(REPO, 'config', 'settings.yaml.example'))
        assert cfg['geometry']['row_alignment_mm'][3] == -935.6

    def test_absorber_keys_are_translated(self):
        cfg = load_config(os.path.join(REPO, 'config', 'settings.yaml.example'))
        entry = cfg['absorber']['layers']['before_row_3']
        assert [layer['thickness_mm'] for layer in entry] == [220, 2200, 130, 100]

    def test_detector_object_is_attached(self):
        cfg = load_config(os.path.join(REPO, 'config', 'settings.yaml.example'))
        assert cfg['detector'].name == 'ADRON-55'


# --------------------------------------------------------------------------
# A second, deliberately different instrument
# --------------------------------------------------------------------------

OTHER = textwrap.dedent("""
    name: Toy telescope
    channel_pitch_mm: 10
    planes:
      - {index: 0, number: 1, projection: X, height_mm: 300, channels: 4,
         sections: [a_top]}
      - {index: 1, number: 2, projection: Y, height_mm: 200, channels: 6,
         sections: [b_top, b_bottom]}
      - {index: 2, number: 3, projection: X, height_mm: 100, channels: 4,
         sections: [a_low], bottom_trigger: true}
    absorber:
      materials:
        iron: {X0_mm: 17.6, lambda_I_mm: 168.0, Z: 26}
      layers:
        before_plane_1: {material: iron, thickness_mm: 10}
        before_plane_2: {material: iron, thickness_mm: 20}
        before_plane_3: {material: iron, thickness_mm: 30}
""")


@pytest.fixture
def other_detector():
    import tempfile
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False,
                                     encoding='utf-8') as handle:
        handle.write(OTHER)
        path = handle.name
    try:
        yield load_detector(path)
    finally:
        os.unlink(path)


class TestDifferentInstrument:
    """Three planes, two projections, uneven widths - and no code change."""

    def test_layout(self, other_detector):
        d = other_detector
        assert d.n_planes == 3
        assert d.heights == [300, 200, 100]
        assert d.plane_numbers('X') == [1, 3]
        assert d.plane_numbers('Y') == [2]
        assert d.expected_channels == {'row_1': 4, 'row_2': 6, 'row_3': 4}
        assert d.bottom_sections == {'a_low'}

    def test_assembly_follows_the_description(self, other_detector):
        """unify_layers must use this detector's sections, not ADRON-55's."""
        arrays = {
            'a_top': [1, 1, 1, 1],
            'b_top': [2, 2, 2, 2, 2, 2],
            'b_bottom': [3, 3, 3, 3, 3, 3],
            'a_low': [4, 4, 4, 4],
        }
        X, X_idx, Y, Y_idx = preprocessing.unify_layers(
            arrays, other_detector.expected_channels, detector=other_detector)
        assert X_idx == [2, 0] and Y_idx == [1]
        assert list(X[0]) == [4, 4, 4, 4]          # plane 3, the deepest X
        assert list(X[1]) == [1, 1, 1, 1]          # plane 1
        assert list(Y[0]) == [5, 5, 5, 5, 5, 5]    # the two Y sections summed

    def test_channel_to_mm_uses_this_pitch(self, other_detector):
        cfg = {'geometry': other_detector.geometry_section()}
        assert preprocessing.channel_to_mm(2.0, 0, cfg) == 0.0    # centre of a 4-channel plane
        assert preprocessing.channel_to_mm(3.0, 0, cfg) == 10.0   # one pitch out

    def test_radiation_lengths_cover_every_plane(self, other_detector):
        from src.physics import get_cumulative_rad_length
        cfg = {'geometry': other_detector.geometry_section(),
               'absorber': other_detector.absorber_section(),
               'detector': other_detector}
        rad = get_cumulative_rad_length(cfg)
        assert sorted(rad) == [0, 1, 2]
        assert rad[0] < rad[1] < rad[2]


class TestValidation:
    """A malformed description must fail at load time, not silently mis-position."""

    def _write(self, text):
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False,
                                         encoding='utf-8') as handle:
            handle.write(text)
            return handle.name

    def test_rejects_non_contiguous_indices(self):
        path = self._write(OTHER.replace('index: 1', 'index: 5'))
        with pytest.raises(DetectorError):
            load_detector(path)
        os.unlink(path)

    def test_rejects_number_index_mismatch(self):
        path = self._write(OTHER.replace('number: 2', 'number: 7'))
        with pytest.raises(DetectorError):
            load_detector(path)
        os.unlink(path)

    def test_rejects_unknown_projection(self):
        path = self._write(OTHER.replace('projection: Y', 'projection: Z'))
        with pytest.raises(DetectorError):
            load_detector(path)
        os.unlink(path)

    def test_rejects_planes_out_of_height_order(self):
        path = self._write(OTHER.replace('height_mm: 200', 'height_mm: 400'))
        with pytest.raises(DetectorError):
            load_detector(path)
        os.unlink(path)

    def test_rejects_a_section_claimed_by_two_planes(self):
        path = self._write(OTHER.replace('sections: [a_low]', 'sections: [a_top]'))
        with pytest.raises(DetectorError):
            load_detector(path)
        os.unlink(path)

    def test_rejects_absorber_material_that_is_not_defined(self):
        path = self._write(OTHER.replace('before_plane_2: {material: iron',
                                         'before_plane_2: {material: lead'))
        with pytest.raises(DetectorError):
            load_detector(path)
        os.unlink(path)

    def test_rejects_absorber_entry_beyond_the_last_plane(self):
        path = self._write(OTHER + "    before_plane_9: {material: iron, thickness_mm: 5}\n")
        with pytest.raises(DetectorError):
            load_detector(path)
        os.unlink(path)

    def test_rejects_a_missing_file(self):
        with pytest.raises(DetectorError):
            load_detector('/nonexistent/detector.yaml')
