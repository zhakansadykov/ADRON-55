"""Unit tests for src/preprocessing.py.

Run with: pytest tests/test_preprocessing.py -v
"""
import numpy as np

from src import preprocessing

ALL_SECTIONS = [
    'left_g', 'right_g', 'front_g', 'back_g',
    'left_1', 'middle_1', 'right_1', 'front_1', 'back_1',
    'left_2', 'middle_2', 'right_2', 'front_2', 'back_2',
    'left_3', 'middle_3', 'right_3', 'front_3', 'back_3',
]


def _empty_event(**overrides):
    """A full set of zero-filled sections, with the given ones replaced."""
    arrays = {name: [0] * 72 for name in ALL_SECTIONS}
    arrays.update(overrides)
    return arrays


class TestPrepareArray:

    def test_minus_one_is_an_empty_channel(self):
        """-1 marks a channel without a reading; the ones after it are kept."""
        result = preprocessing.prepare_array([10, 20, 30, -1, 40, 50], 72)
        assert list(result) == [10, 20, 30, 0, 40, 50]

    def test_minus_one_in_first_channel(self):
        result = preprocessing.prepare_array([-1, 20, 30], 72)
        assert list(result) == [0, 20, 30]

    def test_input_is_not_modified(self):
        raw = np.array([10.0, -1.0, 30.0])
        preprocessing.prepare_array(raw, 72)
        assert list(raw) == [10, -1, 30]

    def test_no_minus_one(self):
        result = preprocessing.prepare_array([10, 20, 30], 72)
        assert list(result) == [10, 20, 30]

    def test_empty_array(self):
        assert len(preprocessing.prepare_array([], 72)) == 0


class TestPadToExpected:

    def test_pads_with_zeros(self):
        result = preprocessing.pad_to_expected(np.array([10, 20, 30]), 5)
        assert list(result) == [10, 20, 30, 0, 0]

    def test_truncates_if_longer(self):
        result = preprocessing.pad_to_expected(np.array([10, 20, 30, 40, 50, 60]), 4)
        assert list(result) == [10, 20, 30, 40]

    def test_no_change_if_equal(self):
        result = preprocessing.pad_to_expected(np.array([10, 20, 30]), 3)
        assert list(result) == [10, 20, 30]


class TestCombineOverlap:
    """Sections overlap: they are summed by index, never truncated."""

    def test_sums_by_index(self):
        result = preprocessing.combine_overlap([[1, 2, 3], [10, 20, 30]], 3)
        assert list(result) == [11, 22, 33]

    def test_does_not_reverse(self):
        """A signal in the first channel of both sections stays in channel 0."""
        result = preprocessing.combine_overlap([[100, 0, 0], [100, 0, 0]], 3)
        assert list(result) == [200, 0, 0]

    def test_short_section_does_not_truncate(self):
        """The shortest section must not clip the full-width ones."""
        result = preprocessing.combine_overlap([[1, 2, 3, 4, 5], [10, 20]], 5)
        assert list(result) == [11, 22, 3, 4, 5]

    def test_pads_to_expected_length(self):
        result = preprocessing.combine_overlap([[1, 2]], 5)
        assert list(result) == [1, 2, 0, 0, 0]


class TestUnifyLayers:

    def test_layer_ordering(self, config):
        """Four planes per projection, ordered bottom to top."""
        expected = config['geometry']['expected_channels']
        X, X_idx, Y, Y_idx = preprocessing.unify_layers(_empty_event(), expected)
        assert len(X) == 4 and len(Y) == 4
        assert X_idx == [6, 4, 2, 0]
        assert Y_idx == [7, 5, 3, 1]

    def test_plane_widths(self, config):
        """Each assembled plane has its nominal channel count."""
        expected = config['geometry']['expected_channels']
        X, X_idx, Y, Y_idx = preprocessing.unify_layers(_empty_event(), expected)
        for layer, idx in zip(X + Y, X_idx + Y_idx):
            assert len(layer) == expected[f'row_{idx + 1}']

    def test_gamma_sections_are_mirrored(self, config):
        """right_g and back_g are read out in the opposite direction to left_g and front_g."""
        expected = config['geometry']['expected_channels']
        left, right = [0] * 50, [0] * 50
        left[10], right[39] = 100, 200     # one shower seen by both sections
        front, back = [0] * 69, [0] * 69
        front[5], back[63] = 300, 400
        arrays = _empty_event(left_g=left, right_g=right, front_g=front, back_g=back)
        X, _, Y, _ = preprocessing.unify_layers(arrays, expected)
        assert X[3][10] == 300 and X[3].sum() == 300
        assert Y[3][5] == 700 and Y[3].sum() == 700

    def test_hadron_sections_are_not_mirrored(self, config):
        """Hadron sections of one plane are summed channel by channel."""
        expected = config['geometry']['expected_channels']
        left, middle, right = [0] * 48, [0] * 48, [0] * 48
        left[7], middle[7], right[7] = 10, 20, 30
        arrays = _empty_event(left_1=left, middle_1=middle, right_1=right)
        X, X_idx, _, _ = preprocessing.unify_layers(arrays, expected)
        row_3 = X[X_idx.index(2)]
        assert row_3[7] == 60 and row_3.sum() == 60

    def test_signal_after_a_dead_channel_keeps_its_position(self, config):
        """front_1 has a dead channel at 35; the signal at 50 must stay at 50."""
        expected = config['geometry']['expected_channels']
        section = [0] * 72
        section[35], section[50] = -1, 400
        arrays = _empty_event(front_1=section)
        _, _, Y, Y_idx = preprocessing.unify_layers(arrays, expected)
        row_4 = Y[Y_idx.index(3)]
        assert row_4[50] == 400
        assert row_4.sum() == 400

    def test_missing_section_is_zero_filled(self, config):
        """An absent section must not raise; it contributes zeros."""
        expected = config['geometry']['expected_channels']
        arrays = _empty_event(left_g=[7, 0, 0])
        del arrays['right_g']
        X, _, _, _ = preprocessing.unify_layers(arrays, expected)
        assert X[3][0] == 7


class TestChannelToMm:
    """Channel-to-position conversion and the per-plane alignment offsets."""

    def test_centres_by_own_plane_width(self, config):
        """The centre of a plane maps to zero when its offset is zero."""
        cfg = {'geometry': dict(config['geometry'], row_alignment_mm={})}
        n_ch = cfg['geometry']['expected_channels']['row_3']
        assert preprocessing.channel_to_mm(n_ch / 2.0, 2, cfg) == 0.0

    def test_pitch(self, config):
        """One channel corresponds to one pitch."""
        cfg = {'geometry': dict(config['geometry'], row_alignment_mm={})}
        w = cfg['geometry']['channel_width']
        n_ch = cfg['geometry']['expected_channels']['row_3']
        assert preprocessing.channel_to_mm(n_ch / 2.0 + 1, 2, cfg) == w

    def test_alignment_offset_is_subtracted(self, config):
        cfg = {'geometry': dict(config['geometry'], row_alignment_mm={2: -214.2})}
        n_ch = cfg['geometry']['expected_channels']['row_3']
        assert preprocessing.channel_to_mm(n_ch / 2.0, 2, cfg) == 214.2

    def test_planes_are_centred_independently(self, config):
        """Planes of different widths both map their own centre to zero."""
        cfg = {'geometry': dict(config['geometry'], row_alignment_mm={})}
        ch = cfg['geometry']['expected_channels']
        assert preprocessing.channel_to_mm(ch['row_3'] / 2.0, 2, cfg) == 0.0
        assert preprocessing.channel_to_mm(ch['row_4'] / 2.0, 3, cfg) == 0.0
