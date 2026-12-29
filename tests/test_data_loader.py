"""Tests for the raw .dat reader: no section may disappear silently."""
from src import data_loader

EVENT = """|EVENT: 21.11.2021 00:01:13 [1]  0 C 1
front_1 : high sensitivity : 0 5 {marker} 0 400
right_1 : high sensitivity : 1 2 3
#
"""


def _read(tmp_path, marker):
    path = tmp_path / "211121.dat"
    path.write_text(EVENT.format(marker=marker), encoding="utf-8")
    events = data_loader.parse_dat_file(str(path))
    assert len(events) == 1
    return events[0]["arrays"]


def test_numeric_marker(tmp_path):
    assert _read(tmp_path, "-1")["front_1"] == [0, 5, -1, 0, 400]


def test_none_is_read_as_the_marker(tmp_path):
    """35 runs write the word None instead of -1; the section must survive."""
    arrays = _read(tmp_path, "None")
    assert arrays["front_1"] == [0, 5, -1, 0, 400]
    assert arrays["right_1"] == [1, 2, 3]
