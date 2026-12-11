import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data_loader  # noqa: E402


def _line(unit, cycle):
    values = [unit, cycle] + [0.1 * i for i in range(24)]
    return " ".join(str(v) for v in values) + "  \n"  # trailing whitespace like the real files


def test_read_file_with_trailing_whitespace(tmp_path):
    path = tmp_path / "train_FD001.txt"
    path.write_text(_line(1, 1) + _line(1, 2) + _line(2, 1))
    df = data_loader.read_cmapss_file(path)
    assert df.shape == (3, 26)
    assert list(df.columns) == config.COLUMN_NAMES
    assert df["unit"].dtype.kind == "i"


def test_wrong_column_count_raises(tmp_path):
    path = tmp_path / "train_FD001.txt"
    path.write_text("1 1 0.5 0.5\n")
    with pytest.raises(ValueError):
        data_loader.read_cmapss_file(path)


def test_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="CMAPSS_DATA_DIR"):
        data_loader.load_train(data_dir=tmp_path)


def test_load_rul(tmp_path):
    (tmp_path / "RUL_FD001.txt").write_text("112\n98\n69\n")
    rul = data_loader.load_rul(data_dir=tmp_path)
    assert list(rul["unit"]) == [1, 2, 3]
    assert list(rul["rul"]) == [112, 98, 69]


def test_summarize(tmp_path):
    path = tmp_path / "train_FD001.txt"
    path.write_text(_line(1, 1) + _line(1, 2) + _line(2, 1))
    summary = data_loader.summarize(data_loader.read_cmapss_file(path))
    assert summary["rows"] == 3 and summary["engines"] == 2 and summary["missing_values"] == 0
