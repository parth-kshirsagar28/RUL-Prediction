import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import add_rul_labels, add_test_rul_labels, last_row_per_engine  # noqa: E402


def _frame(lengths):
    rows = [{"unit": u, "cycle": c} for u, n in lengths.items() for c in range(1, n + 1)]
    return pd.DataFrame(rows)


def test_training_rul_is_last_cycle_minus_cycle():
    df = add_rul_labels(_frame({1: 200}))
    assert df.loc[df["cycle"] == 150, "rul"].iloc[0] == 50  # README example
    assert df.loc[df["cycle"] == 200, "rul"].iloc[0] == 0


def test_capped_rul():
    df = add_rul_labels(_frame({1: 300}), cap=125)
    assert df["rul_capped"].max() == 125
    assert df.loc[df["cycle"] == 250, "rul_capped"].iloc[0] == 50
    assert df["rul"].max() == 299  # uncapped column is unchanged


def test_test_rul_uses_censoring_offset():
    test = _frame({1: 31, 2: 49})
    rul = pd.DataFrame({"unit": [1, 2], "rul": [112, 98]})
    out = add_test_rul_labels(test, rul)
    last = last_row_per_engine(out)
    assert list(last["rul"]) == [112, 98]  # last test row carries the provided RUL
    first = out[(out["unit"] == 1) & (out["cycle"] == 1)]["rul"].iloc[0]
    assert first == 112 + 30  # implied failure cycle 143, minus cycle 1 = 142


def test_test_rul_misaligned_raises():
    test = _frame({1: 5, 2: 5})
    with pytest.raises(ValueError):
        add_test_rul_labels(test, pd.DataFrame({"unit": [1], "rul": [10]}))
