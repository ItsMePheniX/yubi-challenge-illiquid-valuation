from datetime import date

import numpy as np

import illiquid
from illiquid.util.dates import from_ordinal, to_ordinal


def test_version():
    assert illiquid.__version__ == "0.1.0"


def test_ordinal_round_trip():
    ords = to_ordinal(["2024-01-01", date(2030, 6, 15)])
    assert ords.tolist() == [date(2024, 1, 1).toordinal(), date(2030, 6, 15).toordinal()]
    back = from_ordinal(ords)
    assert [d.date() for d in back] == [date(2024, 1, 1), date(2030, 6, 15)]
    assert to_ordinal(np.datetime64("2024-01-01")).tolist() == [date(2024, 1, 1).toordinal()]
