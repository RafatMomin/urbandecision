"""Train / evaluation splits (dates and regions). Deterministic."""
from __future__ import annotations

import pandas as pd

HOLIDAYS = {"2024-07-04"}  # Independence Day (the only federal holiday in our months)


def _days(month: str) -> list[pd.Timestamp]:
    start = pd.Timestamp(month + "-01")
    return list(pd.date_range(start, start + pd.offsets.MonthEnd(0), freq="D"))


def _fmt(ds):
    return [d.strftime("%Y-%m-%d") for d in ds]


def train_months_weekdays() -> list[str]:
    days = _days("2024-03") + _days("2024-04")
    return _fmt([d for d in days if d.day_of_week < 5 and d.strftime("%Y-%m-%d") not in HOLIDAYS])


def id_test_dates() -> list[str]:
    """Every 4th weekday of Mar-Apr is held out for in-distribution testing."""
    wd = train_months_weekdays()
    return [d for i, d in enumerate(wd) if i % 4 == 3]


def train_dates() -> list[str]:
    test = set(id_test_dates())
    return [d for d in train_months_weekdays() if d not in test]


def weekend_dates() -> list[str]:
    days = _days("2024-03") + _days("2024-04")
    return _fmt([d for d in days if d.day_of_week >= 5])


def july_dates() -> list[str]:
    return [d for d in _fmt(_days("2024-07")) if d not in HOLIDAYS]


SPLITS = {
    # name: (region, dates, description)
    "id": ("Manhattan", id_test_dates, "Manhattan, held-out weekdays (Mar-Apr 2024)"),
    "zs_weekend": ("Manhattan", weekend_dates, "Manhattan, weekends (Mar-Apr 2024)"),
    "zs_july": ("Manhattan", july_dates, "Manhattan, unseen month (Jul 2024, excl. Jul 4)"),
    "zs_holiday": ("Manhattan", lambda: sorted(HOLIDAYS), "Manhattan, July 4th holiday"),
    "zs_brooklyn": ("Brooklyn", id_test_dates, "Brooklyn, held-out weekdays (unseen region)"),
    "zs_queens": ("Queens", id_test_dates, "Queens, held-out weekdays (unseen region)"),
}


def split_dates(name: str) -> tuple[str, list[str]]:
    region, fn, _ = SPLITS[name]
    return region, fn()
