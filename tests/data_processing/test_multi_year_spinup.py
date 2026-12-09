"""Multi-year spin-up of the stake tables of `TILikeAlbedoModel` (SFC_SPINUP_DESIGN.md
sections 7.1 and 7.3): spin-up start, calendar columns, the drop rule of 1955 and the
runs of the dataloader (`dataloader.surface_type.stake_runs`). Synthetic data only."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config import SURFACE_TYPE_ALBEDO, surface_type_mode
from data_processing.transform_to_monthly import SPINUP_COLUMN, transform_to_monthly
from data_processing.utils.hydro_year import (
    CALENDAR_MONTH_COLUMN,
    CALENDAR_YEAR_COLUMN,
    first_month_of_measurement,
    month_order,
    multi_year_spinup_start,
    stake_calendar_months,
    table_calendar_months,
)
from data_preprocessing.stakes import combined_monthly_path
from data_preprocessing.wgms import processed_features_stakes_path
from dataloader.surface_type import run_month_index, stake_runs

TAIL_PAD = ["aug_", "sep_"]
HEAD_PAD = ["oct_"]
HYDRO = [
    "oct",
    "nov",
    "dec",
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
]
MONTH_LIST = TAIL_PAD + HYDRO + HEAD_PAD


def _ym(order):
    return int(order) // 12, int(order) % 12 + 1


# --- Spin-up start (section 7.1) ------------------------------------------------------


def test_first_month_of_measurement():
    # 'oct'-'dec' and the months padded before the hydrological year are in YEAR - 1
    year, month = first_month_of_measurement(
        [2001, 2001, 2001, 2001, 2001], ["oct", "dec", "jan", "may", "aug_"]
    )
    assert year.tolist() == [2000, 2000, 2001, 2001, 2000]
    assert month.tolist() == [10, 12, 1, 5, 8]
    # As `stake_calendar_months` dates the same tokens
    cal, num = stake_calendar_months(
        [2001] * 5, ["oct", "dec", "jan", "may", "aug_"], []
    )
    assert cal.tolist() == year.tolist() and num.tolist() == month.tolist()
    with pytest.raises(AssertionError):
        first_month_of_measurement([2001], ["_oct"])


@pytest.mark.parametrize(
    "first, start",
    [
        # On a 1st of October: 5 hydrological years before it, 60 months of spin-up
        ((2000, 10), (1995, 10)),
        # December and January: the 1st of October before, across the calendar year
        ((2000, 12), (1995, 10)),
        ((2001, 1), (1995, 10)),
        # A summer balance starting in May
        ((2001, 5), (1995, 10)),
        # Tail pads of the previous hydrological year: aug_ and sep_ of 2000
        ((2000, 8), (1994, 10)),
        ((2000, 9), (1994, 10)),
    ],
)
def test_spinup_start(first, start):
    s = multi_year_spinup_start([first[0]], [first[1]], 5)[0]
    assert _ym(s) == start
    n_spinup = month_order(*first) - s
    # The first month of the measurement is the 61st to the 72nd of its run
    assert 60 <= n_spinup <= 71


def test_spinup_start_other_lengths():
    assert _ym(multi_year_spinup_start([2000], [10], 1)[0]) == (1999, 10)
    assert _ym(multi_year_spinup_start([2000], [9], 1)[0]) == (1998, 10)


# --- transform_to_monthly with spinup_years --------------------------------------------


def _wide(rows):
    """Measurements as the table of the climate features: one column per variable and
    month token (`MONTH_LIST`), t2m encoding the location and the token."""
    out = []
    for period, start, end, year, lat in rows:
        row = {
            "FROM_DATE": start,
            "TO_DATE": end,
            "YEAR": year,
            "RGIId": "G",
            "PERIOD": period,
            "POINT_LAT": lat,
            "POINT_LON": 0.0,
            "POINT_BALANCE": 1.0,
            "POINT_ELEVATION": 3000.0,
            "ALTITUDE_CLIMATE": 2500.0,
            "ELEVATION_DIFFERENCE": 500.0,
            "aspect": lat,
        }
        for i, m in enumerate(MONTH_LIST):
            row[f"t2m_{m}"] = 100 * lat + i
            row[f"tp_{m}"] = 1.0
            row[f"tp_sum_{m}"] = 30.0
        out.append(row)
    return pd.DataFrame(out)


ROWS = [
    ("winter", "20001001", "20010430", 2001, 1.0),
    ("summer", "20010501", "20010930", 2001, 2.0),
    # From August 2000, padded before the hydrological year 2001
    ("annual", "20000801", "20010930", 2001, 3.0),
    # Ends in October 2001, padded after it
    ("annual", "20001001", "20011015", 2001, 4.0),
    # First month September 1955: its spin-up would start in October 1949
    ("annual", "19550901", "19560930", 1956, 5.0),
    # First month October 1955: its spin-up starts on 1 October 1950, kept
    ("annual", "19551001", "19560930", 1956, 6.0),
]


def _climate(rows):
    """Climate of the spin-up rows: t2m encodes the location and the calendar month,
    tp_sum the days of the month."""
    order = month_order(rows[CALENDAR_YEAR_COLUMN], rows[CALENDAR_MONTH_COLUMN])
    days = pd.to_datetime(
        {
            "year": rows[CALENDAR_YEAR_COLUMN],
            "month": rows[CALENDAR_MONTH_COLUMN],
            "day": 1,
        }
    ).dt.days_in_month
    return pd.DataFrame(
        {
            "t2m": 1e5 * rows["POINT_LAT"].to_numpy() + order,
            "tp": 1.0,
            "tp_sum": days.to_numpy(dtype=float),
        },
        index=rows.index,
    )


def _monthly(df=None, spinup_years=None, climate=_climate):
    return transform_to_monthly(
        _wide(ROWS) if df is None else df,
        ["RGIId", "ID", "N_MONTHS", "MONTHS", "PERIOD", "YEAR"],
        ["t2m", "tp", "tp_sum"],
        ["aspect"],
        None,
        "csv",
        spinup_years=spinup_years,
        spinup_climate=climate if spinup_years is not None else None,
    )


def test_default_is_unchanged():
    # No calendar columns nor spin-up rows without spinup_years
    df = _monthly()
    assert SPINUP_COLUMN not in df and CALENDAR_YEAR_COLUMN not in df


def test_spinup_rows_and_calendar_columns(capsys):
    plain = _monthly()
    df = _monthly(spinup_years=5)
    assert "1 measurements dropped" in capsys.readouterr().out
    own, spin = df[~df[SPINUP_COLUMN]], df[df[SPINUP_COLUMN]]

    # The 1955 rule: the measurement starting in September 1955 is dropped, the one
    # starting in October 1955 is kept
    assert sorted(own.ID.unique()) == [0, 1, 2, 3, 5]
    # The rows of the kept measurements are those of the table without spin-up, in
    # the same order, and come first
    kept = plain[plain.ID != 4].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        df.iloc[: len(kept)][kept.columns].reset_index(drop=True),
        kept,
        check_dtype=False,
    )
    assert not df.iloc[: len(kept)][SPINUP_COLUMN].any()

    # The calendar columns of the own rows agree with the month tokens
    cal, num = stake_calendar_months(own.YEAR.values, own.MONTHS.values, HEAD_PAD)
    assert (own[CALENDAR_YEAR_COLUMN].to_numpy() == cal).all()
    assert (own[CALENDAR_MONTH_COLUMN].to_numpy() == num).all()
    # and `table_calendar_months` reads them
    cal, num = table_calendar_months(df)
    assert (cal == df[CALENDAR_YEAR_COLUMN].to_numpy()).all()

    expected_start = {
        0: (1995, 10),
        1: (1995, 10),
        2: (1994, 10),
        3: (1995, 10),
        5: (1950, 10),
    }
    expected_first = {
        0: (2000, 10),
        1: (2001, 5),
        2: (2000, 8),
        3: (2000, 10),
        5: (1955, 10),
    }
    for i, sub in spin.groupby("ID"):
        order = month_order(sub[CALENDAR_YEAR_COLUMN], sub[CALENDAR_MONTH_COLUMN])
        # Consecutive months from the 1st of October, up to the month before the first
        assert (np.diff(order) == 1).all()
        assert _ym(order[0]) == expected_start[i]
        assert order[-1] + 1 == month_order(*expected_first[i])
        assert len(sub) == month_order(*expected_first[i]) - month_order(
            *expected_start[i]
        )
        # Spin-up tokens '_m' of their month
        assert (sub.MONTHS.str[0] == "_").all()
        assert all(
            pd.Timestamp(year=y, month=m, day=1).strftime("_%b").lower() == t
            for y, m, t in zip(
                sub[CALENDAR_YEAR_COLUMN], sub[CALENDAR_MONTH_COLUMN], sub.MONTHS
            )
        )
        # Climate of its location at its calendar month, its metadata and topography
        first = own[own.ID == i].iloc[0]
        assert (sub.t2m.to_numpy() == 1e5 * first.POINT_LAT + order).all()
        assert (sub.aspect == first.aspect).all() and (
            sub.POINT_LAT == first.POINT_LAT
        ).all()
        assert (sub.N_MONTHS == first.N_MONTHS).all() and (
            sub.PERIOD == first.PERIOD
        ).all()
        assert (sub.YEAR == first.YEAR).all()
    # 1996 and 2000 are leap years: February sums with 29 days
    feb = spin[(spin[CALENDAR_MONTH_COLUMN] == 2)]
    leap = feb[CALENDAR_YEAR_COLUMN].isin([1952, 1996, 2000])
    assert (feb.tp_sum[leap] == 29).all() and (feb.tp_sum[~leap] == 28).all()

    # No NaN climate
    assert not df[["t2m", "tp", "tp_sum"]].isna().any().any()


def test_spinup_without_climate_drops_the_measurement(capsys):
    def climate(rows):
        out = _climate(rows)
        # One spin-up month of the summer measurement without climate
        out.loc[
            (rows.ID == 1).to_numpy() & (rows[CALENDAR_YEAR_COLUMN] == 1997).to_numpy(),
            "tp",
        ] = np.nan
        return out

    df = _monthly(spinup_years=5, climate=climate)
    assert "1 measurements dropped, their spin-up has months without climate" in (
        capsys.readouterr().out
    )
    assert sorted(df.ID.unique()) == [0, 2, 3, 5]


# --- Runs of the dataloader ------------------------------------------------------------


def test_stake_runs():
    df = _monthly(spinup_years=5)
    sfc = stake_runs(df)
    run, month = sfc["run"].numpy(), sfc["month"].numpy()
    ids = pd.factorize(df.ID.values)[0]
    assert (run == ids).all()
    # The first own month of every run is its 61st to 72nd month (t in [61, 72])
    own = ~df[SPINUP_COLUMN].to_numpy()
    first_own = pd.Series(month[own]).groupby(run[own]).min()
    assert first_own.between(60, 71).all()
    assert first_own.tolist() == [60, 67, 70, 60, 60]
    assert (sfc["spinup"].numpy() == ~own).all()
    # Same as `run_month_index` on the calendar columns
    ref = run_month_index(
        df.ID.values,
        month_order(df[CALENDAR_YEAR_COLUMN], df[CALENDAR_MONTH_COLUMN]),
        df[SPINUP_COLUMN].values,
    )
    assert all((sfc[k] == ref[k]).all() for k in ["run", "month", "lengths"])
    # Contiguous months per ID: every run is as long as its rows
    assert (sfc["lengths"].numpy() == np.bincount(run)).all()

    # A split run is refused: the first spin-up months of a measurement missing
    order = month_order(df[CALENDAR_YEAR_COLUMN], df[CALENDAR_MONTH_COLUMN])
    first_of_run = (
        df[SPINUP_COLUMN]
        & (pd.Series(order).groupby(df.ID.values).transform("min") == order).to_numpy()
    )
    with pytest.raises(AssertionError, match="split"):
        stake_runs(df[~first_of_run])
    # Some own months missing
    with pytest.raises(AssertionError):
        stake_runs(df.drop(index=df.index[~df[SPINUP_COLUMN]][-1]))
    # A table without the calendar columns
    with pytest.raises(AssertionError, match="_sfc5"):
        stake_runs(df.drop(columns=[CALENDAR_YEAR_COLUMN]))


# --- Switch and file names --------------------------------------------------------------


def test_surface_type_mode_and_table_names():
    assert surface_type_mode(SimpleNamespace()) is None
    assert surface_type_mode(SimpleNamespace(surface_type=False)) is None
    assert surface_type_mode(SimpleNamespace(surface_type=True)) == "hydro_year"
    assert (
        surface_type_mode(SimpleNamespace(surface_type=SURFACE_TYPE_ALBEDO))
        == SURFACE_TYPE_ALBEDO
    )
    with pytest.raises(AssertionError):
        surface_type_mode(SimpleNamespace(surface_type="other"))
    # The old names are unchanged, the new table has a suffix of its own
    path = combined_monthly_path(11, ["wgms", "glacioclim"])
    assert path.endswith("region_11/wgms+glacioclim_v2.csv")
    assert combined_monthly_path(11, ["wgms", "glacioclim"], True).endswith(
        "wgms+glacioclim_v2_sfc.csv"
    )
    assert combined_monthly_path(11, ["wgms", "glacioclim"], spinup_years=5).endswith(
        "wgms+glacioclim_v2_sfc5.csv"
    )
    assert processed_features_stakes_path(11).endswith("region_11_v2.csv")
    assert processed_features_stakes_path(11, True).endswith("region_11_v2_sfc.csv")
    assert processed_features_stakes_path(11, spinup_years=5).endswith(
        "region_11_v2_sfc5.csv"
    )
    with pytest.raises(AssertionError):
        processed_features_stakes_path(11, True, 5)


def test_set_surface_type():
    from cli.common import setSurfaceType
    from data_processing.utils.hydro_year import CALENDAR_COLUMNS

    def cfg():
        return SimpleNamespace(notMetaDataNotFeatures=["POINT_BALANCE"])

    c = cfg()
    setSurfaceType(c, {"model": {"type": "TIlike"}})
    assert c.surface_type is False and c.notMetaDataNotFeatures == ["POINT_BALANCE"]
    c = cfg()
    setSurfaceType(c, {"model": {"type": "TIlike", "sfc_type": {"snow_scale": 0.2}}})
    assert c.surface_type is True
    assert c.notMetaDataNotFeatures == ["POINT_BALANCE", SPINUP_COLUMN]
    c = cfg()
    setSurfaceType(c, {"model": {"type": "TIlike", "sfc_type": {"albedo": {}}}})
    assert c.surface_type == SURFACE_TYPE_ALBEDO and c.sfc_spinup_years == 5
    assert (
        c.notMetaDataNotFeatures == ["POINT_BALANCE", SPINUP_COLUMN] + CALENDAR_COLUMNS
    )
    c = cfg()
    setSurfaceType(
        c, {"model": {"type": "TIlike", "sfc_type": {"albedo": {}, "spinup_years": 3}}}
    )
    assert c.sfc_spinup_years == 3
