"""Geodetic grids of `TILikeAlbedoModel` (SFC_SPINUP_DESIGN.md sections 7.2 and 7.3): one
run per window and grid cell with a multi-year spin-up, block-diagonal window weights,
window-specific glacier-wide months, the drop rule of 1955 and the runs of the
dataloader (`dataloader.surface_type.grid_runs`). Synthetic grids in a temporary data
tree: no data needed."""

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import data_processing.product_utils as product_utils
import data_processing.gridded_utils as gridded_utils
from data_processing.gridded_utils import (
    GRID_TREE_COLUMN,
    MONTH_TO_ID,
    SPINUP_COLUMN,
    WINDOW_COLUMN,
    _window_month_bounds,
    geodetic_input_Hagg12,
    geodetic_input_Hugonnet21,
    geodetic_window_weights,
    hugonnet21_units,
    prepared_grid_dir_multi_years,
    spinup_years,
    spinup_years_calendar,
    window_spinup_start,
    window_spinup_too_early,
    window_spinup_years,
)
from data_processing.gswp3_w5e5 import calendar_months
from data_processing.product_utils import glacier_id_to_folders
from data_processing.utils.hydro_year import (
    CALENDAR_MONTH_COLUMN,
    CALENDAR_YEAR_COLUMN,
    month_order,
)
from dataloader.surface_type import grid_runs


@pytest.fixture(autouse=True)
def _no_pcsr(monkeypatch):
    """The synthetic grids have no DEM to compute the potential clear-sky radiation
    from: its value is irrelevant here."""
    monkeypatch.setattr(
        gridded_utils, "pcsr_for_rows", lambda df, folder: np.zeros(len(df), np.float32)
    )


GLACIER = "NSF"
RGI_ID = "RGI60-11.01238"
N_POINTS = 3
# Two overlapping windows starting mid-year (August and September)
W0 = (pd.Timestamp("1962-08-01"), pd.Timestamp("1966-10-01"))
W1 = (pd.Timestamp("1964-09-01"), pd.Timestamp("1968-10-01"))


def _ts(year, month):
    return pd.Timestamp(year=year, month=month, day=1)


def _write_grids(root, glacier, tree, years, nan_month=None):
    """Per-year grids of `N_POINTS` cells; `nan_month` (year, month) has no t2m."""
    folder = os.path.join(root, "grids", tree, *glacier_id_to_folders(glacier))
    os.makedirs(folder, exist_ok=True)
    for year in years:
        months = np.repeat(list(MONTH_TO_ID), N_POINTS)
        df = pd.DataFrame(
            {
                "ID": np.tile(np.arange(N_POINTS), 12),
                "MONTHS": months,
                "YEAR": year,
                "POINT_LAT": np.tile(np.arange(N_POINTS, dtype=float), 12),
                "POINT_LON": 0.0,
                "aspect": 0.0,
                "slope": 0.0,
                "t2m": 1.0,
                "tp": 0.1,
            }
        )
        if nan_month is not None and nan_month[0] == year:
            df.loc[df.MONTHS.map(MONTH_TO_ID) == nan_month[1], "t2m"] = np.nan
        df.to_parquet(os.path.join(folder, f"{year}.parquet"))


@pytest.fixture
def data_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(product_utils, "_data_path", str(tmp_path))
    _write_grids(tmp_path, GLACIER, "Hagg12", range(1950, 1969))
    _write_grids(tmp_path, "BLA", "Hagg12", range(1950, 1969), nan_month=(1957, 3))
    _write_grids(tmp_path, RGI_ID, "Hugonnet21", range(1990, 2020))
    return tmp_path


def _with_ints(df):
    return df.assign(GLWD_M_ID_int=pd.factorize(df.GLWD_M_ID)[0])


# --- Spin-up start and the drop rule (sections 7.2, 7.3) --------------------------------


@pytest.mark.parametrize(
    "first, start",
    [
        # Windows starting mid-year: the 1st of October at or before, 5 years earlier
        (_ts(1985, 8), _ts(1979, 10)),
        (_ts(1985, 9), _ts(1979, 10)),
        (_ts(1985, 10), _ts(1980, 10)),
        (_ts(1985, 12), _ts(1980, 10)),
        (_ts(1986, 1), _ts(1980, 10)),
    ],
)
def test_window_spinup_start(first, start):
    window = (first, first + pd.DateOffset(years=10))
    got = window_spinup_start(window, 5)
    assert got == start.year * 12 + start.month - 1
    # The first month of the window is the 61st to the 72nd month of its run
    lo, _ = _window_month_bounds(window)
    assert 60 <= lo - got <= 71


def test_hugonnet_window_needs_october_1994():
    assert window_spinup_start((2000, 2020), 5) == month_order(1994, 10)
    assert hugonnet21_units(range(2000, 2020)) == [(2000, 2020)]
    # Additional years are units of their own, after the window
    assert hugonnet21_units(list(range(2000, 2020)) + [1980, 1981, 2021]) == [
        (2000, 2020),
        (1980, 1982),
        (2021, 2022),
    ]
    assert hugonnet21_units([1990, 1991]) == [(1990, 1992)]
    assert spinup_years_calendar(range(2000, 2020), 5) == list(range(1994, 2000))
    # Without sfc_spinup_years, unchanged
    assert spinup_years_calendar(range(2000, 2020)) == [1999]


def test_windows_before_october_1955_are_dropped():
    assert window_spinup_too_early((_ts(1955, 9), _ts(1970, 1)), 5)
    assert not window_spinup_too_early((_ts(1955, 10), _ts(1970, 1)), 5)
    assert window_spinup_too_early((1955, 1970), 5)
    assert not window_spinup_too_early((1956, 1970), 5)
    # A dropped window adds no spin-up years
    early = (_ts(1955, 1), _ts(1960, 1))
    assert window_spinup_years([early], 5) == []
    assert window_spinup_years([W0], 5) == list(range(1956, 1962))
    # Without sfc_spinup_years, unchanged
    assert spinup_years([W0]) == [1961]


def test_cache_suffixes():
    windows = [W0, W1]
    plain = prepared_grid_dir_multi_years(GLACIER, windows, "Hagg12")
    old = prepared_grid_dir_multi_years(GLACIER, windows, "Hagg12", spinup=True)
    new = prepared_grid_dir_multi_years(GLACIER, windows, "Hagg12", sfc_spinup_years=5)
    key = os.path.basename(os.path.dirname(plain))
    assert key.endswith("_v2")
    assert os.path.basename(os.path.dirname(old)) == key + "_sfc"
    assert os.path.basename(os.path.dirname(new)) == key + "_sfc5"
    three = prepared_grid_dir_multi_years(
        GLACIER, windows, "Hagg12", sfc_spinup_years=3
    )
    assert os.path.basename(os.path.dirname(three)) == key + "_sfc3"
    with pytest.raises(AssertionError):
        prepared_grid_dir_multi_years(
            GLACIER, windows, "Hagg12", spinup=True, sfc_spinup_years=5
        )


# --- Rows per window, weights and runs ---------------------------------------------------


def _months(window, n_years=5):
    lo, hi = _window_month_bounds(window)
    return lo, hi, window_spinup_start(window, n_years)


def test_rows_per_window(data_tree):
    plain = geodetic_input_Hagg12(GLACIER, [W0, W1])
    df = geodetic_input_Hagg12(GLACIER, [W0, W1], sfc_spinup_years=5)
    assert WINDOW_COLUMN not in plain.columns and SPINUP_COLUMN not in plain.columns
    for k, window in enumerate([W0, W1]):
        lo, hi, start = _months(window)
        rows = df[df[WINDOW_COLUMN] == k]
        assert len(rows) == (hi - start) * N_POINTS
        assert rows[SPINUP_COLUMN].sum() == (lo - start) * N_POINTS
        order = month_order(rows[CALENDAR_YEAR_COLUMN], rows[CALENDAR_MONTH_COLUMN])
        assert order.min() == start and order.max() == hi - 1
        assert (order[rows[SPINUP_COLUMN].to_numpy()] < lo).all()
        assert (order[~rows[SPINUP_COLUMN].to_numpy()] >= lo).all()
        assert (rows.GLWD_M_ID.str.startswith(f"{GLACIER}_w{k}_")).all()
    # The calendar columns are the year of the grid and the month of the token
    assert (df[CALENDAR_YEAR_COLUMN] == df.YEAR).all()
    assert (df[CALENDAR_MONTH_COLUMN] == df.MONTHS.map(MONTH_TO_ID)).all()
    assert set(df[GRID_TREE_COLUMN]) == {"Hagg12"}
    # The months shared by the two windows have one row per window, their glacier-wide
    # months never mix
    shared = set(
        df.loc[(df[WINDOW_COLUMN] == 0) & ~df[SPINUP_COLUMN], ["YEAR", "MONTHS"]].apply(
            tuple, axis=1
        )
    ) & set(
        df.loc[(df[WINDOW_COLUMN] == 1) & ~df[SPINUP_COLUMN], ["YEAR", "MONTHS"]].apply(
            tuple, axis=1
        )
    )
    assert len(shared) == 25  # September 1964 to September 1966
    m0 = set(df.GLWD_M_ID[df[WINDOW_COLUMN] == 0])
    m1 = set(df.GLWD_M_ID[df[WINDOW_COLUMN] == 1])
    assert not m0 & m1
    # IDs are per window and year
    assert df.groupby("ID")[[WINDOW_COLUMN, "YEAR"]].nunique().max().max() == 1
    # The own months of the windows are those of the old grid, duplicated
    own = df[~df[SPINUP_COLUMN]]
    assert len(own) == len(plain) + 25 * N_POINTS


def test_block_diagonal_weights(data_tree):
    windows = [W0, W1]
    df = _with_ints(geodetic_input_Hagg12(GLACIER, windows, sfc_spinup_years=5))
    w = geodetic_window_weights(df, windows)
    months = df.groupby("GLWD_M_ID_int")[[WINDOW_COLUMN, SPINUP_COLUMN]].first()
    for k, window in enumerate(windows):
        lo, hi = _window_month_bounds(window)
        assert (w[k, months[WINDOW_COLUMN].to_numpy() != k] == 0).all()
        assert (w[k, months[SPINUP_COLUMN].to_numpy()] == 0).all()
        assert (w[k] > 0).sum() == hi - lo
        assert w[k].sum() == pytest.approx(12)
    # Same rates as the old layout for a series that only depends on the month
    plain = _with_ints(geodetic_input_Hagg12(GLACIER, windows))
    w_old = geodetic_window_weights(plain, windows)

    def series(meta):
        per_month = meta.groupby("GLWD_M_ID_int")[["YEAR", "MONTHS"]].first()
        return np.sin(
            per_month.YEAR * 12 + per_month.MONTHS.map(MONTH_TO_ID)
        ).to_numpy()

    np.testing.assert_allclose(w @ series(df), w_old @ series(plain), rtol=1e-5)
    # Windows kept after a drop keep their number in the grid
    with pytest.raises(AssertionError):
        geodetic_window_weights(df, [W1])  # read as window 0
    w1 = geodetic_window_weights(df, [W1], window_ids=[1])
    np.testing.assert_array_equal(w1[0], w[1])
    with pytest.raises(AssertionError):
        geodetic_window_weights(plain, windows, window_ids=[0, 1])


def test_grid_runs(data_tree):
    df = geodetic_input_Hagg12(GLACIER, [W0, W1], sfc_spinup_years=5)
    sfc = grid_runs(df)
    run, month = sfc["run"].numpy(), sfc["month"].numpy()
    lengths = sfc["lengths"].numpy()
    assert len(lengths) == 2 * N_POINTS
    # One run per window and cell, its months contiguous
    key = df[WINDOW_COLUMN].astype(str) + "_" + df.POINT_LAT.astype(str)
    assert (pd.Series(run).groupby(key.values).nunique() == 1).all()
    assert (np.bincount(run) == lengths).all()
    order = month_order(df[CALENDAR_YEAR_COLUMN], df[CALENDAR_MONTH_COLUMN])
    first = pd.Series(order).groupby(run).min().to_numpy()
    assert (order - first[run] == month).all()
    # Every run starts with a spin-up October, the first window month at t in [61, 72]
    spin = df[SPINUP_COLUMN].to_numpy()
    assert (df[CALENDAR_MONTH_COLUMN].to_numpy()[month == 0] == 10).all()
    assert spin[month == 0].all()
    first_own = pd.Series(month[~spin]).groupby(run[~spin]).min() + 1
    assert first_own.between(61, 72).all()
    assert sorted(first_own.unique()) == [71, 72]  # September and August starts
    assert (sfc["spinup"].numpy() == spin).all()
    # A split run is refused: the first month of a run missing, or a year of a cell
    first_row = np.flatnonzero(month == 0)[0]
    with pytest.raises(AssertionError, match="split"):
        grid_runs(df.drop(index=df.index[first_row]))
    gap = (df[WINDOW_COLUMN] == 0) & (df.POINT_LAT == 0) & (df.YEAR == 1960)
    with pytest.raises(AssertionError):
        grid_runs(df[~gap])
    one_cell_shorter = (df[WINDOW_COLUMN] == 0) & (df.POINT_LAT == 1)
    last = df[one_cell_shorter].index[np.argmax(order[one_cell_shorter.to_numpy()])]
    with pytest.raises(AssertionError, match="same months"):
        grid_runs(df.drop(index=last))
    # A grid of the old layout is refused
    with pytest.raises(AssertionError, match="_sfc"):
        grid_runs(geodetic_input_Hagg12(GLACIER, [W0, W1], spinup=True))


def test_windows_dropped_at_generation(data_tree, capsys):
    early = (_ts(1955, 1), _ts(1960, 1))
    df = geodetic_input_Hagg12(GLACIER, [early, W1], sfc_spinup_years=5)
    assert set(df[WINDOW_COLUMN]) == {1}
    assert "window 0" in capsys.readouterr().out
    # A spin-up month without climate: the window is dropped, the other one kept.
    # March 1957 is in the spin-up of W0 (from October 1956), not of W1 (October 1958)
    df = geodetic_input_Hagg12("BLA", [W0, W1], sfc_spinup_years=5)
    assert set(df[WINDOW_COLUMN]) == {1}
    assert "without climate" in capsys.readouterr().out
    df = geodetic_input_Hagg12("BLA", [early], sfc_spinup_years=5)
    assert len(df) == 0


def test_hugonnet_grid_per_window(data_tree):
    years = list(range(2000, 2020)) + [1998, 1999]
    plain = geodetic_input_Hugonnet21(RGI_ID, years=years)
    df = geodetic_input_Hugonnet21(RGI_ID, years=years, sfc_spinup_years=5)
    # The window from October 1994, the additional years from October 1992
    w0, w1 = df[df[WINDOW_COLUMN] == 0], df[df[WINDOW_COLUMN] == 1]
    assert len(w0) == (20 * 12 + 63) * N_POINTS
    assert len(w1) == (2 * 12 + 63) * N_POINTS
    assert (w0.YEAR[w0[SPINUP_COLUMN]] < 2000).all()
    assert (w0.YEAR[~w0[SPINUP_COLUMN]] >= 2000).all()
    assert len(df[~df[SPINUP_COLUMN]]) == len(plain)
    assert w0[CALENDAR_YEAR_COLUMN].min() == 1994
    meta = _with_ints(df)
    w = geodetic_window_weights(meta, [(2000, 2020)])
    assert (w > 0).sum() == 240 and w.sum() == pytest.approx(12)
    sfc = grid_runs(df)
    assert len(sfc["lengths"]) == 2 * N_POINTS
    first_own = (
        pd.Series(sfc["month"].numpy()[~df[SPINUP_COLUMN].to_numpy()])
        .groupby(sfc["run"].numpy()[~df[SPINUP_COLUMN].to_numpy()])
        .min()
    )
    assert (first_own == 63).all()


def test_gswp3_dates_a_grid_by_its_calendar_columns(data_tree):
    df = geodetic_input_Hugonnet21(RGI_ID, years=range(2000, 2020), sfc_spinup_years=5)
    year, month = calendar_months(df, grid=True)
    assert (year == df[CALENDAR_YEAR_COLUMN]).all()
    assert (month == df[CALENDAR_MONTH_COLUMN]).all()
    # The calendar columns win over the tokens
    shifted = df.head(3).assign(
        **{CALENDAR_YEAR_COLUMN: 1990, CALENDAR_MONTH_COLUMN: 7}
    )
    year, month = calendar_months(shifted, grid=True)
    assert (year == 1990).all() and (month == 7).all()


def test_geodataloader_drops_early_windows():
    from config import SURFACE_TYPE_ALBEDO
    from dataloader.GeoDataLoader import GeoDataLoader

    gdl = GeoDataLoader.__new__(GeoDataLoader)
    gdl.cfg = SimpleNamespace(surface_type=SURFACE_TYPE_ALBEDO, sfc_spinup_years=5)
    windows = pd.DataFrame(
        {
            "FROM_DATE": [_ts(1955, 9), _ts(1955, 10), _ts(1970, 1)],
            "TO_DATE": [_ts(1965, 9), _ts(1965, 10), _ts(1980, 1)],
        }
    )
    kept = gdl._dropEarlyWindows("A10g-05", windows)
    assert kept.FROM_DATE.tolist() == [_ts(1955, 10), _ts(1970, 1)]
    assert gdl._gridSpinup() == {"sfc_spinup_years": 5}
    gdl.cfg = SimpleNamespace(surface_type=True)
    assert gdl._gridSpinup() == {"spinup": True}
    gdl.cfg = SimpleNamespace(surface_type=False)
    assert gdl._gridSpinup() == {"spinup": False}
