"""Time sequences for the surface type (snow or ice) of the TIlike model, see the
`sfc_type` block of the parameters, `models.TorchNeuralNetworkRegressor.TILikeSfcModel`.

The snow fraction of a row depends on the cumulative mass balance of the previous
months of the same point within the same hydrological year (1 October - 30
September). This module builds, from the metadata of the rows, the information the
model needs to compute these cumulative sums on rows that are not ordered in time:

- `perm`: the order of the rows sorted by sequence, then by month;
- `start`: for each row in that order, the position (in that order) of the first row
  of its sequence;
- `spinup`: whether the row is a spin-up row, whose mass balance the model sets to
  zero.

A sequence is one point and one hydrological year. A point is a stake measurement
(its `ID`) for the stakes, and a grid cell (its `POINT_LAT`/`POINT_LON`) for the
geodetic grids, whose IDs are per point and calendar year. The stakes and the grids
both carry spin-up rows, the months before a measurement or a geodetic window since
the start of its hydrological year, with the climate and topography of their own
location (`spinup_month_list` of `transform_to_monthly.transform_to_monthly`, `spinup=True` in
`gridded_utils.load_grid_multi_years`).
"""

from calendar import month_abbr

import numpy as np
import pandas as pd
import torch

from data_processing.gridded_utils import (
    GRID_TREE_COLUMN,
    SPINUP_COLUMN,
    WINDOW_COLUMN,
)
from data_processing.utils.hydro_year import (
    CALENDAR_COLUMNS,
    CALENDAR_MONTH_COLUMN,
    CALENDAR_YEAR_COLUMN,
    month_order,
    stake_calendar_months,
)

# The months of a geodetic grid after September, in its calendar YEAR
GRID_PADDED_MONTHS = ["oct_", "nov_", "dec_"]


def calendar_months(years, months, months_head_pad=None):
    """Calendar year and month number (1-12) of rows given their `YEAR` and `MONTHS`,
    see `utils.hydro_year.stake_calendar_months`, which also covers the geodetic grids
    (calendar years: `jan` to `sep`, then `oct_`, `nov_`, `dec_`)."""
    return stake_calendar_months(years, months, months_head_pad)


def hydro_year_sequences(point_key, years, months, months_head_pad=None):
    """Order of the rows by sequence (point and hydrological year) and month.

    Args:
        point_key (np.ndarray): Integer key of the point of every row.
        years, months: The `YEAR` and `MONTHS` columns, see `calendar_months`.
        months_head_pad (list): The months padded after the hydrological year of the
            whole table the rows are taken from, see `calendar_months`.

    Returns a dict with the np.ndarray of int64 `perm` and `start` described in the
    module docstring.
    """
    point_key = np.asarray(point_key, dtype=np.int64)
    if len(point_key) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return {"perm": empty, "start": empty.copy()}
    cal_year, number = calendar_months(years, months, months_head_pad)
    hydro_year = cal_year + (number >= 10)
    time = cal_year * 12 + number - 1
    hy_min = hydro_year.min()
    seq = point_key * (hydro_year.max() - hy_min + 1) + (hydro_year - hy_min)
    perm = np.lexsort((time, seq))
    seq_sorted, time_sorted = seq[perm], time[perm]
    first = np.ones(len(perm), dtype=bool)
    first[1:] = seq_sorted[1:] != seq_sorted[:-1]
    duplicated = ~first & np.r_[False, time_sorted[1:] == time_sorted[:-1]]
    assert (
        not duplicated.any()
    ), f"{duplicated.sum()} rows repeat the month of another row of the same point."
    start = np.maximum.accumulate(np.where(first, np.arange(len(perm)), 0))
    return {"perm": perm.astype(np.int64), "start": start.astype(np.int64)}


def sequences_to_torch(seq, spinup=None):
    """The output of `hydro_year_sequences` as the `sfc` argument of the model."""
    sfc = {k: torch.from_numpy(v) for k, v in seq.items()}
    sfc["spinup"] = (
        torch.from_numpy(np.asarray(spinup, dtype=bool)) if spinup is not None else None
    )
    return sfc


def stake_sequences(df, months_head_pad=None):
    """`sfc` argument of the model for a stake table, one sequence per measurement
    and hydrological year. `months_head_pad`: the months padded after the
    hydrological year of the whole table, when `df` is a subset of it (see
    `calendar_months`)."""
    point_key, _ = pd.factorize(df["ID"].values)
    seq = hydro_year_sequences(
        point_key, df["YEAR"].values, df["MONTHS"].values, months_head_pad
    )
    spinup = df[SPINUP_COLUMN].values if SPINUP_COLUMN in df.columns else None
    return sequences_to_torch(seq, spinup)


def grid_sequences(df):
    """`sfc` argument of the model for a geodetic grid, one sequence per grid point
    and hydrological year.

    A grid with the spin-up months of the surface type (`spinup=True` in
    `gridded_utils.load_grid_multi_years`) flags them in `SFC_SPINUP`, and keys its
    points by `GRID_TREE` too: the windows of a glacier on outlines of different
    epochs are read from different trees, whose points must not be chained."""
    keys = ["POINT_LAT", "POINT_LON"]
    if GRID_TREE_COLUMN in df.columns:
        keys = [GRID_TREE_COLUMN] + keys
    point_key = df.groupby(keys, sort=False).ngroup().values
    seq = hydro_year_sequences(
        point_key, df["YEAR"].values, df["MONTHS"].values, GRID_PADDED_MONTHS
    )
    spinup = df[SPINUP_COLUMN].values if SPINUP_COLUMN in df.columns else None
    return sequences_to_torch(seq, spinup)


def run_month_index(run_id, month_order, spinup=None):
    """`sfc` argument of `TILikeAlbedoModel`: the dense [run x month] layout of rows
    that are not ordered in time (SFC_SPINUP_DESIGN.md section 5.5).

    A run is a sequence of consecutive months started on bare ice at the start of its
    first month: one stake measurement, or one geodetic window and grid cell, with
    its spin-up months.

    Args:
        run_id (array-like): Run of every row, any hashable values.
        month_order (array-like of int): Month of every row on a common monthly time
            axis, e.g. calendar year * 12 + month number - 1. The months of a run must
            be consecutive, each held by one row.
        spinup (array-like of bool, optional): Spin-up rows, whose balance only
            builds the state of the surface.

    Returns a dict of torch tensors: `run` (int64, per row, 0 .. n_runs - 1, in the
    order of first appearance), `month` (int64, per row, position in its run, 0 for
    the first month), `lengths` (int64, per run, number of months) and `spinup` (bool
    per row, or None).
    """
    run, _ = pd.factorize(np.asarray(run_id), sort=False)
    run = run.astype(np.int64)
    order = np.asarray(month_order, dtype=np.int64)
    assert len(order) == len(run), "run_id and month_order differ in length."
    n_runs = int(run.max()) + 1 if len(run) else 0
    first = np.full(n_runs, np.iinfo(np.int64).max)
    last = np.full(n_runs, np.iinfo(np.int64).min)
    np.minimum.at(first, run, order)
    np.maximum.at(last, run, order)
    lengths = last - first + 1 if n_runs else np.zeros(0, dtype=np.int64)
    counts = np.bincount(run, minlength=n_runs)
    month = order - first[run] if n_runs else np.zeros(0, dtype=np.int64)
    flat = run * (int(lengths.max()) if n_runs else 0) + month
    assert len(np.unique(flat)) == len(
        flat
    ), "Some rows repeat the month of another row of the same run."
    assert np.array_equal(
        counts, lengths
    ), f"{int((counts != lengths).sum())} runs have gaps in their months."
    return {
        "run": torch.from_numpy(run),
        "month": torch.from_numpy(month.astype(np.int64)),
        "lengths": torch.from_numpy(lengths.astype(np.int64)),
        "spinup": (
            torch.from_numpy(np.asarray(spinup, dtype=bool))
            if spinup is not None
            else None
        ),
    }


def stake_runs(df):
    """`sfc` argument of `TILikeAlbedoModel` for a stake table with the multi-year
    spin-up of the surface type (`_sfc5` tables, `transform_to_monthly` with
    `spinup_years`): one run per measurement `ID`, its spin-up rows from the 1st of
    October then its own months, on the axis of the calendar columns
    (`utils.hydro_year.CALENDAR_COLUMNS`), see `run_month_index`.

    `df` must hold every row of each of its measurements, which the stake batches (one
    glacier, or all the stakes) do: a run is never split. This is checked here: every
    run starts on a 1st of October with a spin-up row, its spin-up rows come before its
    own months, and it has `N_MONTHS` months of its own.
    """
    missing = [c for c in CALENDAR_COLUMNS + [SPINUP_COLUMN] if c not in df.columns]
    assert not missing, (
        f"The stake table has no {missing}: it is not a table with the multi-year "
        "spin-up of the surface type (`_sfc5`)."
    )
    spinup = df[SPINUP_COLUMN].to_numpy(dtype=bool)
    order = month_order(
        df[CALENDAR_YEAR_COLUMN].values, df[CALENDAR_MONTH_COLUMN].values
    )
    sfc = run_month_index(df["ID"].values, order, spinup)
    if len(df) == 0:
        return sfc
    run = sfc["run"].numpy()
    month = sfc["month"].numpy()
    n_runs = len(sfc["lengths"])
    first = month == 0
    assert (
        spinup[first].all()
        and (df[CALENDAR_MONTH_COLUMN].to_numpy()[first] == 10).all()
        and np.bincount(run[first], minlength=n_runs).min() == 1
    ), "Some runs do not start on a 1st of October with a spin-up row: a measurement is split."
    last_spinup = np.full(n_runs, -1)
    np.maximum.at(last_spinup, run[spinup], month[spinup])
    first_own = np.full(n_runs, np.iinfo(np.int64).max)
    np.minimum.at(first_own, run[~spinup], month[~spinup])
    own = np.bincount(run[~spinup], minlength=n_runs)
    assert (
        last_spinup + 1 == first_own
    ).all(), (
        "Some runs have no months of their own, or spin-up rows among their own months."
    )
    if "N_MONTHS" in df.columns:
        n_months = np.zeros(n_runs, dtype=np.int64)
        n_months[run] = df["N_MONTHS"].to_numpy(dtype=np.int64)
        assert (own == n_months).all(), "Some measurements miss some of their months."
    return sfc


def grid_runs(df):
    """`sfc` argument of `TILikeAlbedoModel` for a geodetic grid with the runs per window
    (`gridded_utils.load_grid_multi_years` with `sfc_spinup_years`, SFC_SPINUP_DESIGN.md
    section 7.2): one run per window (`gridded_utils.WINDOW_COLUMN`) and grid cell
    (`GRID_TREE`, `POINT_LAT`, `POINT_LON`), its spin-up rows from the 1st of October
    then the months of its window, on the axis of the calendar columns
    (`utils.hydro_year.CALENDAR_COLUMNS`), see `run_month_index`.

    `df` must be the whole grid of the glacier, as the geodetic batches are: a run is
    never split. This is checked here: every run starts on a 1st of October with a
    spin-up row, its spin-up rows come before the months of its window, it has months
    of its window, and all the runs of a window have the same months.
    """
    missing = [
        c
        for c in CALENDAR_COLUMNS + [SPINUP_COLUMN, WINDOW_COLUMN]
        if c not in df.columns
    ]
    assert not missing, (
        f"The geodetic grid has no {missing}: it is not a grid with the runs per "
        "window of TILikeAlbedoModel (`_sfc<N>`)."
    )
    keys = [WINDOW_COLUMN, GRID_TREE_COLUMN, "POINT_LAT", "POINT_LON"]
    run_id = (
        df.groupby([k for k in keys if k in df.columns], sort=False).ngroup().to_numpy()
    )
    spinup = df[SPINUP_COLUMN].to_numpy(dtype=bool)
    order = month_order(
        df[CALENDAR_YEAR_COLUMN].values, df[CALENDAR_MONTH_COLUMN].values
    )
    sfc = run_month_index(run_id, order, spinup)
    if len(df) == 0:
        return sfc
    run = sfc["run"].numpy()
    month = sfc["month"].numpy()
    n_runs = len(sfc["lengths"])
    first = month == 0
    assert (
        spinup[first].all()
        and (df[CALENDAR_MONTH_COLUMN].to_numpy()[first] == 10).all()
        and np.bincount(run[first], minlength=n_runs).min() == 1
    ), "Some runs do not start on a 1st of October with a spin-up row: a run is split."
    last_spinup = np.full(n_runs, -1)
    np.maximum.at(last_spinup, run[spinup], month[spinup])
    first_own = np.full(n_runs, np.iinfo(np.int64).max)
    np.minimum.at(first_own, run[~spinup], month[~spinup])
    assert (
        last_spinup + 1 == first_own
    ).all(), "Some runs have no months of their window, or spin-up rows among them."
    # The runs of a window cover the same months: no cell is missing a year
    start = np.full(n_runs, np.iinfo(np.int64).max)
    np.minimum.at(start, run, order)
    window = np.zeros(n_runs, dtype=np.int64)
    window[run] = df[WINDOW_COLUMN].to_numpy(dtype=np.int64)
    span = pd.DataFrame(
        {"window": window, "start": start, "length": sfc["lengths"].numpy()}
    )
    assert (
        span.groupby("window")[["start", "length"]].nunique().max().max() == 1
    ), "The runs of a window do not all cover the same months: a run is split."
    return sfc
