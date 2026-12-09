"""
This method transforms annual and seasonal data records into to monthly data records, each with
their respective months, e.g., a record for a period winter will be melted in the monthly data records consisting of
the following months: 'oct', 'nov', 'dec', 'jan', 'feb', 'mar', 'apr' (depending on the FROM and TO date).
We account for a variable period for the SMB target data, which gives more flexibility.

Date Created: 21/07/2024
"""

import pandas as pd
import numpy as np
from calendar import month_abbr
from typing import Callable, Dict, List, Optional, Tuple

from data_processing.utils.hydro_year import (
    tag_hydro_year,
    _compute_months_before_after,
    months_hydro_year,
    SPINUP_TOKEN_PREFIX,
    CALENDAR_YEAR_COLUMN,
    CALENDAR_MONTH_COLUMN,
    first_month_of_measurement,
    month_order,
    multi_year_spinup_start,
)

# Flag of the spin-up rows of the surface type, in the stake tables
# (the spin-up of `transform_to_monthly`) and the geodetic grids
# (`data_processing.gridded_utils`)
SPINUP_COLUMN = "SFC_SPINUP"

# Earliest start of a multi-year spin-up (`spinup_years` of `transform_to_monthly`):
# ERA5-Land starts in January 1950, so the first spin-up that starts on a 1st of
# October with climate is the one of 1 October 1950 (SFC_SPINUP_DESIGN.md section 7.3)
EARLIEST_SPINUP_START = (1950, 10)


def transform_to_monthly(
    df: pd.DataFrame,
    meta_data_columns: "list[str]",
    vois_climate: "list[str]",
    vois_topographical: "list[str]",
    output_fname: str,
    output_format: str,
    spinup_month_list: Optional[List[str]] = None,
    spinup_years: Optional[int] = None,
    spinup_climate: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
) -> pd.DataFrame:
    """
    Converts the DataFrame to a monthly format based on climate-related columns.

    With `spinup_month_list`, the tokens of the climate columns of `df` in time order
    (spin-up tokens, padded months, hydrological year, see
    `utils.hydro_year.spinup_tokens`), every measurement also gets the spin-up rows of
    the surface type of the TIlike model (`model.sfc_type`, `TILikeSfcModel`), whose snow cover is the
    cumulative balance since the 1st of October: the months from the 1st of October
    preceding its first month to that month. A measurement starting in its
    hydrological year (e.g. a summer balance) is padded from the 1st of October of
    that year, one starting in the months padded before it ('aug_', 'sep_') from the
    1st of October of the year before ('_oct', ..., '_jul'). The rows are flagged in
    the column `SFC_SPINUP`, have the ID and the other metadata of the measurement
    (`N_MONTHS` counts its own months only), and their climate is read from the same
    row of `df`, at the location of the stake, like its other months. They come
    after the rows of the measurements. A measurement whose spin-up precedes the
    climate data (missing values) is not padded.

    Args:
        df (pd.DataFrame): Input DataFrame with date ranges and climate-related columns + all other columns
            and data from the previous steps.
        meta_data_columns (list[str]): List of metadata columns.
        vois_climate (list[str]): List of climate variable prefixes.
        vois_topographical (list[str]): List of topographical variable prefixes.
        output_fname (str): Name of the output CSV file.
        spinup_month_list (list[str]): Add the spin-up rows of the surface type.
        spinup_years (int): Instead of `spinup_month_list`, add the multi-year
            spin-up rows of `TILikeAlbedoModel`, see `_add_multi_year_spinup`.
        spinup_climate (callable): With `spinup_years`, the climate of the spin-up
            rows, see `_add_multi_year_spinup`.

    Returns:
        pd.DataFrame: Original DataFrame (for consistency with previous implementation).
    """

    # Convert dates to datetime
    df = _convert_dates_to_datetime(df)

    # Generate monthly ranges based on the FROM and TO dates available
    df = _generate_monthly_ranges(df)

    # Add a unique ID column to the dataframe to identify columns of the same data range
    df = _add_id_column(df)

    # Explode the dataframe based on the date range
    df_exploded = _explode_dataframe(df)
    assert spinup_month_list is None or spinup_years is None, (
        "spinup_month_list (one-year spin-up) and spinup_years (multi-year spin-up) "
        "exclude each other."
    )
    spinup = spinup_month_list is not None
    if spinup:
        df_exploded = pd.concat(
            (
                df_exploded.assign(**{SPINUP_COLUMN: False}),
                _explode_dataframe(
                    df.assign(
                        MONTHS=df["MONTHS"].map(
                            lambda m: _spinup_months(m, spinup_month_list)
                        )
                    )
                )
                .dropna(subset=["MONTHS"])
                .assign(**{SPINUP_COLUMN: True}),
            ),
            ignore_index=True,
        )

    # Check that we don't have inconsistent values in MONTHS, every entry should contain a month tag
    assert all(
        [any(m2 in m for m2 in months_hydro_year) for m in df_exploded.MONTHS.unique()]
    ), "MONTHS column in exploded dataframe contains inconsistent values. This is likely because of a nan in MONTHS."

    # Get the column names for the new dataframe
    column_names = _get_column_names(meta_data_columns, vois_topographical)
    if spinup:
        column_names.append(SPINUP_COLUMN)

    # Create the final dataframe with the new exploded climate data
    result_df = _create_result_dataframe(df_exploded, column_names, vois_climate)
    if spinup:
        result_df = _drop_spinup_without_climate(result_df, vois_climate)
    if spinup_years is not None:
        result_df = _add_multi_year_spinup(
            result_df, df, spinup_years, vois_climate, spinup_climate
        )

    if output_fname is not None:
        if output_format == "csv":
            result_df.to_csv(output_fname, index=False)
        elif output_format == "parquet":
            result_df.to_parquet(output_fname, index=False)
        else:
            print("output format must be csv or parquet")
    return result_df


def _convert_dates_to_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 'FROM_DATE' and 'TO_DATE' columns to datetime format."""
    df["FROM_DATE"] = pd.to_datetime(df["FROM_DATE"], format="%Y%m%d")
    df["TO_DATE"] = pd.to_datetime(df["TO_DATE"], format="%Y%m%d")
    return df


def _round_to_start_of_month(date):
    """
    Round date to the nearest start of the month.
    If day < 15, round down to start of current month.
    If day >= 15, round up to start of next month.
    """
    if date.day < 15 and date.day > 1:
        return date - pd.offsets.MonthBegin()
    elif date.day == 1:
        return date
    else:
        return date + pd.offsets.MonthBegin()


def _generate_monthly_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Generate monthly ranges and convert to month names."""
    df["FROM_DATE_RND"] = df["FROM_DATE"].apply(_round_to_start_of_month)
    df["TO_DATE_RND"] = df["TO_DATE"].apply(_round_to_start_of_month)

    df = _compute_months_before_after(df)
    df["MONTHS"] = df.apply(tag_hydro_year, axis=1)
    df["N_MONTHS"] = df["MONTHS"].apply(len)
    df = df.drop(
        columns=[
            "FROM_DATE_RND",
            "TO_DATE_RND",
            "HY_YEAR",
            "HY_START",
            "HY_END",
            "MONTHS_BEFORE",
            "MONTHS_AFTER",
        ]
    )
    return df


def _spinup_months(months: "list[str]", month_list: "list[str]") -> "list[str]":
    """The tokens of `month_list` from the 1st of October preceding the first month of
    `months`, a measurement, to that month: 'oct' for a month of the hydrological
    year, '_oct' (the year before) for a month padded before it."""
    first = months[0]
    start = "oct" if first in months_hydro_year else SPINUP_TOKEN_PREFIX + "oct"
    if start not in month_list:
        # No month padded before the hydrological year: no spin-up token
        assert first in months_hydro_year, f"No spin-up tokens before {first}."
    return month_list[month_list.index(start) : month_list.index(first)]


def _drop_spinup_without_climate(df: pd.DataFrame, vois_climate: "list[str]"):
    """`df` without the spin-up rows of the measurements whose spin-up has a month
    without climate data, see `get_climate_data._process_climate_data`."""
    missing = df[SPINUP_COLUMN].astype(bool) & df[vois_climate].isna().all(axis=1)
    if not missing.any():
        return df
    ids = df.ID[missing].unique()
    print(
        f"Surface type: {len(ids)} measurements are not padded, their spin-up "
        "precedes the climate data."
    )
    return df[~(df[SPINUP_COLUMN].astype(bool) & df.ID.isin(ids))].reset_index(
        drop=True
    )


def _add_multi_year_spinup(
    result_df: pd.DataFrame,
    df: pd.DataFrame,
    spinup_years: int,
    vois_climate: "list[str]",
    spinup_climate: Callable[[pd.DataFrame], pd.DataFrame],
    earliest_start=EARLIEST_SPINUP_START,
) -> pd.DataFrame:
    """The monthly rows `result_df` of the measurements `df` (one row each, with `ID`,
    `YEAR` and the list of month tokens `MONTHS`) with the spin-up rows of
    `TILikeAlbedoModel` (SFC_SPINUP_DESIGN.md sections 7.1 and 7.3):

    - every row gets its calendar year and month number, `CALENDAR_YEAR` and
      `CALENDAR_MONTH` (`utils.hydro_year.CALENDAR_COLUMNS`), which the month tokens
      cannot give for the spin-up rows;
    - every measurement gets the spin-up rows of the months from the 1st of October
      at or before its first month (which can be padded before its hydrological
      year), `spinup_years` years earlier, to the month before its first month: 60
      to 71 rows, so that its first month is the 61st to the 72nd of its run. They are
      flagged in `SFC_SPINUP` (its own rows are not), have the ID and the other
      metadata of the measurement (`N_MONTHS` counts its own months only), its
      topography, and the climate of its location given by `spinup_climate`. Their
      month token is the spin-up token '_m' of their month, whatever their year;
    - a measurement whose spin-up would start before `earliest_start` (calendar year,
      month: 1 October 1950, ERA5-Land starts in January 1950), i.e. whose first
      month is before October 1955 with 5 years, is dropped, as is a measurement with
      a spin-up month without climate (any variable missing). Both are counted in a
      printed message. This replaces `_drop_spinup_without_climate` of the one-year
      spin-up.

    `spinup_climate(rows)` gets the spin-up rows (`POINT_LAT`, `POINT_LON`,
    `CALENDAR_YEAR`, `CALENDAR_MONTH`, ...) and returns their `vois_climate` columns,
    aligned with them (`get_climate_data.monthly_climate_of_rows`).

    The rows of the measurements keep their values and their order, and come first;
    the spin-up rows follow, measurement by measurement in time order.
    """
    assert (
        isinstance(spinup_years, int) and spinup_years > 0
    ), f"spinup_years must be a positive integer, got {spinup_years}."
    assert spinup_climate is not None, "spinup_years needs spinup_climate."
    assert "ID" in result_df.columns, "The multi-year spin-up needs the ID column."
    # First month and start of the spin-up of every measurement
    first_year, first_month = first_month_of_measurement(
        df["YEAR"].values, df["MONTHS"].str[0].values
    )
    first = pd.Series(month_order(first_year, first_month), index=df["ID"].values)
    start = pd.Series(
        multi_year_spinup_start(first_year, first_month, spinup_years),
        index=df["ID"].values,
    )

    # Calendar month of the rows of the measurements: consecutive from the first one
    position = result_df.groupby("ID", sort=False).cumcount().to_numpy()
    order = first.loc[result_df["ID"].values].to_numpy() + position
    result_df = result_df.assign(
        **{
            SPINUP_COLUMN: False,
            CALENDAR_YEAR_COLUMN: order // 12,
            CALENDAR_MONTH_COLUMN: order % 12 + 1,
        }
    )

    # Spin-up that would start before the climate data
    too_early = start < month_order(*earliest_start)
    if too_early.any():
        print(
            f"Surface type: {int(too_early.sum())} measurements dropped, their "
            f"{spinup_years}-year spin-up would start before "
            f"{earliest_start[0]}-{earliest_start[1]:02d}."
        )
    ids = first.index[~too_early.to_numpy()]
    result_df = result_df[result_df["ID"].isin(ids)].reset_index(drop=True)

    # The spin-up rows: the first row of each measurement, repeated
    first_rows = result_df.drop_duplicates("ID")
    n_spinup = (
        first.loc[first_rows["ID"].values] - start.loc[first_rows["ID"].values]
    ).to_numpy()
    spin = first_rows.loc[first_rows.index.repeat(n_spinup)].reset_index(drop=True)
    offset = spin.groupby("ID", sort=False).cumcount().to_numpy()
    order = start.loc[spin["ID"].values].to_numpy() + offset
    names = [m.lower() for m in month_abbr]
    spin = spin.assign(
        **{
            SPINUP_COLUMN: True,
            CALENDAR_YEAR_COLUMN: order // 12,
            CALENDAR_MONTH_COLUMN: order % 12 + 1,
            "MONTHS": [SPINUP_TOKEN_PREFIX + names[m] for m in order % 12 + 1],
        }
    )
    climate = spinup_climate(spin)
    assert len(climate) == len(spin), "spinup_climate changed the number of rows."
    spin[vois_climate] = climate[vois_climate].to_numpy()

    # Spin-up months without climate
    missing = spin[vois_climate].isna().any(axis=1)
    if missing.any():
        dropped = spin.loc[missing, "ID"].unique()
        print(
            f"Surface type: {len(dropped)} measurements dropped, their spin-up has "
            "months without climate data."
        )
        result_df = result_df[~result_df["ID"].isin(dropped)]
        spin = spin[~spin["ID"].isin(dropped)]
    return pd.concat([result_df, spin], ignore_index=True)


def _add_id_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add an ID column to keep track of records when melted."""
    df["ID"] = np.arange(len(df))
    return df


def _explode_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Explode the DataFrame based on the 'MONTHS' column."""
    df_exploded = df.explode("MONTHS")
    return df_exploded.reset_index(drop=True)


def _get_column_names(
    meta_data_columns: "list[str]", vois_topographical: "list[str]"
) -> "list[str]":
    """Get the list of column names to keep in the final DataFrame."""
    column_names = [
        "YEAR",
        "POINT_LON",
        "POINT_LAT",
        "POINT_BALANCE",
        "ALTITUDE_CLIMATE",
        "ELEVATION_DIFFERENCE",
        "POINT_ELEVATION",
    ]
    column_names.extend(meta_data_columns)
    column_names.extend(vois_topographical)
    return list(set(column_names))  # Delete duplicate column names


def _get_climate_values(
    row: pd.Series, vois_climate: "list[str]", column_names: "list[str]"
) -> np.ndarray:
    """Get climate values for a specific row and month."""

    cols = [f'{voi}_{row["MONTHS"]}' for voi in vois_climate]

    all_cols = column_names + cols
    return row[all_cols].values


def _create_result_dataframe(
    df_exploded: pd.DataFrame,
    column_names: "list[str]",
    vois_climate: "list[str]",
    chunk_size=10000,
) -> pd.DataFrame:
    """Create the final result DataFrame."""
    apply_func = lambda row: _get_climate_values(row, vois_climate, column_names)
    if chunk_size > 0:
        # Split call to apply in chunks
        # This is useful when working with large dataframes to avoid having OOM errors
        climate_records = []
        for start in range(0, df_exploded.shape[0], chunk_size):
            chunk = df_exploded.iloc[start : start + chunk_size]
            chunk_records = chunk.apply(apply_func, axis=1).tolist()
            climate_records.extend(chunk_records)
    else:
        climate_records = df_exploded.apply(apply_func, axis=1).tolist()
    final_column_names = column_names + vois_climate
    return pd.DataFrame(climate_records, columns=final_column_names)
