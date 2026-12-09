import numpy as np
import pandas as pd
from calendar import month_abbr
from typing import Union, Callable, Dict, List, Optional, Tuple

months_hydro_year = [
    month.lower() for month in month_abbr[10:] + month_abbr[1:10]
]  # Standard hydro year (oct..sep)

# Months of the spin-up of the surface type that precede the months padded before the
# hydrological year (`months_tail_pad`): the months of the previous hydrological year,
# from its 1st of October, tagged with a leading underscore ('_oct', ..., '_jul' before
# 'aug_'). The token '_m' of a row of YEAR is month m of the hydrological year
# YEAR - 1. They only appear in the stake tables built with the spin-up of the surface
# type, see the spin-up of `transform_to_monthly`. In the tables with the multi-year
# spin-up (`_sfc5`), every spin-up row has the token '_m' of its month whatever its
# year: there the token only gives the month, and the calendar columns
# (`CALENDAR_COLUMNS`) the date.
SPINUP_TOKEN_PREFIX = "_"


def is_spinup_token(token: str) -> bool:
    return token.startswith(SPINUP_TOKEN_PREFIX)


def spinup_tokens(months_tail_pad: List[str]) -> List[str]:
    """The spin-up tokens from the 1st of October of the previous hydrological year
    to the first of the `months_tail_pad`, none without padding before the
    hydrological year."""
    if not months_tail_pad:
        return []
    first = months_hydro_year.index(months_tail_pad[0].strip("_"))
    return [SPINUP_TOKEN_PREFIX + m for m in months_hydro_year[:first]]


def split_padded_tokens(tokens, whole_table=True) -> Tuple[List[str], List[str]]:
    """The months padded after and before the hydrological year among the month
    tokens of a stake table, `(months_head_pad, months_tail_pad)` in time order.

    Both are written 'm_', so they are told apart by their position in the table:
    the padding after the hydrological year is the unbroken run of tokens from
    'oct_' ('oct_', 'nov_', ...), the one before it the unbroken run ending at 'sep_'
    (..., 'aug_', 'sep_'). The two runs cannot overlap since a table pads 12 months
    at most (`_compute_head_tail_pads_from_df`), but all 12 tokens leave the split
    undetermined. The spin-up tokens of the surface type ('_m') are ignored.

    With `whole_table`, the tokens are those of a whole table, whose run before the
    hydrological year must end at 'sep_'; otherwise they may be those of some rows
    only, the padded tokens outside the run from 'oct_' being before it.
    """
    order = [m + "_" for m in months_hydro_year]
    padded = {t for t in tokens if t.endswith("_") and not is_spinup_token(t)}
    unknown = padded - set(order)
    assert not unknown, f"Unknown month tokens {sorted(unknown)}."
    if len(padded) == len(order):
        raise ValueError(
            "Every month is padded in this table: the months padded before and "
            "after the hydrological year cannot be told apart."
        )
    head = []
    for t in order:
        if t not in padded:
            break
        head.append(t)
    tail = [t for t in order if t in padded and t not in head]
    if whole_table and tail != order[len(order) - len(tail) :]:
        raise ValueError(
            f"The months padded before the hydrological year {tail} do not end at "
            "'sep_' without a gap."
        )
    return head, tail


def stake_calendar_months(years, months, months_head_pad=None):
    """Calendar year and month number (1-12) of the rows of a stake table from their
    `YEAR` (hydrological year) and `MONTHS` token:

    - 'oct', 'nov', 'dec': YEAR - 1; 'jan' to 'sep': YEAR;
    - a month padded before the hydrological year ('aug_', ...): YEAR - 1;
    - a month padded after it: 'oct_' to 'dec_' in YEAR, 'jan_', ... in YEAR + 1;
    - a spin-up token of the surface type '_m': month m of the hydrological year
      YEAR - 1 (`spinup_tokens`).

    The geodetic grids, in calendar years ('jan' to 'sep' then 'oct_' to 'dec_' of
    YEAR), follow the same rule. `months_head_pad` are the months padded after the
    hydrological year, by default those of `split_padded_tokens(months)`; give the
    ones of the whole table for a subset of it: a subset without 'oct_' would date
    its other months padded after the hydrological year as if they were before it.

    Returns two np.ndarray of int64.
    """
    # The string operations run on the distinct tokens only (a few tens) and are
    # broadcast to the rows: on a geodetic grid of ~10^6 rows, doing them row by row
    # took ~0.5 s, at every step of the surface type (`dataloader.surface_type`)
    codes, tokens = pd.factorize(np.asarray(months, dtype=object))
    assert (codes >= 0).all(), "Missing month tokens."
    tokens = pd.Series(tokens, dtype="object")
    if months_head_pad is None:
        months_head_pad, _ = split_padded_tokens(tokens, whole_table=False)
    names = [m.lower() for m in month_abbr]
    number = tokens.str.strip("_").map(
        lambda m: names.index(m) if m in names[1:] else np.nan
    )
    assert (
        not number.isna().any()
    ), f"Unknown months: {sorted(set(tokens[number.isna()]))}."
    number = number.to_numpy(dtype=np.int64)[codes]
    years = np.asarray(years, dtype=np.int64)
    autumn = number >= 10
    spinup = tokens.str.startswith(SPINUP_TOKEN_PREFIX).to_numpy()[codes]
    padded = tokens.str.endswith("_").to_numpy()[codes] & ~spinup
    head = padded & tokens.isin(list(months_head_pad)).to_numpy()[codes]
    tail = padded & ~head
    core = ~padded & ~spinup
    cal_year = np.select(
        [core, tail, head, spinup],
        [years - autumn, years - 1, years + ~autumn, years - 1 - autumn],
    )
    return cal_year, number


# Calendar columns of the stake tables with the multi-year spin-up of the surface type
# (`_sfc5` tables, `spinup_years` of `transform_to_monthly`, SFC_SPINUP_DESIGN.md
# section 7.1): the calendar year and the month number (1-12) of every row. The month
# tokens cannot date those spin-up rows ('_m' only means the hydrological year YEAR -
# 1), so in these tables the calendar columns are the reference, see
# `table_calendar_months`. The older tables (`_sfc`, plain) do not have them.
CALENDAR_YEAR_COLUMN = "CALENDAR_YEAR"
CALENDAR_MONTH_COLUMN = "CALENDAR_MONTH"
CALENDAR_COLUMNS = [CALENDAR_YEAR_COLUMN, CALENDAR_MONTH_COLUMN]


def table_calendar_months(df, months_head_pad=None):
    """Calendar year and month number (1-12) of the rows of a stake table `df`: its
    calendar columns (`CALENDAR_COLUMNS`) when it has them, else
    `stake_calendar_months` of its `YEAR` and `MONTHS`. Returns two np.ndarray of
    int64."""
    if all(c in df.columns for c in CALENDAR_COLUMNS):
        return (
            df[CALENDAR_YEAR_COLUMN].to_numpy(dtype=np.int64),
            df[CALENDAR_MONTH_COLUMN].to_numpy(dtype=np.int64),
        )
    return stake_calendar_months(
        df["YEAR"].values, df["MONTHS"].values, months_head_pad
    )


def first_month_of_measurement(years, first_tokens):
    """Calendar year and month number (1-12) of the first month of measurements, from
    their `YEAR` (hydrological year) and the first token of their `MONTHS` (a month of
    the hydrological year, or one padded before it, e.g. 'aug_'). The first month of a
    measurement is never padded after the hydrological year. Returns two np.ndarray
    of int64."""
    tokens = pd.Series(np.asarray(first_tokens, dtype=object))
    assert not tokens.map(
        is_spinup_token
    ).any(), "A measurement starts on a spin-up token."
    names = [m.lower() for m in month_abbr]
    number = tokens.str.strip("_").map(names.index).to_numpy(dtype=np.int64)
    padded = tokens.str.endswith("_").to_numpy()
    years = np.asarray(years, dtype=np.int64)
    # Padded before the hydrological year: YEAR - 1; in it: 'oct'-'dec' in YEAR - 1
    cal_year = np.where(padded | (number >= 10), years - 1, years)
    return cal_year, number


def month_order(cal_year, month):
    """Months on a common monthly axis, calendar year * 12 + month number - 1."""
    return (
        np.asarray(cal_year, dtype=np.int64) * 12
        + np.asarray(month, dtype=np.int64)
        - 1
    )


def multi_year_spinup_start(cal_year, month, spinup_years):
    """Start of the spin-up from bare ice of runs whose first month is (`cal_year`,
    `month`): the 1st of October at or before that month, `spinup_years` years
    earlier (SFC_SPINUP_DESIGN.md section 7.1). Returns the start as `month_order`,
    np.ndarray of int64."""
    cal_year = np.asarray(cal_year, dtype=np.int64)
    month = np.asarray(month, dtype=np.int64)
    october = np.where(month >= 10, cal_year, cal_year - 1)
    return month_order(october - spinup_years, 10)


# ---------------- Flexible month mapping ----------------


def hydro_year_bounds(hy):
    """Return start and end timestamps of hydrological year hy."""
    start = pd.Timestamp(year=hy - 1, month=10, day=1)
    end = pd.Timestamp(year=hy, month=9, day=30)
    return start, end


def overlap_days(a_start, a_end, b_start, b_end):
    """Inclusive overlap in days between two date intervals."""
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    if start > end:
        return 0
    return (end - start).days + 1


def assign_hydro_year(row):
    """
    Assign a single hydrological year to a time interval defined by FROM_DATE and TO_DATE.

    A hydrological year `hy` runs from October 1st of year (hy-1) to September 30th
    of year hy (e.g., hydrological year 2023 spans Oct 1 2022 to Sep 30 2023).

    Parameters
    ----------
    row : pd.Series
        A DataFrame row containing:
        - FROM_DATE : pd.Timestamp – start of the interval (inclusive)
        - TO_DATE   : pd.Timestamp – end of the interval (inclusive)

    Returns
    -------
    int or pd.NA
        The assigned hydrological year, or pd.NA if the input is invalid.

    Notes
    -----
    Selection follows three rules applied in order:

    1. **Exactly one fully covered year** – if the interval fully contains exactly
       one hydrological year (FROM_DATE <= hy_start and TO_DATE >= hy_end),
       that year is returned.
    2. **Multiple fully covered years** – if the interval spans several full
       hydrological years, the earliest one is returned.
    3. **No fully covered year** – if no hydrological year is fully contained,
       the year with the greatest day overlap with the interval is returned.
       In case of a tie, the earliest tied year is chosen.

    Invalid inputs (missing dates or TO_DATE < FROM_DATE) return pd.NA.

    Examples
    --------
    # Interval spanning two full hydrological years -> earliest fully covered is returned
    >>> row = pd.Series({"FROM_DATE": pd.Timestamp("2022-11-01"),
    ...                  "TO_DATE":   pd.Timestamp("2025-02-28")})
    >>> assign_hydro_year(row)
    2024

    # Partial overlap only -> hydrological year with most overlap days is returned
    >>> row = pd.Series({"FROM_DATE": pd.Timestamp("2023-07-01"),
    ...                  "TO_DATE":   pd.Timestamp("2023-11-30")})
    >>> assign_hydro_year(row)
    2023
    """

    from_date = row["FROM_DATE"]
    to_date = row["TO_DATE"]

    if pd.isna(from_date) or pd.isna(to_date):
        return pd.NA
    if to_date < from_date:
        return pd.NA

    # Candidate hydro years to inspect.
    # Wide enough to capture:
    # - fully covered hydro year
    # - nearest hydro year for partial overlap cases
    min_hy = from_date.year
    max_hy = to_date.year

    covered_hys = []
    overlaps = {}

    for hy in range(min_hy, max_hy + 1):
        hy_start, hy_end = hydro_year_bounds(hy)

        # Rule 1/2: fully covered hydro years
        if from_date <= hy_start and to_date >= hy_end:
            covered_hys.append(hy)

        # Rule 3: overlap amount
        overlaps[hy] = overlap_days(from_date, to_date, hy_start, hy_end)

    # Rule 1: exactly one fully covered hydro year
    if len(covered_hys) == 1:
        return covered_hys[0]

    # Rule 2: more than one fully covered hydro year -> take the first one
    if len(covered_hys) > 1:
        return min(covered_hys)

    # Rule 3: no fully covered hydro year -> take the hydro year with maximum overlap
    # In case of tie, min(...) picks the first hydro year
    max_overlap = max(overlaps.values())
    best_hys = [hy for hy, days in overlaps.items() if days == max_overlap]
    return min(best_hys)


def count_touched_months(start, end):
    """Number of calendar months touched by [start, end], inclusive."""
    if pd.isna(start) or pd.isna(end) or end < start:
        return 0
    return (end.year - start.year) * 12 + (end.month - start.month)


def months_before(row):
    # Extra interval before hydrological year
    extra_start = row["FROM_DATE"]
    extra_end = row["HY_START"]
    if extra_start < extra_end:
        # If this extends before the beginning of the hydrological year
        if extra_start.day < 15 and extra_start.day > 1:
            # If FROM_DATE is between the 2nd and the 14th of the month
            # Then we round to the beginning of the current month
            extra_start = extra_start - pd.offsets.MonthBegin()
            # Note: no need to shift the 1st since it is already the correct date
        elif extra_start.day >= 15:
            # If FROM_DATE is between the 15th and the end of the month
            # Then we round to the beginning of the next month
            extra_start = extra_start + pd.offsets.MonthBegin()
    tmp = count_touched_months(extra_start, extra_end)
    return tmp


def months_after(row):
    # Extra interval after hydrological year
    extra_start = row["HY_END"]
    extra_end = row["TO_DATE"]
    if extra_start < extra_end:
        # If this extends after the end of the hydrological year
        offset_two_months = extra_end.day < 15 and extra_end.day > 1
        extra_end = (
            extra_end - pd.offsets.MonthBegin()
        )  # Always shift at least to the beginning of the current month
        if offset_two_months:
            # If the original end date is between the 2nd and the 14th of the month
            # Then discard that month by rounding to the beginning of the month even before
            extra_end = extra_end - pd.offsets.MonthBegin()
    return count_touched_months(extra_start, extra_end)


def _compute_months_before_after(df):
    """
    Padding is always determined the following way:
        1. Determine the hydrological year associated to each measurement.
        2. Compute the number of required padded months before and after the hydrological year.
        3. Build the padded months given these numbers by using the hydrological cycle months through `months_hydro_year`.
    """
    df = df.copy()
    # Determine hydrological year
    df["HY_YEAR"] = df.apply(assign_hydro_year, axis=1)
    # Hydrological year bounds
    df["HY_START"] = pd.to_datetime((df["HY_YEAR"] - 1).astype(str) + "-10-01")
    df["HY_END"] = pd.to_datetime((df["HY_YEAR"]).astype(str) + "-09-30")
    # Determine padding needed for each row
    df["MONTHS_BEFORE"] = df.apply(months_before, axis=1)
    df["MONTHS_AFTER"] = df.apply(months_after, axis=1)
    return df


def tag_hydro_year(row):
    """
    Tag month tokens to disambiguate padding around the Oct→Sep hydrological core.
    Padded months are determined based on columns MONTHS_BEFORE and MONTHS_AFTER.
    These padded months before, resp. after, the hydrological year are tagged as .../'aug_'/'sep_', resp. 'oct_'/'nov_'/...
    """
    tagged = []
    if row["MONTHS_BEFORE"] > 0:
        tagged = tagged + [m + "_" for m in months_hydro_year[-row["MONTHS_BEFORE"] :]]
    start = max(row["HY_START"], row["FROM_DATE_RND"])
    end = min(row["HY_END"], row["TO_DATE_RND"])
    months_within_hydro_year = (
        pd.date_range(
            start=start,
            end=end,
            freq="MS",
            inclusive="left",
        )
        .strftime("%b")
        .str.lower()
        .tolist()
    )
    tagged = tagged + months_within_hydro_year
    if row["MONTHS_AFTER"] > 0:
        tagged = tagged + [m + "_" for m in months_hydro_year[: row["MONTHS_AFTER"]]]
    return tagged


def _compute_head_tail_pads_from_df(df):
    """
    Compute the required padding for a dataframe by determining the padding necessary for each of the entries and taking the largest padding over all of them.
    """
    df = df.astype({"FROM_DATE": str, "TO_DATE": str})
    df["FROM_DATE"] = pd.to_datetime(df["FROM_DATE"])
    df["TO_DATE"] = pd.to_datetime(df["TO_DATE"])
    df = _compute_months_before_after(df)

    assert (
        df.MONTHS_BEFORE.max() + df.MONTHS_AFTER.max() <= 12
    ), "Impossible to pad with less than 12 months. Please review the raw data and filter out entries with a too large time window."

    fromDateMin = 10 - df.MONTHS_BEFORE.max()
    assert (
        fromDateMin > 0
    ), "The padding before the hydrological year cannot go beyond the month of january."
    toDateMax = 9 + df.MONTHS_AFTER.max()
    month_abbr_from_zero = month_abbr[1:]
    months_tail_pad = (
        [month_abbr_from_zero[i - 1].lower() + "_" for i in range(fromDateMin, 10)]
        if fromDateMin <= 9
        else []
    )
    months_head_pad = (
        [
            month_abbr_from_zero[(i - 1) % 12].lower() + "_"
            for i in range(10, toDateMax + 1)
        ]
        if toDateMax >= 10
        else []
    )
    return months_head_pad, months_tail_pad


def _rebuild_month_index(months_head_pad, months_tail_pad) -> None:
    """
    Recompute month list and index mappings given current tail/head pads.
    """
    month_list = _make_month_abbr_hydr(
        months_tail_pad, months_head_pad
    )  # returns ordered list of tokens

    month_pos = {m: i + 1 for i, m in enumerate(month_list)}

    return month_list, month_pos


def _make_month_abbr_hydr(
    months_tail_pad: List[str],
    months_head_pad: List[str],
) -> List[str]:
    """
    Create a flexible hydrological month token list depending on tail/head padding.

    Returns
    -------
    list[str] : ordered tokens, e.g.
        ['aug_', 'sep_', 'oct','nov','dec','jan','feb','mar','apr','may','jun','jul','aug','sep','oct_']
    """

    full = months_tail_pad + months_hydro_year + months_head_pad
    return full


def build_head_tail_pads_from_monthly_df(data):
    """`(months_head_pad, months_tail_pad)` of a monthly stake table, see
    `split_padded_tokens`."""
    assert (
        "MONTHS" in data.keys()
    ), "The dataframe must be in monthly format but the provided dataframe has no 'MONTHS' field."
    return split_padded_tokens(data.MONTHS.unique())
