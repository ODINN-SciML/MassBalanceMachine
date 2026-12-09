"""
Stake measurements of an RGI region combined from several sources.

The sources are combined at the level of the point measurements, before any feature is
computed: the points of every source are put in the format of the WGMS point table,
assigned to their RGI glacier, filtered, de-duplicated, and the topographical and climate
features are then computed once for all of them by the WGMS pipeline. All the stakes of
the monthly table therefore share the same feature definitions, whatever their source.
"""

import os
import numpy as np
import pandas as pd

from data_processing.product_utils import get_data_path
from data_processing.Product import Product
from data_processing.utils import get_rgi
from data_processing.wgms import load_processed_wgms
import data_preprocessing.wgms
import data_preprocessing.nve
import data_preprocessing.iceland
import data_preprocessing.glacioclim

# Source name: RGI regions it covers (None for all)
STAKE_SOURCES = {
    "wgms": None,
    "nve": [8],
    "iceland": [6],
    "glacioclim": [11, 15],
}
DEFAULT_STAKE_SOURCES = ["wgms"]

POINT_COLUMNS = [
    "YEAR",
    "FROM_DATE",
    "TO_DATE",
    "POINT_LAT",
    "POINT_LON",
    "POINT_ELEVATION",
    "POINT_BALANCE",
    "PERIOD",
    "RGIId",
    "FROM_DATE_DT",
    "TO_DATE_DT",
    "MONTH_DIFF",
]


def combined_stakes_folder(rgi_region):
    return os.path.join(get_data_path(), "stakes", "combined", f"region_{rgi_region}")


def combined_monthly_path(rgi_region, sources, spinup=False, spinup_years=None):
    suffix = f"_v{data_preprocessing.wgms.STAKE_TABLE_VERSION}" + (
        data_preprocessing.wgms.spinup_suffix(spinup, spinup_years)
    )
    return os.path.join(
        combined_stakes_folder(rgi_region), "+".join(sources) + suffix + ".csv"
    )


def combined_points_path(rgi_region, sources):
    return os.path.join(
        combined_stakes_folder(rgi_region), "+".join(sources) + "_points.csv"
    )


def load_points(source, rgi_region):
    """The stake measurements of `source` in `rgi_region`, assigned to their RGI glacier
    and filtered with `data_preprocessing.wgms.filter_points`."""
    regions = STAKE_SOURCES.get(source, [])
    assert (
        regions is None or rgi_region in regions
    ), f"Stake source {source} is unknown or does not cover RGI region {rgi_region}."
    if source == "wgms":
        points = data_preprocessing.wgms.prepare_points(
            load_processed_wgms(rgi_region=rgi_region), rgi_region
        )
    elif source == "nve":
        points = data_preprocessing.nve.load_points()
        points = get_rgi(data=points, region=rgi_region)
        points = data_preprocessing.wgms.filter_points(points)
    elif source == "glacioclim":
        points = data_preprocessing.glacioclim.load_points(rgi_region)
        points = get_rgi(data=points, region=rgi_region)
        points = data_preprocessing.wgms.filter_points(points)
    elif source == "iceland":
        # Already assigned to the RGI glaciers of region 06 by the Iceland pipeline
        points = data_preprocessing.wgms.filter_points(
            data_preprocessing.iceland.raw_data()
        )
    # Dates as YYYYMMDD strings, as in the WGMS table
    points = points.astype({"FROM_DATE": str, "TO_DATE": str})
    return points[POINT_COLUMNS].assign(SOURCE=source).reset_index(drop=True)


def drop_duplicate_measurements(
    points, max_days=10, max_distance=100, max_balance_diff=0.05
):
    """Drop the measurements reported by several sources: same glacier and period, start
    and end dates within `max_days` days and positions within `max_distance` m. The
    measurement of the source listed first in `points.SOURCE` is kept, even when the
    balances differ (a source may hold a revised value), and the number of duplicates
    whose balances differ by more than `max_balance_diff` m w.e. is printed."""
    sources = list(dict.fromkeys(points.SOURCE))
    points = points.reset_index(drop=True)
    duplicates = []
    for i, source in enumerate(sources[1:], start=1):
        kept = points[points.SOURCE.isin(sources[:i])].drop(index=duplicates)
        candidates = points[points.SOURCE == source].reset_index()
        pairs = candidates.merge(
            kept, on=["RGIId", "PERIOD", "YEAR"], suffixes=("", "_kept")
        )
        distance = np.hypot(
            (pairs.POINT_LAT - pairs.POINT_LAT_kept) * 111e3,
            (pairs.POINT_LON - pairs.POINT_LON_kept)
            * 111e3
            * np.cos(np.radians(pairs.POINT_LAT)),
        )
        is_duplicate = (
            ((pairs.FROM_DATE_DT - pairs.FROM_DATE_DT_kept).abs().dt.days <= max_days)
            & ((pairs.TO_DATE_DT - pairs.TO_DATE_DT_kept).abs().dt.days <= max_days)
            & (distance <= max_distance)
        )
        found = pairs.loc[is_duplicate, "index"].unique().tolist()
        conflicting = pairs.loc[
            is_duplicate
            & (
                (pairs.POINT_BALANCE - pairs.POINT_BALANCE_kept).abs()
                > max_balance_diff
            ),
            "index",
        ].nunique()
        print(
            f"{source}: {len(found)} of {len(candidates)} measurements already provided by {sources[:i]}, "
            f"{conflicting} of them with a balance differing by more than {max_balance_diff} m w.e."
        )
        duplicates += found
    return points.drop(index=duplicates).reset_index(drop=True)


def drop_identical_measurements(points):
    """Drop the copies of the measurements listed several times by the same source,
    identical in every field (e.g. a WGMS stake reported under several glaciers): for
    the model, they are the same sample counted several times."""
    columns = [c for c in POINT_COLUMNS if c not in ["YEAR", "MONTH_DIFF"]]
    copies = points.duplicated(subset=columns + ["SOURCE"])
    for source, n in points[copies].SOURCE.value_counts().items():
        print(f"{source}: {n} copies of identical measurements dropped")
    return points[~copies].reset_index(drop=True)


def combine_points(rgi_region, sources):
    """The stake measurements of `rgi_region` from all `sources`, without duplicates."""
    points = pd.concat(
        [load_points(source, rgi_region) for source in sources], ignore_index=True
    )
    return drop_duplicate_measurements(drop_identical_measurements(points))


def load_monthly_data(
    rgi_region, sources=None, cfg=None, spinup=False, spinup_years=None
):
    """The monthly stake table of an RGI region combining the stake measurements of
    `sources` (default `DEFAULT_STAKE_SOURCES`), built on first use and read from the data
    tree afterwards. With WGMS alone, it is the table of
    `data_preprocessing.wgms.load_monthly_data`. The combined point table, with the
    source of each measurement in the column SOURCE, is written next to the monthly
    table. `cfg` defaults to `data_preprocessing.wgms.default_monthly_config()`. With
    `spinup`, the table (one of its own) has the spin-up rows of the surface type, see
    `data_processing.transform_to_monthly.transform_to_monthly`. With `spinup_years`,
    the table (`_sfc<N>`, of its own) has the multi-year spin-up rows of
    `TILikeAlbedoModel` and the calendar columns; the combined point table is then
    only written when missing (it is the same for every table of the sources), and
    a message tells if it differs from the points the table is built from."""
    sources = list(sources or DEFAULT_STAKE_SOURCES)
    assert len(set(sources)) == len(sources), f"Stake sources repeated: {sources}"
    if sources == ["wgms"]:
        return data_preprocessing.wgms.load_monthly_data(
            rgi_region, cfg, spinup, spinup_years
        )

    assert isinstance(
        rgi_region, int
    ), "Stake sources can only be combined for a single RGI region at a time."
    path = combined_monthly_path(rgi_region, sources, spinup, spinup_years)
    product = Product(path)
    if not product.is_up_to_date():
        points = combine_points(rgi_region, sources)
        points_path = combined_points_path(rgi_region, sources)
        if spinup_years is None:
            points.to_csv(points_path, index=False)
        elif not os.path.exists(points_path):
            points.to_csv(points_path, index=False)
        else:
            with open(points_path) as f:
                if f.read() != points.to_csv(index=False):
                    print(
                        f"Warning: the combined points {points_path} differ from the "
                        "points the table is built from; the file is left unchanged."
                    )
        print(
            "Stake measurements per source:",
            points.SOURCE.value_counts().to_dict(),
        )
        data_preprocessing.wgms.points_to_monthly(
            points.drop(columns=["SOURCE"]),
            data_preprocessing.wgms.default_monthly_config() if cfg is None else cfg,
            rgi_region,
            path,
            spinup=spinup,
            spinup_years=spinup_years,
        )
        product.gen_chk()
    return pd.read_csv(path)
