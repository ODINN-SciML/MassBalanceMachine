import os, sys
import glob
import pandas as pd
import geopandas as gpd

from data_processing.Dataset import Dataset
from data_processing.utils import get_rgi
from data_processing.wgms import wgms_folder, load_processed_wgms
from data_processing.Product import Product
import config
from data_processing.glacier_utils import get_region_name
from data_processing.potential_radiation import PCSR_COLUMN, pcsr_of_stakes

# Version of the content of the monthly stake tables, part of their file name (here,
# in `data_preprocessing.stakes` and `data_preprocessing.iceland`): `Product` only
# checks that a file exists, so a table built before a change of its columns would
# otherwise be read as it is. 2: `pcsr`.
STAKE_TABLE_VERSION = 2


def processed_stakes_folder():
    return os.path.join(wgms_folder(), "processed")


def spinup_suffix(spinup=False, spinup_years=None):
    """Suffix of the file name of a monthly stake table: '_sfc' with the one-year
    spin-up of the surface type (`spinup`), '_sfc<N>' with the `spinup_years`-year
    spin-up of `TILikeAlbedoModel` (e.g. '_sfc5'), '' without spin-up."""
    assert not (spinup and spinup_years is not None), (
        "spinup (one-year spin-up) and spinup_years (multi-year spin-up) exclude each "
        "other."
    )
    if spinup_years is not None:
        return f"_sfc{int(spinup_years)}"
    return "_sfc" if spinup else ""


def processed_features_stakes_path(rgi_region, spinup=False, spinup_years=None):
    """The monthly stake table of `rgi_region`, and with `spinup` the one with the
    spin-up rows of the surface type (see `transform_to_monthly`), with
    `spinup_years` the one with the multi-year spin-up rows of `TILikeAlbedoModel`
    (`_sfc5` for 5 years)."""
    suffix = f"_v{STAKE_TABLE_VERSION}" + spinup_suffix(spinup, spinup_years)
    if rgi_region is None:
        return os.path.join(processed_stakes_folder(), f"all{suffix}.csv")
    else:
        assert isinstance(rgi_region, int)
        return os.path.join(
            processed_stakes_folder(), f"region_{rgi_region}{suffix}.csv"
        )


def default_monthly_config():
    """Configuration the WGMS monthly stake table is built with, that of the WGMS
    sources of the training and evaluation scripts."""
    return config.Config(
        metaData=[
            "RGIId",
            "ID",
            "N_MONTHS",
            "MONTHS",
            "PERIOD",
            "YEAR",
            "POINT_ELEVATION",
        ],
        notMetaDataNotFeatures=["POINT_BALANCE", "svf"],
    )


def load_monthly_data(rgi_region, cfg=None, spinup=False, spinup_years=None):
    """The monthly stake table of an RGI region, one row per month of every
    measurement, built from the WGMS database on first use and read from the data tree
    afterwards. `cfg` defaults to `default_monthly_config()`. With `spinup`, the
    table also has the spin-up rows of the surface type, see
    `data_processing.transform_to_monthly.transform_to_monthly`; it is a table of its
    own. With `spinup_years`, the table (of its own, `_sfc<N>`) has the multi-year
    spin-up rows of `TILikeAlbedoModel` and the calendar columns."""
    path = processed_features_stakes_path(rgi_region, spinup, spinup_years)
    product = Product(path)
    if not product.is_up_to_date():
        build_monthly_data(
            load_processed_wgms(rgi_region=rgi_region),
            default_monthly_config() if cfg is None else cfg,
            rgi_region,
            spinup=spinup,
            spinup_years=spinup_years,
        )
        product.gen_chk()
    return pd.read_csv(path)


def build_monthly_data(data, cfg, rgi_region=None, spinup=False, spinup_years=None):

    assert (
        rgi_region is not None
    ), "For the moment only one single RGI region can be used at a time with the WGMS data."

    points_to_monthly(
        prepare_points(data, rgi_region),
        cfg,
        rgi_region,
        processed_features_stakes_path(rgi_region, spinup, spinup_years),
        spinup=spinup,
        spinup_years=spinup_years,
    )


def filter_points(data):
    """Drop the stake measurements that MBM cannot use, whatever their source: no RGIId,
    no elevation, unrealistic balance, time window too short or too long to be padded,
    or before 1950 (not covered by ERA5-Land). Adds the columns FROM_DATE_DT,
    TO_DATE_DT and MONTH_DIFF."""

    # Drop measurements where no RGIId was found
    data = data[data.RGIId.notnull()]

    # Filter out measurements with NaN elevation
    data = data[data.POINT_ELEVATION.notnull()]

    # Drop measurements with unrealistic SMB
    data = data[(data.POINT_BALANCE > -200) & (data.POINT_BALANCE < 200)]

    # Drop measurements with inconsistent time period
    df_check = data.copy()

    # Convert dates to datetime objects
    df_check["FROM_DATE_DT"] = pd.to_datetime(df_check["FROM_DATE"], format="%Y%m%d")
    df_check["TO_DATE_DT"] = pd.to_datetime(df_check["TO_DATE"], format="%Y%m%d")

    # Calculate month difference
    df_check["MONTH_DIFF"] = (
        (df_check["TO_DATE_DT"].dt.year - df_check["FROM_DATE_DT"].dt.year) * 12
        + df_check["TO_DATE_DT"].dt.month
        - df_check["FROM_DATE_DT"].dt.month
    )

    # Filter out measurements that cannot be represented with padding (more than 12 padded months to add)
    data = df_check[df_check.MONTH_DIFF <= 24]

    # Filter out measurements with period too small
    data = data[data.MONTH_DIFF > 0]
    data = data[(data.TO_DATE_DT - data.FROM_DATE_DT).dt.days >= 30]

    # Discard points before 1950 since ERA5 Land does not cover this period
    data = data[data.YEAR > 1950]

    return data


def prepare_points(data, rgi_region):
    """The WGMS stake measurements of `rgi_region` (table of `load_processed_wgms`)
    corrected, assigned to their RGI glacier and filtered with `filter_points`."""

    # Drop the copies of a measurement that WGMS lists several times, identical in every
    # field but their record ID: a stake shared by several WGMS glaciers (Hofsjökull
    # summit stake H18 under HOFSJOEKULL E, N and SW; Adler and Findelen stakes 200 and
    # 600 in 2021) or a measurement submitted twice (Grand Etret and Garabashi 2024, several
    # Swiss glaciers in 2023, Lemon Creek 2014).
    data = data[
        ~data.duplicated(
            subset=[
                "WGMS_ID",
                "YEAR",
                "FROM_DATE",
                "TO_DATE",
                "PERIOD",
                "POINT_BALANCE",
                "POINT_LAT",
                "POINT_LON",
                "POINT_ELEVATION",
            ]
        )
    ]

    # Correct coordinates before they are used to assign the RGIId, hence the selection by stake name and position

    # RGI60-15
    # Rikha Samba: latitude of S1/S2/S3/S5 shifted by ~-0.0063° (~700 m south) in 2018-2021 compared to 2012-2017 and 2024 at the same elevation, which puts S2/S3 off the glacier and S1 on a neighbouring glacier
    mask_sel = (
        data.WGMS_ID.isin(
            ["S1_2017", "S1_2018", "S1_2019", "S2_2016", "S2_2017", "S2_2018"]
            + ["S3_2016", "S3_2017", "S3_2018", "S5_2015", "S5_2017"]
        )
        & data.YEAR.isin([2018, 2019, 2021])
        & data.POINT_LAT.between(28.79, 28.84)
        & data.POINT_LON.between(83.48, 83.51)
    )
    data.loc[mask_sel, "POINT_LAT"] = data[mask_sel].POINT_LAT + 0.0063

    # Yala 2025 S6_1124: latitude 28.3847 is 15 km north of the glacier, all the other positions of S6 are at 28.2346
    mask_sel = (
        (data.WGMS_ID == "S6_1124")
        & (data.YEAR == 2025)
        & data.POINT_LON.between(85.61, 85.63)
    )
    data.loc[mask_sel, "POINT_LAT"] = 28.2347

    data = get_rgi(data=data, region=rgi_region)

    data = filter_points(data)

    # Filter out specific measurements with a time window that is too large and that prevent from correctly computing the padding
    # RGI60-11
    data = data[~((data.RGIId == "RGI60-11.01450") & (data.MONTH_DIFF > 15))]  # Aletsch
    data = data[
        ~((data.RGIId == "RGI60-11.01509") & (data.MONTH_DIFF == 24))
    ]  # Oberaar
    data = data[~((data.RGIId == "RGI60-11.00638") & (data.MONTH_DIFF == 19))]  # Pizol
    # RGI60-01
    data = data[
        ~((data.RGIId == "RGI60-01.12645") & (data.MONTH_DIFF == 24))
    ]  # East Yakutat
    data = data[
        ~((data.RGIId == "RGI60-01.23646") & (data.MONTH_DIFF == 24))
    ]  # West Yakutat
    # RGI60-15: two-year totals, the records of the same campaigns with MONTH_DIFF == 25 are already filtered out above
    data = data[
        ~((data.RGIId == "RGI60-15.03448") & (data.MONTH_DIFF == 24))
    ]  # Trambau
    data = data[
        ~((data.RGIId == "RGI60-15.04847") & (data.MONTH_DIFF == 24))
    ]  # Rikha Samba
    data = data[~((data.RGIId == "RGI60-15.03954") & (data.MONTH_DIFF == 24))]  # Yala

    # Filter out or correct measurements based on the MB values

    # Basodino: likely a decimal shift for the whole glacier, dividing by 10 gives a monotonic profile indistinguishable from 2017 and 2020
    mask_sel = (data.RGIId == "RGI60-11.01987") & (data.YEAR == 2018)
    data.loc[mask_sel, "POINT_BALANCE"] = data[mask_sel].POINT_BALANCE / 10

    # Stakes in the upper part of the glacier with a 45-year record and moderate accumulation in average but outliers in 2010
    data = data[
        ~(
            (data.RGIId == "RGI60-11.00897")
            & (data.YEAR == 2010)
            & (
                (data.WGMS_ID == "HJ")
                | (data.WGMS_ID == "SJ")
                | (data.WGMS_ID == "WJ")
                | (data.WGMS_ID == "BE")
                | (data.WGMS_ID == "HOI")
                | (data.WGMS_ID == "TE")
            )
        )
    ]  # Hintereisferner

    # Extreme accumulation but another stake at the same elevation gives a negative MB
    data = data[
        ~(
            (data.RGIId == "RGI60-11.00897")
            & (data.YEAR == 2008)
            & (data.WGMS_ID == "HE")
        )
    ]  # Hintereisferner

    # Malavalle: Inconsistent value for this stake across the years, and nearby stakes give a value 10 times smaller
    mask_sel = (
        (data.RGIId == "RGI60-11.00597") & (data.YEAR == 2023) & (data.WGMS_ID == "P21")
    )
    data.loc[mask_sel, "POINT_BALANCE"] = data[mask_sel].POINT_BALANCE / 10

    # Pendente: Sign flip
    mask_sel = (
        (data.RGIId == "RGI60-11.00603") & (data.YEAR == 2006) & (data.WGMS_ID == "P48")
    )
    data.loc[mask_sel, "POINT_BALANCE"] = -data[mask_sel].POINT_BALANCE

    # Plaine Morte: Annual measurements miss winter+summer by ~2m w.e., while the four other stakes of 2011 close exactly, probably a multi-year read
    data = data[
        ~(
            (data.RGIId == "RGI60-11.02072")
            & (data.YEAR == 2011)
            & (
                (data.WGMS_ID == "plm1-09")
                | (data.WGMS_ID == "plm2-09")
                | (data.WGMS_ID == "plm3-10")
                | (data.WGMS_ID == "plm4-10")
            )
        )
    ]

    # Rikha Samba 2024 S5_2023: +1.83 at 5731 m between -2.32 (5652 m) and -1.40 (5748 m), likely a sign flip
    mask_sel = (
        (data.RGIId == "RGI60-15.04847")
        & (data.YEAR == 2024)
        & (data.WGMS_ID == "S5_2023")
    )
    data.loc[mask_sel, "POINT_BALANCE"] = -data[mask_sel].POINT_BALANCE

    # Rikha Samba 2024 S8_2015: value calculated from the 2017-2024 measurements, not measured over its time window
    mask_sel = (
        (data.RGIId == "RGI60-15.04847")
        & (data.YEAR == 2024)
        & (data.WGMS_ID == "S8_2015")
    )
    data = data[~mask_sel]

    # Yala 2024 S4_1122: stake not found in autumn 2023, the 157-day window starting in June is inconsistent with a value equal to that of the nearby full-year stakes
    mask_sel = (
        (data.RGIId == "RGI60-15.03954")
        & (data.YEAR == 2024)
        & (data.WGMS_ID == "S4_1122")
    )
    data = data[~mask_sel]

    # Yala 2015 S6_itp: labelled summer but covers summer 2014 and the whole of 2015 (571 days)
    mask_sel = (
        (data.RGIId == "RGI60-15.03954")
        & (data.YEAR == 2015)
        & ((data.WGMS_ID == "S6_itp_2") | (data.WGMS_ID == "S6_itp_3"))
        & (data.PERIOD == "summer")
    )
    data = data[~mask_sel]

    # Filter out duplicates years
    mask_sel = (
        (data.RGIId == "RGI60-11.02704")
        & ((data.YEAR == 1960) | (data.YEAR == 1961))
        & (data.PERIOD == "annual")
    )
    data = data[~mask_sel]  # Allalin
    mask_sel = (
        (data.RGIId == "RGI60-11.02746")
        & ((data.YEAR == 1960) | (data.YEAR == 1961))
        & (data.PERIOD == "annual")
    )
    data = data[~mask_sel]  # Schwarzberg
    mask_sel = (
        (data.RGIId == "RGI60-11.00719")
        & ((data.YEAR == 2016) | (data.YEAR == 2017))
        & (data.PERIOD == "annual")
    )
    data = data[~mask_sel]  # Vernagtferner
    mask_sel = (
        (data.RGIId == "RGI60-11.02679")
        & ((data.YEAR == 1960) | (data.YEAR == 1961))
        & (data.PERIOD == "annual")
    )
    data = data[~mask_sel]  # Hohlaub
    mask_sel = (
        (data.RGIId == "RGI60-11.02674")
        & (data.YEAR.between(1960, 1962))
        & (data.PERIOD == "annual")
    )
    data = data[~mask_sel]  # Kessjen-E

    # Filter out duplicate values across the elevation per year
    # This results in no winter balance-elevation gradient
    mask_sel = (
        (data.RGIId == "RGI60-11.00918")
        & (data.YEAR.between(1970, 1984))
        & (data.PERIOD == "winter")
    )
    data = data[~mask_sel]  # Limmern

    # Correct metadata

    # Measurements labelled as annual but should be winter
    mask_sel = (
        (data.RGIId == "RGI60-11.03166")
        & ((data.YEAR == 2024) | (data.YEAR == 2025))
        & (data.PERIOD == "annual")
        & (data.MONTH_DIFF == 8)
    )
    data.loc[mask_sel, "PERIOD"] = "winter"  # Grand Etret

    # Measurements labelled as index, the remarks give the period: summer for the May-November 2016 records, annual otherwise
    mask_sel = (data.RGIId == "RGI60-15.03448") & (data.PERIOD == "index")
    data.loc[mask_sel & (data.MONTH_DIFF <= 6), "PERIOD"] = "summer"  # Trambau
    data.loc[mask_sel & (data.MONTH_DIFF > 6), "PERIOD"] = "annual"  # Trambau

    # End window is inconsistent given the stake value, and the nearby stakes of the same year
    mask_sel = (
        (data.RGIId == "RGI60-11.00804")
        & (data.YEAR == 2025)
        & (data.WGMS_ID == "2408")
        & (data.PERIOD == "annual")
    )
    data.loc[mask_sel, "TO_DATE_DT"] = "2025-09-19"
    data.loc[mask_sel, "TO_DATE"] = "20250919"
    data.loc[mask_sel, "MONTH_DIFF"] = 12  # Silvretta

    # End window is inconsistent given the stake value, and the nearby stakes of the same year
    mask_sel = (data.RGIId == "RGI60-11.00006") & (data.YEAR == 2024)
    data.loc[mask_sel, "PERIOD"] = "summer"  # Hallstätter

    # Start date is a year early
    mask_sel = (
        (data.RGIId == "RGI60-11.01450")
        & (data.WGMS_ID == "al-1024")
        & (data.FROM_DATE == "20231115")
    )
    data.loc[mask_sel, "FROM_DATE_DT"] = "2024-11-15"
    data.loc[mask_sel, "FROM_DATE"] = "20241115"  # Aletsch

    # Elevation is too low
    mask_sel = (
        (data.RGIId == "RGI60-11.00597")
        & (data.WGMS_ID == "P04")
        & (data.POINT_ELEVATION == 1812)
    )
    data.loc[mask_sel, "POINT_ELEVATION"] = (
        data[mask_sel].POINT_ELEVATION + 1000
    )  # Malavalle

    # Elevation is too low
    mask_sel = (data.RGIId == "RGI60-11.00833") & (data.YEAR == 1960)
    data.loc[mask_sel, "POINT_ELEVATION"] = (
        data[mask_sel].POINT_ELEVATION + 500
    )  # Silvretta

    # Elevation is too low
    mask_sel = (
        (data.RGIId == "RGI60-11.00647")
        & (data.WGMS_ID == "22/10")
        & (data.YEAR == 2012)
    )
    data.loc[mask_sel, "POINT_ELEVATION"] = 2828  # Ries Occidentale

    # Coordinates correspond to another glacier
    mask_sel = (
        (data.RGIId == "RGI60-11.02674")
        & (data.YEAR == 2023)
        & (data.WGMS_ID == "s2-001")
    )
    data = data[~mask_sel]

    # RGI60-08
    # Winter balances dated from one autumn survey to the next (11-12 months) while their
    # values are those of a winter (0.6-1.2 m w.e. at median): the end date is that of the
    # annual survey and the date of the spring survey is not known
    mask_sel = (
        data.RGIId.isin(
            ["RGI60-08.00006", "RGI60-08.00188", "RGI60-08.00199", "RGI60-08.00213"]
        )
        & data.YEAR.isin([2023, 2024])
        & (data.PERIOD == "winter")
        & (data.MONTH_DIFF >= 11)
    )
    data = data[~mask_sel]  # Riukojietna, Rabots, Mårma, Storglaciären

    # Annual balance ending on the date of the winter survey (2023-03-28): it ends at the
    # start of the annual balance of 2024
    mask_sel = (
        (data.RGIId == "RGI60-08.00213")
        & (data.YEAR == 2023)
        & (data.PERIOD == "annual")
        & (data.TO_DATE == "20230328")
    )
    data.loc[mask_sel, "TO_DATE_DT"] = pd.Timestamp("2023-09-03")
    data.loc[mask_sel, "TO_DATE"] = "20230903"
    data.loc[mask_sel, "MONTH_DIFF"] = 12  # Storglaciären

    # Annual balance starting on the date of the winter survey (2022-04-14): it starts at
    # the end of the annual balance of 2021
    mask_sel = (
        (data.RGIId == "RGI60-08.00006")
        & (data.YEAR == 2022)
        & (data.PERIOD == "annual")
        & (data.FROM_DATE == "20220414")
    )
    data.loc[mask_sel, "FROM_DATE_DT"] = pd.Timestamp("2021-09-11")
    data.loc[mask_sel, "FROM_DATE"] = "20210911"
    data.loc[mask_sel, "MONTH_DIFF"] = 12  # Riukojietna

    # Measurements labelled as index, a winter (ending in May-June) and an annual balance
    # (ending in September-October) every year, as the NVE copies of the same measurements
    mask_sel = (data.RGIId == "RGI60-08.00868") & (data.PERIOD == "index")
    data.loc[mask_sel & (data.MONTH_DIFF <= 8), "PERIOD"] = "winter"  # Juvfonne
    data.loc[mask_sel & (data.MONTH_DIFF > 8), "PERIOD"] = "annual"  # Juvfonne

    # User does not need this
    return data.drop(columns=["WGMS_ID"])


def points_to_monthly(data, cfg, rgi_region, path, spinup=False, spinup_years=None):
    """Add the topographical and climate features to the stake measurements `data` of
    `rgi_region` (filtered with `filter_points`), convert them to the monthly table and
    write it to `path`. With `spinup`, the table has the spin-up rows of the surface
    type: the months from the 1st of October to the start of every measurement, at
    its location (see `data_processing.transform_to_monthly.transform_to_monthly`).
    With `spinup_years`, it has the multi-year spin-up rows of `TILikeAlbedoModel`
    instead, and the calendar columns (`utils.hydro_year.CALENDAR_COLUMNS`)."""

    region_name = get_region_name(rgi_region)
    dataset = Dataset(
        cfg,
        data=data,
        region_name=region_name,
        region_id=rgi_region,
        spinup=spinup,
        spinup_years=spinup_years,
    )

    voi_topographical = ["aspect", "slope", "svf"]

    # Retrieve the topographical features for each stake measurement based on the latitude and longitude of the stake and add them to the dataset
    dataset.get_topo_features(vois=voi_topographical)

    df = dataset.data
    df["MONTH_START"] = [str(date)[4:6] for date in df.FROM_DATE]
    df["MONTH_END"] = [str(date)[4:6] for date in df.TO_DATE]
    # df.MONTH_START.unique(), df.MONTH_END.unique()

    dataset.get_climate_features()

    # Specify the short names of the climate variables available in the dataset
    vois_climate = [
        "t2m",
        "tp",
        "slhf",
        "sshf",
        "ssrd",
        "fal",
        "str",
        "u10",
        "v10",
        "tp_sum",
        "slhf_sum",
        "sshf_sum",
        "ssrd_sum",
        "str_sum",
    ]

    # For each record, convert to a monthly time resolution
    dataset.convert_to_monthly(
        vois_climate=vois_climate,
        vois_topographical=voi_topographical,
    )

    # The potential clear-sky direct radiation of the month of every row
    dataset.data[PCSR_COLUMN] = pcsr_of_stakes(dataset.data)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    dataset.data.to_csv(path, index=False)
