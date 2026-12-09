"""
The SourceManager class is part of the massbalancemachine package and is in charge
of handling the train/validation/test datasets. It acts as a layer on top of the
Dataset class. It automatically preprocess data depending if it has been
preprocessed and saved to the disk beforehand or not.

Date Created: 03/11/2025
"""

import sys, os

mbm_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(mbm_path)  # Add root of repo to import MBM

import pandas as pd
import numpy as np
import datetime
import urllib
import json
import git

# from data_processing.Dataset import Dataset
# from data_processing.utils import build_head_tail_pads_from_monthly_df, get_hash
from data_processing.utils.hydro_year import build_head_tail_pads_from_monthly_df
from data_processing.utils.data_preprocessing import get_hash
from data_processing.Product import Product
from data_processing.product_utils import get_data_path
from data_processing.gswp3_w5e5 import apply_climate_source, DEFAULT_CLIMATE_SOURCE
from dataloader.DataLoader import DataLoader, set_dataloader_splits
import data_preprocessing.iceland
import data_preprocessing.wgms
import data_preprocessing.stakes
import data_processing.wgms
import config

_default_test_glaciers_switzerland = [
    "tortin",
    "plattalva",
    "sanktanna",
    "schwarzberg",
    "hohlaub",
    "pizol",
    "corvatsch",
    "tsanfleuron",
    "forno",
]
_default_train_glaciers_switzerland = [
    "clariden",
    "oberaar",
    "otemma",
    "gietro",
    "rhone",
    "silvretta",
    "gries",
    "sexrouge",
    "allalin",
    "corbassiere",
    "aletsch",
    "joeri",
    "basodino",
    "morteratsch",
    "findelen",
    "albigna",
    "gorner",
    "murtel",
    "plainemorte",
    "adler",
    "limmern",
    "schwarzbach",
]


_default_additional_var = [
    "ALTITUDE_CLIMATE",
    "ELEVATION_DIFFERENCE",
    "POINT_ELEVATION",
    "pcsr",
]
_default_vois_climate = [
    "t2m",
    "tp",
    "slhf",
    "sshf",
    "ssrd",
    "fal",
    "str",
    "u10",
    "v10",
]
_default_vois_topographical = [
    "aspect_sgi",
    "slope_sgi",
    "hugonnet_dhdt",
    "consensus_ice_thickness",
    "millan_v",
]
_default_input_switzerland = (
    _default_additional_var + _default_vois_climate + _default_vois_topographical
)

_default_test_glaciers_iceland = []
_default_train_glaciers_iceland = [
    "RGI60-06.00228",
    "RGI60-06.00232",
    "RGI60-06.00236",
    "RGI60-06.00238",
]

_default_test_glaciers_norway = [
    "RGI60-08.01258",
    "RGI60-08.01026",
    "RGI60-08.02384",
    "RGI60-08.01598",
    "RGI60-08.01484",
    "RGI60-08.02650",
    "RGI60-08.00434",
    "RGI60-08.01286",
    "RGI60-08.00449",
    "RGI60-08.01013",
    "RGI60-08.02916",
    "RGI60-08.02918",
    "RGI60-08.02920",
    "RGI60-08.02969",
]
_default_train_glaciers_norway = [
    "RGI60-08.02436",
    "RGI60-08.02458",
    "RGI60-08.00287",
    "RGI60-08.01657",
    "RGI60-08.00295",
    "RGI60-08.02666",
    "RGI60-08.02017",
    "RGI60-08.01126",
    "RGI60-08.01186",
    "RGI60-08.01217",
    "RGI60-08.00868",
    "RGI60-08.00987",
    "RGI60-08.00966",
    "RGI60-08.01779",
    "RGI60-08.02966",
    "RGI60-08.02963",
    "RGI60-08.02962",
    "RGI60-08.02643",
]


def _format_data_credit(source, usage_conditions, papers):
    BOLD = "\033[1m"
    RESET = "\033[0m"
    print(
        "------------------------------------------------------------------------------------------------------------------"
    )
    print(
        "||  Your are using an external dataset. Please respect the usage conditions and cite the scientific references! ||"
    )
    print(BOLD + "Source: " + RESET + source)
    print(BOLD + "Data usage conditions: " + RESET + usage_conditions)
    if isinstance(papers, (list, tuple)):
        if len(papers) > 0:
            print(BOLD + "Papers:" + RESET)
            for p in papers:
                print("- " + p)
    else:
        print(BOLD + "Paper: " + RESET + papers)
    print(
        "------------------------------------------------------------------------------------------------------------------"
    )
    print()


# Stake source of data_preprocessing.stakes: arguments of _format_data_credit
_stake_source_credits = {
    "wgms": (
        "WGMS (2026): Fluctuations of Glaciers (FoG) Database. World Glacier Monitoring Service (WGMS), Zurich, Switzerland. https://doi.org/10.5904/wgms-fog-2026-02-10",
        "Open access under the requirement of correct citation",
        [
            "WGMS (2023): Global Glacier Change Bulletin No. 5 (2020-2021). Michael Zemp, Isabelle Gärtner-Roer, Samuel U. Nussbaumer, Ethan Z. Welty, Inés Dussaillant, and Jacqueline Bannwart (eds.), ISC (WDS) / IUGG (IACS) / UNEP / UNESCO / WMO, World Glacier Monitoring Service, Zurich, Switzerland, 134 pp. Based on database version https://doi.org/10.5904/wgms-fog-2023-09.",
            "WGMS (2013): Glacier Mass Balance Bulletin No. 12 (2010-2011). Michael Zemp, Samuel U. Nussbaumer, Kathrin Naegeli, Isabelle Gärtner-Roer, Frank Paul, Martin Hoelzle, and Wilfried Haeberli (eds.), ICSU (WDS) / IUGG (IACS) / UNEP / UNESCO / WMO, World Glacier Monitoring Service, Zurich, Switzerland, 106 pp. Based on database version https://doi.org/10.5904/wgms-fog-2013-11.",
            "WGMS (2012): Fluctuations of Glaciers 2005-2010 (Vol. X): Michael Zemp, Holger Frey, Isabelle Gärtner-Roer, Samuel U. Nussbaumer, Martin Hoelzle, Frank Paul, and Wilfried Haeberli (eds.), ICSU (WDS) / IUGG (IACS) / UNEP / UNESCO / WMO, World Glacier Monitoring Service, Zurich, Switzerland. Based on database version https://doi.org/10.5904/wgms-fog-2012-11.",
        ],
    ),
    "iceland": (
        "https://icelandicglaciers.is/#/page/map",
        "CC-BY license with following references provided for the mass balance data",
        [
            "Finnur Pálsson. 2022. Vatnajökull. Mass balance, meltwater drainage and surface velocity of the glacial year 2021–22. Reykjavík, Landsvirkjun, Institute of Earth Sciences University of Iceland, Rep. LV-2022-054. https://gogn.lv.is/files/2022/2022-054.pdf",
            "Finnur Pálsson. 2022. Afkomu- og hraðamælingar á Langjökli jökulárið 2021–2022 (Mass balance and ice flow measurements of Langjökull in 2021–2022). Reykjavík, Landsvirkjun, Institute of Earth Sciences University of Iceland, Rep. LV-2022-053. https://gogn.lv.is/files/2022/2022-053.pdf",
            "Helgi Björnsson, Finnur Pálsson, Magnús Tumi Guðmundsson and Hannes H. Haraldsson. 1998. Mass balance of western and northern Vatnajökull, Iceland, 1991–1995, Jökull, 45, 35–58, https://doi.org/10.33799/jokull1998.45.035",
            "Þorsteinn Þorsteinsson, Tómas Jóhannesson, Bergur Einarsson, Vilhjálmur S. Kjartansson. 2017. Afkomumælingar á Hofsjökli 1988–2017 [Mass balance measurements on Hofsjökull 1988–2017]. Reykjavík, Veðurstofa Íslands, skýrsla 2017-016. https://www.vedur.is/media/vedurstofan-utgafa-2017/2017_016_hofsjokull30_rs.pdf",
            "Guðfinna Aðalgeirsdóttir, Eyjólfur Magnússon, Finnur Pálsson, Þorsteinn Þorsteinsson, JMC Belart, Tómas Jóhannesson, Hrafnhildur Hannesdóttir, Oddur Sigurðsson, Andri Gunnarsson, Bergur Einarsson, E Berthier, LS Schmidt, Hannes H. Haraldsson, Helgi Björnsson. 2020. Glacier changes in Iceland in the 20th and the beginning of the 21st century. Frontiers of Earth Sciences, 8, 523646, https://doi.org/10.3389/feart.2020.523646",
        ],
    ),
    "nve": (
        "Elvehøy, H., Kjøllmoen, B., Andreassen, L. M. and Sjursen, K. H. (2025): Glaciological point mass balance measurements for Norway 1962-2021. Norwegian Water Resources and Energy Directorate (NVE). https://doi.org/10.58059/sjse-6w92",
        "CC-BY 4.0 license",
        [
            "Sjursen, K. H., Bolibar, J., van der Meer, M., Andreassen, L. M., Biesheuvel, J. P., Dunse, T., Huss, M., Maussion, F., Rounce, D. R. and Tober, B.: Machine learning improves seasonal mass balance prediction for unmonitored glaciers, The Cryosphere, 19, 5801-5826, https://doi.org/10.5194/tc-19-5801-2025, 2025.",
            "Kjøllmoen, B. (Ed.), Andreassen, L. M., Elvehøy, H. and Storheil, S. (2022): Glaciological investigations in Norway 2021. NVE Rapport 27-2022.",
        ],
    ),
    "glacioclim": (
        "GLACIOCLIM: Données des bilans de masse des Alpes et du Népal (région du Khumbu). GLACIOCLIM. Retrieved from https://glacioclim.osug.fr/Donnees-des-Alpes and https://glacioclim.osug.fr/Donnees-du-Nepal-region-du-Khumbu",
        'Acknowledge with: "Les auteurs remercient le Service National d\'Observation GLACIOCLIM (programme du CNRS-INSU, OSUG, IRD, INRAE, IPEV, Météo France) pour les données fournies."',
        [],
    ),
}


def wgms_rgi_regions(sourceData):
    """RGI region(s) of a WGMS `source_data`: None for "wgms", 11 for "wgms:11" and
    [13, 14, 15] for "wgms:13,14,15"."""
    _split = sourceData.split(":")
    if len(_split) == 1:
        return None
    regions = [int(r) for r in _split[1].split(",")]
    return regions[0] if len(regions) == 1 else regions


def _default_input(sourceData):
    if sourceData == "switzerland":
        return _default_input_switzerland
    elif sourceData == "iceland":
        return []
    elif sourceData == "norway":
        return []
    elif "wgms" in sourceData:
        return []
    else:
        raise ValueError(f"source_data={sourceData} is unknown")


def stakeSourcesPerRgiRegion(params):
    """{RGI region: its stake sources} from `training.stake_sources`, which maps RGI
    regions to lists of sources (e.g. {8: ["wgms", "nve"]}), or, with
    `training.regions`, from the `stake_sources` of each region block: a list of sources
    for all the RGI regions of the block, or a mapping of some of them to their sources
    (e.g. {15: ["wgms", "glacioclim"]} in a block of regions 13, 14 and 15). The RGI
    regions left out take `data_preprocessing.stakes.DEFAULT_STAKE_SOURCES`."""
    sources = {
        int(r): list(s)
        for r, s in (params["training"].get("stake_sources") or {}).items()
    }
    for name, block in (params["training"].get("regions") or {}).items():
        blockSources = block.get("stake_sources")
        if not blockSources:
            continue
        if isinstance(blockSources, dict):
            blockRegions = {int(r) for r in block["rgi_regions"]}
            for r, s in blockSources.items():
                assert (
                    int(r) in blockRegions
                ), f"Region {name}: stake_sources names RGI region {r}, not one of {sorted(blockRegions)}."
                sources[int(r)] = list(s)
        else:
            for r in block["rgi_regions"]:
                sources[int(r)] = list(blockSources)
    for regionSources in sources.values():
        for source in regionSources:
            assert (
                source in data_preprocessing.stakes.STAKE_SOURCES
            ), f"Stake source {source} is unknown, choose among {list(data_preprocessing.stakes.STAKE_SOURCES)}."
    return sources


def parseYearSplit(rule):
    """("<", 2000) for "YEAR:<2000": the stakes before 2000 train, the others test;
    (">", 2000) for "YEAR:>2000": the stakes after 2000 train."""
    key, _, value = rule.partition(":")
    assert key == "YEAR" and value[:1] in ("<", ">"), f"{rule} is not a split by year."
    return value[0], int(value[1:])


def isTestYear(year, rule):
    """Whether a stake of `year` is a test stake under the split by year `rule`."""
    side, yearSplit = parseYearSplit(rule)
    return year >= yearSplit if side == "<" else year <= yearSplit


def yearSplitPerRgiRegion(params, defaultRule):
    """{RGI region: its split by year} for the regions of `training.regions` that set
    their own `splitTest`, or {} when none does. The other regions keep `defaultRule`,
    the `splitTest` of the training section, which must then be a split by year too."""
    regions = params["training"].get("regions") or {}
    rules = {
        int(r): block["splitTest"]
        for block in regions.values()
        if block.get("splitTest")
        for r in block["rgi_regions"]
    }
    for rule in list(rules.values()) + ([defaultRule] if rules else []):
        parseYearSplit(rule)
    return rules


class SourceManager:
    def __init__(self, cfg, params, test_split_on="GLACIER"):
        self.cfg = cfg
        self.params = params
        # self.train_glaciers = []
        # self.test_glaciers =  []
        if len(self.test_glaciers) > 0:
            self.glacierNamesProvided = not all(
                e.startswith("RGI") for e in self.test_glaciers
            )
        elif len(self.train_glaciers) > 0:
            self.glacierNamesProvided = not all(
                e.startswith("RGI") for e in self.train_glaciers
            )
        else:
            self.glacierNamesProvided = False
        self.test_split_on = test_split_on
        self.glaciers_list = []
        self.mean_stakes_elevation = {}

    # def train_test_glaciers(self):
    #     return self.train_glaciers, self.test_glaciers

    def load_stakes_data(self):
        raise NotImplemented(
            "This function must be implemented by the child class of SourceManager."
        )

    def train_test_sets(self):
        data_monthly = self.load_stakes_data()
        # The climate of the stakes, ERA5-Land as stored or another source replacing
        # t2m, tp, tp_sum, ALTITUDE_CLIMATE and ELEVATION_DIFFERENCE (see
        # data_processing.gswp3_w5e5); a measurement it does not cover is dropped
        data_monthly = apply_climate_source(
            data_monthly,
            getattr(self.cfg, "climate_source", DEFAULT_CLIMATE_SOURCE),
            grid=False,
            glacier_column="RGIId",
            missing="drop",
        ).reset_index(drop=True)
        self.glaciers_list = data_monthly[
            "GLACIER" if self.glacierNamesProvided else "RGIId"
        ].unique()
        self.mean_stakes_elevation = (
            data_monthly.groupby("GLACIER" if self.glacierNamesProvided else "RGIId")[
                (
                    "POINT_ELEVATION"
                    if "POINT_ELEVATION" in data_monthly.keys()
                    else "ELEVATION_DIFFERENCE"
                )
            ]
            .mean()
            .to_dict()
        )
        months_head_pad, months_tail_pad = build_head_tail_pads_from_monthly_df(
            data_monthly
        )
        dataloader = DataLoader(
            self.cfg,
            data=data_monthly,
            random_seed=self.cfg.seed,
            meta_data_columns=self.cfg.metaData,
        )

        existing_glaciers = set(
            dataloader.data.GLACIER.unique()
            if self.glacierNamesProvided
            else dataloader.data.RGIId.unique()
        )

        if self.test_glaciers is None:
            assert (
                self.train_glaciers is not None
            ), "If test_glaciers is not defined, train_glaciers should be defined to automatically determine the test glaciers based on available data."
            self.test_glaciers = list(
                set(existing_glaciers).difference(self.train_glaciers)
            )
            print(
                f"Determining test glaciers based on available data: {self.test_glaciers}"
            )
        if self.train_glaciers is None:
            assert (
                self.test_glaciers is not None
            ), "If train_glaciers is not defined, test_glaciers should be defined to automatically determine the train glaciers based on available data."
            self.train_glaciers = list(
                set(existing_glaciers).difference(self.test_glaciers)
            )
            print(
                f"Determining train glaciers based on available data: {self.train_glaciers}"
            )

        # Ensure all test glaciers exist in the dataset
        missing_glaciers = [g for g in self.test_glaciers if g not in existing_glaciers]

        if missing_glaciers:
            print(
                f"Warning: The following test glaciers are not in the dataset: {missing_glaciers}"
            )

        # TODO: add some prints and checks

        # Split between train and test sets
        regionRules = yearSplitPerRgiRegion(self.params, self.test_split_on)
        if regionRules:
            # A region of `training.regions` with a `splitTest` of its own: each stake
            # is split with the rule of its RGI region. A measurement has one YEAR, so
            # splitting on its ID keeps its months together.
            data = dataloader.data
            rgiRegion = (
                data.RGIId.str.split("-").str[1].str.split(".").str[0].astype(int)
            )
            rules = rgiRegion.map(
                lambda r: regionRules.get(r, self.test_split_on)
            ).to_numpy()
            is_test = np.array(
                [isTestYear(y, rule) for y, rule in zip(data.YEAR.to_numpy(), rules)]
            )
            train_set, test_set = set_dataloader_splits(
                dataloader,
                test_split_on="ID",
                test_splits=data.ID[is_test].unique(),
                random_state=self.cfg.seed,
            )
        elif "YEAR" in self.test_split_on:
            tmp = self.test_split_on.split(":")
            year_split = int(tmp[1][1:])
            split = tmp[1][0]
            if split == "<":
                # Train glaciers are before year_split
                test_split = dataloader.data[
                    dataloader.data["YEAR"] >= year_split
                ].YEAR.unique()
            elif split == ">":
                # Train glaciers are after year_split
                test_split = dataloader.data[
                    dataloader.data["YEAR"] <= year_split
                ].YEAR.unique()
            else:
                raise ValueError(split)
            train_set, test_set = set_dataloader_splits(
                dataloader,
                test_split_on="YEAR",
                test_splits=test_split,
                random_state=self.cfg.seed,
            )
        else:
            train_set, test_set = set_dataloader_splits(
                dataloader,
                test_split_on=self.test_split_on,
                test_splits=self.test_glaciers,
                random_state=self.cfg.seed,
            )
        return train_set, test_set, months_head_pad, months_tail_pad


class SourceManagerSwitzerland(SourceManager):
    def __init__(self, cfg, params, *args, **kwargs):
        self.train_glaciers = (
            params["training"].get("train_glaciers")
            or _default_train_glaciers_switzerland
        )
        self.test_glaciers = (
            params["training"].get("test_glaciers")
            or _default_test_glaciers_switzerland
        )
        super().__init__(cfg, params, *args, **kwargs)

    def load_stakes_data(self):
        # The Swiss pipeline lives in `papers/LSTM_CH/` of the repository, which is
        # not part of the installed package: it is only available from a checkout.
        from papers.LSTM_CH.scripts.dataset.data_loader import (
            process_or_load_data,
            get_stakes_data,
        )
        from papers.LSTM_CH.scripts.config_CH import (
            path_PMB_GLAMOS_csv,
            path_ERA5_raw,
            path_pcsr,
        )

        # TODO: determine this flag based on existing files
        ###########
        csvFileName = "CH_wgms_dataset_monthly_NN_nongeo.csv"
        process = False
        ###########

        data_glamos = get_stakes_data(self.cfg)
        data_glamos.drop(
            data_glamos[data_glamos.GLACIER == "taelliboden"].index, inplace=True
        )
        downscale = self.params["model"]["downscale"]
        if downscale is not None:
            assert False, "The downscale option is not supported yet."
            # assert downscale == "linear"

        vois_climate = self.params["model"].get("vois_climate", _default_vois_climate)
        vois_topographical = self.params["model"].get(
            "vois_topographical", _default_vois_topographical
        )
        paths = {
            "csv_path": self.cfg.dataPath + path_PMB_GLAMOS_csv,
            "era5_climate_data": self.cfg.dataPath
            + path_ERA5_raw
            + "era5_monthly_averaged_data.nc",
            "geopotential_data": self.cfg.dataPath
            + path_ERA5_raw
            + "era5_geopotential_pressure.nc",
            "radiation_save_path": self.cfg.dataPath + path_pcsr + "zarr/",
        }

        # Transform data to monthly format (run or load data)
        data_monthly = process_or_load_data(
            run_flag=process,
            data_glamos=data_glamos,
            paths=paths,
            cfg=self.cfg,
            vois_climate=vois_climate,
            vois_topographical=vois_topographical,
            output_file=csvFileName,
        )

        data_monthly["GLWD_M_ID"] = data_monthly.apply(
            lambda x: get_hash(f"{x.GLACIER}_{x.YEAR}_{x.MONTHS}"), axis=1
        ).astype(str)
        data_monthly["GLWD_ID"] = data_monthly.apply(
            lambda x: get_hash(f"{x.GLACIER}"), axis=1
        ).astype(str)

        return data_monthly


class SourceManagerIceland(SourceManager):
    def __init__(self, cfg, params, *args, light=False, **kwargs):
        self.train_glaciers = (
            params["training"].get("train_glaciers") or _default_train_glaciers_iceland
        )
        self.test_glaciers = (
            params["training"].get("test_glaciers") or _default_test_glaciers_iceland
        )
        super().__init__(cfg, params, *args, **kwargs)
        self.light = light

    def load_stakes_data(self):
        # TODO: for the moment the arguments are the RGIId but we should manage this properly in the future
        if self.light:
            data = pd.read_csv(
                os.path.join(
                    mbm_path,
                    "notebooks/example_data/iceland/files/iceland_monthly_dataset.csv",
                )
            )
        else:
            p = Product(data_preprocessing.iceland.processed_features_stakes_path())
            if not p.is_up_to_date():
                data = data_preprocessing.iceland.raw_data()
                data_preprocessing.iceland.build_monthly_data(data, self.cfg)
                p.gen_chk()
            data = pd.read_csv(
                data_preprocessing.iceland.processed_features_stakes_path()
            )
            _format_data_credit(*_stake_source_credits["iceland"])

        data["aspect"] = 180 * data["aspect"] / np.pi
        data["slope"] = 180 * data["slope"] / np.pi
        data["t2m"] = data["t2m"] - 273.15

        if self.light:
            # Add period column for the light data, for the full dataset this is already done in the preprocessing
            data = data.assign(PERIOD="")
            for ID in data[data.N_MONTHS <= 8].ID.unique():
                sub = data[data.ID == ID]
                months = sub.MONTHS.to_numpy()
                if "jan" in months:
                    data.loc[data.ID == ID, "PERIOD"] = "winter"
                elif "jul" in months:
                    data.loc[data.ID == ID, "PERIOD"] = "summer"
            data.loc[data.N_MONTHS > 8, "PERIOD"] = "annual"
            assert data.PERIOD.nunique() == 3

        dataloader = DataLoader(
            self.cfg,
            data=data,
            random_seed=self.cfg.seed,
            meta_data_columns=self.cfg.metaData,
        )
        data_monthly = dataloader.data
        # months_head_pad, months_tail_pad = (
        #     mbm.data_processing.utils.build_head_tail_pads_from_monthly_df(data_monthly)
        # )

        # data_test = dataloader.data[dataloader.data.RGIId.isin(test_glaciers)]
        # print("Size of monthly test data:", len(data_test))

        # data_train = dataloader.data[dataloader.data.RGIId.isin(train_glaciers)]
        # print("Size of monthly train data:", len(data_train))

        # if len(data_train) == 0:
        #     print("Warning: No training data available!")
        # else:
        #     test_perc = (len(data_test) / len(data_train)) * 100
        #     print("Percentage of test size: {:.2f}%".format(test_perc))

        return data_monthly

    # # Split on measurements (IDs)
    # test_set, train_set = get_CV_splits_iceland(
    #     dataloader,
    #     test_split_on="RGIId",
    #     test_splits=test_glaciers,
    #     random_state=cfg.seed,
    # )
    # return train_set, test_set, months_head_pad, months_tail_pad


class SourceManagerNorway(SourceManager):
    def __init__(self, cfg, params, *args, **kwargs):
        self.train_glaciers = (
            params["training"].get("train_glaciers") or _default_train_glaciers_norway
        )
        self.test_glaciers = (
            params["training"].get("test_glaciers") or _default_test_glaciers_norway
        )
        super().__init__(cfg, params, *args, **kwargs)

        url_monthly_dataset_train = "https://raw.githubusercontent.com/khsjursen/ML_MB_Norway/refs/heads/main/src/Data/2023-08-28_stake_mb_norway_cleaned_ids_latlon_wattributes_climate_svf_monthly.csv"
        url_monthly_dataset_test = "https://raw.githubusercontent.com/khsjursen/ML_MB_Norway/refs/heads/main/src/Data/2023-08-28_stake_mb_norway_cleaned_ids_latlon_wattributes_climate_test_svf.csv"
        folder_csv = os.path.join(get_data_path(), "stakes", "norway")
        self.path_csv_train = os.path.abspath(
            os.path.join(
                folder_csv,
                "2023-08-28_stake_mb_norway_cleaned_ids_latlon_wattributes_climate_svf_monthly.csv",
            )
        )
        self.path_csv_test = os.path.abspath(
            os.path.join(
                folder_csv,
                "2023-08-28_stake_mb_norway_cleaned_ids_latlon_wattributes_climate_test_svf.csv",
            )
        )
        repo = git.Repo(search_parent_directories=True)
        commit_hash = repo.head.object.hexsha
        path_info_download = os.path.abspath(os.path.join(folder_csv, "checksum.json"))
        commit_match = False
        if os.path.isfile(path_info_download):
            with open(path_info_download, "r") as f:
                d = json.load(f)
                # if d.get("commit_hash") == commit_hash:
                if (
                    True
                ):  # TODO: change this, for the moment we do not redownload but we should build a more robust system dependencies in the future
                    commit_match = True
        if not os.path.isfile(self.path_csv_train) or not commit_match:
            print("Downloading monthly train CSV file")
            if not os.path.isdir(folder_csv):
                os.makedirs(folder_csv, exist_ok=True)
            urllib.request.urlretrieve(url_monthly_dataset_train, self.path_csv_train)

            info = {
                "commit_hash": commit_hash,
                "date": datetime.datetime.now(tz=datetime.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S%z"
                ),
            }
            with open(path_info_download, "w") as f:
                json.dump(info, f, indent=4, sort_keys=True)

        if not os.path.isfile(self.path_csv_test) or not commit_match:
            print("Downloading monthly test CSV file")
            if not os.path.isdir(folder_csv):
                os.makedirs(folder_csv, exist_ok=True)
            urllib.request.urlretrieve(url_monthly_dataset_test, self.path_csv_test)

            info = {
                "commit_hash": commit_hash,
                "date": datetime.datetime.now(tz=datetime.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S%z"
                ),
            }
            with open(path_info_download, "w") as f:
                json.dump(info, f, indent=4, sort_keys=True)

    def load_stakes_data(self):
        data_train = pd.read_csv(self.path_csv_train)
        data_train.drop(["Unnamed: 0", "BREID"], axis=1, inplace=True)
        data_train.rename(
            columns={
                "id": "ID",
                "RGIID": "RGIId",
                "year": "YEAR",
                "altitude_diff": "ELEVATION_DIFFERENCE",
                "balance": "POINT_BALANCE",
                "skyview_factor": "svf",
                "n_months": "N_MONTHS",
                "month": "MONTHS",
            },
            inplace=True,
        )
        data_train["POINT_ELEVATION"] = 0.0
        data_test = pd.read_csv(self.path_csv_test)
        data_test.drop(
            ["Unnamed: 0", "BREID", "altitude_climate"], axis=1, inplace=True
        )
        data_test.rename(
            columns={
                "id": "ID",
                "RGIID": "RGIId",
                "altitude": "POINT_ELEVATION",
                "year": "YEAR",
                "altitude_diff": "ELEVATION_DIFFERENCE",
                "balance": "POINT_BALANCE",
                "skyview_factor": "svf",
                "n_months": "N_MONTHS",
                "month": "MONTHS",
            },
            inplace=True,
        )
        data_test["ID"] = data_test["ID"] + data_train["ID"].max() + 1

        # In the Norway data altitude_diff is the opposite of what we are actually computing with ELEVATION_DIFFERENCE in MBM
        # See https://github.com/khsjursen/ML_MB_Norway/blob/32d8175adab27963c6ca2766f2420f24cdb72a6b/src/scripts/data_processing.py#L96
        data_train["ELEVATION_DIFFERENCE"] = -data_train["ELEVATION_DIFFERENCE"]
        data_test["ELEVATION_DIFFERENCE"] = -data_test["ELEVATION_DIFFERENCE"]

        # Apply some transformations
        data_train["aspect"] = 180 * data_train["aspect"] / np.pi
        data_train["slope"] = 180 * data_train["slope"] / np.pi
        data_train["t2m"] = data_train["t2m"] - 273.15
        data_test["aspect"] = 180 * data_test["aspect"] / np.pi
        data_test["slope"] = 180 * data_test["slope"] / np.pi
        data_test["t2m"] = data_test["t2m"] - 273.15

        # Add period column to train data
        data_train = data_train.assign(PERIOD="")
        for ID in data_train[data_train.N_MONTHS <= 8].ID.unique():
            sub = data_train[data_train.ID == ID]
            months = sub.MONTHS.to_numpy()
            if "jan" in months:
                data_train.loc[data_train.ID == ID, "PERIOD"] = "winter"
            elif "jul" in months:
                data_train.loc[data_train.ID == ID, "PERIOD"] = "summer"
        data_train.loc[data_train.N_MONTHS > 8, "PERIOD"] = "annual"
        assert data_train.PERIOD.nunique() == 3

        # Add period column to test data
        data_test = data_test.assign(PERIOD="")
        for ID in data_test[data_test.N_MONTHS <= 8].ID.unique():
            sub = data_test[data_test.ID == ID]
            months = sub.MONTHS.to_numpy()
            if "jan" in months:
                data_test.loc[data_test.ID == ID, "PERIOD"] = "winter"
            elif "jul" in months:
                data_test.loc[data_test.ID == ID, "PERIOD"] = "summer"
        data_test.loc[data_test.N_MONTHS > 8, "PERIOD"] = "annual"
        assert data_test.PERIOD.nunique() == 3

        data = pd.concat([data_train, data_test]).reset_index(drop=True)

        dataloader = DataLoader(
            self.cfg,
            data=data,
            random_seed=self.cfg.seed,
            meta_data_columns=self.cfg.metaData,
        )
        data_monthly = dataloader.data

        return data_monthly


class SourceManagerWGMS(SourceManager):
    def __init__(self, cfg, params, *args, rgi_region=None, **kwargs):
        self.train_glaciers = params["training"].get("train_glaciers")
        self.test_glaciers = params["training"].get("test_glaciers")
        self.rgi_region = rgi_region
        self.stake_sources = stakeSourcesPerRgiRegion(params)
        super().__init__(cfg, params, *args, **kwargs)

    def load_stakes_data(self):
        # TODO: for the moment the arguments are the RGIId but we should manage this properly in the future

        regions = (
            self.rgi_region
            if isinstance(self.rgi_region, (list, tuple))
            else [self.rgi_region]
        )
        frames, offset, sourcesUsed = [], 0, []
        for rgi_region in regions:
            sources = self.stake_sources.get(
                rgi_region, data_preprocessing.stakes.DEFAULT_STAKE_SOURCES
            )
            # With a surface type, the table with its spin-up rows: one year for
            # TILikeSfcModel, `cfg.sfc_spinup_years` years for TILikeAlbedoModel
            mode = config.surface_type_mode(self.cfg)
            df = data_preprocessing.stakes.load_monthly_data(
                rgi_region,
                sources,
                self.cfg,
                spinup=mode == "hydro_year",
                spinup_years=(
                    self.cfg.sfc_spinup_years
                    if mode == config.SURFACE_TYPE_ALBEDO
                    else None
                ),
            )
            # The measurement IDs restart at 0 in every region
            df["ID"] = df["ID"] + offset
            if len(df) > 0:
                offset = df["ID"].max() + 1
            frames.append(df)
            sourcesUsed += [s for s in sources if s not in sourcesUsed]
        data = pd.concat(frames, ignore_index=True)
        for source in sourcesUsed:
            _format_data_credit(*_stake_source_credits[source])

        data["aspect"] = 180 * data["aspect"] / np.pi
        data["slope"] = 180 * data["slope"] / np.pi
        data["t2m"] = data["t2m"] - 273.15

        dataloader = DataLoader(
            self.cfg,
            data=data,
            random_seed=self.cfg.seed,
            meta_data_columns=self.cfg.metaData,
        )
        data_monthly = dataloader.data

        return data_monthly
