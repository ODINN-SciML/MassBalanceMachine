import functools
import random
from typing import List
import numpy as np
import pandas as pd
import time
import torch
import tqdm
from concurrent.futures import ThreadPoolExecutor

# from papers.LSTM_CH.scripts.geodetic.geodetic_processing import (
#     prepare_geo_targets,
#     build_periods_per_glacier,
#     get_geodetic_MB,
#     create_geodetic_input,
#     has_geodetic_input,
# )

from data_processing.Dataset import Normalizer
from data_processing.gswp3_w5e5 import (
    apply_climate_source,
    replace_metadata_elevation_difference,
    DEFAULT_CLIMATE_SOURCE,
    REPLACED_COLUMNS,
)
from data_processing.utils import _rebuild_month_index
from dataloader.surface_type import (
    stake_sequences,
    grid_sequences,
    stake_runs,
    grid_runs,
)
from data_processing.utils.hydro_year import CALENDAR_COLUMNS
from config import SURFACE_TYPE_ALBEDO, surface_type_mode
from data_processing.gridded_utils import (
    create_gridded_features_RGI,
    create_gridded_features_PGO,
    create_gridded_features_GLAMOS,
    create_gridded_features_Rabatel16,
    create_gridded_features_Fischer11,
    create_gridded_features_Hagg12,
    create_gridded_features_Maurer19,
    create_gridded_features_Maurer19_Hugonnet21,
    create_gridded_features_Belart20,
    create_gridded_features_Andreassen16,
    create_gridded_features_NVE,
    geodetic_input_Hugonnet21,
    SPINUP_COLUMN,
    geodetic_target_Hugonnet21,
    geodetic_target_region_Hugonnet21,
    generate_grid_multi_years,
    geodetic_grid_area,
    geodetic_window_weights,
    load_grid_multi_years,
    load_precomputed_metadata,
    prepare_precomputed_metadata,
    spinup_years_calendar,
    window_spinup_too_early,
    windows_of_grid_multi_years,
    GEODETIC_INPUT_FN,
    WINDOW_COLUMN,
    WINDOWED_SOURCES,
)
from data_processing.pgo import pgo_target_file, geodetic_target_PGO, table_RGI62_to_PGO
from data_processing.glamos import geodetic_target_GLAMOS, table_RGI62_to_GLAMOS
from data_processing.rabatel16 import (
    geodetic_target_Rabatel16,
    table_RGI62_to_Rabatel16,
)
from data_processing.fischer11 import (
    FIRST_EPOCH as FISCHER11_FIRST_EPOCH,
    geodetic_target_Fischer11,
    table_RGI62_to_Fischer11,
)
from data_processing.hagg12 import geodetic_target_Hagg12, table_RGI62_to_Hagg12
from data_processing.maurer19 import (
    LATE_PERIOD as MAURER19_LATE_PERIOD,
    geodetic_target_Maurer19,
    geodetic_target_Maurer19_Hugonnet21,
    geodetic_target_Maurer19_with_Hugonnet21,
    table_RGI62_to_Maurer19,
)
from data_processing.belart20 import geodetic_target_Belart20, table_RGI62_to_Belart20
from data_processing.andreassen16 import (
    geodetic_target_Andreassen16,
    table_RGI62_to_Andreassen16,
)
from data_processing.nve_geodetic import (
    ID_PREFIX as NVE_ID_PREFIX,
    geodetic_target_NVE,
    table_RGI62_to_NVE,
)
from models.TorchNeuralNetworkRegressor import aggrMetadata

# The sources built on the glaciers of Maurer et al. (2019), identified by their RGI 5.0 id
MAURER19_SOURCES = ("Maurer19", "Maurer19_2000", "Maurer19_Hugonnet21")


def isNativeGlacierId(glacierName: str, geodeticSource: str) -> bool:
    """Whether `glacierName` is already expressed in the identifier scheme of
    `geodeticSource`, and therefore needs no translation from an RGI 6.2 id.

    PGO glaciers are named by their RGI v7 id, GLAMOS ones by their SGI id
    ("B36-26"), Rabatel16 ones by their GLIMS id ("G006985E45951N"), Fischer11
    ones by their Austrian inventory number ("2125"), Hagg12, Belart20 and
    Andreassen16 ones by a code of their own ("NSF", "ORA", "NIG"), which for these six
    is anything that is not an RGI id, and Maurer19 ones by their RGI 5.0 id ("RGI50-15.02201"),
    as Maurer19_2000 ones (the same glaciers over 2000-2016) and Maurer19_Hugonnet21 ones.
    NVE ones carry the prefix "NVE-" ("NVE-2297", "NVE-3113+3115+3117").
    """
    if geodeticSource == "PGO":
        return glacierName.startswith("RGI2000-v7.0-G-")
    if geodeticSource in MAURER19_SOURCES:
        return glacierName.startswith("RGI50-")
    if geodeticSource == "NVE":
        return glacierName.startswith(NVE_ID_PREFIX)
    if geodeticSource in (
        "GLAMOS",
        "Rabatel16",
        "Fischer11",
        "Hagg12",
        "Belart20",
        "Andreassen16",
    ):
        return not glacierName.startswith("RGI")
    return True


def buildGlacierMapping(glacierList, geodeticSource: str, idsWithTarget=None):
    """Map every glacier of `glacierList` onto the identifier the geodetic source
    uses for it.

    Several RGI ids mapping onto one entity is expected and kept: the Swiss inventory
    and the RGI do not cut the ice into the same glaciers, and Claridenfirn is one SGI
    glacier that RGI 6.2 splits into four. The reverse - one RGI id matching several
    entities - is dropped, see below, unless the RGI outline lies entirely in each of
    them (`frac_rgi` = 1): the entities are then nested, a glacier and a group of
    glaciers holding it (NVE), and the RGI id goes to the single one of them
    in `idsWithTarget`, the entities carrying a geodetic target, when there is one.
    """
    if isNativeGlacierId(glacierList[0], geodeticSource):
        # Glacier list already follows the source's own identifiers
        return {glacier_id: glacier_id for glacier_id in glacierList}

    # We have to find the mapping between the glacier list, which is in RGI v6, and
    # the identifiers of the geodetic source
    rgi_ids_rgi6 = glacierList
    region_id = int(
        rgi_ids_rgi6[0].split(".")[0].split("-")[1]
    )  # Use first glacier to retrieve region
    if geodeticSource == "PGO":
        table_df = table_RGI62_to_PGO(region_id)
    elif geodeticSource == "GLAMOS":
        table_df = table_RGI62_to_GLAMOS(region_id=region_id)
    elif geodeticSource == "Rabatel16":
        table_df = table_RGI62_to_Rabatel16(region_id=region_id)
    elif geodeticSource == "Fischer11":
        table_df = table_RGI62_to_Fischer11(region_id=region_id)
    elif geodeticSource == "Hagg12":
        table_df = table_RGI62_to_Hagg12(region_id=region_id)
    elif geodeticSource in MAURER19_SOURCES:
        # The periods share their glaciers and their RGI 5.0 ids
        table_df = table_RGI62_to_Maurer19(region_id=region_id)
    elif geodeticSource == "Belart20":
        table_df = table_RGI62_to_Belart20(region_id=region_id)
    elif geodeticSource == "Andreassen16":
        table_df = table_RGI62_to_Andreassen16(region_id=region_id)
    elif geodeticSource == "NVE":
        table_df = table_RGI62_to_NVE(region_id=region_id)
    else:
        raise ValueError(f"No glacier id mapping available for {geodeticSource}.")

    # A glacier is only mapped when the crosswalk gives it exactly one entity. Several
    # rows mean the RGI outline straddles two of them and there is no basis for
    # picking one; attributing a whole glacier-wide geodetic rate to the wrong entity
    # is worse than leaving that glacier out of the geodetic loss altogether.
    mapping = {}
    for rgi_id_rgi6 in rgi_ids_rgi6:
        tmp = table_df[table_df.RGIId == rgi_id_rgi6]
        if tmp.shape[0] > 1 and idsWithTarget is not None and (tmp.frac_rgi == 1).all():
            tmp = tmp[tmp.custom_id.isin(idsWithTarget)]
        if tmp.shape[0] == 1:
            mapping[rgi_id_rgi6] = tmp.custom_id.values[0]
    return mapping


def buildGlacierMappingMultiSource(glacierList, glacierIdsPerSource):
    """Map every glacier of `glacierList` onto its identifier in one of several
    geodetic sources.

    Unlike `buildGlacierMapping`, the list may mix identifier schemes, e.g. SGI ids
    ("B36-26"), GLIMS ids ("G006985E45951N") and RGI 6.2 ids. A glacier already
    expressed in the identifiers of a source is attributed to the source whose target
    holds it: GLAMOS, Rabatel16, Fischer11, Hagg12, Belart20 and Andreassen16 ids all count as native to each source, so only
    the target tells them apart. Maurer19 ids (RGI 5.0) are native to Maurer19 only. RGI 6.2 ids go through the crosswalk of every source.

    Args:
        glacierIdsPerSource: {source: identifiers carrying a geodetic target in it}.

    Returns {source: {glacier of glacierList: identifier in that source}}. A glacier
    that is mapped by two sources raises, since its geodetic data would be ambiguous.
    """
    mapping = {source: {} for source in glacierIdsPerSource}
    rgi_ids = []
    for glacier in glacierList:
        owners = [
            source
            for source, ids in glacierIdsPerSource.items()
            if isNativeGlacierId(glacier, source) and glacier in ids
        ]
        assert (
            len(owners) <= 1
        ), f"Glacier {glacier} has a geodetic target in several sources: {owners}."
        if owners:
            mapping[owners[0]][glacier] = glacier
        elif not any(isNativeGlacierId(glacier, s) for s in glacierIdsPerSource):
            rgi_ids.append(glacier)
        # A native id that no target holds has no geodetic data, like an RGI id the
        # crosswalks leave unmapped, and is left out.

    if len(rgi_ids) > 0:
        for source, ids in glacierIdsPerSource.items():
            for rgi_id, glacier_id in buildGlacierMapping(
                rgi_ids, source, idsWithTarget=ids
            ).items():
                # Only the entities carrying a target matter: an RGI outline matched to
                # an entity without data in this source is not a conflict
                if glacier_id in ids:
                    mapping[source][rgi_id] = glacier_id

    seen = {}
    for source, source_mapping in mapping.items():
        for glacier in source_mapping:
            assert (
                glacier not in seen
            ), f"Glacier {glacier} is mapped by both {seen[glacier]} and {source}."
            seen[glacier] = source
    return mapping


def windowedSourceTarget(source: str, options: dict):
    """Geodetic target of a windowed source and the function generating its grids."""
    if source == "PGO":
        return (
            geodetic_target_PGO(pgo_target_file(), **options),
            create_gridded_features_PGO,
        )
    if source == "GLAMOS":
        return geodetic_target_GLAMOS(**options), create_gridded_features_GLAMOS
    if source == "Rabatel16":
        return geodetic_target_Rabatel16(**options), create_gridded_features_Rabatel16
    if source == "Fischer11":
        # The grids must be built on the inventory the periods were selected for
        epoch = options.get("epoch", FISCHER11_FIRST_EPOCH)
        assert (
            epoch is not None
        ), "Fischer11 periods of both inventories cannot share one grid."
        return geodetic_target_Fischer11(**options), functools.partial(
            create_gridded_features_Fischer11, epoch=epoch
        )
    if source == "Hagg12":
        return geodetic_target_Hagg12(**options), create_gridded_features_Hagg12
    if source == "Maurer19":
        return geodetic_target_Maurer19(**options), create_gridded_features_Maurer19
    if source == "Maurer19_2000":
        # The glaciers of Maurer19, used for evaluation, gridded on the outlines of 2000
        # in a tree of its own. The target is the 2000-2016 period of Maurer19, or with
        # `target="Hugonnet21"` the balance of Hugonnet et al. (2021) over
        # `hugonnet_period`, see `geodetic_target_Maurer19_Hugonnet21`.
        options = dict(options)
        target = options.pop("target", "Maurer19")
        gridded = functools.partial(create_gridded_features_Maurer19, epoch=2000)
        if target == "Hugonnet21":
            return (
                geodetic_target_Maurer19_Hugonnet21(**{"verbose": False, **options}),
                gridded,
            )
        assert target == "Maurer19", f"Maurer19_2000 has no target {target}."
        # The coverage selects the glaciers on the calibration period 1975-2000, as
        # for Hugonnet21, not on the coverage of 2000-2016
        min_coverage = options.pop("min_coverage", None)
        if min_coverage is not None:
            kept = geodetic_target_Maurer19(
                min_coverage=min_coverage,
                glacier_ids_to_keep=options.get("glacier_ids_to_keep"),
                verbose=False,
            ).RGIId
            options["glacier_ids_to_keep"] = list(kept)
        # Several hundred glaciers of the 2000-2016 product have no outline (no
        # 1975-2000 netCDF), so their list is only printed on request.
        assert (
            options.get("period", MAURER19_LATE_PERIOD) == MAURER19_LATE_PERIOD
        ), f"Maurer19_2000 covers {MAURER19_LATE_PERIOD}, not {options['period']}."
        return (
            geodetic_target_Maurer19(
                **{"verbose": False, **options, "period": MAURER19_LATE_PERIOD}
            ),
            gridded,
        )
    if source == "Maurer19_Hugonnet21":
        # Maurer19 1975-2000 on the 1975 outlines, then Hugonnet21 over
        # `hugonnet_period` (2000-2010 by default) on the outlines of 2000
        return (
            geodetic_target_Maurer19_with_Hugonnet21(**options),
            create_gridded_features_Maurer19_Hugonnet21,
        )
    if source == "Belart20":
        return geodetic_target_Belart20(**options), create_gridded_features_Belart20
    if source == "Andreassen16":
        return (
            geodetic_target_Andreassen16(**options),
            create_gridded_features_Andreassen16,
        )
    if source == "NVE":
        return (
            geodetic_target_NVE(**options),
            create_gridded_features_NVE,
        )
    raise ValueError(f"Unknown windowed geodetic source {source}.")


def buildPGOMapping(glacierList):
    return buildGlacierMapping(glacierList, "PGO")


class GeoDataLoader:
    """
    The class that handles both stakes and geodetic data loading. It prepares the
    features and the metadata and add extra columns for the aggregations. It also
    retrieves the ground truth values.

    Args:
        cfg (config.Config): Configuration instance.
        glacierList (list of str): List of glaciers to use in the instanciated
            dataloader.
        trainStakesDf (pd.DataFrame): A pandas dataframe containing the training stake data.
        valStakesDf (pd.DataFrame): A pandas dataframe containing the validation stake data.
        ignoreStakesWithoutGeo (bool): Whether to discard stake measurements whose glacier
            don't have geodetic data.
    """

    def __init__(
        self,
        cfg,
        glacierList: List[str],
        trainStakesDf: pd.DataFrame,
        months_head_pad: list[str],
        months_tail_pad: list[str],
        valStakesDf: pd.DataFrame = None,
        glacierListVal: List[str] = [],
        glacierListGeo=None,
        glacierListValGeo=None,
        ignoreStakesWithoutGeo: bool = False,
        geodeticSource: (
            str | list[str]
        ) = "Hugonnet21",  # a list combines several windowed sources, see `_prepareGeoDataWindowed`
        preloadGeodetic: bool = False,
        keyGlacierSel: str = "GLACIER",
        geoGlaciers: str = "stakes",
        ignoreGlaciers: list[str] = [],
        device=torch.device("cpu"),
        allStakesPerIter=False,
        additionalYears=[],  # years for which to ensure the gridded products are generated in addition to what is required to process the dataset (which is based on the geodeticSource argument); this is used only when geoGlaciers="stakes"
        noGeo=False,
        geodeticSourceOptions: dict = None,  # extra options handed to the geodetic target of `geodeticSource`, keyed by source when several are given; see `_prepareGeoDataWindowed`
    ) -> None:
        self.cfg = cfg
        # Runs of the stakes of TILikeAlbedoModel per glacier, see
        # `_metadata_groups_stakes`
        self._sfcRunsCache = {}
        # With TILikeAlbedoModel, the windows of the grid of every glacier that are
        # kept, and the windows its grid was generated on, see `_syncAlbedoWindows`
        self._windowIds = {}
        self._gridPeriods = {}
        self.glacierList = (
            glacierList.copy() if glacierList is not None else None
        )  # Copy for shuffling
        self.glacierListVal = (
            glacierListVal.copy()
        )  # Copy just in case but we don't shuffle this
        if self.glacierList is not None:
            random.shuffle(self.glacierList)
        self.indGlacier = 0
        self.indGlacierVal = 0
        self.indGlacierGeo = 0
        self.indGlacierValGeo = 0
        self.indGlacierAllGeo = 0
        self.periodToInt = {"annual": 0, "winter": 1, "summer": 2}

        _, self.month_pos = _rebuild_month_index(months_head_pad, months_tail_pad)
        self.months_head_pad = months_head_pad

        self.geodeticSource = geodeticSource
        self.preloadGeodetic = preloadGeodetic
        self.keyGlacierSel = keyGlacierSel
        self.trainStakesDf = self._checkSpinup(trainStakesDf)
        self.valStakesDf = self._checkSpinup(valStakesDf)
        self.geoGlaciers = geoGlaciers
        self.ignoreGlaciers = ignoreGlaciers
        self.device = device
        self.allStakesPerIter = allStakesPerIter
        self.additionalYears = additionalYears
        if isinstance(geodeticSource, (list, tuple)):
            # Several sources are combined glacier by glacier, which only the windowed
            # sources support: each glacier keeps the grids and the target of its own
            # source, see `sourceOfGlacier`
            self.geodeticSources = list(geodeticSource)
            assert (
                len(self.geodeticSources) > 0
            ), "The list of geodetic sources is empty."
            assert len(set(self.geodeticSources)) == len(
                self.geodeticSources
            ), f"A geodetic source is given twice in {self.geodeticSources}."
            assert set(self.geodeticSources) <= WINDOWED_SOURCES, (
                f"Only the windowed sources {sorted(WINDOWED_SOURCES)} can be combined, "
                f"not {self.geodeticSources}."
            )
            options = geodeticSourceOptions or {}
            unknown = set(options).difference(self.geodeticSources)
            assert not unknown, (
                "With several geodetic sources the options are keyed by source, but "
                f"{sorted(unknown)} is not one of {self.geodeticSources}."
            )
            self.geodeticSourceOptions = {
                source: options.get(source) or {} for source in self.geodeticSources
            }
        else:
            self.geodeticSources = (
                [geodeticSource] if geodeticSource is not None else []
            )
            self.geodeticSourceOptions = {geodeticSource: geodeticSourceOptions or {}}
        self.isWindowed = len(self.geodeticSources) > 0 and set(
            self.geodeticSources
        ) <= set(WINDOWED_SOURCES)
        # Source of every glacier carrying windowed geodetic data, keyed by its
        # identifier in that source
        self.sourceOfGlacier = {}
        # Geodetic window weights of every glacier, see `_geoWindowWeights`
        self._window_weights = {}

        if valStakesDf is not None:
            assert (
                len(glacierListVal) > 0
            ), "If validation data stakes are provided you need to provide a list of validation glaciers."
        else:
            assert (
                len(glacierListVal) == 0
            ), "If validation data stakes are not provided we don't expect a list of validation glaciers."

        # Prepare geodetic data
        if not noGeo:
            self.prepareGeoData()
            # Read once here rather than from the grids at every call, see `geodetic_areas`
            self.geodeticAreas = self._readGeodeticAreas()
        else:
            # No glacier carries geodetic data, so that the methods iterating over them
            # (onEpochEnd, lenGeo, hasGeo, ...) still work on stakes only
            self.glaciersWithGeo = []
            self.glaciersValWithGeo = []
            self.glaciersAllWithGeo = []
            self.glacier_id_map = {}
            self.glacier_id_map_val = {}
            self.geodeticAreas = {}
        self.glacierListGeo = self.glaciersWithGeo
        self.glacierListValGeo = self.glaciersValWithGeo
        self.glacierListAllGeo = self.glaciersAllWithGeo
        if ignoreStakesWithoutGeo:
            raise NotImplementedError(
                "We need to implement an intersection between glaciersWithGeo and train/validation glaciers"
            )
            self.glacierList = self.glaciersWithGeo
            self.glacierListGeo = self.glaciersWithGeo  # TODO: change this
            self.glacierListValGeo = self.glaciersValWithGeo  # TODO: change this
            self.glacierListAllGeo = self.glaciersAllWithGeo  # TODO: change this

        if not noGeo:
            if self.preloadGeodetic:
                if self.geodeticSource == "Hugonnet21":
                    print("Preloading Hugonnet21 geodetic grids")
                    self.df_X_geod = {}
                    for rgi_id in tqdm.tqdm(
                        self.glaciersWithGeo + self.glaciersValWithGeo
                    ):
                        self.df_X_geod[rgi_id] = self._withClimate(
                            geodetic_input_Hugonnet21(
                                rgi_id, years=self.years, **self._gridSpinup()
                            )
                        )
                elif self.isWindowed:
                    print(f"Preloading {self.geodeticSource} geodetic grids")
                    self.df_X_geod = {}
                    for glacier_id in tqdm.tqdm(
                        self.glaciersWithGeo + self.glaciersValWithGeo
                    ):
                        geodetic_input = GEODETIC_INPUT_FN[self.sourceOf(glacier_id)]
                        self.df_X_geod[glacier_id] = self._withClimate(
                            geodetic_input(
                                glacier_id,
                                time_range=self.periods_per_glacier[glacier_id],
                                **self._gridSpinup(),
                            )
                        )
                else:
                    raise ValueError(f"Unknown geodetic source {self.geodeticSource}.")
            elif self.geodeticSource is not None:
                self.df_X_geod = None
                if self.geodeticSource == "Hugonnet21":
                    print("Preparing Hugonnet21 geodetic grids")
                    for rgi_id in tqdm.tqdm(
                        self.glaciersWithGeo + self.glaciersValWithGeo
                    ):
                        generate_grid_multi_years(
                            rgi_id,
                            self.years,
                            "Hugonnet21",
                            **self._gridSpinup(),
                        )
                        if self._emptyAlbedoGrid(rgi_id, self.years, "Hugonnet21"):
                            continue
                        prepare_precomputed_metadata(
                            rgi_id,
                            self.years,
                            "Hugonnet21",
                            self.cfg.featureColumns,
                            **self._gridSpinup(),
                        )
                elif self.isWindowed:
                    print(f"Preparing {self.geodeticSource} geodetic grids")
                    for glacier_id in tqdm.tqdm(
                        self.glaciersWithGeo + self.glaciersValWithGeo
                    ):
                        generate_grid_multi_years(
                            glacier_id,
                            self.periods_per_glacier[glacier_id],
                            self.sourceOf(glacier_id),
                            **self._gridSpinup(),
                        )
                        if self._emptyAlbedoGrid(
                            glacier_id,
                            self.periods_per_glacier[glacier_id],
                            self.sourceOf(glacier_id),
                        ):
                            continue
                        prepare_precomputed_metadata(
                            glacier_id,
                            self.periods_per_glacier[glacier_id],
                            self.sourceOf(glacier_id),
                            self.cfg.featureColumns,
                            **self._gridSpinup(),
                        )
                else:
                    raise ValueError(f"Unknown geodetic source {self.geodeticSource}.")
            if self._albedoSurfaceType() and self.geodeticSource is not None:
                self._syncAlbedoWindows()

        if not noGeo and self.df_X_geod is not None:
            self.precomputed_meta = {}
            for rgi_id in self.glaciersWithGeo + self.glaciersValWithGeo:
                self.precomputed_meta[rgi_id] = self._metadata_groups(
                    self.df_X_geod[rgi_id]
                )
        else:
            self.precomputed_meta = None

        if self.allStakesPerIter:
            self.precomputed_meta_stakes = (
                self._metadata_groups_stakes(self.trainStakesDf)
                if self.trainStakesDf is not None
                else None
            )
        else:
            self.precomputed_meta_stakes = None

        self.normalizer = Normalizer({k: cfg.bnds[k] for k in cfg.featureColumns})

        self._prefetch_depth = 3
        self._geo_executor = ThreadPoolExecutor(max_workers=self._prefetch_depth)

    def prepareGeoData(self) -> None:
        if self.geodeticSource == "Hugonnet21":
            stakesDf = (
                self.trainStakesDf
                if self.valStakesDf is None
                else pd.concat(
                    (self.trainStakesDf, self.valStakesDf), ignore_index=True
                )
            )
            # TODO: implement this in a more clever way
            if self.geoGlaciers == "stakes":
                # rgi_ids = list(stakesDf.RGIId.unique())
                rgi_ids = list(set(self.glacierList).union(self.glacierListVal))
                for g in self.ignoreGlaciers:
                    if g in rgi_ids:
                        rgi_ids.remove(g)
                self.years = list(range(2000, 2020)) + self.additionalYears
                create_gridded_features_RGI(
                    self.cfg, rgi_ids, years=self._gridYearsHugonnet()
                )
                geo_target_data = geodetic_target_Hugonnet21(rgi_ids)
            elif "region-" in self.geoGlaciers:
                s = self.geoGlaciers.split("-")
                region_id = int(s[1])
                thres_area = float(s[2])
                geo_target_data = geodetic_target_region_Hugonnet21(
                    region_id, thres_area
                )
                rgi_ids = list(geo_target_data.keys())
                for g in self.ignoreGlaciers:
                    if g in rgi_ids:
                        rgi_ids.remove(g)
                self.years = list(range(2000, 2020))
                create_gridded_features_RGI(
                    self.cfg, rgi_ids, years=self._gridYearsHugonnet()
                )
            self.periods_per_glacier = {}
            self.y_target_geo = {}
            self.err_target_geo = {}
            self.glaciersWithGeo = []
            for rgi_id in rgi_ids:
                if rgi_id in geo_target_data:
                    mean_pmb = geo_target_data[rgi_id]["mean"]
                    err_pmb = geo_target_data[rgi_id]["err"]
                    self.periods_per_glacier[rgi_id] = [(2000, 2020)]
                    self.y_target_geo[rgi_id] = np.array([mean_pmb])
                    self.err_target_geo[rgi_id] = np.array([err_pmb])
                    self.glaciersWithGeo.append(rgi_id)
            if self.valStakesDf is None:
                self.glaciersValWithGeo = []
            else:
                # Split glaciersWithGeo into validation and training glaciers
                # self.glaciersValWithGeo = list(set(self.valStakesDf.RGIId.unique()).intersection(self.glaciersWithGeo))
                # self.glaciersWithGeo = list(set(self.trainStakesDf.RGIId.unique()).intersection(self.glaciersWithGeo))
                trainNoValGlaciers = set(self.glacierList).difference(
                    self.glacierListVal
                )
                self.glaciersValWithGeo = list(
                    set(self.glacierListVal).intersection(self.glaciersWithGeo)
                )
                self.glaciersWithGeo = list(
                    set(trainNoValGlaciers).intersection(self.glaciersWithGeo)
                )
            self.glaciersAllWithGeo = list(
                set(self.glaciersWithGeo).union(self.glaciersValWithGeo)
            )
        elif self.isWindowed:
            self._prepareGeoDataWindowed()
        # else:
        #     # This works only with Swiss data
        #     geodetic_mb = get_geodetic_MB(self.cfg)
        #     self.periods_per_glacier, _ = build_periods_per_glacier(geodetic_mb)
        #     self.y_target_geo = prepare_geo_targets(
        #         geodetic_mb, self.periods_per_glacier
        #     )
        #     self.err_target_geo = {}

        #     self.glaciersWithGeo = []
        #     for g in self.glacierList:
        #         if g in self.periods_per_glacier and has_geodetic_input(
        #             self.cfg, g, self.periods_per_glacier
        #         ):
        #             self.glaciersWithGeo.append(g)
        #             self.err_target_geo[g] = (
        #                 self.y_target_geo[g] * 0
        #             )  # Needed in the geodetic loss, so we just fill with zeros
        #     print(
        #         f"Geodetic data contain {len(self.glaciersWithGeo)} glaciers out of {len(self.glacierList)}."
        #     )

    def _prepareGeoDataWindowed(self) -> None:
        """Prepare a geodetic source whose target covers an arbitrary date window
        rather than a fixed set of calendar years.

        PGO, GLAMOS and Rabatel16 share this shape: a table with one row per window,
        each with its own rate, identifiers of their own that the RGI 6.2 glacier list
        has to be mapped onto, and grids built on the source's own outlines over
        exactly the years the windows span. PGO and Rabatel16 have one window per
        glacier, GLAMOS one or several.

        `geodeticSourceOptions` is forwarded to the source's target function. It
        matters for GLAMOS, whose windows reach back to the 19th century: pass
        `min_year` to keep the selection inside the climate forcing, along with
        `max_year`, `min_window_years` and `min_covered` to choose which windows are
        eligible at all, and `multi_period` to keep several windows per glacier
        (see `data_processing.glamos.select_glamos_windows`). Rabatel16 requires
        `start_year` and `end_year`, the hydrological years its annual balances are
        summed over (see `data_processing.rabatel16.geodetic_target_Rabatel16`).
        Fischer11 takes `epoch`, the Austrian inventory its periods and grids are built
        on, along with `max_year` and `min_year` (see
        `data_processing.fischer11.geodetic_target_Fischer11`). Hagg12 takes the same
        `max_year`, `min_year` and `min_period_years` (see
        `data_processing.hagg12.geodetic_target_Hagg12`). Maurer19 has a single
        1975-2000 period per glacier and takes `min_coverage`, the least percentage
        of a glacier covered by data (see
        `data_processing.maurer19.geodetic_target_Maurer19`). Maurer19_Hugonnet21 adds
        to it the period `hugonnet_period` of Hugonnet et al. (2021), gridded on the
        outlines of 2000 (see
        `data_processing.maurer19.geodetic_target_Maurer19_with_Hugonnet21`). Belart20 takes the
        arguments of Hagg12, and keeps by default a chain of non-overlapping periods
        per glacier (see `data_processing.belart20.geodetic_target_Belart20`).
        Andreassen16 takes the arguments of Hagg12 too, and leaves out the calving
        Austdalsbreen unless `exclude_calving=False` (see
        `data_processing.andreassen16.geodetic_target_Andreassen16`). NVE
        takes the arguments of Belart20 and `exclude_calving`, and `max_area_ratio`,
        the largest mismatch between the surveyed area and the outlines of the
        period, the GAO outlines of 1947-1985 before 1985 and RGI 6.2 after (see
        `data_processing.nve_geodetic.geodetic_target_NVE`). An RGI outline
        lying in a glacier and in a group of glaciers of NVE goes to the one
        carrying a target (see `buildGlacierMapping`).

        GLAMOS, Rabatel16, Fischer11, Hagg12, Belart20 and NVE also take `periods`,
        {entity id: [[y0, y1], ...]}, which names the windows of every entity: this is
        how a split by glacier and window gives each side its own windows of one entity
        (see the target function of each source for the years the pairs hold).

        Several windowed sources can be combined, e.g. `geodeticSource=["GLAMOS",
        "Rabatel16"]` with `geodeticSourceOptions={"GLAMOS": {...}, "Rabatel16":
        {...}}`. Every glacier then keeps the target, the windows and the grids of its
        own source, recorded in `sourceOfGlacier`, and the glacier lists may mix the
        identifiers of the sources with RGI 6.2 ids (see
        `buildGlacierMappingMultiSource`).
        """
        assert len(self.additionalYears) == 0, (
            "Option additionalYears is not available yet with "
            f"{self.geodeticSource} geodetic data."
        )

        targets = {
            source: windowedSourceTarget(source, self.geodeticSourceOptions[source])
            for source in self.geodeticSources
        }
        multiSource = isinstance(self.geodeticSource, (list, tuple))

        def mapGlaciers(glacierList):
            if multiSource:
                return buildGlacierMappingMultiSource(
                    glacierList,
                    {s: set(dfGeo.RGIId) for s, (dfGeo, _) in targets.items()},
                )
            # A single source keeps its historical mapping, which also retains the
            # entities without a target. The target only settles an RGI outline
            # lying in nested entities.
            (source,) = self.geodeticSources
            dfGeo, _ = targets[source]
            return {
                source: buildGlacierMapping(
                    glacierList, source, idsWithTarget=set(dfGeo.RGIId)
                )
            }

        if self.glacierList is None:
            # We are working with geodetic data only, no need to map RGI62 IDs to the
            # identifiers of the geodetic source
            glacier_id_map = {
                s: {g: g for g in dfGeo.RGIId.unique()}
                for s, (dfGeo, _) in targets.items()
            }
            glacier_id_map_val = {s: {} for s in targets}
        else:
            glacier_id_map = mapGlaciers(self.glacierList)
            glacier_id_map_val = {s: {} for s in targets}
            if len(self.glacierListVal) > 0:
                glacier_id_map_val = mapGlaciers(self.glacierListVal)
        self.glacier_id_map = {
            g: glacier_id
            for m in glacier_id_map.values()
            for g, glacier_id in m.items()
        }
        self.glacier_id_map_val = {
            g: glacier_id
            for m in glacier_id_map_val.values()
            for g, glacier_id in m.items()
        }

        self.years = None
        self.periods_per_glacier = {}
        self.y_target_geo = {}
        self.err_target_geo = {}
        self.glaciersWithGeo = []
        self.sourceOfGlacier = {}
        glacier_ids_val_all = []
        for source, (dfGeo, create_gridded_features) in targets.items():
            glacier_ids_val = list(glacier_id_map_val[source].values())
            glacier_ids = list(
                set(glacier_id_map[source].values()).union(glacier_ids_val)
            )
            for g in self.ignoreGlaciers:
                if g in glacier_ids:
                    glacier_ids.remove(g)
                if g in glacier_ids_val:
                    glacier_ids_val.remove(g)

            windows = {}
            for glacier_id in glacier_ids:
                tmp = dfGeo[dfGeo.RGIId == glacier_id].sort_values("FROM_DATE")
                if len(tmp) > 0 and self._albedoSurfaceType():
                    tmp = self._dropEarlyWindows(glacier_id, tmp)
                if len(tmp) > 0:
                    windows[glacier_id] = tmp
            time_ranges = {
                glacier_id: list(zip(tmp.FROM_DATE.values, tmp.TO_DATE.values))
                for glacier_id, tmp in windows.items()
            }
            if len(time_ranges) > 0:
                create_gridded_features(self.cfg, time_ranges)

            for glacier_id, tmp in windows.items():
                assert glacier_id not in self.sourceOfGlacier, (
                    f"Glacier {glacier_id} has a geodetic target in both "
                    f"{self.sourceOfGlacier[glacier_id]} and {source}."
                )
                self.sourceOfGlacier[glacier_id] = source
                # One entry per window, in the order of `periods_per_glacier`
                self.periods_per_glacier[glacier_id] = time_ranges[glacier_id]
                self.y_target_geo[glacier_id] = tmp.mwe_per_year.to_numpy()
                self.err_target_geo[glacier_id] = tmp.sigma_mwe_per_year.to_numpy()
                self.glaciersWithGeo.append(glacier_id)
            glacier_ids_val_all.extend(glacier_ids_val)

        # Split glaciersWithGeo into validation and training glaciers
        self.glaciersValWithGeo = list(
            set(self.glaciersWithGeo).intersection(glacier_ids_val_all)
        )
        self.glaciersWithGeo = list(
            set(self.glaciersWithGeo).difference(self.glaciersValWithGeo)
        )
        self.glaciersAllWithGeo = list(
            set(self.glaciersWithGeo).union(self.glaciersValWithGeo)
        )

    def _dropEarlyWindows(self, glacier_id: str, windows: pd.DataFrame) -> pd.DataFrame:
        """The geodetic windows (rows with FROM_DATE and TO_DATE) of a glacier without
        those whose spin-up from bare ice would start before 1 October 1950 with
        `TILikeAlbedoModel` (`gridded_utils.window_spinup_too_early`,
        SFC_SPINUP_DESIGN.md section 7.3), with a printed message."""
        early = np.array(
            [
                window_spinup_too_early((start, end), self.cfg.sfc_spinup_years)
                for start, end in zip(windows.FROM_DATE.values, windows.TO_DATE.values)
            ],
            dtype=bool,
        )
        if early.any():
            dropped = ", ".join(
                f"{pd.Timestamp(a).date()} - {pd.Timestamp(b).date()}"
                for a, b in zip(
                    windows.FROM_DATE.values[early], windows.TO_DATE.values[early]
                )
            )
            print(
                f"Surface type: {early.sum()} of {len(windows)} geodetic windows of "
                f"{glacier_id} dropped, their {self.cfg.sfc_spinup_years}-year spin-up "
                f"would start before 1950-10: {dropped}."
            )
        return windows[~early]

    def _syncAlbedoWindows(self) -> None:
        """With `TILikeAlbedoModel`, keep the geodetic windows of every glacier that its
        grid holds: the generation of the grid drops the windows whose spin-up has a
        month without climate (`gridded_utils._geodetic_input_per_window`). Their
        targets, errors and areas are dropped with them, and a glacier left without a
        window is removed from the glaciers with geodetic data. The windows kept are
        recorded in `_windowIds`, for `_geoWindowWeights`."""
        for glacierId in list(self.glaciersAllWithGeo):
            periods = self.periods_per_glacier[glacierId]
            if self.df_X_geod is not None:
                df = self.df_X_geod[glacierId]
                held = set(df[WINDOW_COLUMN].unique()) if WINDOW_COLUMN in df else set()
            else:
                held = set(
                    windows_of_grid_multi_years(
                        glacierId,
                        self._gridKey(glacierId),
                        self.sourceOf(glacierId),
                        self.cfg.sfc_spinup_years,
                    )
                )
            # A Hugonnet21 grid also holds units without target (its additional years)
            kept = [k for k in range(len(periods)) if k in held]
            if len(kept) < len(periods):
                print(
                    f"Surface type: {len(periods) - len(kept)} geodetic windows of "
                    f"{glacierId} dropped, their spin-up has months without climate."
                )
            self.periods_per_glacier[glacierId] = [periods[k] for k in kept]
            self.y_target_geo[glacierId] = self.y_target_geo[glacierId][kept]
            self.err_target_geo[glacierId] = self.err_target_geo[glacierId][kept]
            if glacierId in self.geodeticAreas:
                self.geodeticAreas[glacierId] = self.geodeticAreas[glacierId][kept]
            self._windowIds[glacierId] = kept
            if self.isWindowed:
                self._gridPeriods[glacierId] = periods
            if len(kept) == 0:
                for glaciers in (
                    self.glaciersWithGeo,
                    self.glaciersValWithGeo,
                    self.glaciersAllWithGeo,
                ):
                    if glacierId in glaciers:
                        glaciers.remove(glacierId)

    def _emptyAlbedoGrid(self, glacierId: str, years, source: str) -> bool:
        """Whether the grid of `TILikeAlbedoModel` of a glacier lost all its windows at
        its generation (see `_syncAlbedoWindows`); always False with another model."""
        return self._albedoSurfaceType() and not windows_of_grid_multi_years(
            glacierId, years, source, self.cfg.sfc_spinup_years
        )

    def _gridKey(self, glacierId: str):
        """`years` argument of the multi-year grid functions of a glacier: the years of
        the Hugonnet21 grids, the windows of the glacier for a windowed source."""
        if self.geodeticSource == "Hugonnet21":
            return self.years
        return self._gridPeriods.get(glacierId, self.periods_per_glacier[glacierId])

    def sourceOf(self, glacierId: str) -> str:
        """Geodetic source whose grids and target a glacier uses, `glacierId` being
        its identifier in that source."""
        if self.isWindowed:
            return self.sourceOfGlacier[glacierId]
        return self.geodeticSource

    def _toSourceGlacierId(self, glacierName: str) -> str:
        """Translate an RGI 6.2 glacier name into the identifier the geodetic source
        uses, leaving it alone if it already is one."""
        if not self.isWindowed:
            return glacierName
        if any(isNativeGlacierId(glacierName, s) for s in self.geodeticSources):
            return glacierName
        return (
            self.glacier_id_map.get(glacierName) or self.glacier_id_map_val[glacierName]
        )

    def geodetic_periods(self, g):
        return self.periods_per_glacier[self._toSourceGlacierId(g)]

    def geodetic_areas(self, g) -> np.ndarray:
        """Area in km² of the grid every geodetic window of `g` is averaged over, in the
        order of `geodetic_periods`. Read at instantiation, see `_readGeodeticAreas`."""
        return self.geodeticAreas[self._toSourceGlacierId(g)]

    def _readGeodeticAreas(self) -> dict:
        """Area of every geodetic window of every glacier of the dataloader, train and
        validation sides, from its grid (`gridded_utils.geodetic_grid_area`), read on the
        first year of the window: a window of `Maurer19_Hugonnet21` or of `NVE` is on the
        outlines of its own epoch (`gridded_utils.grid_tree`).

        Returns {glacier id in its source: np.ndarray, one area per window, km²}.
        """
        areas = {}
        for glacierId in self.glaciersWithGeo + self.glaciersValWithGeo:
            source = self.sourceOf(glacierId)
            if self.isWindowed:
                years = [
                    pd.Timestamp(start).year
                    for start, _ in self.periods_per_glacier[glacierId]
                ]
            else:
                # Hugonnet21: a single 2000-2020 window, its periods given as years
                years = [self.years[0]]
            areas[glacierId] = np.array(
                [geodetic_grid_area(glacierId, year, source) for year in years]
            )
        return areas

    def elevation_diff_range(self, g: str):
        assert self.hasGeo(g)
        g = self._toSourceGlacierId(g)
        if self.df_X_geod is None:
            if self.geodeticSource == "Hugonnet21":
                df_X_geod = load_grid_multi_years(
                    g, self.years, "Hugonnet21", **self._gridSpinup()
                )
            else:
                df_X_geod = load_grid_multi_years(
                    g,
                    self._gridKey(g),
                    self.sourceOf(g),
                    **self._gridSpinup(),
                )
            df_X_geod = self._withClimate(df_X_geod)
            precomputed_meta = self._metadata_groups(df_X_geod)
        else:
            if self.preloadGeodetic:
                df_X_geod = self.df_X_geod[g]
            else:
                df_X_geod = self.df_X_geod
            if self.precomputed_meta is not None:
                precomputed_meta = self.precomputed_meta[g]
            else:
                precomputed_meta = self._metadata_groups(df_X_geod)
        return (
            precomputed_meta["metadata"].ELEVATION_DIFFERENCE.min(),
            precomputed_meta["metadata"].ELEVATION_DIFFERENCE.max(),
        )

    def onEpochEnd(self) -> None:
        random.shuffle(self.glacierList)
        random.shuffle(self.glacierListGeo)
        self.indGlacier = 0
        self.indGlacierVal = 0
        self.indGlacierGeo = 0
        self.indGlacierValGeo = 0
        self.indGlacierAllGeo = 0

    def __len__(self):
        return len(self.glacierList)

    def lenVal(self):
        return len(self.glacierListVal)

    def lenGeo(self):
        return len(self.glacierListGeo)

    def lenValGeo(self):
        return len(self.glacierListValGeo)

    def glaciers(self):
        """
        Iterator that returns a glacier as a string each time it is called.
        """
        while self.indGlacier < len(self.glacierList):
            yield self.glacierList[self.indGlacier]
            self.indGlacier += 1
        self.indGlacier = 0

    def glaciersVal(self):
        """
        Iterator that returns a glacier as a string each time it is called.
        """
        while self.indGlacierVal < len(self.glacierListVal):
            yield self.glacierListVal[self.indGlacierVal]
            self.indGlacierVal += 1
        self.indGlacierVal = 0

    def glaciersGeo(self):
        """
        Iterator that returns a glacier in the list of geodetic available glaciers as a string each time it is called.
        """
        # TODO: make sure that we don't use val glaciers during training
        while self.indGlacierGeo < len(self.glacierListGeo):
            yield self.glacierListGeo[self.indGlacierGeo]
            self.indGlacierGeo += 1
        self.indGlacierGeo = 0

    def glaciersValGeo(self):
        """
        Iterator that returns a glacier in the list of geodetic available glaciers as a string each time it is called.
        """
        while self.indGlacierValGeo < len(self.glacierListValGeo):
            yield self.glacierListValGeo[self.indGlacierValGeo]
            self.indGlacierValGeo += 1
        self.indGlacierValGeo = 0

    def glaciersAllGeo(self):
        """
        Iterator that returns a glacier in the list of geodetic available glaciers as a string each time it is called.
        It corresponds to the union of glaciersGeo() and glaciersValGeo()
        """
        while self.indGlacierAllGeo < len(self.glacierListAllGeo):
            yield self.glacierListAllGeo[self.indGlacierAllGeo]
            self.indGlacierAllGeo += 1
        self.indGlacierAllGeo = 0

    def _surfaceType(self) -> bool:
        """Whether the model has the surface type of `TILikeSfcModel` (one-year
        spin-up, hydrological-year sequences), see `cli.common.setSurfaceType`."""
        return surface_type_mode(self.cfg) == "hydro_year"

    def _albedoSurfaceType(self) -> bool:
        """Whether the model is a `TILikeAlbedoModel` (multi-year spin-up, runs per
        measurement), see `cli.common.setSurfaceType`."""
        return surface_type_mode(self.cfg) == SURFACE_TYPE_ALBEDO

    def _gridSpinup(self) -> dict:
        """Keyword arguments of the geodetic grid functions of `gridded_utils`
        (`load_grid_multi_years`, `geodetic_input_*`, ...) for the surface type of the
        model: `spinup` for `TILikeSfcModel` (or none), `sfc_spinup_years` for
        `TILikeAlbedoModel`, whose grids have the runs per window (`_sfc<N>`)."""
        if self._albedoSurfaceType():
            return {"sfc_spinup_years": self.cfg.sfc_spinup_years}
        return {"spinup": self._surfaceType()}

    def _gridYearsHugonnet(self):
        """Years of the Hugonnet21 grids to generate: `self.years`, and with a
        surface type the years whose October to December it spins up on, see
        `gridded_utils.spinup_years_calendar`. With `TILikeAlbedoModel`, the years of the
        multi-year spin-up of every unit of `gridded_utils.hugonnet21_units`."""
        if self._albedoSurfaceType():
            return sorted(
                set(self.years).union(
                    spinup_years_calendar(self.years, self.cfg.sfc_spinup_years)
                )
            )
        if not self._surfaceType():
            return self.years
        return sorted(set(self.years).union(spinup_years_calendar(self.years)))

    def _checkSpinup(self, df):
        """The stake table `df`, checked to come with the spin-up rows of the surface
        type when the model has one: the table built with
        the spin-up of `transform_to_monthly`, which the WGMS source manager reads when
        `cfg.surface_type` is set."""
        if df is not None and self._surfaceType():
            assert SPINUP_COLUMN in df.columns, (
                "The surface type needs the stake table with its spin-up rows, the "
                "months from the 1st of October to the start of every measurement, "
                "built with the spin-up of `transform_to_monthly` (column "
                f"{SPINUP_COLUMN}). Only the WGMS source manager builds it so far."
            )
        if df is not None and self._albedoSurfaceType():
            missing = [c for c in [SPINUP_COLUMN] + CALENDAR_COLUMNS if c not in df]
            assert not missing, (
                "TILikeAlbedoModel needs the stake table with the multi-year spin-up "
                f"of every measurement (`_sfc{self.cfg.sfc_spinup_years}`), but "
                f"{missing} are missing. Only the WGMS source manager builds it so far."
            )
        return df

    def _metadata_groups_stakes(self, df, cache_key=None):
        feature_columns = self.cfg.featureColumns
        non_feature_columns = df.columns.difference(feature_columns)
        if "ELEVATION_DIFFERENCE" in feature_columns:
            # We also want this in the metadata as this is useful to have it not unnormalized
            non_feature_columns = list(
                set(non_feature_columns).union(set(["ELEVATION_DIFFERENCE"]))
            )

        # Extract metadata and features
        metadata = df[non_feature_columns]
        features = df[feature_columns].values

        idAggr = metadata["ID"].values
        int_id, unique_id = pd.factorize(idAggr)
        metadata = metadata.assign(ID_int=int_id)
        ret = {
            "metadata": metadata,
            "int_id": int_id,
            "nunique_ids": metadata["ID"].nunique(),
        }
        if self._surfaceType():
            # Time order of the rows for the surface type of the model
            ret["sfc"] = stake_sequences(df, self.months_head_pad)
        elif self._albedoSurfaceType():
            # Runs of the measurements, with their spin-up months. A batch holds
            # whole measurements (one glacier, or all the stakes): `stake_runs`
            # checks that no run is split. Cached per glacier like the order of the
            # geodetic grids: the stakes of a glacier are the same at every step
            if cache_key is None or cache_key not in self._sfcRunsCache:
                sfc = stake_runs(df)
                if cache_key is not None:
                    self._sfcRunsCache[cache_key] = sfc
            else:
                sfc = self._sfcRunsCache[cache_key]
            assert len(sfc["run"]) == len(
                df
            ), "the stakes of the glacier changed since their runs were computed"
            ret["sfc"] = sfc
        return ret

    def stakes(self, glacierName: str, overwriteDf: pd.DataFrame = None):
        """
        Returns the training stake data to be used in the model.

        Args:
            glacierName (str): The glacier associated with the stake data to be
                returned.
            overwriteDf (pd.DataFrame): For internal use only. It allows applying
                the same processing steps to the validation dataset.

        Returns:
            features (np.ndarray): The normalized features.
            metadata (pd.DataFrame): The metadata with non-numeric columns replaced
                by numerical equivalents where each ID has been replaced by values
                ranging from 0 to N-1 where N is the number of unique values for a
                given column. If a column is named "ID", the column in the returned
                dataframe is named "ID_int" where "_int" stands for integer.
            groundTruth (np.ndarray): The ground truth mass balance values.
        """
        X = overwriteDf if overwriteDf is not None else self.trainStakesDf
        if not self.allStakesPerIter:
            X = X[X[self.keyGlacierSel] == glacierName]
            if overwriteDf is None:
                cache_key = ("train", glacierName)
            elif overwriteDf is self.valStakesDf:
                cache_key = ("val", glacierName)
            else:
                cache_key = None
            precomputed_meta = self._metadata_groups_stakes(X, cache_key)
        else:
            if overwriteDf is None:
                precomputed_meta = self.precomputed_meta_stakes
            else:
                precomputed_meta = self._metadata_groups_stakes(
                    X, ("val", None) if overwriteDf is self.valStakesDf else None
                )

        return self._extract_stakes(X, precomputed_meta)

    def _extract_stakes(self, X: pd.DataFrame, precomputed_meta):
        """Split a stakes-like dataframe into normalized features, metadata,
        and ground truth. Shared by `stakes` and `stakesFromDf`.
        """
        feature_columns = self.cfg.featureColumns
        non_feature_columns = X.columns.difference(feature_columns)
        if "ELEVATION_DIFFERENCE" in feature_columns:
            # We also want this in the metadata as this is useful to have it not unnormalized
            non_feature_columns = list(
                set(non_feature_columns).union(set(["ELEVATION_DIFFERENCE"]))
            )
        if "POINT_ELEVATION" in feature_columns:
            # We also want this in the metadata as this is useful to have it not unnormalized
            non_feature_columns = list(
                set(non_feature_columns).union(set(["POINT_ELEVATION"]))
            )
        if "POINT_LAT" in feature_columns:
            # We also want this in the metadata as this is useful to have it not unnormalized
            non_feature_columns = list(
                set(non_feature_columns).union(set(["POINT_LAT"]))
            )
        if "POINT_LON" in feature_columns:
            # We also want this in the metadata as this is useful to have it not unnormalized
            non_feature_columns = list(
                set(non_feature_columns).union(set(["POINT_LON"]))
            )

        # Extract metadata and features
        metadata = X[non_feature_columns]
        features = X[feature_columns].values

        groundTruth = X.POINT_BALANCE.values

        features = self.normalizer.normalize(features)
        # metadata = self._mapStrColToInt(metadata, True)

        return features, metadata, groundTruth, precomputed_meta

    def stakesFromDf(self, df: pd.DataFrame, glacierName: str = None):
        """
        Runs an arbitrary stakes-like dataframe through the same processing as
        `stakes`, without requiring it to be part of `trainStakesDf` /
        `valStakesDf`. Useful for dataframes built outside the usual stake
        pipeline, such as the AWS monthly climate/topographical features from
        `create_aws_climate_topo_features` / `monthly_features`.

        Args:
            df (pd.DataFrame): A stakes-like dataframe. Must contain
                `cfg.featureColumns` and `POINT_BALANCE`. If it has no "ID"
                column, one is added automatically (`np.arange(len(df))`),
                treating each row as an independent measurement, which is
                correct for dataframes already at monthly resolution (one row
                per month, as opposed to the wide hydrological-year rows that
                `transform_to_monthly` explodes into several monthly rows
                sharing one "ID").
            glacierName (str, optional): If given and `df` has a
                `self.keyGlacierSel` column, `df` is filtered to
                `df[self.keyGlacierSel] == glacierName` first, like `stakes`
                does. Ignored if `df` doesn't have that column (e.g. AWS
                dataframes, which use "RGIId" rather than "GLACIER").

        See the `stakes` docstring for the meaning of the returned values.
        """
        df = df.copy()
        if "ID" not in df.columns:
            df["ID"] = np.arange(len(df))
        if glacierName is not None and self.keyGlacierSel in df.columns:
            df = df[df[self.keyGlacierSel] == glacierName]

        precomputed_meta = self._metadata_groups_stakes(df)
        return self._extract_stakes(df, precomputed_meta)

    def stakesVal(self, glacierName: str):
        """
        Returns the validation stake data to be used in the model.

        Args:
            glacierName (str): The glacier associated with the stake data to be
                returned.

        See the `stakes` docstring for more information.
        """
        return self.stakes(glacierName, overwriteDf=self.valStakesDf)

    def stakesKeys(self):
        """
        Returns the keys of the stake measurements for the features and metadata in
        the same order as they are returned in the `stakes` method.
        """
        meta_data_columns = self.cfg.metaData
        feature_columns = self.trainStakesDf.columns.difference(meta_data_columns)

        # remove columns that are not used in metadata or features
        feature_columns = feature_columns.drop(self.cfg.notMetaDataNotFeatures)
        # Convert feature_columns and meta_data_columns to a list (if needed)
        return list(feature_columns), list(meta_data_columns)

    def hasGeo(self, glacierName: str):
        if self.isWindowed:
            if glacierName in self.glacier_id_map:
                return self.glacier_id_map[glacierName] in self.glaciersWithGeo
            elif glacierName in self.glacier_id_map_val:
                return self.glacier_id_map_val[glacierName] in self.glaciersValWithGeo
            else:
                return False
        else:
            return (
                glacierName in self.glaciersWithGeo
                or glacierName in self.glaciersValWithGeo
            )

    def geo(self, glacierName: str):
        return self._geo_sync(glacierName)

    def submit_geo(self, glacierName: str):
        if not self.hasGeo(glacierName):
            return None
        return self._geo_executor.submit(self._geo_sync, glacierName)

    def _metadata_groups(self, df):
        # Retrieve feature columns directly from the config
        feature_columns = self.cfg.featureColumns
        non_feature_columns = df.columns.difference(feature_columns)
        if "ELEVATION_DIFFERENCE" in feature_columns:
            # We also want this in the metadata as this is useful to have it not unnormalized
            non_feature_columns = list(
                set(non_feature_columns).union(set(["ELEVATION_DIFFERENCE"]))
            )
        metadata = df[non_feature_columns]

        # If one day we add stochasticity we will have to make sure that the precomputed indices correspond to the ones obtained in the aggregation of the lost function

        int_id, unique_id = pd.factorize(metadata["ID"].values)
        int_glwd_m_id, _ = pd.factorize(metadata["GLWD_M_ID"].values)
        metadata = metadata.assign(ID_int=int_id, GLWD_M_ID_int=int_glwd_m_id)
        grouped_ids = aggrMetadata(metadata, "ID_int")

        metadataAggrGlWdM = aggrMetadata(metadata, "GLWD_M_ID_int")

        return {
            "metadata": metadata,
            "grouped_ids": grouped_ids,
            "grouped_glwd_m_ids": metadataAggrGlWdM,
            "nunique_glwd_m_ids": metadata["GLWD_M_ID_int"].nunique(),
            "nunique_ids": metadata["ID_int"].nunique(),
        }

    def _climateSource(self) -> str:
        return getattr(self.cfg, "climate_source", DEFAULT_CLIMATE_SOURCE)

    def _withClimate(self, df_X_geod: pd.DataFrame, key=None) -> pd.DataFrame:
        """A geodetic grid with the climate of `cfg.climate_source` (see
        `data_processing.gswp3_w5e5`). The rows are kept: a grid month the source does
        not cover raises. With `key` (the glacier), the replaced columns are computed
        once and reused, as `_geo_sync` reads the same grid at every step."""
        if self._climateSource() == DEFAULT_CLIMATE_SOURCE:
            return df_X_geod
        cache = self.__dict__.setdefault("_climateColumns", {})
        if key is None or key not in cache:
            replaced = apply_climate_source(
                df_X_geod,
                self._climateSource(),
                grid=True,
                glacier_column="RGIId",
                missing="raise",
            )
            columns = {
                c: replaced[c].to_numpy() for c in REPLACED_COLUMNS if c in replaced
            }
            if key is None:
                return replaced
            cache[key] = columns
        columns = cache[key]
        assert all(
            len(v) == len(df_X_geod) for v in columns.values()
        ), "the grid of the glacier changed since its climate was replaced"
        return df_X_geod.assign(**columns)

    def _geo_sync(self, glacierName: str, async_transfer: bool = False):
        """
        Returns the geodetic data to be used in the model.

        Args:
            glacierName (str): The glacier associated with the geodetic data to be
                returned.

        Returns:
            features (np.ndarray): The normalized features.
            metadata (pd.DataFrame): The metadata with non-numeric columns replaced
                by numerical equivalents where each ID has been replaced by values
                ranging from 0 to N-1 where N is the number of unique values for a
                given column. If a column is named "ID", the column in the returned
                dataframe is named "ID_int" where "_int" stands for integer.
            groundTruth (np.ndarray): The ground truth geodetic mass balance values.
        """
        glacierName = self._toSourceGlacierId(glacierName)
        assert (glacierName in self.glaciersWithGeo) or (
            glacierName in self.glaciersValWithGeo
        ), f"Glacier {glacierName} is not in the list of glaciers with available geodetic data for this dataloader."
        if self.df_X_geod is None:
            if self.geodeticSource == "Hugonnet21":
                years = self.years
                df_X_geod = load_grid_multi_years(
                    glacierName, years, "Hugonnet21", **self._gridSpinup()
                )
                precomputed_meta = load_precomputed_metadata(
                    glacierName,
                    years,
                    "Hugonnet21",
                    self.cfg.featureColumns,
                    **self._gridSpinup(),
                )
            elif self.isWindowed:
                years = self._gridKey(glacierName)
                source = self.sourceOf(glacierName)
                df_X_geod = load_grid_multi_years(
                    glacierName, years, source, **self._gridSpinup()
                )
                precomputed_meta = load_precomputed_metadata(
                    glacierName,
                    years,
                    source,
                    self.cfg.featureColumns,
                    **self._gridSpinup(),
                )
            # else:
            #     df_X_geod = create_geodetic_input(
            #         self.cfg, glacierName, self.periods_per_glacier, to_seasonal=False
            #     )
            if self._climateSource() != DEFAULT_CLIMATE_SOURCE:
                df_X_geod = self._withClimate(df_X_geod, key=glacierName)
                precomputed_meta = replace_metadata_elevation_difference(
                    precomputed_meta, df_X_geod
                )
        else:
            df_X_geod = self.df_X_geod[glacierName]
            if self.precomputed_meta is not None:
                precomputed_meta = self.precomputed_meta[glacierName]
            else:
                precomputed_meta = self._metadata_groups(df_X_geod)

        # # NaN values are in aspect_sgi and slope_sgi columns
        # # That's because the GLAMOS and SGI grids don't match exactly on the borders
        # df_X_geod = df_X_geod.dropna()

        assert (
            len(df_X_geod) > 0
        ), f"Geodetic dataframe of glacier {glacierName} is empty."

        # Retrieve feature columns directly from the config
        feature_columns = self.cfg.featureColumns
        # With the geodetic grid we need more features (like POINT_LAT, POINT_LON and GLWD_ID)
        # than what is usually defined for stakes data

        metadata = precomputed_meta["metadata"]

        # Extract metadata and features
        # metadata = df_X_geod[meta_data_columns]  # .values
        features = df_X_geod[feature_columns].values

        features = self.normalizer.normalize(features)

        # return (
        #     features,
        #     metadata,
        #     self.y_target_geo[glacierName],
        #     self.err_target_geo.get(glacierName),
        # )

        if self._surfaceType():
            # Time order of the grid for the surface type of the model, with the
            # spin-up months before the windows. Cached per glacier: the grid read
            # at every step is the same, and the order (~17 bytes per row) is small
            # next to the grid, while computing it takes ~0.1 s per glacier
            cache = self.__dict__.setdefault("_sfcCache", {})
            if glacierName not in cache:
                cache[glacierName] = grid_sequences(df_X_geod)
            sfc = cache[glacierName]
            assert len(sfc["perm"]) == len(
                df_X_geod
            ), "the grid of the glacier changed since its time order was computed"
            precomputed_meta["sfc"] = sfc
        elif self._albedoSurfaceType():
            # Runs of the grid, one per window and cell, with their spin-up months
            # (`grid_runs` checks that none is split). Cached per glacier like the
            # time order above
            cache = self.__dict__.setdefault("_sfcCache", {})
            if glacierName not in cache:
                cache[glacierName] = grid_runs(df_X_geod)
            sfc = cache[glacierName]
            assert len(sfc["run"]) == len(
                df_X_geod
            ), "the grid of the glacier changed since its runs were computed"
            precomputed_meta["sfc"] = sfc

        err = self.err_target_geo[glacierName]
        window_weights = self._geoWindowWeights(glacierName, metadata)
        if async_transfer:
            features = torch.from_numpy(features.astype(np.float32)).pin_memory()
            y = torch.from_numpy(
                self.y_target_geo[glacierName].astype(np.float32)
            ).pin_memory()
            err = torch.from_numpy(err.astype(np.float32)).pin_memory()
            precomputed_meta["GLWD_M_ID_int"] = torch.from_numpy(
                metadata["GLWD_M_ID_int"].values.astype(np.int64)
            ).pin_memory()
            precomputed_meta["geo_window_weights"] = window_weights.pin_memory()
        else:
            features = torch.from_numpy(features.astype(np.float32))
            y = torch.from_numpy(self.y_target_geo[glacierName].astype(np.float32))
            err = torch.from_numpy(err.astype(np.float32))
            precomputed_meta["GLWD_M_ID_int"] = torch.from_numpy(
                metadata["GLWD_M_ID_int"].values.astype(np.int64)
            )
            precomputed_meta["ID_int"] = torch.from_numpy(
                metadata["ID_int"].values.astype(np.int64)
            )
            precomputed_meta["geo_window_weights"] = window_weights
        return features, metadata, y, err, precomputed_meta

    def _geoWindowWeights(self, glacierName: str, metadata: pd.DataFrame):
        """Tensor turning the glacier-wide monthly predictions of a glacier into the
        mean annual mass balance of each of its geodetic windows, see
        `data_processing.gridded_utils.geodetic_window_weights`.

        The grid of a glacier does not change during the life of the dataloader, so
        the tensor is computed once and cached.
        """
        if glacierName not in self._window_weights:
            self._window_weights[glacierName] = torch.from_numpy(
                geodetic_window_weights(
                    metadata,
                    self.periods_per_glacier[glacierName],
                    self._windowIds.get(glacierName),
                )
            )
        return self._window_weights[glacierName]

    def close(self):
        self._geo_executor.shutdown(wait=False)
