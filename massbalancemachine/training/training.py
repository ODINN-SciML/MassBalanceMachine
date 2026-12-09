import os
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torcheval.metrics.functional import r2_score
from torch.profiler import profile, record_function, ProfilerActivity
from contextlib import nullcontext
import numpy as np
import datetime
import heapq
import matplotlib.pyplot as plt
import pandas as pd
import glob
import re
import warnings
import json
import git
import time

from plots import predVSTruth, predVSTruthGlacierWide, glacierWideScores
from data_processing.Dataset import Normalizer
from data_processing.gridded_utils import SPINUP_COLUMN, WINDOW_COLUMN
from models.TorchNeuralNetworkRegressor import (
    aggrPredict,
    aggrMetadata,
    aggrPredictGlwd,
    forward_rows,
    needs_time_order,
)


def check_async_transfer_compatibility(geodataloader):
    if geodataloader.device.type == "cuda":
        try:
            tmp = torch.zeros(3).pin_memory()
            tmp = tmp.to(geodataloader.device, non_blocking=True)
            async_transfer = True
            del tmp
        except Exception as e:
            print(e)
            warnings.warn("Error while trying to setup async data transfer on GPU.")
            async_transfer = False
    else:
        async_transfer = False
    return async_transfer


def in_jupyter_notebook():
    try:
        from IPython import get_ipython

        if "IPKernelApp" in get_ipython().config:
            return True
    except Exception:
        pass
    return False


_inJupyterNotebook = in_jupyter_notebook()
if _inJupyterNotebook:
    import tqdm.notebook as tqdm
else:
    import tqdm

_default_log_dir = os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../logs/")
)
_criterionVal = ["lossVal", "lossStake", "lossValGeo", "mse", "rmse", "mae", "pearson"]
_maxCriterion = ["pearson"]  # Criterion for which higher is better


def compute_stake_loss(
    model,
    stakes,
    metadata,
    point_balance,
    precomputed_meta,
    returnPred=False,
    weightStakes=None,
):
    """
    Computes the stake loss term.

    Args:
        model (CustomTorchNeuralNetRegressor): Model to evaluate.
        stakes (torch.Tensor): Stake measurements features returned by the geodetic
            dataloader.
        metadata (pd.DataFrame): Metadata returned by the geodetic dataloader.
        point_balance (torch.Tensor): Mass balance value of each stake measurement.
            It is returned by the geodetic dataloader.
        returnPred (bool): Whether to return the prediction and the target in a
            dictionary. Default is False.
        weightStakes (None or torch.Tensor): Optional weights to use in the loss
            function.

    Returns a scalar torch value that corresponds to the stake loss term and
    optionally statistics in a dictionary.
    """
    int_id = precomputed_meta["int_id_torch"]

    # Make prediction
    pred = forward_rows(model, stakes, precomputed_meta.get("sfc"))[:, 0]

    nunique = precomputed_meta["nunique_ids"]
    trueMean = torch.zeros((nunique,), device=pred.device, dtype=pred.dtype)
    predSum = torch.zeros((nunique,), device=pred.device, dtype=pred.dtype)

    # Aggregate per stake and periods
    aggrPredict(point_balance, int_id, reduce="mean", out=trueMean)
    aggrPredict(pred, int_id, out=predSum)

    if weightStakes is None:
        mse = nn.functional.mse_loss(predSum, trueMean, reduction="mean")
    else:
        err = (predSum - trueMean) ** 2
        mse = (weightStakes * err).sum() / predSum.shape[0]
    ret = {}
    if returnPred:
        ret["target"] = trueMean.detach()
        ret["pred"] = predSum.detach()
    return mse, ret, int_id


def geodeticWindowPred(predSumGeodPeriod, windowWeights, geod_periods):
    """
    Mean annual glacier-wide MB of every geodetic time window of a glacier.

    Args:
        predSumGeodPeriod (torch.Tensor): Predicted glacier-wide MB values for each
            month, indexed by GLWD_M_ID_int.
        windowWeights (torch.Tensor): Matrix of shape (number of windows, number of
            months) returned by the geodetic dataloader, see
            `data_processing.gridded_utils.geodetic_window_weights`. It is built on
            the geodetic periods and checks that the grid covers each of them.
        geod_periods (list of tuple): The geodetic time windows, only used to check
            that the weights correspond to them.

    Returns a torch.Tensor with one value per time window.
    """
    assert windowWeights.shape == (
        len(geod_periods),
        predSumGeodPeriod.shape[0],
    ), f"The window weights have shape {tuple(windowWeights.shape)} but there are {len(geod_periods)} geodetic periods and {predSumGeodPeriod.shape[0]} months."
    return windowWeights.to(predSumGeodPeriod.dtype) @ predSumGeodPeriod


# TODO: time aggregation!
def timeWindowGeodeticLoss(
    predSumGeodPeriod,
    geoTarget,
    errGeoTarget,
    windowWeights,
    geod_periods,
    scalingGeo,
):
    """
    Given glacier-wide mass balance values for different months, this function
    computes the predicted geodetic MB values over different time windows and then
    computes the loss term for each of these windows.

    Args:
        predSumGeodPeriod (torch.Tensor): Predicted glacier-wide MB values for each month.
        geoTarget (torch.Tensor): Ground truth MB values for the different time windows.
        errGeoTarget (torch.Tensor): 1 sigma error of the ground truth MB values for the
            different time windows.
        windowWeights (torch.Tensor): Weights turning the monthly values into the
            mean annual MB of every time window, see `geodeticWindowPred`.
        geod_periods (list of tuple): The time windows. Must be of the same size as
            `geoTarget`.

    Returns a torch.Tensor that contains the geodetic loss terms for each of the
    time windows, and the predicted geodetic MB of each window.
    """
    assert len(geoTarget) == len(
        geod_periods
    ), f"Size of the ground truth is {geoTarget.shape} but doesn't match with the number of geodetic periods which is {len(geod_periods)}"
    geodetic_MB_pred = geodeticWindowPred(
        predSumGeodPeriod, windowWeights, geod_periods
    )
    if scalingGeo == "quad":
        return ((geodetic_MB_pred - geoTarget) / errGeoTarget) ** 2, geodetic_MB_pred
    elif scalingGeo == "linear":
        return (geodetic_MB_pred - geoTarget) ** 2 / errGeoTarget, geodetic_MB_pred


def predict_monthly_gridded(model, geoGrid, metadata, sfc=None):
    # Make prediction. `sfc` is the time order of the grid that a model with a
    # surface type needs, `precomputed_meta["sfc"]` of the dataloader
    pred = forward_rows(model, geoGrid, sfc)[:, 0]
    return pred


def ti_intermediates_gridded(model, geo_dataloader, glacierName):
    """
    Evaluates the intermediate variables of a TIlike model on the geodetic grid of
    a glacier.

    Args:
        model (CustomTorchNeuralNetRegressor): Model whose module is a TILikeModel.
        geo_dataloader (GeoDataLoader): Dataloader providing the geodetic grid of
            the glacier.
        glacierName (str): Glacier to evaluate.

    Returns a pd.DataFrame with one row per grid point and month of the geodetic
    period. Besides the location and time columns (RGIId, YEAR, MONTHS, POINT_LAT,
    POINT_LON, POINT_ELEVATION), it contains the id of the glacier in the geodetic
    source (GEODETIC_ID, e.g. an SGI id for GLAMOS, whereas RGIId is `glacierName`), the downscaled temperature
    (T_downscaled), the temperature bias (T_bias), the precipitation correction scaling factor
    (scaling), the bias corrected precipitation (P_corrected) and the
    accumulation and ablation factors (cor_acc, cor_abl) and the shortwave radiation
    contribution to the monthly mass balance (R_sw). For a model with a surface type,
    cor_abl and R_sw are those of snow, and the snow water equivalent (SWE), the snow
    cover fraction (f_snow) and the effective factor and contribution of the surface
    (cor_abl_eff, R_sw_eff) are added. For a `TILikeAlbedoModel` (`snow_cover`), SWE is
    the snow and firn bucket S at the start of the month, f_snow its cover 1 - w_ice,
    cor_abl_eff cor_abl and R_sw_eff the absorbed shortwave melt Q, and the albedo
    (`surface_state`) and the window of every row (GEOD_WINDOW, its grid has one run
    per window and cell) are added.
    """
    module = model.module
    assert hasattr(
        module, "get_cor_T"
    ), f"Model {type(module).__name__} does not expose the intermediate variables of a TIlike model."
    cfg = geo_dataloader.cfg
    with torch.no_grad():
        geoGrid, metadata, _, _, precomputed_meta = geo_dataloader.geo(glacierName)
        geoGrid = geoGrid.to(geo_dataloader.device)
        cor_T, cor_T_val, P, T, _, P_scaling, _, _, cor_acc, cor_abl, R_sw = (
            module.get_cor_T(geoGrid)
        )
        # P_cor is a scalar when the model has no precipitation bias correction
        P_scaling = torch.as_tensor(P_scaling, device=P.device).expand_as(P)
        # R_sw is a scalar when the model has no shortwave radiation contribution
        R_sw = torch.as_tensor(R_sw, device=P.device).expand_as(P)

        df = pd.DataFrame(
            {
                # The windowed sources key their grids by their own ids (SGI ids for
                # GLAMOS), which the maps would not find under `glacierName`
                "RGIId": glacierName,
                "GEODETIC_ID": metadata["RGIId"].values,
                "YEAR": metadata["YEAR"].values,
                "MONTHS": metadata["MONTHS"].values,
                "T_downscaled": (T + cor_T).cpu().numpy(),
                "T_bias": cor_T_val[:, 1].cpu().numpy(),
                "P_scaling": P_scaling.cpu().numpy(),
                "P_corrected": (P * P_scaling).cpu().numpy(),
                "cor_acc": cor_acc.cpu().numpy(),
                "cor_abl": cor_abl.cpu().numpy(),
                "R_sw": R_sw.cpu().numpy(),
            }
        )
        if needs_time_order(module):
            swe, f_snow, cor_abl_eff, R_sw_eff = module.snow_cover(
                geoGrid, precomputed_meta["sfc"]
            )
            df["SWE"] = swe.cpu().numpy()
            df["f_snow"] = f_snow.cpu().numpy()
            df["cor_abl_eff"] = cor_abl_eff.cpu().numpy()
            df["R_sw_eff"] = R_sw_eff.expand_as(f_snow).cpu().numpy()
        if hasattr(module, "surface_state"):
            state = module.surface_state(geoGrid, precomputed_meta["sfc"])
            df["albedo"] = state["alpha"].cpu().numpy()
        if WINDOW_COLUMN in metadata.columns:
            df[WINDOW_COLUMN] = metadata[WINDOW_COLUMN].values
        # Location columns that are model inputs are not part of the metadata, so
        # they are recovered from the normalized features
        for col in ["POINT_LAT", "POINT_LON", "POINT_ELEVATION"]:
            if col in metadata.columns:
                df[col] = metadata[col].values
            else:
                df[col] = Normalizer._unorm(
                    geoGrid[:, cfg.featureColumns.index(col)].cpu().double().numpy(),
                    cfg.bnds[col][0],
                    cfg.bnds[col][1],
                )
    if SPINUP_COLUMN in metadata.columns:
        # The spin-up months of the surface type are in no geodetic window
        df = df[~metadata[SPINUP_COLUMN].to_numpy(bool)].reset_index(drop=True)
    return df


def predict_annual_gridded(model, geoGrid, metadata, precomputed_meta):
    pred = predict_monthly_gridded(
        model, geoGrid, metadata, sfc=precomputed_meta.get("sfc")
    )

    ID_int = precomputed_meta["ID_int"]

    # Aggregate per point on the grid
    grouped_ids = precomputed_meta["grouped_ids"]
    nunique = precomputed_meta["nunique_ids"]
    predSumAnnual = torch.zeros((nunique,), device=pred.device, dtype=pred.dtype)
    aggrPredict(pred, ID_int, out=predSumAnnual)

    return grouped_ids, predSumAnnual


def eval_geodetic(
    model,
    geo_dataloader,
    return_grid_pred=[],
    callback_annual=None,
    callback_monthly=None,
    include_val=False,
):
    geoPred = {}
    geoTarget = {}
    geoErr = {}
    return_monthly = "monthly" in return_grid_pred
    return_annual = "annual" in return_grid_pred
    df_gridded_monthly = pd.DataFrame() if return_monthly else None
    df_gridded_annual = pd.DataFrame() if return_annual else None
    with torch.no_grad():

        async_transfer = check_async_transfer_compatibility(geo_dataloader)

        total = geo_dataloader.lenGeo() + (
            geo_dataloader.lenValGeo() if include_val else 0
        )
        with tqdm.tqdm(
            (
                geo_dataloader.glaciersAllGeo()
                if include_val
                else geo_dataloader.glaciersGeo()
            ),
            total=total,
        ) as pbar:

            glacier_iter = iter(
                geo_dataloader.glaciersAllGeo()
                if include_val
                else geo_dataloader.glaciersGeo()
            )

            # Pre-submit the first prefetch_depth glaciers to the queue
            prefetch_queue = []
            for _ in range(geo_dataloader._prefetch_depth):
                try:
                    g = next(glacier_iter)
                    future = geo_dataloader.submit_geo(g)
                    prefetch_queue.append((g, future))
                except StopIteration:
                    break

            batch_idx = 0
            while prefetch_queue:
                # Consume the oldest future from the queue
                current_g, current_geo_future = prefetch_queue.pop(0)

                pbar.set_description("Geodetic pred for %s" % (current_g), refresh=True)
                pbar.update(1)

                # Submit the next glacier (if any) to keep the queue filled
                try:
                    next_g = next(glacier_iter)
                    next_future = geo_dataloader.submit_geo(next_g)
                    prefetch_queue.append((next_g, next_future))
                except StopIteration:
                    pass

                # Consume prefetched current batch
                if current_geo_future is not None:
                    geoGrid, metadata, ygeo, errgeo, precomputed_meta = (
                        current_geo_future.result()
                    )
                else:
                    geoGrid, metadata, ygeo, errgeo, precomputed_meta = (
                        geo_dataloader.geo(current_g)
                    )

                geoGrid = geoGrid.to(geo_dataloader.device, non_blocking=async_transfer)
                precomputed_meta["GLWD_M_ID_int"] = precomputed_meta[
                    "GLWD_M_ID_int"
                ].to(geo_dataloader.device, non_blocking=async_transfer)
                precomputed_meta["ID_int"] = precomputed_meta["ID_int"].to(
                    geo_dataloader.device, non_blocking=async_transfer
                )
                precomputed_meta["geo_window_weights"] = precomputed_meta[
                    "geo_window_weights"
                ].to(geo_dataloader.device, non_blocking=async_transfer)
                geod_periods = geo_dataloader.geodetic_periods(current_g)
                # One value per geodetic window of the glacier
                geoPred[current_g] = (
                    predict_geo(
                        model, geoGrid, metadata, ygeo, geod_periods, precomputed_meta
                    )
                    .cpu()
                    .numpy()
                )
                geoTarget[current_g] = ygeo.cpu().numpy()
                geoErr[current_g] = errgeo.cpu().numpy()

                if callback_annual is not None or return_annual:
                    grouped_ids, predSumAnnual = predict_annual_gridded(
                        model, geoGrid, metadata, precomputed_meta
                    )
                    grouped_ids["pred"] = predSumAnnual.cpu()
                    if SPINUP_COLUMN in metadata.columns:
                        # The point-years made only of spin-up months of the surface
                        # type are in no window
                        spinup_only = metadata.groupby("ID_int")[SPINUP_COLUMN].all()
                        grouped_ids = grouped_ids[
                            ~spinup_only.reindex(grouped_ids.index).to_numpy()
                        ]
                    if callback_annual is not None:
                        callback_annual(current_g, grouped_ids)
                    if return_annual:
                        grouped_ids = grouped_ids.drop(columns=["PERIOD"])
                        df_gridded_annual = pd.concat([df_gridded_annual, grouped_ids])
                if callback_monthly is not None or return_monthly:
                    predMonthly = predict_monthly_gridded(
                        model, geoGrid, metadata, sfc=precomputed_meta.get("sfc")
                    )
                    metadata = metadata.assign(pred=predMonthly.cpu().numpy())
                    if SPINUP_COLUMN in metadata.columns:
                        # The spin-up months of the surface type are in no window
                        metadata = metadata[~metadata[SPINUP_COLUMN].to_numpy(bool)]
                    if callback_monthly is not None:
                        callback_monthly(current_g, metadata)
                    if return_monthly:
                        agg_monthly = metadata.groupby("GLWD_M_ID").agg(
                            {
                                "RGIId": "first",
                                "YEAR": "first",
                                "MONTHS": "first",
                                "pred": "mean",
                            }
                        )
                        df_gridded_monthly = pd.concat(
                            [df_gridded_monthly, agg_monthly]
                        )

                batch_idx += 1

    dict_df_gridded = {}
    if return_monthly:
        dict_df_gridded["monthly"] = df_gridded_monthly
    if return_annual:
        dict_df_gridded["annual"] = df_gridded_annual
    return geoPred, geoTarget, geoErr, dict_df_gridded


def predict_geo(model, geoGrid, metadata, ygeo, geod_periods, precomputed_meta):
    pred = predict_monthly_gridded(
        model, geoGrid, metadata, sfc=precomputed_meta.get("sfc")
    )

    idAggr = precomputed_meta["GLWD_M_ID_int"]

    # Aggregate glacier wide
    nunique = precomputed_meta["nunique_glwd_m_ids"]
    predSumGeodPeriod = torch.zeros((nunique,), device=pred.device, dtype=pred.dtype)
    aggrPredict(pred, idAggr, reduce="mean", out=predSumGeodPeriod)

    assert len(ygeo) == len(
        geod_periods
    ), f"Size of the ground truth is {ygeo.shape} but doesn't match with the number of geodetic periods which is {len(geod_periods)}"
    return geodeticWindowPred(
        predSumGeodPeriod, precomputed_meta["geo_window_weights"], geod_periods
    )


def compute_geo_loss(
    model,
    geoGrid,
    metadata,
    ygeo,
    errgeo,
    geod_periods,
    precomputed_meta,
    scalingGeo,
    windowWeights=None,
    errFloor=None,
):
    # TODO: update docstring
    """
    Computes the geodetic loss term.

    `windowWeights` (torch.Tensor, one value per geodetic window) weights the loss term
    of every window, see `geodeticAreaWeights`; by default every window counts the same.

    `errFloor` (float, m w.e. a-1) is a lower bound on the 1 sigma error of the windows
    in the loss, so that a window with a very small error does not dominate the loss;
    by default the errors are used as they are.

    Args:
        model (CustomTorchNeuralNetRegressor): Model to evaluate.
        geoGrid (torch.Tensor): Geodetic features returned by the geodetic dataloader.
        metadata (pd.DataFrame): Metadata returned by the geodetic dataloader.
        ygeo (torch.Tensor): Geodetic mass balance values. It is returned by the
            geodetic dataloader.
        errgeo (torch.Tensor): 1 sigma error of the geodetic mass balance values.
            It is also returned by the geodetic dataloader.

    Returns a scalar torch value that corresponds to the geodetic loss term.
    """

    # Make prediction
    with record_function("geo_forward"):
        pred = forward_rows(model, geoGrid, precomputed_meta.get("sfc"))[:, 0]

    with record_function("aggregation_GLWD_M_ID"):

        # Aggregate glacier wide
        idAggr = precomputed_meta["GLWD_M_ID_int"]
        nunique = precomputed_meta["nunique_glwd_m_ids"]
        predSumGeodPeriod = torch.zeros(
            (nunique,), device=pred.device, dtype=pred.dtype
        )
        aggrPredictGlwd(pred, idAggr, out=predSumGeodPeriod)

    if errFloor:
        errgeo = torch.clamp(errgeo, min=errFloor)

    # Compute the geodetic MB for the different time windows
    with record_function("timeWindowGeodeticLoss"):
        lossGeo, ypred = timeWindowGeodeticLoss(
            predSumGeodPeriod,
            ygeo,
            errgeo,
            precomputed_meta["geo_window_weights"],
            geod_periods,
            scalingGeo,
        )

    if windowWeights is not None:
        lossGeo = lossGeo * windowWeights.to(lossGeo.device)
    return lossGeo.mean(), ypred  # Compute mean of the different time window scores


def geodeticAreaWeights(geodataloader, glaciers):
    """Weight of the geodetic loss term of every window of `glaciers`, proportional to
    the area of the window (`GeoDataLoader.geodetic_areas`) and normalized so that the
    windows of `glaciers` average to 1: `wGeo` keeps its scale, only the share of the
    large glaciers grows.

    Returns {glacier: torch.Tensor with one weight per window}.
    """
    areas = {g: geodataloader.geodetic_areas(g) for g in glaciers}
    meanArea = np.concatenate(list(areas.values())).mean()
    return {
        g: torch.tensor(a / meanArea, dtype=torch.float32) for g, a in areas.items()
    }


def scores(pred: torch.Tensor, target: torch.Tensor):
    mse = nn.functional.mse_loss(pred, target, reduction="mean")
    rmse = mse.sqrt()
    mae = nn.functional.l1_loss(pred, target, reduction="mean")
    pearson_corr = torch.corrcoef(
        torch.cat((pred[:, None], target[:, None]), axis=1).T
    )[0, 1]
    r2 = r2_score(pred, target)
    bias = torch.mean(pred - target)
    return mse, rmse, mae, pearson_corr, r2, bias


def entityGeodeticTable(geoTarget, geoErr, geoPred, geoArea, entityOf):
    """Glacier-wide test values merged per entity, one row per entity.

    The geodetic test (Hugonnet21) is per RGI 6.2 glacier, whereas training is per
    entity of its own inventory (an SGI 1973 glacier, a 1985 French glacier, ...), which
    RGI 6.2 often cuts into several outlines. Merging the outlines of an entity scores it
    as it was trained. Target, prediction and error are area-weighted over the outlines,
    the errors of an entity's outlines being taken as fully correlated. A glacier that
    `entityOf` does not map is an entity of its own. Each glacier must carry a single
    window, which Hugonnet21 does.

    Returns a dataframe indexed by entity with the columns target, pred, err, area and
    n_glaciers.
    """
    rows = []
    for g in geoPred:
        assert (
            len(geoPred[g]) == 1
        ), f"{g} has {len(geoPred[g])} geodetic windows, not 1"
        rows.append(
            dict(
                entity=entityOf.get(g, g),
                target=float(geoTarget[g][0]),
                pred=float(geoPred[g][0]),
                err=float(geoErr[g][0]),
                area=float(geoArea[g][0]),
            )
        )
    df = pd.DataFrame(rows)

    def merge(d):
        w = d.area.to_numpy()
        return pd.Series(
            {
                "target": np.average(d.target, weights=w),
                "pred": np.average(d.pred, weights=w),
                "err": np.average(d.err, weights=w),
                "area": w.sum(),
                "n_glaciers": len(d),
            }
        )

    return df.groupby("entity").apply(merge, include_groups=False)


def assessOnTest(
    log_dir,
    model,
    geodataloader_test,
    params,
    light=False,
    color="blue",
    entityOf=None,
):
    """Scores of `model` on the test stakes and, unless `light`, on the glacier-wide test.

    `entityOf` ({test glacier: training entity}, see `cli.common.geodeticEntities`) adds
    the glacier-wide scores per entity (`entityGeodeticTable`), keys suffixed `Entity`.
    """
    wWinter = params["training"].get("wWinter", 1.0)
    wSummer = params["training"].get("wSummer", 1.0)
    scalingStakes = params["training"]["scalingStakes"]
    if wWinter == 1.0 and wSummer == 1.0:
        weightStakes = None

    targetAll = []
    predAll = []
    periodAll = []
    for g in geodataloader_test.glaciers():
        stakes, metadata, point_balance, precomputed_meta = geodataloader_test.stakes(g)
        stakes = torch.tensor(stakes.astype(np.float32)).to(geodataloader_test.device)
        point_balance = torch.tensor(point_balance.astype(np.float32)).to(
            geodataloader_test.device
        )
        int_id = precomputed_meta["int_id"]
        precomputed_meta["int_id_torch"] = torch.tensor(int_id.astype(np.int64)).to(
            geodataloader_test.device
        )

        if wWinter != 1.0 or wSummer != 1.0:
            if stakes.shape[0] == 0:
                weightStakes = None
            else:
                weightStakes = torch.ones(
                    (precomputed_meta["nunique_ids"],),
                    device=geodataloader_test.device,
                    dtype=point_balance.dtype,
                )
                period = metadata["PERIOD"].values
                winter_mask = period == "winter"
                summer_mask = period == "summer"
                if winter_mask.any():
                    weightStakes[np.unique(int_id[winter_mask])] = wWinter
                if summer_mask.any():
                    weightStakes[np.unique(int_id[summer_mask])] = wSummer

        l, ret, _ = compute_stake_loss(
            model,
            stakes,
            metadata,
            point_balance,
            precomputed_meta,
            returnPred=True,
            weightStakes=weightStakes,
        )
        targetAll.append(ret["target"])
        predAll.append(ret["pred"])
        grouped_ids = (
            precomputed_meta["metadata"].groupby("ID_int").agg({"PERIOD": "first"})
        )
        periodAll.append(np.array(grouped_ids["PERIOD"].values))

        if scalingStakes == "full":
            # All stakes are processed at once and this is independent from the provided glacier
            break
    targetAll = torch.concatenate(targetAll).cpu()
    predAll = torch.concatenate(predAll).cpu()
    periodAll = np.concatenate(periodAll)

    mse, rmse, mae, pearson_corr, r2, bias = scores(predAll, targetAll)

    indAnnual = np.argwhere(periodAll == "annual")[:, 0]
    indWinter = np.argwhere(periodAll == "winter")[:, 0]
    indSummer = np.argwhere(periodAll == "summer")[:, 0]
    predAnnual = predAll[indAnnual]
    targetAnnual = targetAll[indAnnual]
    predWinter = predAll[indWinter]
    targetWinter = targetAll[indWinter]
    predSummer = predAll[indSummer]
    targetSummer = targetAll[indSummer]
    mse_annual, rmse_annual, mae_annual, pearson_corr_annual, r2_annual, bias_annual = (
        scores(predAnnual, targetAnnual)
    )
    mse_winter, rmse_winter, mae_winter, pearson_corr_winter, r2_winter, bias_winter = (
        scores(predWinter, targetWinter)
    )
    if len(targetSummer) > 1:
        (
            mse_summer,
            rmse_summer,
            mae_summer,
            pearson_corr_summer,
            r2_summer,
            bias_summer,
        ) = scores(predSummer, targetSummer)

    # Make plots
    plot_pred_vs_obs(log_dir, targetAll, predAll, {"rmse": rmse, "mae": mae, "r2": r2})

    stats = {
        "mse": mse.item(),
        "rmse": rmse.item(),
        "mae": mae.item(),
        "pearson": pearson_corr.item(),
        "r2": r2.item(),
        "bias": bias.item(),
        "mse_annual": mse_annual.item(),
        "rmse_annual": rmse_annual.item(),
        "mae_annual": mae_annual.item(),
        "pearson_annual": pearson_corr_annual.item(),
        "r2_annual": r2_annual.item(),
        "bias_annual": bias_annual.item(),
        "mse_winter": mse_winter.item(),
        "rmse_winter": rmse_winter.item(),
        "mae_winter": mae_winter.item(),
        "pearson_winter": pearson_corr_winter.item(),
        "r2_winter": r2_winter.item(),
        "bias_winter": bias_winter.item(),
    }
    if len(targetSummer) > 1:
        stats["mse_summer"] = mse_summer.item()
        stats["rmse_summer"] = rmse_summer.item()
        stats["mae_summer"] = mae_summer.item()
        stats["pearson_summer"] = pearson_corr_summer.item()
        stats["r2_summer"] = r2_summer.item()
        stats["bias_summer"] = bias_summer.item()

    if not light:
        # Geodetic prediction
        geoPred, geoTarget, geoErr, _ = eval_geodetic(model, geodataloader_test)
        geoArea = {g: geodataloader_test.geodetic_areas(g) for g in geoPred}
        fig = predVSTruthGlacierWide(
            geoTarget,
            geoPred,
            geoErr,
            title="Glacier wide MB on test",
            color=color,
            ax_xlim=(-4, 3),
            ax_ylim=(-4, 3),
            geoArea=geoArea,
        )
        plt.savefig(os.path.join(log_dir, "geodetic_test.png"))
        plt.close(fig)

        kGl = list(geoPred.keys())
        sigmaAllGeo = np.concatenate([geoErr[k] for k in kGl])
        predAllGeo = np.concatenate([geoPred[k] for k in kGl])
        targetAllGeo = np.concatenate([geoTarget[k] for k in kGl])
        w = 1 / sigmaAllGeo**2
        rmse_geo = np.sqrt((w * (targetAllGeo - predAllGeo) ** 2).sum() / (w.sum()))
        stats["rmseGeo"] = rmse_geo.item()
        # The scores of the figure, unweighted and area-weighted
        sGeo = glacierWideScores(
            targetAllGeo,
            predAllGeo,
            sigmaAllGeo,
            np.concatenate([geoArea[k] for k in kGl]),
        )
        stats["biasGeo"] = float(sGeo["bias"])
        stats["biasGeoArea"] = float(sGeo["bias_area"])
        stats["rmseGeoArea"] = float(sGeo["rmse_area"])

        if entityOf is not None:
            ent = entityGeodeticTable(geoTarget, geoErr, geoPred, geoArea, entityOf)
            sEnt = glacierWideScores(ent.target, ent.pred, ent.err, ent.area)
            stats["nGeoEntity"] = len(ent)
            stats["rmseGeoEntity"] = float(sEnt["rmse_weighted"])
            stats["rmseGeoEntityUnweighted"] = float(sEnt["rmse"])
            stats["biasGeoEntity"] = float(sEnt["bias"])
            stats["biasGeoEntityArea"] = float(sEnt["bias_area"])
            stats["rmseGeoEntityArea"] = float(sEnt["rmse_area"])

    return stats


def assessOnVal(
    model,
    geodataloader,
    params,
    async_transfer=None,
    separateLoader=False,
):
    """Loss and metrics of a model on the validation set.

    Args:
        geodataloader (GeoDataLoader): by default the training dataloader, whose
            validation lists and validation stakes are used. With `separateLoader` it
            is instead a dataloader built for the validation set alone, holding the
            validation stakes as its stake data and the validation glaciers as its
            glacier list; its own train-side accessors are then the validation ones.
            That is what a split by year needs, since the same glacier can carry a
            geodetic window on each side and one dataloader only holds one window per
            glacier.
    """
    wGeo = params["training"]["wGeo"]
    scalingGeo = params["training"].get("scalingGeo", "quad")
    assert scalingGeo in ["quad", "linear"]
    errGeoFloor = params["training"].get("errGeoFloor")
    scalingStakes = params["training"]["scalingStakes"]
    # Accessors of the validation side, which are the train-side ones of a loader built
    # for the validation set alone
    lenGeoVal = geodataloader.lenGeo if separateLoader else geodataloader.lenValGeo
    glaciersGeoVal = (
        geodataloader.glaciersGeo if separateLoader else geodataloader.glaciersValGeo
    )
    glaciersVal = (
        geodataloader.glaciers if separateLoader else geodataloader.glaciersVal
    )
    stakesVal = geodataloader.stakes if separateLoader else geodataloader.stakesVal
    iterPerEpoch = lenGeoVal() if wGeo > 0 else len(geodataloader)
    # The validation windows are weighted as the training ones, on their own mean area
    areaWeights = (
        geodeticAreaWeights(
            geodataloader,
            (
                geodataloader.glacierListGeo
                if separateLoader
                else geodataloader.glacierListValGeo
            ),
        )
        if wGeo > 0 and params["training"].get("areaWeightGeo", False)
        else None
    )
    nColsProgressBar = 500 if _inJupyterNotebook else 85
    wWinter = params["training"].get("wWinter", 1.0)
    wSummer = params["training"].get("wSummer", 1.0)
    if wWinter == 1.0 and wSummer == 1.0:
        weightStakes = None
    useStakes = scalingStakes != "none"
    statsVal = {}

    if async_transfer is None:
        async_transfer = check_async_transfer_compatibility(geodataloader)

    model.eval()
    with torch.no_grad():
        cntStake = 0
        cntGeo = 0
        lossStake = 0.0
        lossGeo = 0.0
        targetAll = []
        predAll = []
        periodAll = []
        targetAllGeo = []
        sigmaAllGeo = []
        predAllGeo = []

        with tqdm.tqdm(
            total=iterPerEpoch,
            desc=f"Batch (val)",
            position=1,
            leave=False,
            ncols=nColsProgressBar,
        ) as batch_bar:

            glacier_iter = iter(glaciersGeoVal() if wGeo > 0 else glaciersVal())

            # Pre-submit the first prefetch_depth glaciers to the queue
            prefetch_queue = []
            if wGeo > 0:
                for _ in range(geodataloader._prefetch_depth):
                    try:
                        g = next(glacier_iter)
                        if geodataloader.hasGeo(g):
                            future = geodataloader.submit_geo(g)
                            prefetch_queue.append((g, future))
                        else:
                            # Non-geo glacier: add with None future
                            prefetch_queue.append((g, None))
                    except StopIteration:
                        break

            batch_idx = 0
            while prefetch_queue or (wGeo == 0):
                # For non-geo case, fetch directly from iterator
                if wGeo == 0:
                    try:
                        current_g = next(glacier_iter)
                    except StopIteration:
                        break
                    current_geo_future = None
                else:
                    # Consume the oldest future from the queue
                    if not prefetch_queue:
                        break
                    current_g, current_geo_future = prefetch_queue.pop(0)

                    # Submit the next glacier (if any) to keep the queue filled
                    try:
                        next_g = next(glacier_iter)
                        if geodataloader.hasGeo(next_g):
                            next_future = geodataloader.submit_geo(next_g)
                            prefetch_queue.append((next_g, next_future))
                        else:
                            prefetch_queue.append((next_g, None))
                    except StopIteration:
                        pass

                if (scalingStakes != "full" or batch_idx == 0) and useStakes:
                    # When scalingStakes="full" all stakes are processed at once and this is independent from the provided glacier
                    stakes, metadata, point_balance, precomputed_meta = stakesVal(
                        current_g
                    )
                    stakes = torch.tensor(stakes.astype(np.float32)).to(
                        geodataloader.device
                    )
                    point_balance = torch.tensor(point_balance.astype(np.float32)).to(
                        geodataloader.device
                    )
                    int_id = precomputed_meta["int_id"]
                    precomputed_meta["int_id_torch"] = torch.tensor(
                        int_id.astype(np.int64)
                    ).to(geodataloader.device)

                    if wWinter != 1.0 or wSummer != 1.0:
                        if stakes.shape[0] == 0:
                            weightStakes = None
                        else:
                            weightStakes = torch.ones(
                                (precomputed_meta["nunique_ids"],),
                                device=geodataloader.device,
                                dtype=point_balance.dtype,
                            )
                            period = metadata["PERIOD"].values
                            winter_mask = period == "winter"
                            summer_mask = period == "summer"
                            if winter_mask.any():
                                weightStakes[np.unique(int_id[winter_mask])] = wWinter
                            if summer_mask.any():
                                weightStakes[np.unique(int_id[summer_mask])] = wSummer

                    l, ret, _ = compute_stake_loss(
                        model,
                        stakes,
                        metadata,
                        point_balance,
                        precomputed_meta,
                        returnPred=True,
                        weightStakes=weightStakes,
                    )
                    target = ret["target"]
                    pred = ret["pred"]
                    targetAll.append(target)
                    predAll.append(pred)
                    grouped_ids = (
                        precomputed_meta["metadata"]
                        .groupby("ID_int")
                        .agg({"PERIOD": "first"})
                    )
                    periodAll.append(np.array(grouped_ids["PERIOD"].values))

                    valScalingStakes = (
                        precomputed_meta["nunique_ids"]
                        if scalingStakes == "meas"
                        else 1.0
                    )
                    l = l * valScalingStakes

                    lossStake += l
                    cntStake += valScalingStakes

                if wGeo > 0 and geodataloader.hasGeo(current_g):

                    # consume prefetched current batch
                    if current_geo_future is not None:
                        geoGrid, metadata, ygeo, errgeo, precomputed_meta = (
                            current_geo_future.result()
                        )
                    else:
                        geoGrid, metadata, ygeo, errgeo, precomputed_meta = (
                            geodataloader.geo(current_g)
                        )

                    # geoGrid, metadata, ygeo, errgeo = geodataloader.geo(g)
                    # geoGrid = torch.tensor(geoGrid.astype(np.float32)).to(
                    #     geodataloader.device
                    # )
                    # ygeo = torch.tensor(ygeo.astype(np.float32)).to(
                    #     geodataloader.device
                    # )
                    # errgeo = torch.tensor(errgeo.astype(np.float32)).to(
                    #     geodataloader.device
                    # )
                    geoGrid = geoGrid.to(
                        geodataloader.device, non_blocking=async_transfer
                    )
                    ygeo = ygeo.to(geodataloader.device, non_blocking=async_transfer)
                    errgeo = errgeo.to(
                        geodataloader.device, non_blocking=async_transfer
                    )
                    precomputed_meta["GLWD_M_ID_int"] = precomputed_meta[
                        "GLWD_M_ID_int"
                    ].to(geodataloader.device, non_blocking=async_transfer)
                    precomputed_meta["geo_window_weights"] = precomputed_meta[
                        "geo_window_weights"
                    ].to(geodataloader.device, non_blocking=async_transfer)
                    geod_periods = geodataloader.geodetic_periods(current_g)
                    lossGeo_i, ypredgeo = compute_geo_loss(
                        model,
                        geoGrid,
                        metadata,
                        ygeo,
                        errgeo,
                        geod_periods,
                        precomputed_meta,
                        scalingGeo,
                        windowWeights=(
                            areaWeights[current_g] if areaWeights is not None else None
                        ),
                        errFloor=errGeoFloor,
                    )
                    targetAllGeo.append(ygeo.detach())
                    predAllGeo.append(ypredgeo.detach())
                    sigmaAllGeo.append(errgeo.detach())
                    lossGeo += lossGeo_i
                    cntGeo += 1

                batch_idx += 1
                batch_bar.update(1)
        targetAll = torch.concatenate(targetAll).cpu()
        predAll = torch.concatenate(predAll).cpu()
        periodAll = np.concatenate(periodAll)
        if wGeo > 0:
            targetAllGeo = torch.concatenate(targetAllGeo).cpu()
            predAllGeo = torch.concatenate(predAllGeo).cpu()
            sigmaAllGeo = torch.concatenate(sigmaAllGeo).cpu()
        else:
            targetAllGeo = torch.zeros(0)
            predAllGeo = torch.zeros(0)
            sigmaAllGeo = torch.zeros(0)

        if cntStake != 0:
            lossStake /= cntStake
        else:
            lossStake = torch.tensor(torch.nan)
        if wGeo > 0 and cntGeo > 0:
            lossGeo /= cntGeo
            if useStakes:
                loss = lossStake + wGeo * lossGeo
            else:
                loss = wGeo * lossGeo
        else:
            lossGeo = torch.tensor(torch.nan)
            loss = lossStake
        if useStakes:
            mse, rmse, mae, pearson_corr, r2, bias = scores(predAll, targetAll)

            indAnnual = np.argwhere(periodAll == "annual")[:, 0]
            indWinter = np.argwhere(periodAll == "winter")[:, 0]
            predAnnual = predAll[indAnnual]
            targetAnnual = targetAll[indAnnual]
            predWinter = predAll[indWinter]
            targetWinter = targetAll[indWinter]
            (
                mse_annual,
                rmse_annual,
                mae_annual,
                pearson_corr_annual,
                r2_annual,
                bias_annual,
            ) = scores(predAnnual, targetAnnual)
            if targetWinter.shape[0] > 1:
                (
                    mse_winter,
                    rmse_winter,
                    mae_winter,
                    pearson_corr_winter,
                    r2_winter,
                    bias_winter,
                ) = scores(predWinter, targetWinter)
            else:
                mse_winter = rmse_winter = mae_winter = pearson_corr_winter = (
                    r2_winter
                ) = bias_winter = torch.tensor(torch.nan)
        else:
            mse = rmse = mae = pearson_corr = r2 = bias = torch.tensor(torch.nan)
            mse_annual = rmse_annual = mae_annual = pearson_corr_annual = r2_annual = (
                bias_annual
            ) = torch.tensor(torch.nan)
            mse_winter = rmse_winter = mae_winter = pearson_corr_winter = r2_winter = (
                bias_winter
            ) = torch.tensor(torch.nan)
        w = 1 / sigmaAllGeo**2
        rmse_geo = ((w * (targetAllGeo - predAllGeo) ** 2).sum() / (w.sum())).sqrt()

        statsVal["lossValStake"] = lossStake.item()
        statsVal["lossValGeo"] = lossGeo.item()
        statsVal["lossVal"] = loss.item()
        statsVal["mse"] = mse.item()
        statsVal["rmse"] = rmse.item()
        statsVal["mae"] = mae.item()
        statsVal["pearson"] = pearson_corr.item()
        statsVal["r2"] = r2.item()
        statsVal["bias"] = bias.item()
        statsVal["mse_annual"] = mse_annual.item()
        statsVal["rmse_annual"] = rmse_annual.item()
        statsVal["mae_annual"] = mae_annual.item()
        statsVal["pearson_annual"] = pearson_corr_annual.item()
        statsVal["r2_annual"] = r2_annual.item()
        statsVal["bias_annual"] = bias_annual.item()
        statsVal["mse_winter"] = mse_winter.item()
        statsVal["rmse_winter"] = rmse_winter.item()
        statsVal["mae_winter"] = mae_winter.item()
        statsVal["pearson_winter"] = pearson_corr_winter.item()
        statsVal["r2_winter"] = r2_winter.item()
        statsVal["bias_winter"] = bias_winter.item()

        statsVal["rmseGeo"] = rmse_geo.item()

    return statsVal


def plot_pred_vs_obs(log_dir, target, pred, scores):
    grouped_ids = pd.DataFrame({"target": target.numpy(), "pred": pred.numpy()})
    fig = predVSTruth(
        grouped_ids, scores=scores, marker="o", title="NN on test", alpha=0.5
    )
    plt.savefig(os.path.join(log_dir, "predVsObs.png"))
    plt.close(fig)


def bestModelFile(log_dir):
    """Checkpoint of `log_dir` with the best validation score, and that score.

    This is the checkpoint `loadBestModel` loads."""
    files = glob.glob(os.path.join(log_dir, "model_epoch*.pt"))
    best = None
    bestVal = None
    bestEpoch = None
    for f in files:
        # Checkpoints are named model_epoch<epoch>_<criterion><score>.pt
        match = re.fullmatch(
            r"model_epoch(\d+)_([A-Za-z]+)(.+)\.pt", os.path.basename(f)
        )
        if match is None or match.group(2) not in _criterionVal:
            warnings.warn(f"Ignoring checkpoint {f} whose name cannot be parsed.")
            continue
        epoch = int(match.group(1))
        higherBetter = match.group(2) in _maxCriterion
        val = float(match.group(3))
        if bestVal is None:
            better = True
        elif val == bestVal:
            warnings.warn(
                "Two models have exactly the same validation score. Taking the one with the largest epoch number."
            )
            better = epoch > bestEpoch
        else:
            better = val > bestVal if higherBetter else val < bestVal
        if better:
            best = f
            bestVal = val
            bestEpoch = epoch
    if best is None:
        raise Exception("No model found.")
    return best, bestVal


def loadBestModel(log_dir, model):
    bestFile, bestVal = bestModelFile(log_dir)
    model.load_state_dict(torch.load(bestFile, weights_only=True, map_location="cpu"))
    return bestFile, bestVal


def train_geo(
    model,
    geodataloader,
    optim,
    params,
    scheduler=None,
    timeExec=False,
    useProfiler=False,
    geodataloaderVal=None,
):
    """
    Train a model with both stake measurements and geodetic data.

    Args:
        model (CustomTorchNeuralNetRegressor): Model to train.
        geodataloader (GeoDataLoader): Dataloader that provides both stake
            measurements and geodetic data.
        optim (PyTorch optimizer): Optimizer instance to use.
        params (dict): Model and training hyper-parameters.
        scheduler (PyTorch LR scheduler): The learning rate scheduler (optional).
        timeExec (bool): Whether to evaluate loading and inference time.
        useProfiler (bool): Whether to profile the code.
        geodataloaderVal (GeoDataLoader): Dataloader of the validation set, when it is
            held by a dataloader of its own rather than by the validation lists of
            `geodataloader`; see `assessOnVal`.
    """
    Nepochs = params["training"]["Nepochs"]
    wGeo = params["training"]["wGeo"]
    scalingGeo = params["training"].get("scalingGeo", "quad")
    assert scalingGeo in ["quad", "linear"]
    errGeoFloor = params["training"].get("errGeoFloor")
    # One optimizer step per epoch, on the gradient averaged over the geodetic glaciers,
    # instead of one step per geodetic glacier
    geoStepPerEpoch = wGeo > 0 and params["training"].get("geoStepPerEpoch", False)
    freqVal = params["training"]["freqVal"]
    bestModelCriterion = params["training"]["bestModelCriterion"]
    assert bestModelCriterion in _criterionVal
    scalingStakes = params["training"]["scalingStakes"]
    assert scalingStakes in ["meas", "glacier", "full", "none"]
    if wGeo > 0:
        assert (
            scalingStakes == "full"
        ), "With geodetic training, only scalingStakes='full' is possible."
    iterPerEpoch = geodataloader.lenGeo() if wGeo > 0 else len(geodataloader)
    nColsProgressBar = 500 if _inJupyterNotebook else 85
    wWinter = params["training"].get("wWinter", 1.0)
    wSummer = params["training"].get("wSummer", 1.0)
    if wWinter == 1.0 and wSummer == 1.0:
        weightStakes = None
    useStakes = scalingStakes != "none"
    # Geodetic loss term of every window weighted by its area, see `geodeticAreaWeights`
    areaWeights = (
        geodeticAreaWeights(geodataloader, geodataloader.glacierListGeo)
        if wGeo > 0 and params["training"].get("areaWeightGeo", False)
        else None
    )

    # Setup logging
    # Given when several runs make one experiment, so that their folders share it
    run_name = params["training"].get("run_name") or datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    log_suffix = params["training"]["log_suffix"]
    if log_suffix != "":
        log_suffix = "_" + log_suffix
    log_prefix = params["training"].get("log_prefix", "")
    if log_prefix != "":
        log_prefix = log_prefix + "_"
    if params["training"]["log_dir"] is None:
        log_dir = os.path.join(
            _default_log_dir,
            f"{log_prefix}geo_{run_name}{log_suffix}",
        )
    else:
        log_dir = params["training"]["log_dir"]
    os.makedirs(log_dir, exist_ok=True)

    # Save params
    repo = git.Repo(search_parent_directories=True)
    params["commit_hash"] = repo.head.object.hexsha
    with open(os.path.join(log_dir, "params.json"), "w") as f:
        json.dump(params, f, indent=4, sort_keys=True)

    print(f"Training over {Nepochs} epochs and logging in {log_dir}")

    writer = SummaryWriter(log_dir=log_dir)

    statsTraining = {
        "loss": [],
        "lossStake": [],
        "lossGeo": [],
        "lr": [],
    }
    valMetrics = ["mse", "rmse", "mae", "pearson", "r2", "bias"]
    statsVal = {
        "lossVal": [],
        "lossValStake": [],
        "lossValGeo": [],
        "rmseGeo": [],
    }
    for suffix in ["", "_annual", "_winter", "_summer"]:
        for metric in valMetrics:
            statsVal[metric + suffix] = []
    top_models = []  # Heap of (val_loss, filepath) to store top 5 models

    async_transfer = check_async_transfer_compatibility(geodataloader)

    separateLoaderVal = geodataloaderVal is not None
    hasVal = separateLoaderVal or geodataloader.lenVal() > 0

    def runVal():
        return assessOnVal(
            model,
            geodataloaderVal if separateLoaderVal else geodataloader,
            params,
            # The flag was computed for the training dataloader, so the
            # validation one determines its own
            async_transfer=None if separateLoaderVal else async_transfer,
            separateLoader=separateLoaderVal,
        )

    metric2tbEntry = {
        "lossValStake": "LossStake/val",
        "lossValGeo": "LossGeo/val",
        "lossVal": "Loss/val",
        "rmse": "RMSE/val",
        "rmse_annual": "RMSE_annual/val",
        "rmse_winter": "RMSE_winter/val",
        "mae": "MAE/val",
        "mae_annual": "MAE_annual/val",
        "mae_winter": "MAE_winter/val",
        "pearson": "Pearson/val",
        "pearson_annual": "Pearson_annual/val",
        "pearson_winter": "Pearson_winter/val",
        "r2": "R2/val",
        "r2_annual": "R2_annual/val",
        "r2_winter": "R2_winter/val",
        "bias": "bias/val",
        "bias_annual": "bias_annual/val",
        "bias_winter": "bias_winter/val",
        "rmseGeo": "RMSEGeo/val",
    }

    def logScalarParameters(step):
        """Learnable scalars of a TIlike model, as the model uses them."""
        if hasattr(model.module, "scalar_parameters"):
            values = model.module.scalar_parameters()
            for k in [
                "snow_slope",
                "snow_threshold",
                "pdd_curvature",
                "ice_ratio",
                "sw_ratio",
                "sw_gate_threshold",
            ]:
                if k in values:
                    writer.add_scalar(f"Parameters/{k}", values[k], step)

    logScalarParameters(-1)

    # Validation of the model before any update, logged at step -1 so that epoch e
    # keeps step e. It is kept apart from the per-epoch statistics and is not a
    # checkpoint candidate.
    statsValInit = {}
    if freqVal and hasVal:
        statsValInit = runVal()
        for k, v in statsValInit.items():
            if k in metric2tbEntry:
                writer.add_scalar(metric2tbEntry[k], v, -1)
        tqdm.tqdm.write(
            f"[Before training] Loss: {statsValInit['lossVal']:.3f}, RMSE: {statsValInit['rmse']:.3f}, R2: {statsValInit['r2']:.3f}"
        )

    try:

        for epoch in tqdm.tqdm(
            range(Nepochs),
            desc="Epochs",
            position=0,
            leave=True,
            ncols=nColsProgressBar,
        ):

            avg_training_loss = 0.0
            iter_counter = 0
            model.train()
            if geoStepPerEpoch:
                optim.zero_grad()
            with tqdm.tqdm(
                total=iterPerEpoch,
                desc=f"Batch (train)",
                position=1,
                leave=False,
                ncols=nColsProgressBar,
            ) as batch_bar:

                if wGeo > 0:
                    glacier_iter = iter(geodataloader.glaciersGeo())
                else:
                    glacier_iter = iter(geodataloader.glaciers())

                # Pre-submit the first prefetch_depth glaciers to the queue
                prefetch_queue = []
                if wGeo > 0:
                    for _ in range(geodataloader._prefetch_depth):
                        try:
                            g = next(glacier_iter)
                            if geodataloader.hasGeo(g):
                                future = geodataloader.submit_geo(g)
                                prefetch_queue.append((g, future))
                            else:
                                # Non-geo glacier: add with None future
                                prefetch_queue.append((g, None))
                        except StopIteration:
                            break
                else:
                    # Non-geo case: pre-fill with glaciers (no futures needed)
                    for _ in range(geodataloader._prefetch_depth):
                        try:
                            g = next(glacier_iter)
                            prefetch_queue.append((g, None))
                        except StopIteration:
                            break

                if useStakes and geodataloader.allStakesPerIter:
                    if prefetch_queue:
                        current_g, _ = prefetch_queue[0]
                    else:
                        current_g = None

                    stakes, metadata, point_balance, precomputed_meta_stakes = (
                        geodataloader.stakes(current_g)
                    )
                    stakes = torch.tensor(stakes.astype(np.float32)).to(
                        geodataloader.device
                    )
                    point_balance = torch.tensor(point_balance.astype(np.float32)).to(
                        geodataloader.device
                    )
                    int_id = precomputed_meta_stakes["int_id"]
                    precomputed_meta_stakes["int_id_torch"] = torch.tensor(
                        int_id.astype(np.int64)
                    ).to(geodataloader.device)

                    if wWinter != 1.0 or wSummer != 1.0:
                        if stakes.shape[0] == 0:
                            weightStakes = None
                        else:
                            weightStakes = torch.ones(
                                (precomputed_meta_stakes["nunique_ids"],),
                                device=geodataloader.device,
                                dtype=point_balance.dtype,
                            )
                            period = metadata["PERIOD"].values
                            winter_mask = period == "winter"
                            summer_mask = period == "summer"
                            if winter_mask.any():
                                weightStakes[np.unique(int_id[winter_mask])] = wWinter
                            if summer_mask.any():
                                weightStakes[np.unique(int_id[summer_mask])] = wSummer

                batch_idx = 0
                while prefetch_queue:

                    # Consume the oldest future from the queue
                    current_g, current_geo_future = prefetch_queue.pop(0)

                    # Submit the next glacier (if any) to keep the queue filled
                    if wGeo > 0:
                        try:
                            next_g = next(glacier_iter)
                            if geodataloader.hasGeo(next_g):
                                next_future = geodataloader.submit_geo(next_g)
                                prefetch_queue.append((next_g, next_future))
                            else:
                                prefetch_queue.append((next_g, None))
                        except StopIteration:
                            pass
                    else:
                        try:
                            next_g = next(glacier_iter)
                            prefetch_queue.append((next_g, None))
                        except StopIteration:
                            pass

                    prof_ctx = (
                        profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            record_shapes=True,
                            profile_memory=True,
                        )
                        if useProfiler
                        else nullcontext()
                    )
                    with prof_ctx as prof:

                        if not geoStepPerEpoch:
                            optim.zero_grad()

                        if useStakes:
                            if not geodataloader.allStakesPerIter:
                                if timeExec:
                                    torch.cuda.synchronize()
                                    st = time.time()
                                (
                                    stakes,
                                    metadata,
                                    point_balance,
                                    precomputed_meta_stakes,
                                ) = geodataloader.stakes(current_g)
                                stakes = torch.tensor(stakes.astype(np.float32)).to(
                                    geodataloader.device
                                )
                                point_balance = torch.tensor(
                                    point_balance.astype(np.float32)
                                ).to(geodataloader.device)
                                int_id = precomputed_meta_stakes["int_id"]
                                precomputed_meta_stakes["int_id_torch"] = torch.tensor(
                                    int_id.astype(np.int64)
                                ).to(geodataloader.device)

                                if wWinter != 1.0 or wSummer != 1.0:
                                    if stakes.shape[0] == 0:
                                        weightStakes = None
                                    else:
                                        weightStakes = torch.ones(
                                            (precomputed_meta_stakes["nunique_ids"],),
                                            device=geodataloader.device,
                                            dtype=point_balance.dtype,
                                        )
                                        period = metadata["PERIOD"].values
                                        winter_mask = period == "winter"
                                        summer_mask = period == "summer"
                                        if winter_mask.any():
                                            weightStakes[
                                                np.unique(int_id[winter_mask])
                                            ] = wWinter
                                        if summer_mask.any():
                                            weightStakes[
                                                np.unique(int_id[summer_mask])
                                            ] = wSummer

                            if timeExec:
                                torch.cuda.synchronize()
                                stakesDataloaderTime = time.time() - st
                                st = time.time()
                            with record_function("stake_forward"):
                                lossStake, _, _ = compute_stake_loss(
                                    model,
                                    stakes,
                                    metadata,
                                    point_balance,
                                    precomputed_meta_stakes,
                                    weightStakes=weightStakes,
                                )
                            if timeExec:
                                torch.cuda.synchronize()
                                stakesInferenceTime = time.time() - st

                            # TODO: is it scaled by the number of measurements properly?
                            valScalingStakes = (
                                precomputed_meta_stakes["nunique_ids"]
                                if scalingStakes == "meas"
                                else 1.0
                            )
                            lossStake = lossStake * valScalingStakes
                        else:
                            lossStake = torch.tensor(torch.nan)

                        if wGeo > 0 and geodataloader.hasGeo(current_g):
                            if timeExec:
                                torch.cuda.synchronize()
                                st = time.time()

                            # consume prefetched current batch
                            if current_geo_future is not None:
                                geoGrid, metadata, ygeo, errgeo, precomputed_meta = (
                                    current_geo_future.result()
                                )
                            else:
                                geoGrid, metadata, ygeo, errgeo, precomputed_meta = (
                                    geodataloader.geo(current_g)
                                )

                            # geoGrid, metadata, ygeo, errgeo = geodataloader.geo(g)
                            # Transfer below takes 20 to 40ms
                            # geoGrid = torch.tensor(geoGrid.astype(np.float32)).to(
                            #     geodataloader.device
                            # )
                            # ygeo = torch.tensor(ygeo.astype(np.float32)).to(
                            #     geodataloader.device
                            # )
                            # errgeo = torch.tensor(errgeo.astype(np.float32)).to(
                            #     geodataloader.device
                            # )
                            geoGrid = geoGrid.to(
                                geodataloader.device, non_blocking=async_transfer
                            )
                            ygeo = ygeo.to(
                                geodataloader.device, non_blocking=async_transfer
                            )
                            errgeo = errgeo.to(
                                geodataloader.device, non_blocking=async_transfer
                            )
                            precomputed_meta["GLWD_M_ID_int"] = precomputed_meta[
                                "GLWD_M_ID_int"
                            ].to(geodataloader.device, non_blocking=async_transfer)
                            precomputed_meta["geo_window_weights"] = precomputed_meta[
                                "geo_window_weights"
                            ].to(geodataloader.device, non_blocking=async_transfer)
                            if timeExec:
                                torch.cuda.synchronize()
                                geoDataloaderTime = time.time() - st
                            geod_periods = geodataloader.geodetic_periods(current_g)
                            if timeExec:
                                torch.cuda.synchronize()
                                st = time.time()
                            lossGeo, ypredgeo = compute_geo_loss(
                                model,
                                geoGrid,
                                metadata,
                                ygeo,
                                errgeo,
                                geod_periods,
                                precomputed_meta,
                                scalingGeo,
                                windowWeights=(
                                    areaWeights[current_g]
                                    if areaWeights is not None
                                    else None
                                ),
                                errFloor=errGeoFloor,
                            )
                            if timeExec:
                                torch.cuda.synchronize()
                                geoInferenceTime = time.time() - st

                            if useStakes:
                                loss = lossStake + wGeo * lossGeo
                            else:
                                loss = wGeo * lossGeo
                        else:
                            lossGeo = torch.tensor(torch.nan)
                            loss = lossStake
                            geoDataloaderTime = 0.0
                            geoInferenceTime = 0.0

                        if timeExec:
                            torch.cuda.synchronize()
                            st = time.time()
                        with record_function("backward"):
                            if not torch.isnan(loss):
                                if geoStepPerEpoch:
                                    # Accumulated over the epoch: the stake term, the
                                    # same at every iteration, keeps its weight
                                    (loss / iterPerEpoch).backward()
                                else:
                                    loss.backward()
                                    optim.step()
                        if timeExec:
                            torch.cuda.synchronize()
                            backwardOptimTime = time.time() - st

                    if useProfiler:
                        prof.export_chrome_trace(f"trace_{batch_idx}.json")
                        if batch_idx == 3:
                            assert False

                    # Statistics
                    lr = optim.param_groups[0]["lr"]
                    statsTraining["lossStake"].append(lossStake.item())
                    statsTraining["lossGeo"].append(lossGeo.item())
                    statsTraining["loss"].append(loss.item())
                    statsTraining["lr"].append(lr)
                    if not torch.isnan(loss):
                        # This happens when there is no data to compute the loss (no geodetic term + no stakes)
                        avg_training_loss += loss.item()
                        iter_counter += 1

                    # Log to TensorBoard
                    globalStep = iterPerEpoch * epoch + batch_idx
                    # Metrics
                    writer.add_scalar("Loss/train", loss.item(), globalStep)
                    writer.add_scalar("LossStake/train", lossStake.item(), globalStep)
                    writer.add_scalar("LossGeo/train", lossGeo.item(), globalStep)
                    writer.add_scalar("Step", optim.param_groups[0]["lr"], globalStep)

                    # Timing
                    if timeExec:
                        if useStakes:
                            writer.add_scalar(
                                "TimeLoading/stakes", stakesDataloaderTime, globalStep
                            )
                            writer.add_scalar(
                                "TimeInference/stakes", stakesInferenceTime, globalStep
                            )
                        writer.add_scalar(
                            "TimeLoading/geo", geoDataloaderTime, globalStep
                        )
                        writer.add_scalar(
                            "TimeInference/geo", geoInferenceTime, globalStep
                        )
                        writer.add_scalar(
                            "TimeBackwardOptim", backwardOptimTime, globalStep
                        )

                    batch_idx += 1

                    batch_bar.set_postfix(
                        l=f"{statsTraining['loss'][-1]:.3f}",
                        lStake=f"{statsTraining['lossStake'][-1]:.3f}",
                        lGeo=f"{statsTraining['lossGeo'][-1]:.3f}",
                    )
                    batch_bar.update(1)

            if geoStepPerEpoch:
                optim.step()
            avg_training_loss /= iter_counter
            if scheduler is not None:
                scheduler.step()

            logScalarParameters(epoch)

            if freqVal and hasVal:
                statsValEpoch = runVal()
                for k, v in statsValEpoch.items():
                    statsVal[k].append(v)
                    # Log to TensorBoard
                    if k in metric2tbEntry:
                        writer.add_scalar(metric2tbEntry[k], statsVal[k][-1], epoch)

                # Check if current model is among the top 5
                scalarBestModelCriterion = (
                    statsVal[bestModelCriterion][-1]
                    if len(statsVal[bestModelCriterion]) > 0
                    else np.nan
                )
                assert not np.isnan(
                    scalarBestModelCriterion
                ), f"The statistics {bestModelCriterion} used for best model selection contains NaN."
                higherBetterCriterion = (
                    1
                    if any(crit in bestModelCriterion for crit in _maxCriterion)
                    else -1
                )
                model_path = os.path.join(
                    log_dir,
                    f"model_epoch{epoch}_{bestModelCriterion}{scalarBestModelCriterion:.4f}.pt",
                )

                # The heap is keyed by higherBetterCriterion * score, so its first
                # element is the worst of the kept models whatever the criterion
                if (
                    len(top_models) < 5
                    or higherBetterCriterion * scalarBestModelCriterion
                    > top_models[0][0]
                ):

                    if len(top_models) >= 5:
                        # Pop the worst among top 5
                        _, worst_path = heapq.heappop(top_models)
                        if os.path.exists(worst_path):
                            os.remove(worst_path)

                    # Save the new model
                    # Use -scalarBestModelCriterion for max-heap
                    heapq.heappush(
                        top_models,
                        (
                            higherBetterCriterion * scalarBestModelCriterion,
                            model_path,
                        ),
                    )
                    torch.save(model.state_dict(), model_path)

            rmse = statsVal["rmse"][-1] if len(statsVal["rmse"]) > 0 else np.nan
            r2 = statsVal["r2"][-1] if len(statsVal["r2"]) > 0 else np.nan
            loss = statsVal["lossVal"][-1] if len(statsVal["lossVal"]) > 0 else np.nan

            geodataloader.onEpochEnd()

            # Show progress bar
            tqdm.tqdm.write(
                f"[Epoch {epoch+1} / {Nepochs}] Avg training loss: {avg_training_loss:.3f}, Loss: {loss:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}"
            )

    except KeyboardInterrupt:
        print("Stopping training after KeyboardInterrupt...")

    # Close TensorBoard
    writer.close()

    return {
        "training": statsTraining,
        "validation": statsVal,
        "validationInit": statsValInit,
        "misc": {"log_dir": log_dir},
    }
