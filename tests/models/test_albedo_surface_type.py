"""Surface type with an explicit albedo in a closed loop (`TILikeAlbedoModel`,
SFC_SPINUP_DESIGN.md sections 2-6) and the dense [run x month] layout of its inputs
(`dataloader.surface_type.run_month_index`). Synthetic data only."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dataloader.surface_type import run_month_index
from models.TorchNeuralNetworkRegressor import (
    TILikeAlbedoModel,
    TILikeModel,
    TILikeSfcModel,
    class_albedos,
    createModel,
    forward_rows,
    needs_time_order,
)

INPUTS = ["ELEVATION_DIFFERENCE", "t2m", "tp_sum", "ssrd", "slope"]
BOUNDS = {
    "ELEVATION_DIFFERENCE": (0, 1000),
    "t2m": (-20, 15),
    "tp_sum": (0, 1),
    "ssrd": (0, 3e7),
    "slope": (0, 90),
}
ALBEDO_LAW = dict(
    fresh_snow=0.8, firn=0.5, ice=0.3, snow_aging_days=21.9, firn_to_ice_months=[12, 60]
)
AGE_CLASSES = [1, 12, 24, 36, 48, 60]


def _params(sfc_type=None, sw_contrib=None):
    params = {
        "inputs": INPUTS,
        "grad_T": {"inputs": ["t2m"], "layers": [4]},
        "bias_T": {"inputs": ["ELEVATION_DIFFERENCE"], "layers": [4]},
        "sw_contrib": {
            "inputs": ["slope"],
            "layers": [4],
            "max": 1.0,
            "scale_by_ssrd": True,
            **(sw_contrib or {}),
        },
        "cor_acc": {"inputs": ["t2m"], "layers": [4]},
        "cor_abl": {"inputs": ["t2m"], "layers": [4]},
    }
    if sfc_type is not None:
        params["sfc_type"] = sfc_type
    return params


def _model(sfc_type=None, sw_contrib=None):
    torch.manual_seed(0)
    return TILikeAlbedoModel(
        _params({"albedo": {}, **(sfc_type or {})}, sw_contrib), BOUNDS
    )


# --- Section 3.2: the LIFO stack and its closed forms ------------------------------


def _stack_young_material(m):
    """Explicit stack of section 3.1 driven by m(1..T): Y[tau, t] = material deposited
    after time tau still there at time t, for 0 <= tau <= t <= T."""
    T = len(m)
    Y = np.zeros((T + 1, T + 1))
    stack = []  # [label, thickness], bottom to top
    for t in range(1, T + 1):
        if m[t - 1] > 0:
            stack.append([t, m[t - 1]])
        elif m[t - 1] < 0:
            left = -m[t - 1]
            while left > 0 and stack:
                take = min(left, stack[-1][1])
                stack[-1][1] -= take
                left -= take
                if stack[-1][1] <= 0:
                    stack.pop()
        for tau in range(t + 1):
            Y[tau, t] = sum(th for s, th in stack if s > tau)
    return Y


def test_lifo_stack_matches_the_closed_forms():
    rng = np.random.default_rng(0)
    for _ in range(200):
        T = int(rng.integers(1, 30))
        m = rng.normal(0, 1, T) * (rng.random(T) > 0.1)
        C = np.r_[0.0, np.cumsum(m)]
        Y = _stack_young_material(m)
        for t in range(T + 1):
            # Lemma 1: S(t) = C(t) - min_{0<=s<=t} C(s)
            assert Y[0, t] == pytest.approx(C[t] - C[: t + 1].min(), abs=1e-12)
            # Lemma 2: Y_tau(t) = C(t) - min_{tau<=u<=t} C(u)
            for tau in range(t + 1):
                assert Y[tau, t] == pytest.approx(
                    C[t] - C[tau : t + 1].min(), abs=1e-12
                )


# --- Section 4.3: class albedos -----------------------------------------------------


def test_class_albedos_match_the_design_table():
    values = class_albedos(AGE_CLASSES, **ALBEDO_LAW)
    table = [0.588, 0.503, 0.473, 0.423, 0.373, 0.323, 0.300]
    assert np.allclose(values, table, atol=1e-3)
    precise = [0.5877, 0.5026, 0.4729, 0.4229, 0.3729, 0.3230, 0.300]
    assert np.allclose(values, precise, atol=1e-4)
    # Closed form of the snow-aging term of the first class (one month = 30.4 days,
    # DAYS_PER_MONTH)
    t_star = 21.9
    closed = (t_star / 30.4 * (1 - np.exp(-30.4 / t_star))) ** 2
    assert closed == pytest.approx(0.2923, abs=1e-4)
    assert values[0] == pytest.approx(0.3 + 0.2 + 0.3 * closed, abs=1e-10)
    model = _model()
    assert torch.allclose(model.class_albedo, torch.tensor(values, dtype=torch.float64))
    # Not saved in the checkpoints
    assert "class_albedo" not in model.state_dict()


# --- Section 5.5: the loop against layers tracked with their ages -------------------


def _reference_loop(A, M, E, run, month, lengths, albedo, age_classes, d_star):
    """Slow reference: explicit layers with their deposit month, the albedo of the
    month from the stack at its start, the weights of the depth law."""
    out = np.zeros(len(A))
    for r, T in enumerate(lengths):
        rows = {int(month[i]): i for i in np.flatnonzero(run == r)}
        stack = []  # [deposit month (1-based), thickness], bottom to top
        for t in range(1, T + 1):
            i = rows[t - 1]
            D = [sum(th for s, th in stack if t - s <= a_k) for a_k in age_classes]
            F = [1 - np.exp(-d / d_star) for d in D]
            w = [F[0]] + [F[k] - F[k - 1] for k in range(1, len(F))] + [1 - F[-1]]
            alpha = float(np.dot(w, albedo))
            m = A[i] - M[i] - (1 - alpha) * E[i]
            out[i] = m
            if m > 0:
                stack.append([t, m])
            elif m < 0:
                left = -m
                while left > 0 and stack:
                    take = min(left, stack[-1][1])
                    stack[-1][1] -= take
                    left -= take
                    if stack[-1][1] <= 0:
                        stack.pop()
    return out


def _synthetic_runs(rng, lengths):
    """Rows of runs of the given lengths, shuffled, with seasonal A, M and E. The melt
    of the runs goes from an ablation area (all the snow melts every summer) to an
    accumulation area, with yearly anomalies, so that snow and firn of every age
    class reach the surface in some months."""
    run_id, order, melt_scale = [], [], []
    for r, T in enumerate(lengths):
        start = int(rng.integers(0, 24))
        run_id += [f"run{r}"] * T
        order += list(range(start, start + T))
        melt_scale += [[1.0, 0.2, 0.35][r % 3]] * T
    perm = rng.permutation(len(run_id))
    run_id, order = np.array(run_id)[perm], np.array(order)[perm]
    melt_scale = np.array(melt_scale)[perm]
    year_anomaly = rng.normal(1.0, 0.5, size=order.max() // 12 + 1)[order // 12]
    season = np.cos(2 * np.pi * (order % 12) / 12)  # 1 in January
    n = len(order)
    A = np.clip(0.15 * season + 0.05 + 0.05 * rng.normal(size=n), 0, None)
    M = (
        melt_scale
        * year_anomaly.clip(0, None)
        * np.clip(-0.3 * season + 0.05 * rng.normal(size=n), 0, None)
    )
    E = melt_scale * np.clip(-0.4 * season + 0.5 + 0.05 * rng.normal(size=n), 0, None)
    return run_id, order, A, M, E


@pytest.mark.parametrize("depth_scale", [0.01, 0.3])
def test_loop_matches_explicit_layers(depth_scale):
    rng = np.random.default_rng(1)
    lengths = [1, 7, 30, 75, 90]
    run_id, order, A, M, E = _synthetic_runs(rng, lengths)
    sfc = run_month_index(run_id, order)
    model = _model({"depth_scale": depth_scale}).double()
    with torch.no_grad():
        MB, diag = model._closed_loop(
            *(torch.tensor(v) for v in (A, M, E)), sfc, diagnostics=True
        )
    run, month = sfc["run"].numpy(), sfc["month"].numpy()
    expected = _reference_loop(
        A,
        M,
        E,
        run,
        month,
        sfc["lengths"].tolist(),
        model.class_albedo.numpy(),
        AGE_CLASSES,
        depth_scale,
    )
    assert np.allclose(MB.numpy(), expected, atol=1e-10)
    # The weights are a convex mix, and the first month of every run is bare ice
    w = diag["weights"].numpy()
    assert (w >= 0).all() and np.allclose(w.sum(axis=1), 1.0)
    # With the wider depth scale, every age class shows at the surface in some month
    if depth_scale > 0.1:
        assert (w[:, :-1] > 0.05).any(axis=0).all()
    first = month == 0
    assert np.allclose(w[first, -1], 1.0) and np.allclose(diag["S"].numpy()[first], 0)
    assert np.allclose(diag["alpha"].numpy()[first], 0.3)
    # S is the bucket at the start of the month, max(0, S + m) of the previous ones
    for r in range(len(lengths)):
        rows = np.flatnonzero(run == r)[np.argsort(month[run == r])]
        S = 0.0
        for i in rows:
            assert diag["S"][i].item() == pytest.approx(S, abs=1e-10)
            S = max(0.0, S + expected[i])
    # Float32 agrees to rounding
    with torch.no_grad():
        MB32, _ = model.float()._closed_loop(
            *(torch.tensor(v, dtype=torch.float32) for v in (A, M, E)), sfc
        )
    assert np.allclose(MB32.numpy(), expected, atol=1e-4)


def test_spinup_rows_feed_the_state_but_are_zero():
    rng = np.random.default_rng(2)
    run_id, order, A, M, E = _synthetic_runs(rng, [40, 66])
    spinup = np.zeros(len(order), dtype=bool)
    sfc_all = run_month_index(run_id, order)
    spinup[sfc_all["month"].numpy() < 30] = True
    sfc = run_month_index(run_id, order, spinup)
    model = _model().double()
    tensors = [torch.tensor(v) for v in (A, M, E)]
    with torch.no_grad():
        MB_all, _ = model._closed_loop(*tensors, sfc_all)
        MB, _ = model._closed_loop(*tensors, sfc)
    assert (MB[spinup] == 0).all()
    assert torch.equal(MB[~spinup], MB_all[~spinup])


def test_run_month_index_layout():
    sfc = run_month_index(["b", "a", "b", "a", "b"], [12, 3, 10, 4, 11])
    assert sfc["run"].tolist() == [0, 1, 0, 1, 0]
    assert sfc["month"].tolist() == [2, 0, 0, 1, 1]
    assert sfc["lengths"].tolist() == [3, 2] and sfc["spinup"] is None
    with pytest.raises(AssertionError, match="gaps"):
        run_month_index([0, 0], [1, 3])
    with pytest.raises(AssertionError, match="repeat"):
        run_month_index([0, 0, 0], [1, 1, 2])


# --- The model: forward, gradients, options, dispatch -------------------------------


def test_forward_and_gradients_through_the_loop():
    rng = np.random.default_rng(3)
    run_id, order, *_ = _synthetic_runs(rng, [70, 20])
    sfc = run_month_index(run_id, order)
    model = _model({"depth_scale": 0.1})
    x = torch.rand((len(order), len(INPUTS)))
    pred = forward_rows(model, x, sfc)
    assert pred.shape == (len(order), 1) and torch.isfinite(pred).all()
    pred.sum().backward()
    for name in ["R_sw_contrib", "cor_acc", "cor_abl", "bias_T", "grad_T"]:
        grads = [p.grad for p in getattr(model, name).parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), name
        assert any(g.abs().sum() > 0 for g in grads), name
    # The accumulation of an early month reaches the balance of later months through
    # the albedo
    x.requires_grad_(True)
    model.zero_grad()
    out = model(x, sfc)[:, 0]
    first = int(
        np.flatnonzero((sfc["run"] == 0).numpy() & (sfc["month"] == 0).numpy())[0]
    )
    later = (sfc["run"] == 0) & (sfc["month"] >= 1)
    (g,) = torch.autograd.grad(out[later].sum(), x)
    assert torch.isfinite(g).all() and g[first].abs().sum() > 0
    # The inspection gives the training's four columns and the full state
    swe, f_snow, cor_abl, Q = model.snow_cover(x.detach(), sfc)
    state = model.surface_state(x.detach(), sfc)
    assert torch.allclose(state["MB"], out.detach(), atol=1e-6)
    assert torch.allclose(f_snow, 1 - state["weights"][:, -1])
    assert torch.allclose(Q, (1 - state["alpha"]) * state["E"], atol=1e-6)
    assert (swe >= 0).all() and state["D"].shape == (len(order), len(AGE_CLASSES))


def test_shortwave_fraction_starts_near_0_4():
    for k_max in (1.0, 0.8):
        model = _model(sw_contrib={"max": k_max})
        bias = model.R_sw_contrib[-1].bias
        assert (k_max * torch.sigmoid(bias)).item() == pytest.approx(0.4, abs=1e-6)
    with pytest.raises(AssertionError, match="max"):
        _model(sw_contrib={"max": 1.5})
    with pytest.raises(AssertionError, match="scale_by_ssrd"):
        _model(sw_contrib={"scale_by_ssrd": False})


def test_options_are_validated():
    model = _model()
    assert model.spinup_years == 5 and model.age_classes == AGE_CLASSES
    assert model.depth_scale == 0.01
    for key in ["ice_ratio", "sw_ratio", "snow_scale", "snow_midpoint", "foo"]:
        with pytest.raises(AssertionError, match="Unknown sfc_type options"):
            _model({key: 1.0})
    with pytest.raises(AssertionError, match="Unknown sfc_type.albedo"):
        _model({"albedo": {"snow": 0.9}})
    with pytest.raises(AssertionError, match="Unknown sfc_type.albedo"):
        _model({"albedo": {"trainable": True}})
    with pytest.raises(AssertionError, match="Unknown sfc_type.albedo"):
        _model({"albedo": {"trainable": False}})
    with pytest.raises(AssertionError, match="age_classes"):
        _model({"age_classes": [12, 1]})
    with pytest.raises(AssertionError, match="depth_scale"):
        _model({"depth_scale": 0.0})
    # Other class boundaries give other class albedos
    model = _model({"age_classes": [1, 6, 12], "albedo": {"ice": 0.25}})
    assert model.class_albedo.shape == (4,) and model.class_albedo[-1] == 0.25
    # The hydrological-year sequences of TILikeSfcModel are refused
    x = torch.rand((3, len(INPUTS)))
    seq = {"perm": torch.arange(3), "start": torch.zeros(3, dtype=torch.int64)}
    with pytest.raises(ValueError, match="dense"):
        model(x, seq)
    with pytest.raises(ValueError, match="dense"):
        forward_rows(model, x, None)


def test_create_model_dispatch_and_old_models_unchanged():
    cfg = SimpleNamespace(bnds=BOUNDS, featureColumns=INPUTS)
    plain = {"type": "TIlike", **_params()}
    assert type(createModel(cfg, plain)) is TILikeModel
    assert type(createModel(cfg, {**plain, "sfc_type": None})) is TILikeSfcModel
    assert (
        type(createModel(cfg, {**plain, "sfc_type": {"sw_ratio": {"value": 2.0}}}))
        is TILikeSfcModel
    )
    albedo = createModel(cfg, {**plain, "sfc_type": {"albedo": None}})
    assert type(albedo) is TILikeAlbedoModel and needs_time_order(albedo)
    # The old classes keep their parameters and initial values: the new class only
    # changes the last bias of sw_contrib
    torch.manual_seed(0)
    sfc_model = TILikeSfcModel(_params({}), BOUNDS)
    torch.manual_seed(0)
    plain_model = TILikeModel(_params(), BOUNDS)
    torch.manual_seed(0)
    albedo_model = TILikeAlbedoModel(_params({"albedo": {}}), BOUNDS)
    sd_sfc, sd_plain, sd_albedo = (
        m.state_dict() for m in (sfc_model, plain_model, albedo_model)
    )
    assert set(sd_plain) == set(sd_sfc) == set(sd_albedo)
    for key in sd_plain:
        assert torch.equal(sd_plain[key], sd_sfc[key])
        if key != f"R_sw_contrib.{len(albedo_model.R_sw_contrib) - 1}.bias":
            assert torch.equal(sd_plain[key], sd_albedo[key]), key
