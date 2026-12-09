# Surface type with a 5-year spin-up and layer age: design note

Status: stages 1-3 implemented (2026-12-09); stage 4 pending. It is a new model, `TILikeAlbedoModel`, next to the
present `TILikeSfcModel`
([TorchNeuralNetworkRegressor.py](massbalancemachine/models/TorchNeuralNetworkRegressor.py)), which
stays unchanged so that existing checkpoints can be re-run (section 10).

## 0. Decisions

1. **Closed loop.** The surface type sets the predicted balance, and the predicted balance feeds
   the snow/firn bucket that sets the surface type.
2. **One run per prediction unit, started from bare ice.**
   - Stakes: one run per measurement `ID`, as now. Rows stay per measurement, even when two
     measurements share a location.
   - Geodetic grids: one run per **window and grid cell**, matching the stakes (section 7.2). Two
     windows that share months get their own rows for those months.
   - Each run starts on bare ice (empty bucket) 5 hydrological years before the first month of the
     unit.
   - The years of a unit share one run. There is no restart at 1 October.
3. **Memory may leak past 5 years through the feedback.** This is accepted; no mechanism bounds it.
4. **Units whose spin-up would start before ERA5-Land are dropped** (section 7.3).
5. **Full differentiation through the spin-up**, with no `no_grad` and no truncated gradient.
6. **Only the shortwave term depends on the surface type, through an explicit albedo** (enhanced TI
   split, section 5). The temperature term `cor_abl` does not. `TILikeAlbedoModel` has no
   `ice_ratio` or `sw_ratio`. Albedos: Hock (2005); aging and depth laws:
   Oerlemans & Knap (1998) (section 4).

## 1. Notation

- $t = 1, \dots, T$: the months of one run, in time order.
- Month $t$ spans the interval $(t-1, t]$. "Time $t$" means the end of month $t$; $t = 0$ is the
  start of the run.
- $m(t)$: predicted net balance of month $t$ (m w.e.).
- Within a month only the net value counts. A month with $m(t) \ge 0$ adds material; a month with
  $m(t) < 0$ removes material. A month that both snows and melts is merged into its net value.
  This limit comes with a monthly time step.
- Cumulative balance: $C(0) = 0$ and $C(t) = \sum_{s=1}^{t} m(s)$.
- $\sigma(x) = 1/(1+e^{-x})$ is the logistic function.

## 2. The bucket

The bucket $S(t) \ge 0$ is the snow and firn lying on the ice (m w.e.). It starts empty, and it
cannot go below zero: melt beyond the bucket melts ice and leaves no deficit for later snow to fill.

$$
S(0) = 0, \qquad S(t) = \max\big(0,\ S(t-1) + m(t)\big).
\tag{2.1}
$$

**Lemma 1.** For every $t \ge 0$:
$$
S(t) = C(t) - \min_{0 \le s \le t} C(s).
$$

*Proof.* Write $\mu_t = \min_{0 \le s \le t} C(s)$. We use the identity $\max(0, x - y) = x - \min(x, y)$.

- At $t = 0$: $C(0) - \mu_0 = 0 = S(0)$.
- Suppose $S(t-1) = C(t-1) - \mu_{t-1}$. Then
  $$
  S(t) = \max\big(0,\ C(t-1) - \mu_{t-1} + m(t)\big) = \max\big(0,\ C(t) - \mu_{t-1}\big)
  = C(t) - \min\big(C(t), \mu_{t-1}\big) = C(t) - \mu_t. \qquad \square
  $$

Lemma 1 is the reflected random walk (Lindley's recursion). It is not used by the algorithm of
section 5, but it gives the closed forms of section 3.

## 3. Layers and their age

### 3.1 The layer model

The bucket is a stack of layers, each labelled with the month it was deposited in:

- if $m(t) > 0$: a layer labelled $t$, of thickness $m(t)$, is put **on top** of the stack;
- if $m(t) < 0$: $|m(t)|$ is removed **from the top down** (last in, first out) until it is used
  up or the stack is empty; any remainder melts ice and does not change the stack;
- if $m(t) = 0$: nothing changes.

Write $L_s(t)$ for the thickness left at time $t$ of the layer labelled $s$, with $L_s(t) = 0$ when
$s > t$. Then $S(t) = \sum_s L_s(t)$. The update rules give exactly (2.1).

**Lemma 0 (order).** At every time the labels increase from the bottom of the stack to the top.

*Proof.* The statement holds for the empty stack. A new layer is labelled $t$, larger than every
label in the stack, and goes on top. A removal takes material from the top only, so the order of
what is left does not change. $\square$

### 3.2 Material younger than a given time

For $0 \le \tau \le t$, let
$$
Y_\tau(t) = \sum_{s > \tau} L_s(t)
$$
be the material deposited after time $\tau$ that is still there at time $t$.

**Lemma 2.** For $0 \le \tau \le t$:
$$
Y_\tau(\tau) = 0, \qquad Y_\tau(t) = \max\big(0,\ Y_\tau(t-1) + m(t)\big) \quad (t > \tau),
$$
and therefore
$$
Y_\tau(t) = C(t) - \min_{\tau \le u \le t} C(u).
$$

*Proof.*

- At time $\tau$, no layer has a label above $\tau$, so $Y_\tau(\tau) = 0$.
- For $t > \tau$, if $m(t) \ge 0$: the new layer has label $t > \tau$, so $Y_\tau$ grows by $m(t)$.
  This is the recursion, since $Y_\tau(t-1) + m(t) \ge 0$.
- For $t > \tau$, if $m(t) < 0$: by Lemma 0, all the layers labelled above $\tau$ lie on top of all
  the others, so the top-down removal takes them first.
  - If $|m(t)| \le Y_\tau(t-1)$, then $Y_\tau$ loses $|m(t)|$.
  - Otherwise they are all removed, $Y_\tau(t) = 0$, and the rest of the removal acts on the older
    layers or on ice.
  - In both cases $Y_\tau(t) = \max(0, Y_\tau(t-1) + m(t))$.
- This recursion is (2.1) started at $\tau$, driven by $m(\tau+1), m(\tau+2), \dots$. Apply
  Lemma 1 to the shifted cumulative sum $C(u) - C(\tau)$; the constant $C(\tau)$ cancels. $\square$

Two consequences:

- $Y_0(t) = S(t)$, as Lemma 1 requires.
- $Y_\tau(t)$ depends only on $m(\tau+1), \dots, m(t)$, and not on anything before $\tau$. Given the
  balances, the age structure of the top of the stack has a memory exactly as long as the window.
  The feedback of section 5 is the only source of longer memory.

The formula $S(t) - \min_{\tau \le u \le t} S(u)$ from the earlier discussion equals
$Y_\tau(t)$, but Lemma 2 is the simpler form; use that one.

**Numerical check.** An explicit stack (the rules of 3.1) was simulated on 2000 random balance
series of 1 to 40 months, and compared with Lemma 1 and Lemma 2 for every $(\tau, t)$. The largest
difference was $2 \times 10^{-14}$. The earlier $S$-based form agrees to $7 \times 10^{-15}$. Script:
`check_lifo.py` in the session scratchpad. It is short and can go into `tests/` if wanted.

### 3.3 Depth of material younger than $a$ months

For an age $a$ in months:
$$
D_a(t) = Y_{t-a}(t) = C(t) - \min_{t-a \le u \le t} C(u), \qquad \text{with } m(s) = 0,\ C(s) = 0 \text{ for } s \le 0.
$$

Before the start of the run there is no material (bare ice), so for $a \ge t$ we have
$D_a(t) = S(t)$.

- $D_a(t) \ge 0$, because the window contains $u = t$.
- $D_a(t)$ can only grow with $a$: a longer window has a smaller or equal minimum.
- The surface, the top of the stack, is the youngest material present. So the surface is younger
  than $a$ months exactly when $D_a(t) > 0$.

## 4. Surface states and albedo

### 4.1 Albedo values (decided 2026-12-08)

End members: the standard values of **Hock (2005)**, as used in the "Decay-Constant" run of
Draeger & Radić (2026), Supporting Information S2:

| Surface | Albedo | Source |
|---|---|---|
| fresh snow $\alpha_{fs}$ | 0.80 | Hock (2005) |
| firn $\alpha_{firn}$ | 0.50 | Hock (2005) |
| ice $\alpha_{ice}$ | 0.30 | Hock (2005) |

Hock's value for snow at the start of the melt season (0.9) goes with the snow-free-day decay of
Hirose & Marshall (2013) and has no counterpart here, so it is not used.

Hock (2005) gives no aging law. The aging and depth laws are those of **Oerlemans & Knap (1998)**,
with their fitted scales:

- **Aging.** Snow of age $x$ (days) has albedo
  $\alpha_{snow}(x) = \alpha_{firn} + (\alpha_{fs} - \alpha_{firn})\, e^{-x/t^*}$, with $t^* = 21.9$
  days. In their scheme firn is the limit that aged snow tends to, reached within a few weeks. They
  have no further aging of firn; section 4.2 adds the darkening from firn to ice over the years.
- **Depth.** A snow layer of depth $d$ over a darker surface gives
  $\alpha = \alpha_{snow} + (\alpha_{below} - \alpha_{snow})\, e^{-d/d^*}$, with $d^* = 3.2$ cm of
  snow. Their $d$ is a snow depth from an acoustic sensor. At a snow density of 300 kg m$^{-3}$ this
  gives $d^* \approx 0.01$ m w.e., the value used here (section 9).

**Why fixed values are acceptable.** The shortwave term is $k\,(1-\alpha)\,\mathrm{ssrd}$, and $k$ is
learned, so a common bias in the albedo level or in ssrd mostly goes into $k$. What the albedos impose
is the contrast between surfaces. Relative to ice:

| | Hock (2005) | Oerlemans & Knap (1998) |
|---|---|---|
| $(1-\alpha_{firn})/(1-\alpha_{ice})$ | 0.71 | 0.71 |
| $(1-\alpha_1)/(1-\alpha_{ice})$, first class of 4.3 | 0.59 | 0.61 |

The two standard sets give almost the same contrasts, which supports the choice. Draeger & Radić
(2026) found that these fixed values overestimate the absolute summer albedo (0.67 against 0.49-0.54
from MODIS). Their calibrated additive albedo bias reached its upper bound of 0.15 in several
subregions. In our model, that level bias is absorbed by $k$.

### 4.2 Albedo as a function of age

The surface layer of age $x$ has the albedo
$$
\alpha(x) = \alpha_{ice} + (\alpha_{firn} - \alpha_{ice})\,\varphi(x) + (\alpha_{fs} - \alpha_{firn})\,e^{-x/t^*},
\qquad
\varphi(x) = \begin{cases} 1 & x \le x_0 \\[2pt] 1 - \dfrac{x - x_0}{x_1 - x_0} & x_0 < x < x_1 \\[4pt] 0 & x \ge x_1 \end{cases}
$$
with $x_0 = 12$ months and $x_1 = 60$ months. Ages in months are converted to days with the model's
month length, `DAYS_PER_MONTH` = 30.4 days (the constant behind `SSRD_TO_MELT`).

- **The snow-aging term** (weeks) is Oerlemans & Knap's law of 4.1: fresh snow (0.80) tends to the firn
  value (0.50) with $t^* = 21.9$ days.
- **The firn-darkening term** (years) takes firn linearly from 0.50 to the ice value (0.30) between
  $x_0$ and $x_1$.
  - **Start at $x_0 = 12$ months.** Firn is, by the usual glaciological definition, snow that has
    survived one melt season, so the literature firn value applies at the age at which firn is
    defined.
  - **End at $x_1 = 60$ months.** This is the 5-year convention of Huss & Hock (2015), used in
    GloGEM and PyGEM, and of OGGM's `SfcTypeTIModel` (Schuster et al., 2023). The albedo reaches the
    ice value exactly, with no jump at 60 months and no forced value.
  - **The linear shape** is OGGM's `melt_f_change="linear"` option, applied to albedo instead of the
    melt factor. It adds no parameter.

**What is literature and what is convention.** The values 0.80, 0.50 and 0.30 and the scale $t^*$ are
from the literature. The darkening from firn to ice between 12 and 60 months is a modelling
convention: no field study measures it.

- In the density sense, firn becomes ice much later in the Alps: pore close-off on Grosser
  Aletschgletscher is at 18-26 m, with the ~10-year-old 2015 layer still at about 750 kg m$^{-3}$
  (Patil et al., 2026). On temperate glaciers the transition takes 4-31 years (Kawashima & Yamada,
  1997).
- Old firn does darken, mainly through impurities re-exposed in negative years (Gabbi et al., 2015;
  Roussel et al., 2025). The convention is a smooth stand-in for that process.

### 4.3 Age classes at a monthly step

Class boundaries $a_k = (1, 12, 24, 36, 48, 60)$ months, so $K = 6$; material older than 60 months is
ice.

The albedo of class $k$ is the mean of $\alpha(x)$ over the ages its material has during month $t$:

- Material deposited in month $t - j$ has, at the start of month $t$, an age $(j-1)$ months plus $u$,
  with $u$ uniform on $[0, 1]$ month.
- During month $t$ it ages by a further $v$, uniform on $[0, 1]$ month. The weights use the state at
  the start of the month (section 5.4).
- The class mean is taken over the $j$ in the class, with $u$ and $v$.

For the snow-aging term of the first class this mean has the closed form
$\big[\tfrac{t^*}{30.4}(1 - e^{-30.4/t^*})\big]^2 = 0.292$ (month length 30.4 days, section 4.2). The other class means are computed numerically
at model construction, from the parameters of 4.2.

| Class | Age | Albedo |
|---|---|---|
| 1 | $< 1$ month | 0.588 |
| 2 | 1-12 months | 0.503 |
| 3 | 12-24 months | 0.473 |
| 4 | 24-36 months | 0.423 |
| 5 | 36-48 months | 0.373 |
| 6 | 48-60 months | 0.323 |
| ice | none, or $> 60$ months | 0.300 |

From class 3 onward, the step between classes is about 0.05 per year, including the last step into
ice (0.023, half a class, since the class value sits at mid-age). That comes from discretising the
law into classes; the law itself is continuous.

### 4.4 Class weights: the depth law

The weights follow the depth law of 4.1, applied to the young-material depths $D_a$ of section 3.3:
$$
F_k = 1 - e^{-D_{a_k}/d^*}, \qquad
w_1 = F_1, \quad w_k = F_k - F_{k-1}\ (k = 2..K), \quad w_{ice} = 1 - F_K = e^{-D_{a_K}/d^*},
\qquad
\alpha = \sum_{k=1}^{K} w_k\,\alpha_k + w_{ice}\,\alpha_{ice}.
$$

**Properties.**

- $D_{a_k}$ can only grow with $k$ (section 3.3), so $0 \le F_1 \le \dots \le F_K \le 1$. Each weight
  then lies in $[0, 1]$, and the weights add up to 1.
- **It is Oerlemans & Knap's Eq. 5 in their case.** Take one snow layer of depth $d$, all in one age
  class $j$, on ice. Then $D_{a_k} = 0$ for $k < j$ and $D_{a_k} = d$ for $k \ge j$, which gives
  $\alpha = \alpha_j + (\alpha_{ice} - \alpha_j)\,e^{-d/d^*}$.
- **With several layers it extends their scheme.** A thin young layer on older snow or firn lets the
  older layer show through, with weight $e^{-D_{a_k}/d^*}$ for what lies below class $k$. Oerlemans &
  Knap give the whole snowpack the age of the last snowfall instead.
- **There is no sigmoid.** `snow_scale` and `snow_midpoint` are replaced by the single published
  parameter $d^*$. The gradient $\partial F_k/\partial D = e^{-D/d^*}/d^*$ is nonzero for all
  $D \ge 0$, but it is only appreciable within a few $d^*$ of zero.

## 5. The closed loop

### 5.1 Melt split (enhanced temperature index)

The monthly balance is accumulation minus two melt terms, following the enhanced temperature-index
split, melt $= \mathrm{TF}\cdot T + \mathrm{SRF}\,(1-\alpha)\,G$ (Pellicciotti et al., 2005):
$$
m(t) = A(t) - M(t) - Q(t).
$$

- $A(t) = \beta_1\, \mathrm{cor\_acc}\, P_{\mathrm{solid}}$ is accumulation, as now.
- $M(t)$ is the temperature term (section 5.2). It does not depend on the surface.
- $Q(t)$ is the absorbed-shortwave term (section 5.3). It is the only term that depends on the
  surface, through the albedo $\alpha(t)$.

### 5.2 Temperature term

$$
M(t) = \beta_2\, \mathrm{cor\_abl}(t)\, \mathrm{PDD}(t), \quad \text{as now.}
$$

It stands for the heat transfer from the air (turbulent and longwave fluxes), so it has no
surface-type factor. In a classical TI model, most of the snow/ice contrast in the melt factor comes
from albedo, which $Q$ now carries explicitly.

`TILikeAlbedoModel` has no `ice_ratio` (the snow/ice ratio on `cor_abl` of `TILikeSfcModel`). It
is already fixed at 1 in the repo yml, and the one run that learned it (143523) drove it to
1.06-1.08.

### 5.3 Absorbed-shortwave term with explicit albedo

$$
Q(t) = k(t)\,\big(1 - \alpha(t)\big)\,\mathrm{ssrd}(t)\, c\, g(t),
\qquad
\alpha(t) = \sum_{j} w_j(t)\, \alpha_j .
$$

- $\mathrm{ssrd}(t)$: ERA5-Land downward shortwave radiation (J m$^{-2}$ per day, monthly mean).
- $c$ = `SSRD_TO_MELT` $= 30.4 / (L_f\, \rho_w)$, which turns absorbed energy into melt (m w.e. per
  month).
- $g(t) \in [0, 1]$: the existing optional temperature gate,
  $\sigma\big((T - T_{\mathrm{thr}})/\mathrm{width}\big)$. It is 1 when no gate is configured.
- $k(t) = k_{\max}\, \sigma\big(\mathrm{net}(\text{inputs})\big) \in [0, k_{\max}]$, the `sw_contrib`
  network: the **fraction of the absorbed shortwave that goes into melt**.
  - Energy conservation gives $k \le 1$, so $k_{\max} \le 1$.
  - It is below 1 where part of the absorbed energy warms a cold snowpack or is lost by other fluxes.
  - The inputs stay as now (aspect, slope, ssrd, pcsr, ...), so $k$ also absorbs the terrain effects
    on the shortwave that ERA5-Land does not resolve.
- $w_j(t)$: the surface-state weights of section 4, with $w_{\mathrm{ice}}$ as the last one. They add
  up to 1, so $\alpha(t)$ is a convex mix.
- $\alpha_j$: the albedo of class $j$, computed from the law of section 4.2 (values in 4.3). Fixed.

**States and values.** Six age classes and ice (section 4.3), from 0.588 for snow under 1 month to
0.300 for ice. Their weights come from the depth law of section 4.4.

**Compared with today.** Today `R_sw` $= R_{\max}\,\sigma(\mathrm{net})\,\mathrm{ssrd}\,c\,g$ on snow, then
multiplied by a mix of 1 and `sw_ratio` on ice.

- $R_{\max}\,\sigma(\mathrm{net})$ was in effect $k\,(1-\alpha_{\mathrm{snow}})$, so the albedo and
  the efficiency were mixed in one number.
- Now the network learns $k$ alone. There is no `sw_ratio`, since the albedos set the contrast
  between surfaces.
- $k_{\max}$ must be larger than today's $R_{\max}$ (0.2). Since $k = R/(1-\alpha)$, with
  $1-\alpha_{\mathrm{snow}} \approx 0.25$-$0.5$ today's bound corresponds to $k \approx 0.4$-$0.8$.
  The proposal is $k_{\max} = 1$, the physical bound. The initial value of the network's last bias
  should be restated, so that $k$ starts near the values implied by present runs.
- `scale_by_ssrd` becomes mandatory with `sfc_type`, because $Q$ is defined on ssrd.

**Checkpoints.** The present `sfc_type` runs (202908, 082017, 101230, 143523, 180831 and later) keep
running on `TILikeSfcModel`, unchanged (section 10).

### 5.4 Timing within a month, and why not "$\tfrac12 A(t)$"

The present code evaluates the snow cover at the middle of the month:

- `swe = before + 0.5 * delta`, i.e. $C(t-1) + \tfrac12 \delta(t)$;
- this works because the present $\delta(t)$ is the fresh-snow balance, which is known before the
  surface is.

In the closed loop the bucket is driven by $m(t)$, and $m(t)$ depends on the albedo of month $t$.
Evaluating the surface at mid-month would make $m(t)$ depend on itself, an equation to solve at
every step.

In the earlier discussion I suggested adding only half of the month's **accumulation**,
$\tfrac12 A(t)$, which is known in advance, to mimic the mid-month state without that equation.
It is a half-measure: it counts this month's snowfall but not this month's melt. It is dropped here.

**Proposal: use the state at the start of the month.** The weights of month $t$ come from
$D_{a_k}(t-1)$, which uses only $m(1), \dots, m(t-1)$. So class 1 holds the material deposited in
month $t-1$.

The cost: a fresh snowfall does not raise the albedo in the month it falls. For example, an early
September snowfall on bare ice leaves September at the ice albedo. That is a limit of the monthly
step. The only exact cure is a shorter time step.

### 5.5 The prediction and the algorithm

Everything except the albedo is computed before the loop, for all rows at once. That includes the
shortwave melt potential at zero albedo, $E(t) = k(t)\,\mathrm{ssrd}(t)\,c\,g(t)$. Then
$$
m(t) = A(t) - M(t) - \big(1 - \alpha(t)\big)\,E(t),
\qquad \alpha(t) \text{ built from } D_{a_k}(t-1).
$$

The algorithm runs over one batch of runs laid out as a dense tensor [run × month]. Runs shorter
than the longest one are padded at the end and masked.

```
C_hist = zeros(n_runs, a_K + 1)      # C(t-1-a_K .. t-1), all 0 before the start (bare ice)
for t in 1..T:
    for k: D_k = C_hist[:, -1] - min(C_hist[:, -(a_k + 1):], dim=1)   # D_{a_k}(t-1)
    w      = state_weights(D)         # section 4, last column = ice
    alpha  = w @ albedo               # section 5.3
    m[:, t] = A[:, t] - M[:, t] - (1 - alpha) * E[:, t]
    C_hist = roll(C_hist); C_hist[:, -1] += m[:, t]   # C(t) = C(t-1) + m(t)
```

The loop is causal and explicit, and autograd differentiates it exactly: `min` has a subgradient,
as in max-pooling. The networks run once, before the loop. Only elementwise operations are
sequential. $C$ is kept in double precision, as the present cumulative sum is.

The spin-up months have their $m(t)$ computed and fed into $C$, but they are left out of the
aggregation per measurement and per window, as now (`SFC_SPINUP`).

## 6. Parameters (yml sketch)

```yaml
model:
  sw_contrib:
    scale_by_ssrd: true        # required with sfc_type: Q is defined on ssrd
    max: 1.0                   # k_max, physical bound on the melt fraction of absorbed shortwave
    gate: {...}                # unchanged, optional
  sfc_type:
    spinup_years: 5            # length of the spin-up from bare ice
    age_classes: [1, 12, 24, 36, 48, 60]   # a_k, months (section 4.3); older than the last = ice
    depth_scale: 0.01          # d*, m w.e. (Oerlemans & Knap 1998: 3.2 cm of snow at 300 kg m-3)
    albedo:                    # section 4.2; class values computed at model construction (4.3)
      fresh_snow: 0.80         # Hock (2005)
      firn: 0.50               # Hock (2005)
      ice: 0.30                # Hock (2005)
      snow_aging_days: 21.9    # t*, Oerlemans & Knap (1998)
      firn_to_ice_months: [12, 60]   # x0, x1: linear firn darkening (convention, OGGM "linear")
    # no snow_scale or snow_midpoint (replaced by depth_scale, 4.4)
    # no ice_ratio (5.2), no sw_ratio (5.3)
```

**The albedos are fixed; there is no `trainable` option** (decided 2026-12-09). Few stakes lie in
firn, and the geodetic windows average over the glacier, so the data could not constrain learned
albedos. The learned $k$ absorbs the absolute level (section 4.1).

**Bounds on $k_{\max}$.** `sw_contrib.max` must satisfy $0.4 < k_{\max} \le 1$:

- the upper bound is energy conservation (5.3);
- the lower bound lets $k$ start at 0.4. "$k \approx 0.4$ at initialisation" means the last bias of
  `sw_contrib` is set to $\mathrm{logit}(0.4/k_{\max})$, so $k = 0.4$ when the hidden layers output
  zero.

**Temperature path.** `TILikeAlbedoModel` requires the `grad_T`/`bias_T` inputs (no `cor_T` or
`cor_dir`), because only that path of `_terms` computes the shortwave term.

## 7. Data

### 7.1 Stakes: per measurement ID

- Each measurement gets spin-up rows from **1 October, 5 hydrological years before the first month
  of the measurement**. That first month can be a tail-pad month (`aug_`, `sep_` of the previous
  year).
- The first measured month therefore sits at $t \in [61, 72]$ of its run, and every 60-month window
  lies inside the run.
- The spin-up rows use the climate and topography of the measurement's own location (no donors), as
  now.
- **Size (Alps, `wgms+glacioclim_v2_sfc.csv`):** 33.7k measurements, 414k rows today, of which 97k
  are spin-up rows (2.9 per measurement). The 5-year spin-up adds about 60 rows per measurement, so
  the table grows to **~2.4M rows (×5.9)**. Network cost grows in proportion. The loop runs ~84
  sequential steps on tensors of 33.7k.

### 7.2 Geodetic grids: per window (decided 2026-12-08)

- Each geodetic window is one unit, like a stake measurement. Every grid cell of the window has its
  own run, from 1 October 5 hydrological years before the window's first month to the window's end.
- No gaps can arise, because each run covers exactly its spin-up and its window.
- **Change from today.** A month shared by two windows of the same glacier is currently one row,
  predicted once and weighted into both windows (`geodetic_window_weights`). Under the new scheme:
  - each window has its own rows for its months and its spin-up;
  - a shared month is predicted once per window, and the predictions can differ, because the runs
    started at different times;
  - the window weights become block-diagonal: window $k$ only reads its own months;
  - month IDs (`GLWD_M_ID`) must include the window, so the months of different windows do not
    merge when aggregated glacier-wide.
- **Size:** each window costs (window length + 5 years) of grid rows.
  - On a glacier with a single window this is +5 years: about +25 % for Hugonnet (20 years), +15 %
    for 30-40 year windows, +50 % for Hagg12 and +100 % for PGO.
  - Glaciers with several overlapping windows (the multi-window grids `_2w`, `_3w` of Belart20,
    Maurer19_Hugonnet21, GLAMOS, NVE) also pay again for every shared month.
  - The total is to be measured on the training split before any training run.
  - The Hugonnet grids (windows from 2000-01-01) need October 1994 to December 1999 for every
    glacier.
- **Annual gridded outputs.** A point-year split between two adjacent windows (e.g. NSF 1969:
  January-September in window 0, October-December in window 1) appears once per window in the
  annual per-point output. The monthly and per-window outputs do not double count, and the Hugonnet
  maps are not affected. Truly overlapping windows do not occur in the Alps train/val configs; only
  spin-ups overlap.
- **Measured on two glaciers (stage 3):** NSF (Hagg12, 2 adjacent windows) 234,000 → 351,000 rows
  (×1.50; window 1's spin-up repeats 60 months of window 0); RGI60-11.00916 (Hugonnet21)
  27,702 → 34,542 rows (×1.25). Extra per-year grid months for the training windows: GLAMOS +31 %,
  Rabatel16 +31 %, Fischer11 +22 %, Hagg12 +47 %. Assembly of a multi-year grid ~1.2× the old time.
- **Loop length:** up to ~540 sequential steps for a 40-year window plus spin-up. At ~15 elementwise
  kernels per step, Python overhead may matter on GPU. If it does, batch the windows of a step into
  one [run × month] tensor, or use `torch.compile`.

### 7.3 Dropping units close to 1950

ERA5-Land starts in January 1950, so the first complete spin-up starts on 1 October 1950. A unit is
dropped if its spin-up would start earlier, i.e. if its first month is before October 1955.

- **Stakes (Alps):** 229 measurements have HY ≤ 1955. Up to ~350 are dropped once tail pads before
  October 1955 are counted, out of 33.7k. On the three test glaciers of stage 2, 1 of 36 was dropped.
- **Geodetic (Alps):** windows whose first month is before October 1955. Four training windows are
  dropped, none of the validation windows:
  - GLAMOS E22-03 (1955-09-02 to 1985-08-21), E23-06 and E23-11 (1955-09-02 to 1991-10-01). These are
    each glacier's only window, so the three glaciers lose their geodetic data;
  - Fischer11 2125 (1953-10-01 to 1964-10-01). Its 1969-1979 window stays.
- Windows with missing climate in their spin-up are dropped when the grid is built, with a log
  line. The loader then drops their targets, errors and areas, and drops the glacier if no window is
  left. With ERA5-Land from January 1950 and the 1955 rule this should not trigger.
- The drop replaces today's `_drop_spinup_without_climate`, which only drops the spin-up rows that
  have no climate.

## 8. Code to change (expected)

Every change is **additive** (section 10): the present `sfc_type` path keeps its code, files and
results. The new model is switched on by `sfc_type.albedo` alone; `spinup_years` without
`albedo` is rejected by `TILikeSfcModel` as an unknown option.

| File | Change |
|---|---|
| `models/TorchNeuralNetworkRegressor.py` | **New class `TILikeAlbedoModel`**, subclass of `TILikeModel`, next to `TILikeSfcModel`. `createModel` picks it when `sfc_type` has `albedo`, else `TILikeSfcModel` as now. It holds the loop of 5.5, the explicit-albedo shortwave term $k\,(1-\alpha)\,\mathrm{ssrd}\,c\,g$ (with `sw_contrib.max` as $k_{\max}$ and `scale_by_ssrd` required), and the options `spinup_years`, `age_classes`, `depth_scale`, `albedo` (section 4). It has no `ice_ratio`, `sw_ratio`, `snow_scale` or `snow_midpoint`. Its `snow_cover()` keeps the 4-tuple interface used in `training.py`: (S, 1 - $w_{ice}$, `cor_abl`, $Q$). There, S is the bucket at the **start** of the month, the state the albedo uses, not the mid-month SWE of `TILikeSfcModel`, so the `SWE` column changes meaning. `surface_state()` gives the full diagnostics (D, weights, $\alpha$). `TILikeSfcModel`, `TILikeModel`, `forward_rows` and `needs_time_order` stay as they are; the new class only plugs into them. |
| `data_processing/utils/hydro_year.py` | The `_m` spin-up tokens only mean HY−1, and the old `_sfc` tables use them, so they stay. The new tables add explicit calendar columns `CALENDAR_YEAR`, `CALENDAR_MONTH` (1-12), the time reference of these tables. `table_calendar_months(df)` uses them when present, else `stake_calendar_months` (unchanged). In the `_sfc5` tables every spin-up row carries the token `_m` of its month whatever its year, so there the token only gives the month. *(Done, stage 2.)* |
| `data_processing/get_climate_data.py` | `_create_month_range` is unchanged: the wide month columns cannot hold several years, and with tail pads the reach would be 7 years. The spin-up climate is read month by month at each row's location (`monthly_climate_of_rows`, same nearest cell). Side effect: spin-up `*_sum` values use the real days of each calendar month; the old one-year path took February's days from the hydrological year (wrong in leap years). The old tables are untouched. *(Done, stage 2.)* |
| `data_processing/Dataset.py`, `transform_to_monthly.py` | A spin-up length argument `spinup_years` (default: today's one-year spin-up). With 5 years, the measurement is dropped when its spin-up starts before October 1950 or has missing climate (7.3); with the default, `_drop_spinup_without_climate` keeps its present behaviour. *(Done, stage 2.)* |
| `data_preprocessing/wgms.py`, `stakes.py` | Write the new tables under the suffix `_sfc5` (`_sfc<N>` for N spin-up years). The `_sfc` tables are left in place. Full Alps table: `load_monthly_data(11, ['wgms','glacioclim'], spinup_years=5)`. *(Done, stage 2.)* |
| `data_processing/gridded_utils.py` | The present spin-up rule ("1 October at or before the window") is kept unchanged in `_spinup_lower_bound` and `spinup_years`; the new mode uses new helpers (`window_spinup_start`, `window_spinup_too_early`, `window_spinup_years`, `_geodetic_input_per_window`, `windows_of_grid_multi_years`). An argument `sfc_spinup_years` runs through every `geodetic_input_*` function and the prepared-grid and metadata caches, which get the suffix `_sfc<N>`. Every new-mode grid row has `GEOD_WINDOW` (position of the window after the 1955 drop), `SFC_SPINUP`, `GRID_TREE`, `CALENDAR_YEAR`, `CALENDAR_MONTH`; `ID` is renumbered per (window, year); `GLWD_M_ID = "<glacier>_w<k>_<year>_<MONTHS>"`. `geodetic_window_weights(window_ids=...)` is block-diagonal. Hugonnet21: window 0 is 2000-2019 (spin-up from October 1994); additional years (maps, `--inspectFirstYear`) are extra units with their own spin-up and zero weight, so window 0 is unchanged. *(Done, stage 3.)* |
| `dataloader/surface_type.py` | `run_month_index` (stage 1); `stake_runs` (one run per measurement ID, stage 2); `grid_runs` (one run per `GEOD_WINDOW`, `GRID_TREE` and cell, with checks that runs are contiguous, start with a spin-up October and are never split, stage 3). `stake_sequences`/`grid_sequences` (per hydrological year, `perm`/`start`) stay for `TILikeSfcModel`. *(Done.)* |
| `config.py`, `cli/common.py`, `dataloader/GeoDataLoader.py`, `dataloader/SourceManager.py` | Switch: `model.sfc_type.albedo` makes `setSurfaceType` set `cfg.surface_type = "albedo"` and `cfg.sfc_spinup_years` (default 5); `config.surface_type_mode(cfg)` is the single reader of the mode (None, "hydro_year" or "albedo"). In that mode the loader reads the `_sfc5` stake tables and builds `sfc = stake_runs(df)` (one run per ID), cached per glacier. *(Stakes done, stage 2; grids: stage 3.)* |
| `scripts/netcfg/*.yml`, `tests/` | New config. Tests: the stack check of 3.2; the loop against a slow reference loop; **regression**: an existing `sfc_type` checkpoint (e.g. geo_20261112_101700) gives the same predictions before and after the change, on stakes and on geodetic windows. |

## 9. Open points

1. $d^*$. The published 3.2 cm of snow is about 0.01 m w.e., which makes the states nearly binary at
   monthly scale. A cell of 30-90 m over a month has patchy snow, which would argue for a larger
   effective $d^*$, but that departs from the published value. Start with 0.01 and revisit only if
   training needs it.
2. Is the extra stage-1 cost acceptable? Two things to measure before any training run: the grid
   rows added per window (with the duplicated shared months), and the loop time on the largest
   Hugonnet grid.

## 10. Compatibility with existing models

Decided 2026-12-08: existing checkpoints must stay re-runnable, with identical predictions.

- **Models without `sfc_type`** (e.g. 110528): unaffected. `TILikeModel` keeps its present shortwave
  term `R_sw_max * sigmoid(net)`.
- **Present `sfc_type` models** (202908, 082017, 101230, 143523, 180831, ..., 101700): they run on
  `TILikeSfcModel` and the present data path, both kept unchanged:
  - the one-year spin-up reset on 1 October, in the open loop;
  - `ice_ratio` and `sw_ratio`;
  - the `_sfc` stake tables and grid caches, where windows share months;
  - `perm`/`start` sequences per hydrological year.
- **New models** use `TILikeAlbedoModel` and the `_sfc5` data. Both are opt-in through the yml.
- **No conversion:** an old checkpoint cannot be turned into a `TILikeAlbedoModel`, since the two
  models differ physically.
- **Cost:** two data paths to maintain. Any later change to the shared preprocessing must keep the
  regression test of section 8 passing.

## References

- Draeger, C. and Radić, V. (2026). The energy balance behind glacier retreat: a regional
  reconstruction for western Canada (1980-2022). JGR Earth Surface, doi:10.1029/2025JF008740
  (Supporting Information S2: Hock 2005 values used in the "Decay-Constant" run).
- Gabbi, J. et al. (2015). The Cryosphere 9, 1385, doi:10.5194/tc-9-1385-2015.
- Hock, R. (2005). Glacier melt: a review of processes and their modelling. Progress in Physical
  Geography 29(3), 362-391. Values as cited by Draeger & Radić (2026); not checked in the original.
- Huss, M. and Hock, R. (2015). Front. Earth Sci. 3:54, doi:10.3389/feart.2015.00054.
- Kawashima, K. and Yamada, T. (1997). Ann. Glaciol. 24, 181-185, doi:10.3189/S0260305500012143.
- Oerlemans, J. and Knap, W. H. (1998). A 1 year record of global radiation and albedo in the
  ablation zone of Morteratschgletscher, Switzerland. J. Glaciol. 44(147), 231-238,
  doi:10.3189/S0022143000002574.
- Patil et al. (2026). The Cryosphere 20, 4927-4955, doi:10.5194/tc-20-4927-2026.
- Pellicciotti, F. et al. (2005). An enhanced temperature-index glacier melt model including the
  shortwave radiation balance. J. Glaciol. 51(175).
- Roussel et al. (2025). The Cryosphere 19, 5201, doi:10.5194/tc-19-5201-2025.
- Schuster, L., Rounce, D. R. and Maussion, F. (2023). Ann. Glaciol., doi:10.1017/aog.2023.57.


## 11. Implementation handoff (decided 2026-12-09)

- **Scope:** the Alps only (region 11: `wgms+glacioclim` stakes and their geodetic sources). Other
  regions come later.
- **Starting value of $k$:** set the last bias of `sw_contrib` so that $k \approx 0.4$ at
  initialisation, i.e. today's cap of 0.2 divided by $1 - 0.5$ (firn albedo).
- **Heavy computations are run by the user.** The agent writes the code and tests it on a few
  glaciers only, with debug-scale loops. The user regenerates the full `_sfc5` stake tables and
  grid caches, runs the trainings, and measures the stage-1 cost (open point 2).
- **Git:** work on the current branch `globalTIModel`. No new branch; no commit unless asked.
- **Environment:** `/home/devcopilot/anaconda3/envs/MassBalanceMachine/bin/python`. When running
  pytest, deselect `test_wgms_preprocessing`: it deletes the processed WGMS stake tables.
- **Stages, each followed by a stop for the user's review:**
  1. `TILikeAlbedoModel` (sections 4-6): the loop of 5.5, the class albedos of 4.3 computed at
     construction, the depth law of 4.4, and the shortwave term of 5.3. Tests on synthetic data:
     - the stack check of 3.2;
     - the loop against a brute-force reference that tracks explicit layers (3.1) and their ages;
     - gradients reach the inputs through the loop.
     `TILikeSfcModel` and `TILikeModel` must stay unchanged.
  2. The stake data path (7.1, 7.3; table rows of section 8). It is tested on a few glaciers.
  3. The per-window geodetic path (7.2). It is tested on a few glaciers.
  4. Regression test on geo_20261112_101700 (section 10), and a small cost measurement on one or two
     grids.
