# Simulated Market Data Generation & MCP Resource Architecture

> [!NOTE]
> Because this repository does not bundle live vendor market feeds, `rustingale-mcp` serves **deterministic, arbitrage-free simulated market snapshots**: a set of fixed example files (sections 1-7) and a daily simulated market for today or any date in the last two years ([section 8](#8-daily-simulated-market)). Generating quotes from closed-form and semi-analytic ground-truth models guarantees calibration convergence across every curve, surface, and option pricer in `rustingale`.

---

## 1. Why Generative Ground-Truth Data Beats Ad-Hoc Numbers

Hand-typed option prices, volatilities, or par rates frequently violate static no-arbitrage constraints:

- **Yield curves** with kinks or inconsistent compounding produce negative forward rates.
- **Implied-volatility surfaces** without calendar-variance monotonicity or butterfly convexity fail Dupire local volatility (`local_vol^2 < 0`), `KahaleSmileSection`, and `calibrate_andreasen_huge_surface`.
- **Swaption / Cap-Floor term surfaces** inconsistent with the discount curve cause `OptionletStripper1` root-finding to diverge.
- **Multi-asset correlation matrices** with negative eigenvalues fail Cholesky / spectral decomposition in `ChoiBasketEngine` and `MultiPathGenerator`.

Instead, we generate each dataset from a **well-posed parametric model** using `rustingale` itself, verify no-arbitrage invariants automatically, and serialize the outputs directly in `rustingale-mcp` tool schema format.

```mermaid
flowchart LR
    P["Parametric Literature Ground Truth (NSS, Heston, SSVI, NoArb-SABR, Hazard)"] --> G["Rustingale Generator (Analytic / Closed-Form Pricers)"]
    G --> V["No-Arbitrage Checks (Positive Forwards, Convex Calls, PSD Corr)"]
    V --> J["Static JSON Snapshots (tools/rustingale-mcp/data/*.json)"]
    J --> R["MCP Resources (rustingale://market-data/...)"]
    R --> T["MCP Tools (execute_tool / Direct Valuation & Calibration)"]
```

---

## 2. USD SOFR & US Treasury Yield Curves

### Literature References
1. **Nelson, C. R. & Siegel, A. F. (1987).** *"Parsimonious Modeling of Yield Curves."* *The Journal of Business*, Vol. 60, No. 4, pp. 473–489. [DOI: 10.1086/296409](https://doi.org/10.1086/296409)
2. **Svensson, L. E. O. (1994).** *"Estimating and Interpreting Forward Interest Rates: Sweden 1992–1994."* NBER Working Paper No. 4871. [NBER Link](https://www.nber.org/papers/w4871)

*(Optional free real-world EOD snapshots without subscriptions: Federal Reserve Bank of New York SOFR Reference Rates and US Department of the Treasury Daily Par Yield Curve Rates publish free daily CSV/XML feeds that can populate the exact same JSON schema.)*

### Mathematical Equations

Under the **Nelson–Siegel–Svensson (NSS)** model, the continuously compounded instantaneous forward rate $f(t)$ and spot zero rate $z(t)$ at maturity $t > 0$ are:

$$
f(t) = \beta_0 + \beta_1 e^{-t/\tau_1} + \beta_2 \left(\frac{t}{\tau_1}\right) e^{-t/\tau_1} + \beta_3 \left(\frac{t}{\tau_2}\right) e^{-t/\tau_2}
$$

$$
z(t) = \beta_0 + \beta_1 \left(\frac{1 - e^{-t/\tau_1}}{t/\tau_1}\right) + \beta_2 \left(\frac{1 - e^{-t/\tau_1}}{t/\tau_1} - e^{-t/\tau_1}\right) + \beta_3 \left(\frac{1 - e^{-t/\tau_2}}{t/\tau_2} - e^{-t/\tau_2}\right)
$$

Discount factors are $P(0, t) = e^{-z(t)t}$. Setting $\beta_3 = 0$ recovers the 4-parameter Nelson–Siegel curve. Positivity of long-end forwards requires $\beta_0 > 0$, and smooth monotonicity is checked via $f(t) > 0$ for all $t \in (0, 30]$.

From $P(0, t)$, consistent market quotes matching `bootstrap_yield_curve` inputs are derived directly:

- **Money-market deposit rate** with Actual/360 year fraction $\delta$ from $t_0$ to $t_1$, the convention `bootstrap_yield_curve` uses to read deposit quotes:

$$
r_{\text{dep}} = \frac{1}{\delta}\left(\frac{P(0, t_0)}{P(0, t_1)} - 1\right)
$$

- **Par swap rate** over fixed payment dates $\{T_1, \dots, T_n\}$ with accrual fractions $\Delta_i$:

$$
S_{\text{par}} = \frac{P(0, T_0) - P(0, T_n)}{\sum_{i=1}^{n} \Delta_i P(0, T_i)}
$$

### Regime Parameter Sets

| Regime | $\beta_0$ | $\beta_1$ | $\beta_2$ | $\beta_3$ | $\tau_1$ | $\tau_2$ | Resulting Shape (1M → 2Y → 10Y → 30Y) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Normal / Mild Contango** | 0.046 | -0.008 | -0.012 | 0.006 | 1.5 | 4.0 | ~3.8% short, dip near 2Y, upward to ~4.6% |
| **Inverted (Tightening Cycle)** | 0.041 | +0.013 | -0.018 | -0.008 | 1.2 | 3.5 | ~5.3% front-end inverting down to ~4.1% |
| **Steep (Easing / Expansion)** | 0.048 | -0.025 | -0.010 | 0.010 | 1.8 | 5.0 | ~2.3% front-end steepening to ~4.8% |

### Rustingale Functions Called
- Ground-truth curve: [fitted_bond_discount_curve.rs](../../crates/rustingale-termstructures/src/yields/fitted_bond_discount_curve.rs#L708-L800) (`NelsonSiegelFitting`, `SvenssonFitting`) or [flat_forward.rs](../../crates/rustingale-termstructures/src/yields/flat_forward.rs) / custom NSS zero curve via `InterpolatedZeroCurve`.
- Par quote derivation & validation: [deposit.rs](../../crates/rustingale-engines/src/ratehelpers/deposit.rs#L14), [ois.rs](../../crates/rustingale-engines/src/ratehelpers/ois.rs#L168), [swap.rs](../../crates/rustingale-engines/src/ratehelpers/swap.rs#L195), and `YieldTermStructure::discount_time` in [yield_term_structure.rs](../../crates/rustingale-termstructures/src/yields/yield_term_structure.rs#L142).
- MCP verification target: `bootstrap_yield_curve` in [yield_curve.rs](src/tools/yield_curve.rs).

---

## 3. Equity Option Chains & Implied / Local Volatility Surfaces

### Literature References
1. **Heston, S. L. (1993).** *"A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options."* *The Review of Financial Studies*, Vol. 6, No. 2, pp. 327–343. [DOI: 10.1093/rfs/6.2.327](https://doi.org/10.1093/rfs/6.2.327)
2. **Gatheral, J. & Jacquier, A. (2014).** *"Arbitrage-free SVI volatility surfaces."* *Quantitative Finance*, Vol. 14, No. 1, pp. 59–71. [arXiv:1204.0646](https://arxiv.org/abs/1204.0646) · [DOI: 10.1080/14697688.2013.819986](https://doi.org/10.1080/14697688.2013.819986)
3. **Andreasen, J. & Huge, B. N. (2011).** *"Volatility Interpolation."* *Risk*, March 2011, pp. 76–79. [SSRN 1694972](https://ssrn.com/abstract=1694972) · [DOI: 10.2139/ssrn.1694972](https://doi.org/10.2139/ssrn.1694972)
4. **Kahalé, N. (2004).** *"An Arbitrage-Free Interpolation of Volatilities."* *Risk*, Vol. 17, No. 5, pp. 102–106.

### Method A: Heston Ground-Truth Option Chain + Implied Vol Matrix

Under Heston (1993), spot $S_t$ and instantaneous variance $v_t$ follow:

$$
dS_t = (r - q) S_t\,dt + \sqrt{v_t} S_t\,dW_t^S, \qquad dv_t = \kappa(\theta - v_t)\,dt + \sigma_v \sqrt{v_t}\,dW_t^v, \qquad d\langle W^S, W^v\rangle_t = \rho\,dt
$$

To keep variance strictly positive, enforce the **Feller condition** $2\kappa\theta > \sigma_v^2$. Because European call/put prices $C_{\text{Heston}}(K, T)$ come from an arbitrage-free martingale measure, inverting them via Black–Scholes produces implied volatilities $\sigma_{\text{BS}}(K, T)$ that are free of both static butterfly and calendar arbitrage:

$$
C_{\text{BS}}(F, K, \sigma_{\text{BS}}\sqrt{T}, P(0, T)) = C_{\text{Heston}}(K, T), \qquad F = S_0 \frac{P_q(0, T)}{P_r(0, T)}
$$

Realistic bid/ask option chain prices can be wrapped tightly around mid-price (e.g., $\pm \max(0.01, 0.002 \cdot \text{mid})$) while preserving the exact mid-volatility matrix for local-vol calibration.

#### Realistic Equity Regime Parameters (`SPX-like`)

| Regime | $S_0$ | $r$ | $q$ | $v_0$ | $\kappa$ | $\theta$ | $\sigma_v$ | $\rho$ | $2\kappa\theta / \sigma_v^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline Equity Skew** | 100.0 | 0.045 | 0.015 | 0.036 (19.0% vol) | 1.8 | 0.048 (21.9% vol) | 0.38 | -0.70 | 1.20 (> 1, Feller satisfied) |
| **Stressed Crash Skew** | 100.0 | 0.040 | 0.015 | 0.078 (27.9% vol) | 2.2 | 0.055 (23.5% vol) | 0.45 | -0.80 | 1.19 (> 1, Feller satisfied) |

Grid recommendation: expiries `{1M, 3M, 6M, 1Y, 18M, 2Y}` × strikes `{75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125}`.

### Method B: Gatheral–Jacquier SSVI Closed-Form Surface

For fast closed-form smile/surface generation with provable static no-arbitrage, **Surface SVI (SSVI)** defines total implied variance $w(k, t) = \sigma_{\text{BS}}(k, t)^2 t$ in log-moneyness $k = \ln(K / F_t)$:

$$
w(k, \theta_t) = \frac{\theta_t}{2}\left(1 + \rho\,\varphi(\theta_t)k + \sqrt{(\varphi(\theta_t)k + \rho)^2 + 1 - \rho^2}\right)
$$

with a power-law mixing function $\varphi(\theta) = \eta\,\theta^{-\gamma}(1 + \theta)^{-(1-\gamma)}$ (or Heston-like $\varphi(\theta) = \frac{1}{\gamma\theta}(1 - \frac{1 - e^{-\gamma\theta}}{\gamma\theta})$) and increasing ATM total variance $\theta_t = \sigma_{\text{ATM}}^2 t$.

Per Gatheral & Jacquier (2014), Theorem 4.2, the surface is free of butterfly arbitrage if:

$$
\eta(1 + |\rho|) \le 2 \quad \text{(with } \gamma = 0.5\text{, } \eta > 0\text{, } |\rho| < 1\text{)}
$$

For single-maturity raw SVI slices $w(k) = a + b(\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2})$, Rustingale validates Roger Lee wing and positivity conditions inside `check_svi_parameters` before constructing `SviSmileSection`.

### Dupire Local Volatility Check

For any generated implied-variance grid $w(y, t) = \sigma_{\text{BS}}^2 t$ with $y = \ln(K / F_t)$, Dupire's formula gives local variance:

$$
\sigma_{\text{loc}}^2(K, t) = \frac{\partial_t w}{1 - \frac{y}{w}\partial_y w + \frac{1}{4}\left(-\frac{1}{4} - \frac{1}{w} + \frac{y^2}{w^2}\right)(\partial_y w)^2 + \frac{1}{2}\partial_{yy} w}
$$

Verifying $\sigma_{\text{loc}}^2 > 0$ across the entire $(T, K)$ grid confirms the dataset will never fail `build_black_vol_surface` or `LocalVolSurface`.

### Rustingale Functions Called
- Heston option chain: `HestonProcess::new` ([heston.rs](../../crates/rustingale-models/src/processes/heston.rs#L110)), `HestonModel::new` ([heston_model.rs](../../crates/rustingale-models/src/equity/heston_model.rs#L55)), `AnalyticHestonEngine::new` ([analytic_heston_engine.rs](../../crates/rustingale-engines/src/vanilla/analytic_heston_engine.rs#L97)).
- Implied-vol inversion: `black_formula_implied_std_dev` ([black_formula.rs](../../crates/rustingale-termstructures/src/black_formula.rs#L353)).
- Surface / local-vol verification & MCP tools: `BlackVarianceSurface::new` ([equityfx_surfaces.rs](../../crates/rustingale-termstructures/src/volatility/equityfx_surfaces.rs#L276)), `LocalVolSurface::new` ([local_vol.rs](../../crates/rustingale-termstructures/src/volatility/local_vol.rs#L275)), `AndreasenHugeVolatilityInterpl::with_config` ([andreasen_huge.rs](../../crates/rustingale-termstructures/src/volatility/andreasen_huge.rs#L457)), `SviSmileSection::from_time` ([smiles_svi_zabr.rs](../../crates/rustingale-termstructures/src/volatility/smiles_svi_zabr.rs#L79)), `KahaleSmileSection::new` ([smiles_kahale.rs](../../crates/rustingale-termstructures/src/volatility/smiles_kahale.rs#L366)).

---

## 4. Swaption Volatility Cubes & Cap/Floor Surfaces (SABR / No-Arb SABR)

### Literature References
1. **Hagan, P. S., Kumar, D., Lesniewski, A. S. & Woodward, D. E. (2002).** *"Managing Smile Risk."* *Wilmott Magazine*, pp. 84–108.
2. **Doust, P. (2012).** *"No-Arbitrage SABR."* *The Journal of Computational Finance*, Vol. 15, No. 3, pp. 3–31. [DOI: 10.21314/JCF.2012.254](https://doi.org/10.21314/JCF.2012.254)

### Mathematical Equations

Under shifted SABR, the forward swap/LIBOR/SOFR rate $F_t$ and stochastic volatility $\alpha_t$ satisfy:

$$
dF_t = \alpha_t (F_t + s)^\beta\,dW_t^1, \qquad d\alpha_t = \nu\,\alpha_t\,dW_t^2, \qquad d\langle W^1, W^2\rangle_t = \rho\,dt
$$

Hagan's asymptotic shifted-lognormal Black volatility $\sigma_{\text{SABR}}(K, F_0)$ (with $\tilde{F} = F_0 + s$, $\tilde{K} = K + s$, $z = \frac{\nu}{\alpha_0}(\tilde{F}\tilde{K})^{(1-\beta)/2}\ln(\tilde{F}/\tilde{K})$) is:

$$
\sigma_{\text{SABR}}(K, F_0) \approx \frac{\alpha_0}{(\tilde{F}\tilde{K})^{(1-\beta)/2}\left[1 + \frac{(1-\beta)^2}{24}\ln^2\!\left(\frac{\tilde{F}}{\tilde{K}}\right) + \frac{(1-\beta)^4}{1920}\ln^4\!\left(\frac{\tilde{F}}{\tilde{K}}\right)\right]} \cdot \frac{z}{x(z)} \cdot \left[1 + \left(\frac{(1-\beta)^2\alpha_0^2}{24(\tilde{F}\tilde{K})^{1-\beta}} + \frac{\rho\beta\nu\alpha_0}{4(\tilde{F}\tilde{K})^{(1-\beta)/2}} + \frac{2 - 3\rho^2}{24}\nu^2\right)T\right]
$$

where $x(z) = \ln\!\left(\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho}\right)$.

**Why Doust (2012) No-Arbitrage SABR is preferred for generating smile quotes:** Hagan's asymptotic expansion can exhibit negative implied densities at low strikes/long expiries, whereas Doust's `NoArbSabrSmileSection` integrates the exact absorption probability at zero and strictly positive density, ensuring every generated strike spread produces arbitrage-free option prices.

#### Realistic USD Swaption & Cap/Floor Parameter Sets

- **Swaption ATM Normal / Lognormal Grid:** Option tenors `{1Y, 2Y, 5Y, 10Y}` × Swap tenors `{2Y, 5Y, 10Y, 30Y}` with smooth ATM shifted-lognormal vols tapering from `26%` (1Yx2Y) to `19%` (10Yx30Y), or Bachelier normal vols tapering from `95 bps` to `68 bps`.
- **SABR Smile Parameters (around forward swap rates from the NSS SOFR curve):**
  - $\beta = 0.50$, $\nu(T_{\text{opt}}) = 0.45 - 0.02 T_{\text{opt}}$ (clamped $\ge 0.25$), $\rho = -0.15$, with $\alpha$ calibrated or scaled to match ATM vol at each `(option_tenor, swap_tenor)` node.
  - Strike spreads for `evaluate_swaption_vol_surface`: `[-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02]`.
- **Cap/Floor Term Vol Grid:** Expiries `{1Y, 2Y, 3Y, 5Y, 7Y, 10Y}` × Strikes `{0.02, 0.03, 0.04, 0.05, 0.06}` generated from term-averaged caplet prices using a smooth term structure of forward-forward `NoArbSabrSmileSection`s, then solved back into par term volatilities so `OptionletStripper1` strips cleanly with positive forward caplet variances.

### Rustingale Functions Called
- SABR & No-Arb SABR smiles: `SabrSmileSection::from_time` ([smiles.rs](../../crates/rustingale-termstructures/src/volatility/smiles.rs#L532)), `NoArbSabrSmileSection::new` ([noarb_sabr.rs](../../crates/rustingale-math/src/interpolations/noarb_sabr.rs)).
- Swaption matrix & cube: `SwaptionVolatilityMatrix::from_eval_date` ([matrix.rs](../../crates/rustingale-termstructures/src/volatility/swaption/matrix.rs#L137)), `SabrSwaptionVolatilityCube::with_config` ([xabr_cube.rs](../../crates/rustingale-termstructures/src/volatility/swaption/xabr_cube.rs#L727)).
- Cap/Floor surface & stripping: `CapFloorTermVolSurface::new` ([capfloor_optionlet.rs](../../crates/rustingale-termstructures/src/volatility/capfloor_optionlet.rs#L502)), `OptionletStripper1::new` ([capfloor_optionlet.rs](../../crates/rustingale-termstructures/src/volatility/capfloor_optionlet.rs#L1745)), `StrippedOptionletAdapter::new`.

---

## 5. Corporate Credit Curves & Par CDS Spreads

### Literature Reference
- **Duffie, D. & Singleton, K. J. (1999).** *"Modeling Term Structures of Defaultable Bonds."* *The Review of Financial Studies*, Vol. 12, No. 4, pp. 687–720. [DOI: 10.1093/rfs/12.4.687](https://doi.org/10.1093/rfs/12.4.687)
- **O'Kane, D. (2008).** *Modelling Single-name and Multi-name Credit Derivatives.* Wiley Finance (ISDA Standard CDS Model conventions).

### Mathematical Equations

Given a deterministic or piecewise-constant hazard rate $\lambda(t) \ge 0$, survival probability to time $t$ is:

$$
S(t) = \mathbb{P}(\tau > t) = \exp\!\left(-\int_0^t \lambda(u)\,du\right)
$$

With recovery rate $R \in [0, 1)$, risk-free discount curve $P(0, t)$, and quarterly premium accrual fractions $\Delta_i$ on dates $\{t_1, \dots, t_n\}$, the par CDS spread $s_{\text{par}}(T)$ equates the protection leg PV to the premium leg PV:

$$
s_{\text{par}}(T) = \frac{(1 - R)\int_0^T P(0, t)\,(-dS(t))}{\sum_{i=1}^n \Delta_i\,P(0, t_i)\,S(t_i) + \text{accrued-on-default}}
$$

Using a smooth upward-sloping hazard-rate schedule $\lambda(t) = \lambda_\infty - (\lambda_\infty - \lambda_0)e^{-\kappa_\lambda t}$ guarantees strictly positive hazard rates at every bootstrapped CDS tenor (`1Y, 2Y, 3Y, 5Y, 7Y, 10Y`).

### Representative Credit Tier Parameters ($R = 40\%$)

| Tier | $\lambda_0$ | $\lambda_\infty$ | $\kappa_\lambda$ | Approximate Par CDS Spreads (`1Y / 3Y / 5Y / 7Y / 10Y` in bps) |
|---|---:|---:|---:|---|
| **Investment Grade (`ig-corp`)** | 0.0065 | 0.0280 | 0.18 | ~60 / 76 / 90 / 100 / 111 bps |
| **High Yield (`hy-corp`)** | 0.0350 | 0.0900 | 0.22 | ~273 / 319 / 355 / 378 / 401 bps |

### Rustingale Functions Called
- Hazard-rate & piecewise credit curves: `FlatHazardRate` ([flat_hazard_rate.rs](../../crates/rustingale-termstructures/src/credit/flat_hazard_rate.rs#L19)), `PiecewiseDefaultCurve` ([piecewise_default_curve.rs](../../crates/rustingale-termstructures/src/credit/piecewise_default_curve.rs#L439)).
- Par CDS spread calculation: `CreditDefaultSwap`, `MidPointCdsEngine` ([midpoint.rs](../../crates/rustingale-engines/src/credit/midpoint.rs#L25)), `IsdaCdsEngine` ([isda.rs](../../crates/rustingale-engines/src/credit/isda.rs#L59)).
- MCP verification target: `bootstrap_credit_curve` in [credit_curve.rs](src/tools/credit_curve.rs).

---

## 6. Multi-Asset Correlation & Exotic Parameter Sets

Multi-asset tools (`price_basket_option`, `price_advanced_barrier_option` two-asset, `price_multi_exotic_option` Margrabe / Correlation) require a symmetric **positive-semidefinite (PSD)** correlation matrix $C \in \mathbb{R}^{n \times n}$ with $C_{ii} = 1$.

To construct guaranteed-PSD correlation matrices for $n$ assets, build a single-factor (or sector-factor) loading vector $\beta \in (-1, 1)^n$:

$$
C = B B^\top + \operatorname{diag}\!\left(1 - \|B_{i,\cdot}\|_2^2\right), \qquad C_{ij} = \beta_i \beta_j \;\;(i \ne j),\quad C_{ii} = 1
$$

- Because $1 - \beta_i^2 > 0$, $C$ is **strictly positive-definite by construction** for any dimension $n \ge 2$.
- For stress scenarios where ad-hoc correlation shocks break positive-definiteness, Rustingale repairs the matrix via `pseudo_sqrt(..., SalvagingAlgorithm::Spectral)` and checks via `cholesky_decomposition` in [pseudo_sqrt.rs](../../crates/rustingale-math/src/matrix_utilities/pseudo_sqrt.rs#L371) and [cholesky.rs](../../crates/rustingale-math/src/matrix_utilities/cholesky.rs#L82).

---

## 7. Recommended Storage & MCP Resource Layout

Store generated snapshots as static JSON files under `tools/rustingale-mcp/data/` and embed them directly at compile time via `include_str!(...)` so the distroless Docker container needs no filesystem mounts or network access:

| Resource URI | Payload Contents | Directly Feeds MCP Tools |
|---|---|---|
| `rustingale://market-data/sofr-curve/normal` | Evaluation date, deposits, OIS/SOFR swaps (`1M..30Y`) | `bootstrap_yield_curve`, `price_bond`, `price_interest_rate_swap`, `price_swaption`, `price_capfloor` |
| `rustingale://market-data/sofr-curve/inverted` | Inverted regime SOFR curve quotes | `bootstrap_yield_curve`, `price_swaption` |
| `rustingale://market-data/treasury-curve/normal` | US Treasury par yields & benchmark bonds | `bootstrap_yield_curve`, `price_bond` |
| `rustingale://market-data/equity-vol-surface/spx-sim` | `S0`, `r`, `q`, Heston ground-truth params, call/put chain, implied vol matrix, SSVI params | `build_black_vol_surface`, `calibrate_andreasen_huge_surface`, `price_stochastic_vol_option`, `price_exotic_option` |
| `rustingale://market-data/swaption-vol-cube/usd-sim` | Option tenors, swap tenors, ATM matrix, SABR spreads | `evaluate_swaption_vol_surface`, `price_swaption` |
| `rustingale://market-data/capfloor-vol-surface/usd-sim` | Cap/floor tenors, strikes, term vol matrix | `strip_capfloor_vol`, `price_capfloor` |
| `rustingale://market-data/credit-spreads/ig-corp` | Recovery rate + par CDS spreads (`1Y..10Y`) | `bootstrap_credit_curve` |
| `rustingale://market-data/credit-spreads/hy-corp` | High-yield recovery + par CDS spreads (`1Y..10Y`) | `bootstrap_credit_curve` |
| `rustingale://market-data/multi-asset/equity-basket` | 4-asset spots, divs, vols, PSD factor correlation matrix | `price_basket_option`, `price_multi_exotic_option` |
| `rustingale://market-data/historical-scenarios/multi-asset-sim` | 272 daily snapshots ending 2025-01-15 | `compute_historical_var` |

All files except the last are generated by `cargo run --bin generate_market_data`. A unit test fails if they no longer match the generator.

### Automated Pre-Publish Validation Checklist
Every generated JSON snapshot can be validated in an integration test before packaging:
1. **Curve monotonicity & positivity:** All bootstrapped discount factors $P(0, t)$ strictly decrease and instantaneous forward rates remain finite and positive.
2. **Surface calibration round-trip:** `build_black_vol_surface` extracts positive finite Dupire local vols at all interior points, and `calibrate_andreasen_huge_surface` achieves `avg_error < 1e-3`.
3. **Caplet stripping consistency:** `OptionletStripper1` strips positive forward caplet vols across all tenors without root-finding failures.
4. **Correlation PSD check:** `cholesky_decomposition` succeeds on every stored multi-asset correlation matrix.

---

## 8. Daily Simulated Market

Besides the fixed files, the server can produce a complete, consistent market for the latest business day or any date in the last two years. Nothing is downloaded or stored: each day is computed from its date.

> [!IMPORTANT]
> The data is realistic but **does not match the actual market**. Levels for late 2026 were tuned to resemble that period. Earlier and later dates follow the simulation, not history. Every dataset is labelled `"simulated": true`.

### How to Get It

- **Tool:** `get_market_data` with a `dataset` and an optional `date` (`YYYY-MM-DD`). It is visible in every mode, including lazy.
- **Resource:** `rustingale://market-data/latest/<dataset>`, or a date in place of `latest`.

Weekends and US holidays use the previous business day. "Today" is the UTC date. Future dates, and dates more than two years old, return an error.

| Tool `dataset` | Resource `<dataset>` | Contents | Feeds |
|---|---|---|---|
| `sofr_curve` | `sofr-curve` | USD deposits and swaps, 1M-30Y | `bootstrap_yield_curve` |
| `treasury_curve` | `treasury-curve` | Treasury curve and 2Y/5Y/10Y benchmark bonds | `bootstrap_yield_curve`, `price_bond` |
| `eur_curve` | `eur-curve` | EUR deposits and swaps, 1M-30Y | `bootstrap_yield_curve` |
| `fx_rates` | `fx-rates` | EUR/USD, GBP/USD, and USD/JPY spots and vols | `compute_portfolio_xva` |
| `equity_vol_surface` | `equity-vol-surface` | Index option chain and vol matrix | `build_black_vol_surface`, `calibrate_andreasen_huge_surface` |
| `swaption_vol_cube` | `swaption-vol-cube` | ATM matrix and SABR smile spreads | `evaluate_swaption_vol_surface` |
| `capfloor_vol_surface` | `capfloor-vol-surface` | Cap/floor term vols | `strip_capfloor_vol` |
| `credit_spreads_ig`, `credit_spreads_hy` | `credit-spreads-ig`, `credit-spreads-hy` | Par CDS spreads, 1Y-10Y | `bootstrap_credit_curve` |
| `equity_basket` | `equity-basket` | Four assets and their correlation matrix | `price_basket_option` |
| `historical_scenarios` | `historical-scenarios` | 272 daily snapshots ending on the date | `compute_historical_var` |

Inside a dataset, each object named after a tool holds arguments for that tool.

### How It Works

One path of 14 risk factors starts on 3 January 2023 and moves one US business day at a time ([market_path.rs](src/market_path.rs)):

| Factors | Dynamics |
|---|---|
| Treasury level, slope, and curvature; SOFR spread; EUR level and slope | Mean-reverting, normal moves |
| EUR/USD, GBP/USD, USD/JPY | Mean-reverting in logs |
| Equity spot | 6% drift, with realised volatility at 85% of implied |
| Equity vol, rate vol, IG and HY hazard rates | Mean-reverting in logs |

- **Shocks are correlated.** For example, equity spot has correlation -0.75 with equity vol and -0.70 with HY hazard rates.
- **Tails are fat.** On 4% of days every shock is 2.5 times larger, normalised so that average variance is unchanged.
- **Values are bounded** to ranges the pricing models accept.
- **A date always gives the same data.** The random seeds are fixed, and extending the path never changes earlier days. The in-memory cache ([market_store.rs](src/market_store.rs)) only saves time.

Each day's factors then go through the generators described in sections 2-6, so a day's curves, surfaces, and credit spreads are consistent with each other. The first request for a dataset takes milliseconds.

### Historical VaR

`get_market_data` returns a summary and a `resource_id` for `historical_scenarios`, not the snapshots, which would flood a model's context. `compute_historical_var` loads them on the server.

The history must end on the `evaluation_date`; any other combination is rejected, because a later history would include market moves that had not happened yet. It covers USD and EUR curves, EUR/USD, and one equity index with the identifier `SPX`, in a USD base currency. The last snapshot equals that day's other datasets, with the 1Y at-the-money vol as the equity vol.

### Changing the Simulation

Any change to the factors, seeds, or generators rewrites past days. Increase `GENERATOR_VERSION` when that happens; it is returned with every dataset. Then run the full check, which calibrates every dataset on every business day and takes about a minute:

```bash
cargo test --lib -- --ignored
```
