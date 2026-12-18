# Rustingale MCP Showcase Prompts

Ready-to-run prompts that demonstrate Rustingale's native Rust quantitative finance engines together with **simulated market data** (10 fixed example datasets, plus a daily market for today or any date in the last two years) and **Lazy Tool Discovery** (`search_tools` → `describe_tool` → `execute_tool`).

For the full mathematical specification, literature references, and parameter calibration details behind the simulated datasets, see [SIMULATED_MARKET_DATA.md](SIMULATED_MARKET_DATA.md).

---

## Architecture & Context-Efficiency Highlights

- **Lazy Exposure by Default (`/mcp`):** `rustingale-mcp` serves on `http://localhost:8080/mcp` in `lazy` mode by default, exposing only `get_market_data` and 3 compact meta-tools (`search_tools`, `describe_tool`, `execute_tool`) up front while keeping all **23 tools** one lookup away. Additional endpoints (`/mcp/all`, `/mcp/hybrid`, `/mcp/lazy`, and `/healthz`) remain available for clients that prefer eager schemas.
- **Tool-Agnostic Prompts:** Prompts do not need to name MCP tools. The LLM autonomously discovers the embedded market-data resources, searches the Rustingale catalog (`curves`, `credit`, `equity`, `fixed_income`, `market_data`, `market_risk`, `rates`, `schedules`, `volatility`, `xva`), inspects exact JSON schemas via `describe_tool`, and chains tool calls together.
- **In-Process Curve Caching:** Bootstrapping a yield curve (`bootstrap_yield_curve`) returns a cached `curve_id` that subsequent swaps, bonds, swaptions, caps/floors, and CDS hazard-rate bootstraps reuse without re-bootstrapping or resending market quotes over the wire.
- **Native Rust Performance:** Multi-curve bootstrapping, Andreasen-Huge local-volatility calibration, Heston/Bates/SABR option pricing, caplet stripping, hazard-rate bootstrapping, and multi-asset correlation pricing execute in milliseconds without Python/C++ FFI overhead.

---

## Embedded Market-Data Resources (`rustingale://market-data/...`)

All 10 JSON payloads are embedded directly into the `rustingale-mcp` server binary and exposed via standard MCP `resources/list` and `resources/read`:

| Resource URI | Dataset Summary | Primary Quantitative Model / Source |
| :--- | :--- | :--- |
| `rustingale://market-data/sofr-curve/normal` | USD SOFR deposits & OIS/swap quotes (normal upward-sloping regime) | Nelson-Siegel-Svensson (1994) |
| `rustingale://market-data/sofr-curve/inverted` | USD SOFR deposits & OIS/swap quotes (tightening/inverted regime) | Nelson-Siegel-Svensson (1994) |
| `rustingale://market-data/treasury-curve/normal` | US Treasury curve quotes + 2Y/5Y/10Y fixed-rate benchmark bond payloads | Nelson-Siegel-Svensson (1994) |
| `rustingale://market-data/equity-vol-surface/spx-sim` | Simulated SPX option chain (bid/mid/ask) & implied volatility matrix | Heston (1993) stochastic volatility |
| `rustingale://market-data/swaption-vol-cube/usd-sim` | USD swaption ATM matrix & arbitrage-free SABR smile spreads | No-Arbitrage SABR (Doust 2012) |
| `rustingale://market-data/capfloor-vol-surface/usd-sim` | USD cap/floor term implied volatility surface (1Y–10Y × 2%–6%) | Term-consistent forward caplet variance |
| `rustingale://market-data/credit-spreads/ig-corp` | Investment Grade corporate par CDS spreads (1Y–10Y bps, $R=40\%$) | Duffie-Singleton hazard-rate curve |
| `rustingale://market-data/credit-spreads/hy-corp` | High Yield corporate par CDS spreads (1Y–10Y bps, $R=40\%$) | Duffie-Singleton hazard-rate curve |
| `rustingale://market-data/multi-asset/equity-basket` | Global 4-asset equity basket parameters & PD correlation matrix | Cholesky-verified PD correlation matrix |
| `rustingale://market-data/historical-scenarios/multi-asset-sim` | 272 correlated daily market snapshots (`USD`, `EUR` curves, `EUR/USD` FX, `SPX` spot & vol) | Historical simulation fat-tail daily generator |

Prompts 1-7 use these fixed files, so their results do not change from day to day.

## Daily Simulated Market (`get_market_data`)

Prompts 8-10 use a market that changes every business day. Ask for "today" or any date in the last two years; the same date always returns the same data. The 11 datasets are also listed as resources under `rustingale://market-data/latest/...`. The values are realistic but do not match the actual market. See [SIMULATED_MARKET_DATA.md](SIMULATED_MARKET_DATA.md#8-daily-simulated-market).

---

## Prompt 1: Flagship Multi-Asset Desk Showcase (Full Stack)

### Prompt
```text
Using the simulated market data resources available on the Rustingale MCP server, run a cross-asset pricing and risk briefing:

1. Rates & Regime Comparison: Bootstrap both the normal and inverted USD SOFR curves, then price a 5Y $10M par-like payer swap (paying 4.25% fixed vs. SOFR) under both regimes and compare NPV, fair swap rate, and DV01/basis-point sensitivity.
2. Equity Volatility Surface & Stochastic Vol: Load the simulated SPX option chain, calibrate an arbitrage-free Andreasen-Huge local volatility surface from the option quotes, and compare a 1Y ATM and 90%-strike put priced under Black-Scholes vs. Heston stochastic volatility using the dataset's underlying parameters.
3. Rates Volatility & Options: Strip caplet volatilities from the USD cap/floor term vol surface, evaluate the USD swaption SABR vol cube at 1Yx5Y and 5Yx5Y (ATM and +/-100 bps), and price a 1Yx5Y ATM payer swaption alongside a 5Y 4.5% USD interest rate cap.
4. Credit Risk: Bootstrap both the Investment Grade and High Yield corporate credit curves against the normal SOFR curve, and compare 5Y survival probabilities and hazard rates.
5. Multi-Asset Exotics: Load the 4-asset global equity basket and correlation matrix, and price a 1Y ATM equal-weight basket call option.

Present the results in a concise executive summary table with key Greeks/risk metrics and call out any notable regime or model differences.
```

### Why This Works So Well
- **Resources Used:** `sofr-curve/normal`, `sofr-curve/inverted`, `equity-vol-surface/spx-sim`, `capfloor-vol-surface/usd-sim`, `swaption-vol-cube/usd-sim`, `credit-spreads/ig-corp`, `credit-spreads/hy-corp`, `multi-asset/equity-basket`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `price_interest_rate_swap` → `calibrate_andreasen_huge_surface` → `price_vanilla_option` & `price_stochastic_vol_option` → `strip_capfloor_vol` → `evaluate_swaption_vol_surface` → `price_swaption` & `price_capfloor` → `bootstrap_credit_curve` → `price_basket_option`.
- **Quant & Analytical Highlights:** Exercises every major asset class in Rustingale in one workflow—dual-regime discounting, arbitrage-free local-vol calibration vs. Heston skew pricing on downside puts, forward optionlet stripping, SABR smile interpolation, ISDA-style credit bootstrapping, and correlated multi-asset pricing.
- **Context & Speed Advantage:** In lazy mode, the client discovers schemas on the fly without pre-loading every tool definition, while cached `curve_id` handles let the swap, swaption, cap, and CDS calls share bootstrapped discount curves in microseconds.

---

## Prompt 2: Equity Volatility Surface & Exotic Pricing Showcase

### Prompt
```text
Inspect the simulated SPX equity volatility surface and multi-asset basket resources on the Rustingale MCP server, then:

1. Build a Black variance surface and calibrate an Andreasen-Huge arbitrage-free volatility interpolation surface from the simulated SPX option chain, reporting calibration fit across strikes and maturities.
2. Price a 1Y 100%-strike up-and-out call (barrier at 120% of spot) and a 1Y Heston stochastic-vol call using the SPX dataset parameters, and compare them against a vanilla Black-Scholes call.
3. Using the 4-asset equity basket resource, price both an ATM basket call and a multi-asset/worst-of exotic payoff, and explain how correlation drives the value difference.
```

### Why This Works So Well
- **Resources Used:** `equity-vol-surface/spx-sim`, `multi-asset/equity-basket`.
- **Expected Rustingale Tool Chain:**
  `build_black_vol_surface` → `calibrate_andreasen_huge_surface` → `price_vanilla_option` → `price_exotic_option` (or `price_advanced_barrier_option`) → `price_stochastic_vol_option` → `price_basket_option` & `price_multi_exotic_option`.
- **Quant & Analytical Highlights:** Showcases non-parametric volatility calibration (Andreasen-Huge) vs. Black variance surfaces (Dupire local vol), path-dependent barrier pricing, stochastic-volatility smiles (Heston), and how multi-asset dispersion changes basket vs. worst-of/correlation payoffs.

---

## Prompt 3: Fixed Income, Rates Vol & Credit Stress-Test Showcase

### Prompt
```text
Using the simulated SOFR (normal vs. inverted), US Treasury, USD swaption/cap-floor vol, and IG/HY credit spread resources on the Rustingale MCP server:

1. Bootstrap the US Treasury curve and price the 2Y, 5Y, and 10Y benchmark Treasury bonds (clean/dirty price, yield, and duration/convexity).
2. Compare the 1Y-10Y discount factors and forward rates between the normal and inverted SOFR regimes, and measure the valuation impact on a 5Y interest rate cap and a 2Yx5Y payer swaption.
3. Bootstrap the IG and HY CDS curves and report the implied 1Y, 3Y, 5Y, and 10Y cumulative default probabilities for each credit tier.
```

### Why This Works So Well
- **Resources Used:** `treasury-curve/normal`, `sofr-curve/normal`, `sofr-curve/inverted`, `capfloor-vol-surface/usd-sim`, `swaption-vol-cube/usd-sim`, `credit-spreads/ig-corp`, `credit-spreads/hy-corp`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `price_bond` → `strip_capfloor_vol` → `evaluate_swaption_vol_surface` → `price_capfloor` & `price_swaption` → `bootstrap_credit_curve`.
- **Quant & Analytical Highlights:** Combines deterministic Treasury bond analytics (accrued interest, YTM, modified/Macaulay duration, convexity, DV01) with rates-volatility regime shifts (normal vs. inverted SOFR forwards driving caplet/swaption optionality) and credit term structures.

---

## Prompt 4: Portfolio Unilateral CVA Showcase (Exact Swaption-Replicated Exposure)

### Prompt
```text
Using the simulated market data resources on the Rustingale MCP server, run a counterparty credit risk and unilateral CVA analysis for a $25M 5-year USD payer interest rate swap (paying 4.25% fixed vs. SOFR) facing two alternative counterparties: an Investment Grade (IG) bank and a High Yield (HY) corporate.

1. Market Setup: Bootstrap the normal USD SOFR curve, and bootstrap both the IG and HY corporate CDS curves against it to extract survival probabilities S(t_i), marginal default probabilities delta_PD_i = S(t_{i-1}) - S(t_i), and recovery rate (R = 40%) at annual grid dates t_i in {1Y, 2Y, 3Y, 4Y}.
2. Base Valuation: Price the 5Y $25M payer swap on the normal SOFR curve to establish current mark-to-market (MtM) and fair swap rate.
3. Discounted Expected Positive Exposure (EPE) Profile: Using the exact swaption-replication identity—where discounted expected positive exposure at each future date t_i equals the value of a European payer swaption expiring at t_i into the remaining (5 - t_i)-year swap struck at 4.25%—evaluate the USD swaption SABR volatility cube and price the 1Yx4Y, 2Yx3Y, 3Yx2Y, and 4Yx1Y payer swaptions.
4. Unilateral CVA Calculation: Combine the discounted EPE profile with the bootstrapped IG and HY marginal default probabilities to compute unilateral CVA:
   CVA = (1 - R) * sum_i [ SwaptionPV(t_i, 5 - t_i, K) * (S(t_{i-1}) - S(t_i)) ]
   Report CVA in USD, as a percentage of notional, and as a running credit spread charge (bps/yr) for both IG and HY counterparties.
5. Regime Stress (Wrong-Way Risk): Re-bootstrap using the inverted SOFR curve, reprice the swap, and discuss how a curve-inversion shock changes MtM exposure and counterparty CVA.

Present the exposure profile (1Y-4Y), survival curve comparison, and final IG vs. HY CVA summary in clean tables.
```

### Why This Works So Well
- **Resources Used:** `sofr-curve/normal`, `sofr-curve/inverted`, `swaption-vol-cube/usd-sim`, `credit-spreads/ig-corp`, `credit-spreads/hy-corp`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `bootstrap_credit_curve` → `price_interest_rate_swap` → `evaluate_swaption_vol_surface` → `price_swaption` (repeated across $1\text{Y}\times4\text{Y}$, $2\text{Y}\times3\text{Y}$, $3\text{Y}\times2\text{Y}$, $4\text{Y}\times1\text{Y}$, plus normal vs. inverted curve stress).
- **Quant & Analytical Highlights:** Uses an exact quantitative finance identity rather than an uncalibrated approximation—without wrong-way risk, a single-currency payer swap's discounted Expected Positive Exposure at $t_i$ is mathematically identical to a European payer swaption expiring at $t_i$ into the remaining tenor $(T - t_i)$ struck at the fixed coupon $K$:
  $$\text{CVA} = (1 - R) \sum_{i} \text{SwaptionPV}(t_i, T - t_i, K) \cdot \left[S(t_{i-1}) - S(t_i)\right]$$
  This lets the LLM build an institutional-grade CVA table directly from Rustingale's curve, SABR swaption, and CDS engines.

---

## Prompt 5: Multi-Asset Portfolio Stress-Test & 10-Day 99% VaR Showcase

### Prompt
```text
Using the simulated market data resources on the Rustingale MCP server, construct and risk-analyze a cross-asset trading book consisting of:
- Rates: $10M 5Y USD payer swap (4.25% fixed vs. SOFR) + $5M face value of the 10Y benchmark US Treasury bond
- Equity Index: Long 1,000 contracts (or $5M notional equivalent) of a 1Y ATM SPX put option (using the simulated SPX vol surface)
- Multi-Asset Equity: $5M notional of a 1Y ATM equal-weight call on the 4-asset global equity basket

Perform the following analytics using Rustingale's pricing and curve engines:
1. Base Portfolio Valuation & Greeks: Bootstrap the normal SOFR and Treasury curves, build the SPX volatility surface, and compute base MtM plus exact first-order sensitivities (DV01/duration for rates & bonds, Delta/Gamma/Vega for equity options).
2. Parametric 10-Day 99% VaR: Using the exact Greeks returned by Rustingale, the 4-asset correlation matrix from the basket resource, and reasonable daily factor volatilities (e.g., 8 bps/day parallel rates, implied ATM vol for equities, 1.5 vol-pt/day vega), compute standalone component VaR by asset class, undiversified VaR, and diversified portfolio 10-day 99% VaR.
3. Full-Revaluation Tail Stress Scenarios: Reprice every position from scratch in Rustingale under two severe scenarios:
   - Scenario A (Curve Inversion Shock): Switch from the normal SOFR curve to the simulated inverted SOFR curve.
   - Scenario B (Risk-Off Crash): -15% equity spot shock across SPX and the 4-asset basket, +5% absolute implied volatility shock, and a -50 bps Treasury/SOFR rally.

Present a portfolio P&L attribution table comparing base MtM, parametric VaR, and full-revaluation stress P&L, highlighting where convexity (bond convexity + option Gamma/Vega) causes full revaluation to diverge from linear Delta/DV01 approximations.
```

### Why This Works So Well
- **Resources Used:** `sofr-curve/normal`, `sofr-curve/inverted`, `treasury-curve/normal`, `equity-vol-surface/spx-sim`, `multi-asset/equity-basket`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `price_interest_rate_swap` → `price_bond` → `build_black_vol_surface` → `price_vanilla_option` → `price_basket_option` (evaluated at base, curve-inverted, and risk-off shocked inputs).
- **Quant & Analytical Highlights:** Bridges linear risk (parametric 10-day 99% VaR using exact analytical Greeks, DV01s, and the Cholesky-valid basket correlation matrix) with **exact full-revaluation stress testing**—demonstrating Rustingale's fast repricing speed and clearly surfacing second-order convexity, Gamma, and Vega effects during large tail shocks.

---

## Prompt 6: Multi-Asset & Path-Dependent Portfolio XVA Showcase (EPE, ENE, PFE, CVA/DVA & Netting Benefit)

### Prompt
```text
Using the simulated market data resources on the Rustingale MCP server, run a full Monte Carlo counterparty credit risk and bilateral XVA simulation (EPE, ENE, 95% PFE, Basel EE/EEE/EPE/EEPE, unilateral CVA, DVA, and Bilateral CVA) for a correlated multi-asset netting set that mixes vanilla and path-dependent derivatives.

1. Market & Credit Setup (Cached Curves):
   - Bootstrap the normal USD SOFR curve from the embedded SOFR resource (`rustingale://market-data/sofr-curve/normal`) and keep its cached `curve_id`; align the portfolio `evaluation_date` (and the 1Y/2Y/3Y/5Y trade dates below) to that resource's reference date.
   - Bootstrap both the High Yield corporate credit curve (as counterparty credit, 40% recovery) and the Investment Grade corporate credit curve (as our own credit curve, 40% recovery) against that USD SOFR curve using their cached `credit_curve_id`s.
   - Set up a 2-currency cross-asset simulation (USD base, LGM1F sigma = 0.012, kappa = 0.02; EUR curve at 2.5% flat rate, LGM1F sigma = 0.010, kappa = 0.02, FX spot = 1.10 USD/EUR, FX vol = 12%) plus SPX equity spot = 100 (USD, vol = 25%, dividend yield = 1.5%), with instantaneous correlations: corr(IR USD, FX EUR) = -0.25 and corr(IR USD, EQ SPX) = +0.15.

2. Netting-Set Portfolio (8 Trades across IR, FX & Path-Dependent Equity/Rates):
   - `USD_SWAP_5Y`: 5Y $1,000,000 USD payer swap paying 4.0% fixed vs. SOFR.
   - `USD_BERMUDAN_SWAPTION`: Long 5Y $1,000,000 physical-settled Bermudan payer swaption struck at 4.0%, exercisable annually at 1Y, 2Y, and 3Y.
   - `EUR_FX_FWD_2Y`: 2Y EUR/USD FX forward buying EUR 500,000 at strike 1.12.
   - `EUR_FX_CALL_2Y`: Short 2Y EUR/USD FX call on EUR 400,000 notional struck at 1.10.
   - `SPX_VANILLA_CALL`: Long 1,000-unit 2Y European SPX call struck at 100.
   - `SPX_BARRIER_UPOUT`: Long 1,000-unit 2Y Up-and-Out SPX call struck at 95 with barrier at 135 and rebate 2.0.
   - `SPX_ASIAN_ARITH`: Long 1,000-unit 2Y arithmetic-average SPX call struck at 100.
   - `SPX_LOOKBACK_FIXED`: Long 500-unit 2Y fixed-strike lookback SPX call struck at 100.

3. Simulation & Counterparty Risk Analysis:
   - Run the cross-asset Monte Carlo exposure simulation on a quarterly (`3M`) grid with 1,000 Sobol-Brownian-Bridge paths under close-out netting (`netting_enabled: true`).
   - Repeat with `netting_enabled: false` (or swap in the IG credit curve for the counterparty) to quantify the close-out netting benefit in both USD and percentage terms.

Present:
- A portfolio exposure summary (t0 MtM, Peak EPE, Peak ENE, Peak 95% PFE, 1Y Basel EPE/EEPE, unilateral CVA, DVA, Bilateral CVA, unnetted sum of standalone CVAs, and netting benefit).
- A per-trade breakdown comparing standalone CVA/DVA and peak EPE/ENE across vanilla vs. path-dependent instruments (explaining why the Short FX Call generates ENE/DVA, how barrier knock-out caps PFE/EPE on `SPX_BARRIER_UPOUT` vs. the vanilla call, how Asian averaging dampens exposure variance, and how physical Bermudan exercise extends post-exercise swap exposure).
- Key milestone dates from the portfolio EPE, ENE, PFE, and Basel EE/EEE time profile.
```

### Why This Works So Well
- **Resources Used:** `sofr-curve/normal`, `credit-spreads/hy-corp`, `credit-spreads/ig-corp`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `bootstrap_credit_curve` (counterparty HY + own IG) → `compute_portfolio_xva` (executed with `netting_enabled: true` and compared with `netting_enabled: false`).
- **Quant & Analytical Highlights:** Exercises Rustingale's full `CrossAssetModel` ORE engine end-to-end via MCP: correlated LGM1F IR + BS FX + BS Equity Sobol-Brownian-Bridge state evolution with spectral correlation salvaging, pathwise knock-out state tracking (`AnalyticBarrierEngine`), pathwise seasoned averaging (`TurnbullWakemanAsianEngine`), running extremum lookbacks (`AnalyticContinuousFixedLookbackEngine`), two-pass Longstaff-Schwartz American Monte Carlo for the Bermudan swaption, and close-out netting aggregation across EPE, ENE, PFE, Basel EEPE, CVA, and DVA—all without global evaluation date state.

---

## Prompt 7: Historical Simulation VaR, Expected Shortfall & Tail-Risk Attribution Showcase

### Prompt
```text
Using the embedded multi-asset historical scenarios resource (`rustingale://market-data/historical-scenarios/multi-asset-sim`) on the Rustingale MCP server as of `2025-01-15` (reporting in `USD`), run a full ORE-style Historical Simulation VaR & Expected Shortfall study across a 9-trade linear + path-dependent portfolio:

Portfolio (all maturing from `2026-07-15` to `2030-01-15`):
- `USD_IRS_5Y`: 5Y $2,000,000 USD payer swap paying 4.0% fixed.
- `XCCY_EUR_USD_5Y`: 5Y cross-currency swap paying EUR 1,000,000 floating (EURIBOR) and receiving USD 1,100,000 floating (USD LIBOR) with initial/final notional exchange.
- `FXFWD_EUR_2Y`: 2Y EUR/USD FX forward buying EUR 500,000 at strike 1.12.
- `FXOPT_EUR_CALL`: Long 1.5Y EUR/USD FX call on EUR 400,000 struck at 1.14 (12% FX vol).
- `USD_CORP_BOND_5Y`: 5Y $1,000,000 USD 5.0% fixed-rate corporate bond with a 120 bps credit spread.
- `SPX_VANILLA_CALL`: Long 1,000-unit 1.5Y European SPX call struck at 100 (`dividend_yield = 1.5%`).
- `SPX_BARRIER_UPOUT`: Long 1,000-unit 1.5Y Up-and-Out SPX call struck at 95 with barrier 135 and rebate 2.0.
- `SPX_ASIAN_ARITH`: Long 1,000-unit 1.5Y arithmetic-average SPX call struck at 98.
- `SPX_LOOKBACK_FIXED`: Long 500-unit 1.5Y fixed-strike lookback SPX call struck at 100.

Tasks:
1. Run 10-business-day overlapping Clean Historical VaR (`include_theta: false`, `mpor_calendar: UnitedStates`) reporting 95% & 99% VaR, 95% & 99% Expected Shortfall, and distribution statistics (mean, median, std dev, worst/best window dates).
2. Inspect the standalone Risk-Class breakdown (`All` vs `InterestRate` vs `FX` vs `Equity`), highlighting cross-asset diversification between rates, FX, and equity tail shocks.
3. Inspect the single-factor attribution on the worst loss window (`worst_window_factor_attribution`) to identify which specific discount pillar, FX spot, or equity/vol factor drove the tail event.
4. Re-run with Dirty P&L (`include_theta: true`, `include_period_cashflows: true`) on a subset or the full book and quantify how 10-day carry/theta shifts the 95% and 99% VaR quantiles relative to Clean P&L.
```

### Why This Works So Well
- **Resources Used:** `historical-scenarios/multi-asset-sim` (272 daily snapshots over 1Y with correlated fat-tail market shocks).
- **Expected Rustingale Tool Chain:**
  `compute_historical_var` (Clean P&L with risk-class + single-factor attribution) → `compute_historical_var` (Dirty P&L comparison).
- **Quant & Analytical Highlights:** Mirrors ORE's `HistoricalSimulationVarReport` (`LogLinear` unadjusted pillar curve reconstruction, T+2 joint-calendar FX conversion, log/relative/absolute `ReturnConfiguration`, full revaluation of swaps, XCCY swaps, bonds, FX options, and Barrier/Asian/Lookback equity options across 250+ rolling MPOR windows, plus exact Boost-compatible order-statistic VaR/ES).

---

## Prompt 8: Today's Market vs. Three Months Ago

### Prompt
```text
Using Rustingale's simulated market data, compare today's market with the market three months ago:

1. Show the SOFR curve (3M, 2Y, 5Y, 10Y, 30Y), the 10Y Treasury, EUR/USD, the equity index level and 1Y at-the-money vol, and 5Y investment-grade and high-yield CDS spreads on both dates, with the change.
2. Price a new 5Y $10M payer swap with a 4.75% fixed rate on each date, starting two US business days after the market date, and report NPV and fair rate.
3. Summarise in three sentences what moved most and how it affected the swap.

State the market dates used, and that the data is simulated.
```

### Why This Works So Well
- **Datasets Used:** `sofr_curve`, `treasury_curve`, `fx_rates`, `equity_vol_surface`, `credit_spreads_ig`, and `credit_spreads_hy`, for two dates.
- **Expected Rustingale Tool Chain:** `get_market_data` (both dates) → `bootstrap_yield_curve` → `price_interest_rate_swap`.
- **Quant & Analytical Highlights:** Every dataset for a date comes from the same simulated day, so rates, credit, and equity moves can be read together.

---

## Prompt 9: Today's Volatility & Credit Desk Brief

### Prompt
```text
Using Rustingale's simulated market data for today:

1. Bootstrap the SOFR curve and strip caplet volatilities from the cap/floor surface.
2. Evaluate the swaption vol cube at 1Yx5Y and 5Yx10Y, at the money and 100 bps either side.
3. Calibrate an Andreasen-Huge surface to the equity index option chain, and report the fit and the 1Y skew between the 90% and 110% strikes.
4. Bootstrap the investment-grade and high-yield credit curves and compare 5Y survival probabilities.

Present one table per section, and state that the data is simulated.
```

### Why This Works So Well
- **Datasets Used:** `sofr_curve`, `capfloor_vol_surface`, `swaption_vol_cube`, `equity_vol_surface`, `credit_spreads_ig`, `credit_spreads_hy`.
- **Expected Rustingale Tool Chain:** `get_market_data` → `bootstrap_yield_curve` → `strip_capfloor_vol` → `evaluate_swaption_vol_surface` → `calibrate_andreasen_huge_surface` → `bootstrap_credit_curve`.
- **Quant & Analytical Highlights:** Each dataset already contains arguments for its calibration tool, so the model mostly passes them on and changes the queries.

---

## Prompt 10: Historical VaR as of Today and a Past Date

### Prompt
```text
Using Rustingale's simulated market history, run a 10-day historical VaR in USD as of today for this portfolio:
- A $10M payer swap at 4.75%, maturing five years from today.
- A forward to buy EUR 5M at 1.10, maturing one year from today.
- Long 20,000 one-year calls on the equity index (SPX), struck at 125.

1. Report 95% and 99% VaR, 99% expected shortfall, and the split by risk class.
2. Identify the worst 10-day window and the factor that drove it.
3. Run the same portfolio as of 30 June 2026, using the history that ends on that date, and explain the difference.

State that the data is simulated.
```

### Why This Works So Well
- **Datasets Used:** `historical_scenarios`, for two dates.
- **Expected Rustingale Tool Chain:** `get_market_data` → `compute_historical_var`, once per date.
- **Quant & Analytical Highlights:** The server loads each 272-day history itself, so no snapshots pass through the model. It rejects a history that does not end on the valuation date, which prevents look-ahead.

---

## Prompt 11: 10,000 Monte Carlo Paths, Charted and Downloadable

### Prompt
```text
Using Rustingale's simulated market data for today, take the equity index spot, rate, dividend yield, and Heston parameters from the equity volatility dataset, then:

1. Simulate 10,000 one-year daily paths under Heston, and again under Black-Scholes with the 1Y at-the-money vol.
2. Draw a fan chart of the Heston percentile bands with a few sample paths on top.
3. Compare the 1st and 99th percentiles of the two models at one year and explain the difference.
4. Give me the download links for the full Heston path set.

State that the data is simulated.
```

### Why This Works So Well
- **Datasets Used:** `equity_vol_surface`.
- **Expected Rustingale Tool Chain:** `get_market_data` → `simulate_paths` (once per model).
- **Quant & Analytical Highlights:** The bands use all 10,000 paths, but the model only sees about 1,400 numbers. The full set (about 10 MB in binary) goes straight from the server to the browser or front end.

### Using the Full Path Set in a Front End

`simulate_paths` returns `download.csv_url` and `download.binary_url`. The binary file is the faster one to plot: little-endian 32-bit floats, one row per path, `columns` values per row.

```js
const { binary_url, rows, columns } = result.download;
const response = await fetch(binary_url);
if (!response.ok) throw new Error((await response.json()).error);
const prices = new Float32Array(await response.arrayBuffer());
const price = (path, step) => prices[path * columns + step];
```

- **Nothing is stored.** The link holds the inputs and seed, and the server repeats the simulation, so a link works until the simulation code changes (it then returns `410 Gone`).
- **Any web page may fetch the files**, but charts drawn inside a chat app may be blocked from doing so. Use the percentile bands and sample paths there.
- **At most 4 downloads run at once.** Further requests get `503`; retry shortly.
- **Set `MCP_PUBLIC_BASE_URL`** to the server's public address when deploying. Otherwise links point to `http://localhost:<port>`. In `--stdio` mode there is no HTTP server, so `download` is `null`.

---

## Prompting & Customization Tips

1. **Lazy vs. Eager MCP Endpoints:**
   - Default `/mcp` (and `/mcp/lazy`) exposes `get_market_data`, `search_tools`, `describe_tool`, and `execute_tool`, minimizing context bloat when mixing Rustingale with other MCP servers.
   - `/mcp/hybrid` exposes core curve/option/bond/swap tools eagerly alongside the discovery tools.
   - `/mcp/all` exposes 9 tools directly (`get_market_data` and the 8 core pricing and curve tools) for clients that do not support multi-step schema lookup. The other 14 tools are not available on this endpoint; use `/mcp` or `/mcp/hybrid` for those.
2. **Follow-Up Variations You Can Ask Next:**
   - *"Re-run `compute_historical_var` with `overlapping: false` to compare non-overlapping 10-day VaR/ES sample noise against rolling overlapping windows."* (uses `compute_historical_var`)
   - *"Re-run the 8-trade XVA portfolio using `netting_enabled: false` vs. `netting_enabled: true` and stress the IR–Equity and IR–FX correlations from `[-0.5, +0.5]` to measure Wrong-Way Risk on CVA and 95% PFE."* (uses `compute_portfolio_xva`)
   - *"Sweep the SABR vs. SVI smile parameters across strikes with `evaluate_smile_section` and inspect the risk-neutral implied density for butterfly arbitrage."* (uses `evaluate_smile_section`)
   - *"Shift the inverted SOFR curve by +25 bps / -25 bps parallel and steepening twists to compute key-rate DV01s on the 5Y swap and 10Y Treasury."*
   - *"Price a Bermudan callable swaption vs. its European counterparts using Hull-White 1-factor and check the early-exercise premium."*
