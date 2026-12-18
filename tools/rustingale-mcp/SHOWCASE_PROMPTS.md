# Rustingale MCP Showcase Prompts

Ready-to-run prompts that demonstrate Rustingale's native Rust quantitative finance engines together with **simulated market data** (10 fixed example datasets, plus a daily market for today or any date in the last two years) and **Lazy Tool Discovery** (`search_tools` → `describe_tool` → `execute_tool`).

For the full mathematical specification, literature references, and parameter calibration details behind the simulated datasets, see [SIMULATED_MARKET_DATA.md](SIMULATED_MARKET_DATA.md).

---

## How to Use These Prompts

Each prompt is split into short steps. Paste **Step 1** into a new chat, wait for the answer, then paste the next step into the same chat. Later steps rely on earlier ones, so keep the order. You can stop after any step, or ask your own questions in between.

If a step says a curve ID is unknown or expired, ask: *"Bootstrap the curves again and carry on."* The server forgets a curve after 30 minutes without use, and whenever it restarts.

| # | Prompt | Topic | Steps |
| :--- | :--- | :--- | :--- |
| 1 | [Flagship Multi-Asset Desk Showcase (Full Stack)](#prompt-1-flagship-multi-asset-desk-showcase-full-stack) | Cross-asset | 6 |
| 2 | [Equity Volatility Surface & Exotic Pricing Showcase](#prompt-2-equity-volatility-surface--exotic-pricing-showcase) | Equity | 3 |
| 3 | [Fixed Income, Rates Vol & Credit Stress-Test Showcase](#prompt-3-fixed-income-rates-vol--credit-stress-test-showcase) | Rates and credit | 4 |
| 4 | [Portfolio Unilateral CVA Showcase (Exact Swaption-Replicated Exposure)](#prompt-4-portfolio-unilateral-cva-showcase-exact-swaption-replicated-exposure) | Counterparty risk | 5 |
| 5 | [Multi-Asset Portfolio Stress-Test & 10-Day 99% VaR Showcase](#prompt-5-multi-asset-portfolio-stress-test--10-day-99-var-showcase) | Market risk | 6 |
| 6 | [Multi-Asset & Path-Dependent Portfolio XVA Showcase (EPE, ENE, PFE, CVA/DVA & Netting Benefit)](#prompt-6-multi-asset--path-dependent-portfolio-xva-showcase-epe-ene-pfe-cvadva--netting-benefit) | Counterparty risk | 6 |
| 7 | [Historical Simulation VaR, Expected Shortfall & Tail-Risk Attribution Showcase](#prompt-7-historical-simulation-var-expected-shortfall--tail-risk-attribution-showcase) | Market risk | 5 |
| 8 | [Today's Market vs. Three Months Ago](#prompt-8-todays-market-vs-three-months-ago) | Daily market | 3 |
| 9 | [Today's Volatility & Credit Desk Brief](#prompt-9-todays-volatility--credit-desk-brief) | Daily market | 5 |
| 10 | [Historical VaR as of Today and a Past Date](#prompt-10-historical-var-as-of-today-and-a-past-date) | Daily market, market risk | 3 |
| 11 | [10,000 Monte Carlo Paths in a Chat Chart](#prompt-11-10000-monte-carlo-paths-in-a-chat-chart) | Paths and charts | 4 |
| 12 | [Interactive Chart from the Downloaded Paths](#prompt-12-interactive-chart-from-the-downloaded-paths) | Paths and charts (download) | 4 |
| 13 | [EUR/USD Paths and the Chance of Touching a Level](#prompt-13-eurusd-paths-and-the-chance-of-touching-a-level) | Paths and charts (download) | 4 |
| 14 | [Price Options from the Paths and Check the Engines](#prompt-14-price-options-from-the-paths-and-check-the-engines) | Paths and charts (download) | 5 |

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

Prompts 8-14 use a market that changes every business day. Ask for "today" or any date in the last two years; the same date always returns the same data. The 11 datasets are also listed as resources under `rustingale://market-data/latest/...`. The values are realistic but do not match the actual market. See [SIMULATED_MARKET_DATA.md](SIMULATED_MARKET_DATA.md#8-daily-simulated-market).

---

## Prompt 1: Flagship Multi-Asset Desk Showcase (Full Stack)

**Step 1 of 6: Rates in two regimes**

```text
Using the simulated market data resources on the Rustingale MCP server, bootstrap both the normal and the inverted USD SOFR curve. Then price a 5Y $10M payer swap (paying 4.25% fixed vs. SOFR) on each curve. Start every new swap and cap two US business days after the market date.

Compare NPV, fair swap rate, and DV01 in one table.
```

**Step 2 of 6: Equity volatility**

```text
Load the simulated SPX option chain and calibrate an arbitrage-free Andreasen-Huge local volatility surface from its quotes. Report how well it fits.

Then price a 1Y at-the-money put and a 1Y 90%-strike put under Black-Scholes and under Heston, using the dataset's own parameters. Explain the difference between the two models.
```

**Step 3 of 6: Rates volatility and options**

```text
Using the normal SOFR curve:
- Strip caplet volatilities from the USD cap/floor surface.
- Evaluate the USD swaption SABR cube at 1Yx5Y and 5Yx5Y, at the money and 100 bps either side.
- Price a 1Yx5Y at-the-money payer swaption and a 5Y 4.5% interest rate cap, both on $10M.
```

**Step 4 of 6: Credit**

```text
Bootstrap the investment-grade and high-yield corporate credit curves against the normal SOFR curve. Compare their 5Y survival probabilities and hazard rates.
```

**Step 5 of 6: Multi-asset option**

```text
Load the 4-asset global equity basket and its correlation matrix, and price a 1Y at-the-money equal-weight basket call.
```

**Step 6 of 6: Summary**

```text
Summarise everything so far in one executive table with the key Greeks and risk measures. Then list the most notable differences between regimes and between models.
```

### Why This Works So Well
- **Resources Used:** `sofr-curve/normal`, `sofr-curve/inverted`, `equity-vol-surface/spx-sim`, `capfloor-vol-surface/usd-sim`, `swaption-vol-cube/usd-sim`, `credit-spreads/ig-corp`, `credit-spreads/hy-corp`, `multi-asset/equity-basket`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `price_interest_rate_swap` → `calibrate_andreasen_huge_surface` → `price_vanilla_option` & `price_stochastic_vol_option` → `strip_capfloor_vol` → `evaluate_swaption_vol_surface` → `price_swaption` & `price_capfloor` → `bootstrap_credit_curve` → `price_basket_option`.
- **Quant & Analytical Highlights:** Exercises every major asset class in Rustingale in one workflow—dual-regime discounting, arbitrage-free local-vol calibration vs. Heston skew pricing on downside puts, forward optionlet stripping, SABR smile interpolation, ISDA-style credit bootstrapping, and correlated multi-asset pricing.
- **Context & Speed Advantage:** In lazy mode, the client discovers schemas on the fly without pre-loading every tool definition, while cached `curve_id` handles let the swap, swaption, cap, and CDS calls share bootstrapped discount curves in microseconds.

---

## Prompt 2: Equity Volatility Surface & Exotic Pricing Showcase

**Step 1 of 3: Volatility surface**

```text
Using the simulated SPX volatility surface on the Rustingale MCP server, build a Black variance surface and calibrate an Andreasen-Huge surface from the option chain. Report the calibration fit across strikes and maturities.
```

**Step 2 of 3: Barrier and stochastic volatility**

```text
Using the same SPX dataset's parameters, price these 1Y at-the-money calls and compare them:
- A vanilla Black-Scholes call.
- An up-and-out call with its barrier at 120% of spot.
- A Heston stochastic-volatility call.
```

**Step 3 of 3: Correlation**

```text
Load the 4-asset equity basket. Price a 1Y at-the-money basket call and a worst-of call on the same assets, and explain how correlation drives the difference in value.
```

### Why This Works So Well
- **Resources Used:** `equity-vol-surface/spx-sim`, `multi-asset/equity-basket`.
- **Expected Rustingale Tool Chain:**
  `build_black_vol_surface` → `calibrate_andreasen_huge_surface` → `price_vanilla_option` → `price_exotic_option` (or `price_advanced_barrier_option`) → `price_stochastic_vol_option` → `price_basket_option` & `price_multi_exotic_option`.
- **Quant & Analytical Highlights:** Showcases non-parametric volatility calibration (Andreasen-Huge) vs. Black variance surfaces (Dupire local vol), path-dependent barrier pricing, stochastic-volatility smiles (Heston), and how multi-asset dispersion changes basket vs. worst-of/correlation payoffs.

---

## Prompt 3: Fixed Income, Rates Vol & Credit Stress-Test Showcase

**Step 1 of 4: Treasury bonds**

```text
Using the simulated US Treasury data on the Rustingale MCP server, bootstrap the Treasury curve and price the 2Y, 5Y, and 10Y benchmark bonds. Show clean and dirty price, yield, duration, and convexity.
```

**Step 2 of 4: Two rate regimes**

```text
Bootstrap the normal and the inverted SOFR curves. Compare their discount factors and forward rates from 1Y to 10Y.
```

**Step 3 of 4: Effect on rates options**

```text
Price a 5Y 4.5% interest rate cap and a 2Yx5Y 4.25% payer swaption, both on $10M, on each SOFR curve. Take the volatilities from the simulated cap/floor and swaption datasets. Start every new swap and cap two US business days after the market date.

Explain how the change of regime affects each value.
```

**Step 4 of 4: Default probabilities**

```text
Bootstrap the investment-grade and high-yield CDS curves against the normal SOFR curve. Report the cumulative default probabilities at 1Y, 3Y, 5Y, and 10Y for each.
```

### Why This Works So Well
- **Resources Used:** `treasury-curve/normal`, `sofr-curve/normal`, `sofr-curve/inverted`, `capfloor-vol-surface/usd-sim`, `swaption-vol-cube/usd-sim`, `credit-spreads/ig-corp`, `credit-spreads/hy-corp`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `price_bond` → `strip_capfloor_vol` → `evaluate_swaption_vol_surface` → `price_capfloor` & `price_swaption` → `bootstrap_credit_curve`.
- **Quant & Analytical Highlights:** Combines deterministic Treasury bond analytics (accrued interest, YTM, modified/Macaulay duration, convexity, DV01) with rates-volatility regime shifts (normal vs. inverted SOFR forwards driving caplet/swaption optionality) and credit term structures.

---

## Prompt 4: Portfolio Unilateral CVA Showcase (Exact Swaption-Replicated Exposure)

**Step 1 of 5: Curves and default probabilities**

```text
Using the simulated market data on the Rustingale MCP server, bootstrap the normal USD SOFR curve. Then bootstrap the investment-grade (IG) and high-yield (HY) corporate CDS curves against it, with 40% recovery.

Show survival probabilities S(t) at 1Y, 2Y, 3Y, and 4Y for both, and the marginal default probability in each year: S(t_{i-1}) - S(t_i).
```

**Step 2 of 5: Price the swap**

```text
Price a $25M 5-year USD payer swap, paying 4.25% fixed vs. SOFR, on the normal curve. Start it two US business days after the market date. Report NPV and fair swap rate.
```

**Step 3 of 5: Exposure profile**

```text
Estimate the swap's discounted expected positive exposure at 1Y, 2Y, 3Y, and 4Y. At each date it equals the value of a European payer swaption that expires then, into the remaining swap, struck at 4.25%.

Take volatilities from the simulated swaption SABR cube at that strike, and price the 1Yx4Y, 2Yx3Y, 3Yx2Y, and 4Yx1Y payer swaptions on $25M. Show the exposure profile in a table.
```

**Step 4 of 5: CVA**

```text
Compute unilateral CVA for the IG and the HY counterparty from the exposures and default probabilities above:

CVA = (1 - R) * sum_i [ SwaptionPV(t_i) * (S(t_{i-1}) - S(t_i)) ]

Report it in USD, as a percentage of notional, and as a running spread in bps per year.
```

**Step 5 of 5: Stress the curve**

```text
Re-bootstrap with the inverted SOFR curve and reprice the swap and the four swaptions. How do mark-to-market, exposure, and CVA change for each counterparty? Finish with one table comparing IG and HY under both curves.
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

**Step 1 of 6: Build and value the book**

```text
Using the simulated market data on the Rustingale MCP server, value this trading book with the normal SOFR curve, the Treasury curve, and the SPX volatility surface:
- A $10M 5Y USD payer swap at 4.25% fixed vs. SOFR.
- $5M face value of the 10Y benchmark US Treasury bond.
- A long 1Y at-the-money SPX put on $5M notional.
- A long 1Y at-the-money equal-weight call on the 4-asset global equity basket, on $5M notional.

Start every new swap and cap two US business days after the market date. Show the value of each position and the total.
```

**Step 2 of 6: Sensitivities**

```text
Show the first-order risk of each position: DV01 and duration for the swap and the bond, and delta, gamma, and vega for the equity options. If a tool does not return a sensitivity, reprice with a small bump and say so.
```

**Step 3 of 6: 10-day 99% VaR**

```text
Compute a parametric 10-day 99% VaR from those sensitivities. Assume 8 bps per day for parallel rate moves, the implied at-the-money vols for equities, and 1.5 vol points per day for volatility. Use the basket dataset's correlation matrix, and state any other correlation you assume.

Report VaR by asset class, the undiversified sum, and the diversified total.
```

**Step 4 of 6: Curve inversion stress**

```text
Scenario A: replace the normal SOFR curve with the simulated inverted one and reprice every affected position in full. Show the P&L by position.
```

**Step 5 of 6: Risk-off stress**

```text
Scenario B: equities fall 15%, implied volatilities rise 5 points, and Treasury and SOFR rates fall 50 bps. Reprice every position in full. Show the P&L by position.
```

**Step 6 of 6: Compare**

```text
Compare the base value, the parametric VaR, and both stress results in one table. Where does full repricing differ most from what the sensitivities predict, and is that due to convexity, gamma, or vega?
```

### Why This Works So Well
- **Resources Used:** `sofr-curve/normal`, `sofr-curve/inverted`, `treasury-curve/normal`, `equity-vol-surface/spx-sim`, `multi-asset/equity-basket`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `price_interest_rate_swap` → `price_bond` → `build_black_vol_surface` → `price_vanilla_option` → `price_basket_option` (evaluated at base, curve-inverted, and risk-off shocked inputs).
- **Quant & Analytical Highlights:** Bridges linear risk (parametric 10-day 99% VaR using Greeks, DV01s, and the Cholesky-valid basket correlation matrix) with **exact full-revaluation stress testing**—demonstrating Rustingale's fast repricing speed and clearly surfacing second-order convexity, Gamma, and Vega effects during large tail shocks.

---

## Prompt 6: Multi-Asset & Path-Dependent Portfolio XVA Showcase (EPE, ENE, PFE, CVA/DVA & Netting Benefit)

**Step 1 of 6: Curves**

```text
Using the simulated market data on the Rustingale MCP server, bootstrap the normal USD SOFR curve. Against it, bootstrap the high-yield credit curve as the counterparty and the investment-grade credit curve as our own credit, both with 40% recovery. Keep the curve IDs, and use the SOFR dataset's date as the evaluation date from here on.
```

**Step 2 of 6: Simulation setup**

```text
We will run a portfolio XVA simulation with the settings below. Find the right tool and check its inputs, but do not run it yet.

- USD base currency: Hull-White/LGM volatility 0.012, mean reversion 0.02.
- EUR: flat 2.5% curve, volatility 0.010, mean reversion 0.02.
- EUR/USD: spot 1.10, volatility 12%.
- SPX: spot 100, volatility 25%, dividend yield 1.5%, in USD.
- Correlations: USD rates with EUR/USD -0.25; USD rates with SPX +0.15.
- Quarterly (3M) exposure dates and 1,000 Sobol Brownian-bridge paths.
```

**Step 3 of 6: Run the portfolio**

```text
Run the simulation with close-out netting enabled for these 8 trades:

- USD_SWAP_5Y: 5Y $1,000,000 payer swap at 4.0% fixed vs. SOFR.
- USD_BERMUDAN_SWAPTION: long $1,000,000 physically settled Bermudan payer swaption at 4.0% on a 5Y swap, exercisable at 1Y, 2Y, and 3Y.
- EUR_FX_FWD_2Y: 2Y forward buying EUR 500,000 at 1.12.
- EUR_FX_CALL_2Y: short 2Y EUR/USD call on EUR 400,000 at 1.10.
- SPX_VANILLA_CALL: long 1,000 2Y European calls at 100.
- SPX_BARRIER_UPOUT: long 1,000 2Y up-and-out calls at 95, barrier 135, rebate 2.0.
- SPX_ASIAN_ARITH: long 1,000 2Y arithmetic-average calls at 100.
- SPX_LOOKBACK_FIXED: long 500 2Y fixed-strike lookback calls at 100.

Summarise today's value, peak EPE, peak ENE, peak 95% PFE, 1Y Basel EPE and EEPE, CVA, DVA, and bilateral CVA.
```

**Step 4 of 6: Netting benefit**

```text
Run the same portfolio again with netting disabled. How much does close-out netting reduce CVA, in USD and as a percentage?
```

**Step 5 of 6: Explain the trades**

```text
Compare standalone CVA, DVA, peak EPE, and peak ENE for each trade. Explain:
- Why the short FX call produces ENE and DVA.
- How the knock-out barrier limits exposure compared with the vanilla call.
- How averaging reduces the Asian option's exposure.
- How physical exercise extends the Bermudan swaption's exposure.
```

**Step 6 of 6: Exposure over time**

```text
Draw a chart of the netted portfolio's EPE, ENE, and 95% PFE over time, and point out the key dates.
```

### Why This Works So Well
- **Resources Used:** `sofr-curve/normal`, `credit-spreads/hy-corp`, `credit-spreads/ig-corp`.
- **Expected Rustingale Tool Chain:**
  `bootstrap_yield_curve` → `bootstrap_credit_curve` (counterparty HY + own IG) → `compute_portfolio_xva` (executed with `netting_enabled: true` and compared with `netting_enabled: false`).
- **Quant & Analytical Highlights:** Exercises Rustingale's full `CrossAssetModel` ORE engine end-to-end via MCP: correlated LGM1F IR + BS FX + BS Equity Sobol-Brownian-Bridge state evolution with spectral correlation salvaging, pathwise knock-out state tracking (`AnalyticBarrierEngine`), pathwise seasoned averaging (`TurnbullWakemanAsianEngine`), running extremum lookbacks (`AnalyticContinuousFixedLookbackEngine`), two-pass Longstaff-Schwartz American Monte Carlo for the Bermudan swaption, and close-out netting aggregation across EPE, ENE, PFE, Basel EEPE, CVA, and DVA—all without global evaluation date state.

---

## Prompt 7: Historical Simulation VaR, Expected Shortfall & Tail-Risk Attribution Showcase

**Step 1 of 5: Run the VaR**

```text
Using the historical scenarios resource `rustingale://market-data/historical-scenarios/multi-asset-sim` on the Rustingale MCP server, run a historical simulation VaR as of 2025-01-15, in USD, for this portfolio:

- USD_IRS_5Y: 5Y $2,000,000 payer swap at 4.0% fixed.
- XCCY_EUR_USD_5Y: 5Y cross-currency swap paying EUR 1,000,000 floating (EURIBOR) and receiving USD 1,100,000 floating (USD LIBOR), with initial and final notional exchange.
- FXFWD_EUR_2Y: 2Y forward buying EUR 500,000 at 1.12.
- FXOPT_EUR_CALL: long 1.5Y EUR/USD call on EUR 400,000 at 1.14, FX volatility 12%.
- USD_CORP_BOND_5Y: 5Y $1,000,000 corporate bond, 5.0% fixed coupon, 120 bps credit spread.
- SPX_VANILLA_CALL: long 1,000 1.5Y European calls at 100.
- SPX_BARRIER_UPOUT: long 1,000 1.5Y up-and-out calls at 95, barrier 135, rebate 2.0.
- SPX_ASIAN_ARITH: long 1,000 1.5Y arithmetic-average calls at 98.
- SPX_LOOKBACK_FIXED: long 500 1.5Y fixed-strike lookback calls at 100.

Use a 1.5% SPX dividend yield, overlapping 10-business-day windows, the US calendar, and clean P&L (no theta). Report 95% and 99% VaR and expected shortfall.
```

**Step 2 of 5: Distribution**

```text
Describe the P&L distribution from that run: mean, median, standard deviation, and the dates of the worst and best windows.
```

**Step 3 of 5: Risk classes**

```text
Break the VaR down into interest rates, FX, and equity. How much does diversification between them reduce the total?
```

**Step 4 of 5: Worst window**

```text
Look at the worst loss window. Which single market factors drove it, and how much did each contribute?
```

**Step 5 of 5: Clean vs. dirty P&L**

```text
Run the same portfolio again including theta and cashflows during the window (dirty P&L). How much do 10 days of carry move the 95% and 99% VaR compared with the first run?
```

### Why This Works So Well
- **Resources Used:** `historical-scenarios/multi-asset-sim` (272 daily snapshots over 1Y with correlated fat-tail market shocks).
- **Expected Rustingale Tool Chain:**
  `compute_historical_var` (Clean P&L with risk-class + single-factor attribution) → `compute_historical_var` (Dirty P&L comparison).
- **Quant & Analytical Highlights:** Mirrors ORE's `HistoricalSimulationVarReport` (`LogLinear` unadjusted pillar curve reconstruction, T+2 joint-calendar FX conversion, log/relative/absolute `ReturnConfiguration`, full revaluation of swaps, XCCY swaps, bonds, FX options, and Barrier/Asian/Lookback equity options across 250+ rolling MPOR windows, plus exact Boost-compatible order-statistic VaR/ES).

---

## Prompt 8: Today's Market vs. Three Months Ago

**Step 1 of 3: Compare the markets**

```text
Using Rustingale's simulated market data, compare today's market with the market three months ago. Show both dates and the change for:
- The SOFR curve at 3M, 2Y, 5Y, 10Y, and 30Y.
- The 10Y Treasury yield and EUR/USD.
- The equity index level and its 1Y at-the-money vol.
- 5Y investment-grade and high-yield CDS spreads.

State the market dates used, and that the data is simulated.
```

**Step 2 of 3: Price a swap on both dates**

```text
Price a new 5Y $10M payer swap with a 4.75% fixed rate on each of those dates, starting two US business days after the market date. Report NPV and fair rate.
```

**Step 3 of 3: Explain**

```text
In three sentences, what moved most between the two dates, and how did it affect the swap?
```

### Why This Works So Well
- **Datasets Used:** `sofr_curve`, `treasury_curve`, `fx_rates`, `equity_vol_surface`, `credit_spreads_ig`, and `credit_spreads_hy`, for two dates.
- **Expected Rustingale Tool Chain:** `get_market_data` (both dates) → `bootstrap_yield_curve` → `price_interest_rate_swap`.
- **Quant & Analytical Highlights:** Every dataset for a date comes from the same simulated day, so rates, credit, and equity moves can be read together.

---

## Prompt 9: Today's Volatility & Credit Desk Brief

**Step 1 of 5: Caplet volatilities**

```text
Using Rustingale's simulated market data for today, bootstrap the SOFR curve and strip caplet volatilities from the cap/floor surface. Show them in a table, and state that the data is simulated.
```

**Step 2 of 5: Swaption smile**

```text
Evaluate today's swaption vol cube at 1Yx5Y and 5Yx10Y, at the money and 100 bps either side.
```

**Step 3 of 5: Equity skew**

```text
Calibrate an Andreasen-Huge surface to today's equity index option chain. Report the fit and the 1Y skew between the 90% and 110% strikes.
```

**Step 4 of 5: Credit**

```text
Bootstrap today's investment-grade and high-yield credit curves and compare 5Y survival probabilities.
```

**Step 5 of 5: Desk brief**

```text
Turn the results above into a one-page desk brief with one short table per section.
```

### Why This Works So Well
- **Datasets Used:** `sofr_curve`, `capfloor_vol_surface`, `swaption_vol_cube`, `equity_vol_surface`, `credit_spreads_ig`, `credit_spreads_hy`.
- **Expected Rustingale Tool Chain:** `get_market_data` → `bootstrap_yield_curve` → `strip_capfloor_vol` → `evaluate_swaption_vol_surface` → `calibrate_andreasen_huge_surface` → `bootstrap_credit_curve`.
- **Quant & Analytical Highlights:** Each dataset already contains arguments for its calibration tool, so the model mostly passes them on and changes the queries.

---

## Prompt 10: Historical VaR as of Today and a Past Date

**Step 1 of 3: VaR as of today**

```text
Using Rustingale's simulated market history, run a 10-day historical VaR in USD as of today for this portfolio:
- A $10M payer swap at 4.75%, maturing five years from today.
- A forward to buy EUR 5M at 1.10, maturing one year from today.
- Long 20,000 one-year calls on the equity index (SPX), struck at 125.

Report 95% and 99% VaR, 99% expected shortfall, and the split by risk class. State that the data is simulated.
```

**Step 2 of 3: Worst window**

```text
What was the worst 10-day window, and which factor drove it?
```

**Step 3 of 3: VaR as of a past date**

```text
Run the same portfolio, with the same maturity dates, as of 30 June 2026, using the history that ends on that date. Explain why the result differs from today's.
```

### Why This Works So Well
- **Datasets Used:** `historical_scenarios`, for two dates.
- **Expected Rustingale Tool Chain:** `get_market_data` → `compute_historical_var`, once per date.
- **Quant & Analytical Highlights:** The server loads each 272-day history itself, so no snapshots pass through the model. It rejects a history that does not end on the valuation date, which prevents look-ahead.

---

## Prompt 11: 10,000 Monte Carlo Paths in a Chat Chart

**Step 1 of 4: Simulate**

```text
Using Rustingale's simulated market data for today, take the equity index spot, rate, dividend yield, and Heston parameters from the equity volatility dataset. Simulate 10,000 one-year daily price paths under Heston.

Show the mean at one year next to the theoretical forward, and state that the data is simulated.
```

**Step 2 of 4: Draw the fan chart**

```text
Draw a fan chart of the Heston result: shade the percentile bands, draw the median as a line, and put a few of the sample paths on top.
```

**Step 3 of 4: Compare with Black-Scholes**

```text
Simulate the same number of paths under Black-Scholes with the 1Y at-the-money vol. Plot the 1st, 50th, and 99th percentiles of both models on one chart, and explain the difference in the tails.
```

**Step 4 of 4: Get the full data**

```text
Give me the download links for all 10,000 Heston paths, with the number of rows and columns and the file size.
```

### Why This Works So Well
- **Datasets Used:** `equity_vol_surface`.
- **Expected Rustingale Tool Chain:** `get_market_data` → `simulate_paths` (once per model).
- **Quant & Analytical Highlights:** The bands use all 10,000 paths, but the model only sees about 1,400 numbers. The full set (about 10 MB in binary) goes straight from the server to the browser or front end.

---

## Prompt 12: Interactive Chart from the Downloaded Paths

> **Needs a client that can run code and reach the server**, such as Claude Code. Code run by a web chat app usually cannot reach a server on `localhost`, and may be blocked from other addresses too. Use Prompt 11 there.

**Step 1 of 4: Simulate and get the link**

```text
Using Rustingale's simulated equity index data for today, simulate 10,000 one-year daily paths under Heston with the dataset's own parameters. Give me the binary download link, its size, and its rows and columns.
```

**Step 2 of 4: Download and check**

```text
Download the binary file. It holds little-endian 32-bit floats, one row per path, with no header. Check that its size matches, then compute from all the paths:
- The share of paths that end below today's price.
- The median and the 95th percentile of the largest peak-to-trough fall along each path.
```

**Step 3 of 4: Build an interactive page**

```text
Build one self-contained HTML page that fetches the binary link when it opens and shows:
- 500 of the paths drawn on a canvas, with the 5th, 50th, and 95th percentile lines on top.
- A histogram of the prices at one year, using all 10,000 paths.
- A slider that moves the histogram to any earlier day.

Show a clear message if the download fails.
```

**Step 4 of 4: Try another seed**

```text
Change only the seed in the download link to 7 and load it into the same page. How much do the 1st, 50th, and 99th percentiles at one year change, and what does that say about the simulation error?
```

### Why This Works So Well
- **Datasets Used:** `equity_vol_surface`.
- **Expected Rustingale Tool Chain:** `get_market_data` → `simulate_paths`, then the client downloads `/download/paths.bin` itself.
- **Quant & Analytical Highlights:** The largest fall along a path cannot be worked out from percentile bands, so this needs the full set. All 2.53 million prices go straight from the server to the page, and changing the seed in the link gives a new set without another tool call.

---

## Prompt 13: EUR/USD Paths and the Chance of Touching a Level

> **Needs a client that can run code and reach the server**, such as Claude Code. Code run by a web chat app usually cannot reach a server on `localhost`, and may be blocked from other addresses too. Use Prompt 11 there.

**Step 1 of 4: Simulate EUR/USD**

```text
Using Rustingale's simulated market data for today, simulate 10,000 one-year daily EUR/USD paths under Black-Scholes. Use the EUR/USD spot and vol from the FX dataset. Bootstrap the SOFR and EUR curves, and use their 1Y zero rates as the rate and the dividend yield.

Draw the percentile bands, and state that the data is simulated.
```

**Step 2 of 4: Touching a level vs. ending beyond it**

```text
Download the CSV with all the paths. Its first row holds the times in years, and each later row is one path. For the levels 1.00, 1.05, 1.15, and 1.20, compare:
- The share of paths that touch the level at any time in the year.
- The share of paths that end the year beyond it.
```

**Step 3 of 4: Chart it**

```text
Draw a bar chart of those two probabilities for each level. In two sentences, why does this matter when choosing a stop-loss or a barrier?
```

**Step 4 of 4: A small file for a spreadsheet**

```text
Simulate EUR/USD again with the same inputs but only 200 paths and 12 monthly steps, and give me the CSV link so I can open it in a spreadsheet.
```

### Why This Works So Well
- **Datasets Used:** `fx_rates`, `sofr_curve`, `eur_curve`.
- **Expected Rustingale Tool Chain:** `get_market_data` → `bootstrap_yield_curve` (USD and EUR) → `simulate_paths`, then the client downloads `/download/paths.csv`.
- **Quant & Analytical Highlights:** A level is touched far more often than it is finished beyond. With the market of 18 December 2026, about 49% of paths touch 1.05 but only 23% end the year below it.

---

## Prompt 14: Price Options from the Paths and Check the Engines

> **Needs a client that can run code and reach the server**, such as Claude Code. Code run by a web chat app usually cannot reach a server on `localhost`, and may be blocked from other addresses too. Use Prompt 11 there.

**Step 1 of 5: Simulate**

```text
Using Rustingale's simulated equity index data for today, simulate 10,000 one-year paths with 252 steps under Black-Scholes, using the 1Y at-the-money vol. Give me the download links.
```

**Step 2 of 5: Price options from the paths**

```text
Download all the paths and use them to price these 1Y calls, each struck at today's spot. Discount at the dataset's rate and give a standard error for each:
- A European call.
- An arithmetic Asian call averaging 12 monthly prices (every 21st step).
- An up-and-out call with its barrier at 120% of spot, checked at every step.
```

**Step 3 of 5: Check against the pricing engines**

```text
Price the same three options with Rustingale's own pricing tools, and compare them with the path-based prices in a table. Express each difference in standard errors.
```

**Step 4 of 5: Explain the barrier gap**

```text
The pricing tool watches the barrier continuously, but the paths only check it once a day. Reprice the up-and-out call with the barrier moved up by a factor of exp(0.5826 * vol * sqrt(1/252)). Does that explain the gap?
```

**Step 5 of 5: Chart the knock-outs**

```text
Plot 100 of the paths with the barrier as a horizontal line. Colour the paths that were knocked out differently from those that survived, and give the share knocked out across all 10,000.
```

### Why This Works So Well
- **Datasets Used:** `equity_vol_surface`.
- **Expected Rustingale Tool Chain:** `get_market_data` → `simulate_paths` → download → `price_vanilla_option` → `price_exotic_option` (Asian, barrier, and shifted barrier).
- **Quant & Analytical Highlights:** Two independent routes to the same prices. With the market of 18 December 2026, the paths gave 11.41 ± 0.17 for the European call (engine: 11.53) and 6.80 ± 0.10 for the Asian (engine: 6.91). The up-and-out call came to 1.49 ± 0.04 against 1.36 with a continuously watched barrier, and 1.54 once the barrier was shifted for daily checks.

---

## Using the Full Path Set in a Front End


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
