# `rustingale-ore` Porting Guide

`rustingale-ore` (re-exported as `rustingale::ore`) is a safe-Rust port of ORE `QuantExt` cross-asset models and `OREAnalytics` Monte Carlo exposure simulation, built strictly without any global evaluation date or mutable singleton state.

## Architecture & Deliberate Design Differences vs C++

| Aspect | ORE / QuantLib C++ | `rustingale-ore` |
|---|---|---|
| Valuation date state | Global `Settings::instance().evaluationDate()` singleton | Zero global evaluation date; every term structure, `DateGrid`, pricing engine, `CrCirpp::default_curve`, and scenario step carries an explicit `Date` |
| Historical index fixings | Global `IndexManager::instance()` singleton | Path-owned `FixingHistory` passed locally per sample in `DiscountingSwapEngine` |
| Shared model observation | Mutable `Observable` + `Handle<CrossAssetModel>` raw observer graph | Immutable snapshot or thread-safe `SharedCrossAssetModel` (`Arc<RwLock<CrossAssetModel>>`) for joint IR/FX/EQ calibration |
| Errors & invariants | C++ exceptions (`QL_REQUIRE` / `QL_FAIL`) | Explicit `Result<T, QlError>` propagation |
| Memory safety | Raw/shared pointers across Boost/QuantLib | `#![forbid(unsafe_code)]`, zero `unsafe`, clippy pedantic + `unwrap_used` enforced |
| Inflation & Credit LGM1F | Template classes `Lgm1fParametrization<TS>` | Shared `Lgm1fKernel` powering `InfLgm1fParametrization` (`ZeroInflationTermStructure`) and `CrLgm1fParametrization` (`DefaultProbabilityTermStructure`) |

## C++ to Rust API Mapping

### Models & Parametrizations (`models/`)

| ORE `QuantExt` C++ | `rustingale_ore::models` |
|---|---|
| `Parametrization`, `PiecewiseConstantHelper1/2/3/11` | `parametrization::{Parametrization, PiecewiseConstantHelper1, PiecewiseConstantHelper2, PiecewiseConstantHelper3, PiecewiseConstantHelper11}` |
| `IrModel`, `IrModel::Measure`, `LinearGaussMarkovModel::Discretization` | `ir_model::{IrModel, IrMeasure, LgmDiscretization}` |
| `IrLgm1fParametrization`, `IrLgm1fConstantParametrization`, `IrLgm1fPiecewiseConstantParametrization`, `IrLgm1fPiecewiseConstantHullWhiteAdaptor`, `IrLgm1fPiecewiseLinearParametrization` | `ir_lgm1f::{IrLgm1fParametrization, IrLgm1fConstantParametrization, IrLgm1fPiecewiseConstantParametrization, IrLgm1fPiecewiseConstantHullWhiteAdaptor, IrLgm1fPiecewiseLinearParametrization}` |
| `LinearGaussMarkovModel` (`LGM`), `IrLgm1fStateProcess` | `lgm::{LinearGaussMarkovModel, IrLgm1fStateProcess}` |
| `IrHwParametrization`, `IrHwConstantParametrization`, `IrHwPiecewiseParametrization`, `HwModel`, `IrHwStateProcess` | `hw_model::{IrHwParametrization, IrHwConstantParametrization, IrHwPiecewiseParametrization, HwModel, HwDiscretization, IrHwStateProcess}` |
| `FxBsParametrization`, `FxBsConstantParametrization`, `FxBsPiecewiseConstantParametrization` | `fx_bs::{FxBsParametrization, FxBsConstantParametrization, FxBsPiecewiseConstantParametrization}` |
| `FxModel`, `FxBsModel` | `fx_model::{FxModel, FxBsModel, FxDiscretization}` |
| `InfDkParametrization` (constant, piecewise constant, piecewise linear, HW adaptor), `inflationGrowth`, `lowerDate` | `inf_dk::{InfDkParametrization, InfLgm1fParametrization, inflation_growth, lower_date}` |
| `InfJyParameterization` | `inf_jy::InfJyParametrization` |
| `CrLgm1fParametrization` | `cr_lgm1f::CrLgm1fParametrization` |
| `CrCirppParametrization`, `CirppConstantParametrization`, `CirppConstantWithFellerParametrization`, `CrCirpp` | `cr_cirpp::{CrCirppParametrization, CrCirppConstantParametrization, CrCirppConstantWithFellerParametrization, CrCirpp}` |
| `CrStateParametrization` | `cr_state::CrStateParametrization` |
| `EqBsParametrization`, `EqBsConstantParametrization`, `EqBsPiecewiseConstantParametrization` | `eq_bs::{EqBsParametrization, EqBsConstantParametrization, EqBsPiecewiseConstantParametrization}` |
| `PriceTermStructure`, `CommoditySchwartzParametrization`, `CommoditySchwartzConstantParametrization`, `CommoditySchwartzPiecewiseConstantParametrization`, `CommoditySchwartzModel`, `CommoditySchwartzStateProcess` | `com_schwartz::{PriceTermStructure, FlatPriceTermStructure, InterpolatedPriceTermStructure, CommoditySchwartzParametrization, CommoditySchwartzConstantParametrization, CommoditySchwartzPiecewiseConstantParametrization, CommoditySchwartzModel, CommoditySchwartzDiscretization, CommoditySchwartzStateProcess}` |
| `CrossAssetModel` (`AssetType`, `ModelType`, `Discretization`) | `cross_asset_model::{CrossAssetModel, SharedCrossAssetModel, CamParametrization, AssetType, ModelType, Discretization}` |
| `CrossAssetAnalytics` (`ir_*`, `fx_*`, `inf_*`, `cr_*`, `eq_*`, `com_*`, `crstate_*`, `aux_*`) | `cross_asset_analytics::*` |
| `CrossAssetStateProcess` (`Exact` & `Euler` & `HW` & `CIR++`) | `cross_asset_state_process::CrossAssetStateProcess` |

### Pricing Engines, Calibration, Simulation & XVA

| ORE C++ | `rustingale_ore` |
|---|---|
| `AnalyticLgmSwaptionEngine` | `pricing_engines::analytic_lgm_swaption_engine::{AnalyticLgmSwaptionEngine, FloatSpreadMapping}` |
| `AnalyticCcLgmFxOptionEngine` | `pricing_engines::analytic_cc_lgm_fx_option_engine::AnalyticCcLgmFxOptionEngine` |
| `AnalyticXAssetLgmEquityOptionEngine` | `pricing_engines::analytic_xasset_lgm_eq_option_engine::AnalyticXAssetLgmEquityOptionEngine` |
| `FxEqOptionHelper` | `pricing_engines::fx_eq_option_helper::{FxEqOptionHelper, FxOptionPricer}` |
| `ore::data::DateGrid` | `simulation::date_grid::{DateGrid, parse_period}` |
| `LgmImpliedYtsFwdFwdCorrected` / `CrossAssetModelScenarioGenerator` | `simulation::scenario_generator::{CrossAssetModelScenarioGenerator, SequenceType, DynamicYieldTermStructure, ScenarioPath, ScenarioStep, lgm_implied_discount_fwd_fwd, build_lgm_simulated_discount_curve}` |
| `ore::analytics::NPVCube` | `xva::npv_cube::NpvCube` |
| `ore::analytics::ExposureCalculator` | `xva::exposure::{ExposureCalculator, ExposureProfile, ExposureRow, XvaValuation, compute_cva_dva}` |
| `ore::analytics::ReturnConfiguration` | `market_risk::risk_factor::{ReturnConfiguration, ReturnSpec, ReturnType, RiskClass, RiskFactorKey, RiskFactorKeyType}` |
| `ore::analytics::HistoricalScenarioLoader` / `HistoricalScenarioGenerator` | `market_risk::historical_scenario::{HistoricalScenarioLoader, HistoricalScenarioGenerator, HistoricalScenarioWindow, MarketScenario}` |
| `ore::analytics::HistoricalSimulationVarCalculator` | `market_risk::historical_var::{HistoricalSimulationVarCalculator, HistoricalPnlMode, HistoricalVarReport, RiskClassVarSummary, RiskFactorAttribution}` |

## Preserved ORE Numerical Conventions

1. **Grid vs Curve Day Counters**: `DateGrid` computes simulation times with `ActualActual::ISDA`, while simulated `LogLinear` discount curves (`build_lgm_simulated_discount_curve`) evaluate unadjusted `NullCalendar` tenor pillars under `Actual365Fixed` matching `YieldCurveConfig::zeroDayCounter_`.
2. **Discount Factor Floor**: Simulated curve discount factors clamp to `DISCOUNT_FLOOR = 1e-5`, matching `CrossAssetModelScenarioGenerator::next()`.
3. **Swap Settlement Flows**: `DiscountingSwapEngine` uses explicit `sim_date` and `.with_include_settlement_date_flows(true)` to match ORE swap NPVs at valuation/grid dates.
4. **Exposure Quantile & Basel Metrics**: `ExposureCalculator` computes PFE using ORE's index quantile (`quantile * (n - 1)` linear interpolation or floor matching ORE `ExposureCalculator`), undiscounted `BaselEE = EPE(t) / P(0, t)`, `BaselEEE(t) = max_{s <= t} BaselEE(s)`, and 1Y time-weighted `BaselEPE` / `BaselEEPE`.
5. **Step-Cached State Process**: `CrossAssetModelScenarioGenerator::new` invokes `reset_cache(steps)` on `CrossAssetStateProcess`, cutting `Example_1` runtime from ~21.3s to ~1.3s in `--release`.

## Test Mapping

| Rust Integration Test | ORE Reference / Coverage |
|---|---|
| `tests/parametrizations.rs` | `QuantExt/test/crossassetmodelparametrizations.cpp` (LGM1F & FXBS parametrizations, invariants, helpers) |
| `tests/cross_asset_model.rs` | `QuantExt/test/crossassetmodel.cpp` (`testLgm5fMoments`, `testCcyLgm3fForeignPayouts`, Exact vs Euler IR-FX) |
| `tests/calibration.rs` | `QuantExt/test/crossassetmodel.cpp` (`testLgm5fFxCalibration`, `testLgm5fFullCalibration`) |
| `tests/multi_asset_models.rs` | `QuantExt/test/hwpiecewiseparametrization.cpp`, `commodityschwartzmodel.cpp`, `crcirpp.cpp`, `crossassetmodel.cpp` (HW, EQ + engine/cal, INF DK & JY, CR LGM1F/CIR++/CrState, COM Schwartz, unified all-7-asset Exact vs Euler) |
| `tests/correlation_recovery.rs` | `QuantExt/test/crossassetmodel.cpp` (`testCorrelationRecovery`, `testIrFxCrCorrelationRecovery`, `testIrFxInfCrCorrelationRecovery`, `testIrFxInfCrEqCorrelationRecovery`) |
| `tests/lgm31f_and_invariances.rs` | `QuantExt/test/crossassetmodel2.cpp` (`testLgm31fPositiveCovariance`, `testLgm31fMoments`, `testLgm31fMartingaleProperty`), `crossassetmodel.cpp` (`testLgmMcWithShift`, `testCcyLgm3fForeignPayouts`, `testLgm1fCalibration`), `crossassetmodelvega.cpp` (`testLgmCalibrationVegaBump`), `crossassetmodelpricing.cpp` (`testLgmCalibrationPricing`) |
| `tests/example_1_exposure.rs` & `examples/ore_exposure_simulation.rs` | ORE `Examples/Legacy/Example_1` (`Swap_20y`, 5-ccy IR + 4 FX calibration, 1,000 SobolBrownianBridge paths) |
| `tests/historical_sim_var.rs` & `examples/ore_historical_var.rs` | ORE `Examples/MarketRisk/Input/HistSimVar` (715 rolling 10D windows, `XCCY_Swap_EUR_USD` + `FXFWD_EURUSD_10Y`, Clean/Dirty P&L, IR/FX risk-class & factor attribution) |

## Observed `Example_1` Verification Results

Running `cargo run --release -p rustingale-ore --example ore_exposure_simulation` (1,000 Sobol-Brownian-Bridge samples, seed `42`, `JoeKuoD7`, `Ordering::Steps`):

- **t0 NPV**: `597.9617 EUR` vs ORE C++ `597.9564 EUR`
- **Elapsed**: `1.279s` (calibration + 1,000 × 81-date simulation + exposure aggregation)
- **Scalar 1Y Basel Summary**: `BaselEPE = 261844.80`, `BaselEEPE = 261844.80`

| Date | Time | ORE EPE | Rust EPE | ORE PFE | Rust PFE |
|---|---|---|---|---|---|
| 2016-02-05 (`t0`) | 0.000000 | 598 | 598 | 598 | 598 |
| 2016-05-06 (`3M`) | 0.248634 | 162395 | 155061 | 687597 | 664283 |
| 2016-08-05 (`6M`) | 0.497268 | 223660 | 217084 | 947969 | 892282 |
| 2017-02-06 (`1Y`) | 1.003002 | 366189 | 343997 | 1501715 | 1438543 |
| 2018-02-05 (`2Y`) | 2.000262 | 457523 | 456641 | 1890320 | 1838129 |
| 2021-02-05 (`5Y`) | 5.000262 | 579645 | 574557 | 2726487 | 2530890 |
| 2026-02-05 (`10Y`) | 10.000262 | 525417 | 514308 | 2684865 | 2620882 |
| 2031-02-05 (`15Y`) | 15.000262 | 326804 | 340170 | 1840321 | 1947520 |
| 2036-02-05 (`20Y`) | 20.000000 | 72629 | 74577 | 306503 | 319140 |
| 2036-05-06 (`20Y3M`) | 20.248634 | 0 | 0 | 0 | 0 |
