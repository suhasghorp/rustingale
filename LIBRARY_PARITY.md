# Where each QuantLib header is

Written by `tools/library-parity/parity.py`; don't edit it. The notes on what
is missing or has another form are in `tools/library-parity/notes.toml`, and the
stages are those of `PORT_COMPLETION_PLAN.md`.

Every header of QuantLib 1.44's `ql/`, except `ql/legacy/`, has a line. A class
counts as ported when the port defines it or documents what replaces it. That
says little about its methods, which were compared by name once, when this file
was started, and nothing about its tests, which are in `TEST_PARITY.md`.

| | Headers | C++ lines |
|---|---:|---:|
| Ported | 1262 | 422,510 |
| Ported in part | 1 | 209 |
| Not ported | 16 | 3,013 |
| Not needed in Rust | 27 | 3,403 |
| Deprecated and empty | 20 | 587 |
| Total | 1326 | 429,722 |

| Stage | Headers to port | to complete | C++ lines of the former |
|---|---:|---:|---:|
| 8 | 16 | 1 | 3,013 |

## `ql`

| Header | Ported | Where |
|---|---|---|
| `any.hpp` | ported | `std::any` |
| `auto_link.hpp` | not needed | build configuration |
| `cashflow.hpp` | ported | `cashflows/cashflow.rs`; `earlier_than`: cash flows are sorted by `date()` |
| `compounding.hpp` | ported | `core/compounding.rs` |
| `config.ansi.hpp` | not needed | build configuration |
| `config.mingw.hpp` | not needed | build configuration |
| `config.msvc.hpp` | not needed | build configuration |
| `config.sun.hpp` | not needed | build configuration |
| `currency.hpp` | ported | `currencies/currency.rs` |
| `default.hpp` | ported | `instruments/credit_default_swap.rs` |
| `discretizedasset.hpp` | ported | `methods/lattices/lattice.rs` |
| `errors.hpp` | ported | `QlError` |
| `event.hpp` | ported | `time/event.rs` |
| `exchangerate.hpp` | ported | `currencies/exchangerate.rs` |
| `exercise.hpp` | ported | `time/exercise.rs`, `methods/montecarlo/mod.rs` |
| `functional.hpp` | – | deprecated: empty, or includes another header |
| `grid.hpp` | – | deprecated: empty, or includes another header |
| `handle.hpp` | ported | `Arc`; nothing is relinked |
| `index.hpp` | ported | `indexes/index.rs` |
| `instrument.hpp` | ported | `instruments/instrument.rs` |
| `interestrate.hpp` | ported | `time/interestrate.rs` |
| `mathconstants.hpp` | ported | `std::f64::consts` |
| `money.hpp` | ported | `currencies/money.rs` |
| `numericalmethod.hpp` | ported | `methods/lattices/lattice.rs` |
| `option.hpp` | ported | `termstructures/quotes.rs`, `engines/swaption/basket_generation.rs`, `instruments/option_results.rs` |
| `optional.hpp` | ported | `cashflows/cap_floored_coupon.rs` |
| `payoff.hpp` | ported | `core/payoff.rs` |
| `position.hpp` | ported | `core/position.rs` |
| `prices.hpp` | ported | `core/prices.rs` |
| `pricingengine.hpp` | ported | `instruments/pricing_engine.rs`; `GenericEngine`: `PricingEngine<I>` |
| `qldefines.hpp` | not needed | build configuration |
| `quote.hpp` | ported | `core/quote.rs`; `handleFromVariant`: constructors take a quote or a number |
| `rebatedexercise.hpp` | ported | `time/exercise.rs` |
| `settings.hpp` | ported | the evaluation date and the other settings are arguments |
| `shared_ptr.hpp` | not needed | `Arc` |
| `stochasticprocess.hpp` | ported | `methods/stochastic_process.rs` |
| `termstructure.hpp` | ported | `termstructures/termstructure.rs` |
| `timegrid.hpp` | ported | `time/timegrid.rs` |
| `timeseries.hpp` | ported | `time/timeseries.rs` |
| `tuple.hpp` | – | deprecated: empty, or includes another header |
| `types.hpp` | ported | `core/types.rs` |
| `userconfig.hpp` | not needed | build configuration |
| `version.hpp` | not needed | `CARGO_PKG_VERSION` |
| `volatilitymodel.hpp` | ported | `models/volatility/mod.rs` |

## `ql/cashflows`

| Header | Ported | Where |
|---|---|---|
| `averagebmacoupon.hpp` | ported | `cashflows/average_bma_coupon.rs` |
| `blackovernightindexedcouponpricer.hpp` | ported | `cashflows/overnight_indexed_coupon.rs` |
| `capflooredcoupon.hpp` | ported | `cashflows/cap_floored_coupon.rs` |
| `capflooredinflationcoupon.hpp` | ported | `cashflows/yoy_inflation_coupon.rs` |
| `cashflows.hpp` | ported | `cashflows/cashflows.rs` |
| `cashflowvectors.hpp` | ported | `cashflows/digital_coupon.rs`, `experimental/swaptions/irregular_swap.rs` |
| `cmscoupon.hpp` | ported | `cashflows/cms_coupon.rs` |
| `conundrumpricer.hpp` | ported | `cashflows/cms_coupon.rs`; `VanillaOptionPricer`, `MarketQuotedOptionPricer`, `HaganPricer`: inside `AnalyticHaganPricer` and `NumericHaganPricer` |
| `coupon.hpp` | ported | `cashflows/coupon.rs`; `coupon_cast`: `CashFlow::as_coupon` |
| `couponpricer.hpp` | ported | `cashflows/floating_rate_coupon.rs`, `cashflows/ibor_coupon.rs`, `cashflows/cms_coupon.rs` |
| `cpicoupon.hpp` | ported | `cashflows/cpi_coupon.rs` |
| `cpicouponpricer.hpp` | ported | `cashflows/cpi_coupon.rs` |
| `digitalcmscoupon.hpp` | ported | `cashflows/digital_coupon.rs` |
| `digitalcoupon.hpp` | ported | `cashflows/digital_coupon.rs` |
| `digitaliborcoupon.hpp` | ported | `cashflows/digital_coupon.rs` |
| `dividend.hpp` | ported | `cashflows/dividend.rs` |
| `duration.hpp` | ported | `cashflows/cashflows.rs` |
| `equitycashflow.hpp` | ported | `cashflows/equity_cashflow.rs`, `cashflows/floating_rate_coupon.rs` |
| `fixedratecoupon.hpp` | ported | `cashflows/fixed_rate_coupon.rs` |
| `floatingratecoupon.hpp` | ported | `cashflows/floating_rate_coupon.rs` |
| `iborcoupon.hpp` | ported | `cashflows/ibor_coupon.rs` |
| `indexedcashflow.hpp` | ported | `cashflows/indexed_cashflow.rs` |
| `inflationcoupon.hpp` | ported | `cashflows/inflation_coupon.rs` |
| `inflationcouponpricer.hpp` | ported | `cashflows/yoy_inflation_coupon.rs`, `cashflows/inflation_coupon.rs`, `cashflows/floating_rate_coupon.rs` |
| `lineartsrpricer.hpp` | ported | `cashflows/cms_coupon.rs` |
| `multipleresetscoupon.hpp` | ported | `cashflows/multiple_resets_coupon.rs` |
| `overnightindexedcoupon.hpp` | ported | `cashflows/overnight_indexed_coupon.rs` |
| `overnightindexedcouponpricer.hpp` | ported | `cashflows/overnight_indexed_coupon.rs` |
| `rangeaccrual.hpp` | ported | `cashflows/range_accrual.rs` |
| `rateaveraging.hpp` | ported | `indexes/interest_rate_index.rs` |
| `replication.hpp` | ported | `cashflows/lib.rs`, `cashflows/replication.rs` |
| `simplecashflow.hpp` | ported | `cashflows/simple_cashflow.rs` |
| `stubiborcoupon.hpp` | ported | `cashflows/stub_ibor_coupon.rs` |
| `timebasket.hpp` | ported | `cashflows/time_basket.rs` |
| `yoyinflationcoupon.hpp` | ported | `cashflows/yoy_inflation_coupon.rs` |
| `zeroinflationcashflow.hpp` | ported | `cashflows/zero_inflation_cashflow.rs` |

## `ql/currencies`

| Header | Ported | Where |
|---|---|---|
| `africa.hpp` | ported | `currencies/africa.rs` |
| `america.hpp` | ported | `currencies/america.rs` |
| `asia.hpp` | ported | `currencies/asia.rs` |
| `crypto.hpp` | ported | `currencies/crypto.rs` |
| `europe.hpp` | ported | `currencies/europe.rs` |
| `exchangeratemanager.hpp` | ported | `currencies/exchangeratemanager.rs` |
| `oceania.hpp` | ported | `currencies/oceania.rs` |

## `ql/experimental/asian`

| Header | Ported | Where |
|---|---|---|
| `analytic_cont_geom_av_price_heston.hpp` | ported | `experimental/asian/analytic_continuous_geometric_average_price_heston.rs` |
| `analytic_discr_geom_av_price_heston.hpp` | ported | `engines/asian/analytic_discrete_geometric_average_price_heston.rs` |

## `ql/experimental/averageois`

| Header | Ported | Where |
|---|---|---|
| `arithmeticaverageois.hpp` | – | deprecated: empty, or includes another header |
| `arithmeticoisratehelper.hpp` | – | deprecated: empty, or includes another header |
| `makearithmeticaverageois.hpp` | – | deprecated: empty, or includes another header |

## `ql/experimental/barrieroption`

| Header | Ported | Where |
|---|---|---|
| `binomialdoublebarrierengine.hpp` | ported | `experimental/barrieroption/binomial_double_barrier_engine.rs` |
| `discretizeddoublebarrieroption.hpp` | ported | `experimental/barrieroption/binomial_double_barrier_engine.rs` |
| `mcdoublebarrierengine.hpp` | ported | `experimental/barrieroption/mc_double_barrier_engine.rs` |
| `perturbativebarrieroptionengine.hpp` | ported | `experimental/barrieroption/perturbative_engine.rs` |
| `quantodoublebarrieroption.hpp` | ported | `experimental/barrieroption/mod.rs` |
| `suowangdoublebarrierengine.hpp` | ported | `experimental/barrieroption/suo_wang_double_barrier_engine.rs` |
| `vannavolgabarrierengine.hpp` | ported | `experimental/barrieroption/vanna_volga_engines.rs` |
| `vannavolgadoublebarrierengine.hpp` | ported | `experimental/barrieroption/vanna_volga_engines.rs` |
| `vannavolgainterpolation.hpp` | ported | `experimental/barrieroption/vanna_volga.rs`, `experimental/barrieroption/mod.rs` |

## `ql/experimental/basismodels`

| Header | Ported | Where |
|---|---|---|
| `swaptioncfs.hpp` | ported | `experimental/basismodels/swaption_cash_flows.rs` |
| `tenoroptionletvts.hpp` | ported | `experimental/basismodels/tenor_optionlet_vol.rs` |
| `tenorswaptionvts.hpp` | ported | `experimental/basismodels/tenor_swaption_vol.rs` |

## `ql/experimental/callablebonds`

| Header | Ported | Where |
|---|---|---|
| `blackcallablebondengine.hpp` | ported | `experimental/callablebonds/black_callable_bond_engine.rs` |
| `callablebond.hpp` | ported | `experimental/callablebonds/callable_bond.rs` |
| `callablebondconstantvol.hpp` | ported | `experimental/callablebonds/volatility.rs` |
| `callablebondvolstructure.hpp` | ported | `experimental/callablebonds/volatility.rs` |
| `discretizedcallablefixedratebond.hpp` | ported | `DiscretizedCallableBond` |
| `treecallablebondengine.hpp` | ported | `experimental/callablebonds/tree_callable_bond_engine.rs` |

## `ql/experimental/catbonds`

| Header | Ported | Where |
|---|---|---|
| `catbond.hpp` | ported | `experimental/catbonds/cat_bond.rs` |
| `catrisk.hpp` | ported | `experimental/catbonds/cat_risk.rs` |
| `montecarlocatbondengine.hpp` | ported | `experimental/catbonds/monte_carlo_cat_bond_engine.rs` |
| `riskynotional.hpp` | ported | `experimental/catbonds/risky_notional.rs` |

## `ql/experimental/commodities`

| Header | Ported | Where |
|---|---|---|
| `commodity.hpp` | **no** | **stage 8**: `PricingError`, `Commodity` |
| `commoditycashflow.hpp` | **no** | **stage 8**: `CommodityCashFlow` |
| `commoditycurve.hpp` | **no** | **stage 8**: `CommodityCurve` |
| `commodityindex.hpp` | **no** | **stage 8**: `CommodityIndex` |
| `commoditypricinghelpers.hpp` | **no** | **stage 8**: `CommodityPricingHelper` |
| `commoditysettings.hpp` | **no** | **stage 8**: `CommoditySettings` |
| `commoditytype.hpp` | ported | `experimental/commodities/commodity_type.rs` |
| `commodityunitcost.hpp` | **no** | **stage 8**: `CommodityUnitCost` |
| `dateinterval.hpp` | **no** | **stage 8**: `DateInterval` |
| `energybasisswap.hpp` | **no** | **stage 8**: `EnergyBasisSwap` |
| `energycommodity.hpp` | **no** | **stage 8**: `EnergyDailyPosition`, `EnergyCommodity` |
| `energyfuture.hpp` | **no** | **stage 8**: `EnergyFuture` |
| `energyswap.hpp` | **no** | **stage 8**: `EnergySwap` |
| `energyvanillaswap.hpp` | **no** | **stage 8**: `EnergyVanillaSwap` |
| `exchangecontract.hpp` | **no** | **stage 8**: `ExchangeContract` |
| `paymentterm.hpp` | **no** | **stage 8**: `PaymentTerm` |
| `petroleumunitsofmeasure.hpp` | ported | `experimental/commodities/unit_of_measure.rs` |
| `pricingperiod.hpp` | **no** | **stage 8**: `PricingPeriod` |
| `quantity.hpp` | ported | `core/comparison.rs`, `experimental/commodities/quantity.rs` |
| `unitofmeasure.hpp` | in part | `experimental/commodities/unit_of_measure.rs`; **stage 8**: `LotUnitOfMeasure` |
| `unitofmeasureconversion.hpp` | ported | `experimental/commodities/unit_of_measure_conversion.rs` |
| `unitofmeasureconversionmanager.hpp` | ported | `experimental/commodities/unit_of_measure_conversion_manager.rs` |

## `ql/experimental/coupons`

| Header | Ported | Where |
|---|---|---|
| `cmsspreadcoupon.hpp` | ported | `cashflows/cms_spread/cms_spread_coupon.rs` |
| `digitalcmsspreadcoupon.hpp` | ported | `cashflows/cms_spread/digital_cms_spread_leg.rs`; `DigitalCmsSpreadCoupon`: `DigitalCoupon` on a `CmsSpreadCoupon` |
| `lognormalcmsspreadpricer.hpp` | ported | `cashflows/cms_spread/lognormal_cms_spread_pricer.rs` |
| `proxyibor.hpp` | ported | `IborIndex::with_proxy` |
| `quantocouponpricer.hpp` | ported | `BlackIborCouponPricer::with_quanto_adjustment` |
| `strippedcapflooredcoupon.hpp` | ported | `experimental/coupons/stripped_capped_floored_coupon.rs`; `StrippedCappedFlooredCouponLeg`: `strip_capped_floored_leg` |
| `swapspreadindex.hpp` | ported | `indexes/swap_spread_index.rs` |

## `ql/experimental/credit`

| Header | Ported | Where |
|---|---|---|
| `basecorrelationlossmodel.hpp` | ported | `experimental/credit/base_correlation.rs` |
| `basecorrelationstructure.hpp` | ported | `BaseCorrelationSurface`, from dates instead of tenors |
| `basket.hpp` | ported | `experimental/credit/basket.rs` |
| `binomiallossmodel.hpp` | ported | `experimental/credit/binomial_loss_model.rs` |
| `blackcdsoptionengine.hpp` | ported | `experimental/credit/black_cds_option_engine.rs` |
| `cdo.hpp` | ported | `SyntheticCdo` with `PoolLossModel`, `OneFactorCopulaPolicy` and `IntegralCdoEngine` |
| `cdsoption.hpp` | ported | `experimental/credit/cds_option.rs` |
| `constantlosslatentmodel.hpp` | ported | `experimental/credit/constant_loss_model.rs` |
| `correlationstructure.hpp` | ported | base class; `BaseCorrelationSurface` |
| `defaultevent.hpp` | ported | `experimental/credit/credit_event.rs`; `earlier_than`, `FailureToPayEvent`, `BankruptcyEvent`: `DefaultEvent` with a `CreditEventType` |
| `defaultlossmodel.hpp` | ported | `experimental/credit/basket.rs` |
| `defaultprobabilitykey.hpp` | ported | `DefaultKey` |
| `defaultprobabilitylatentmodel.hpp` | ported | `experimental/credit/constant_loss_model.rs` |
| `defaulttype.hpp` | ported | `experimental/credit/credit_event.rs`; `AtomicDefault`, `DefaultType`, `FailureToPay`: `CreditEventType` and `CoveredEvent` |
| `distribution.hpp` | ported | `LossDistribution`, with points instead of a histogram |
| `factorspreadedhazardratecurve.hpp` | ported | `experimental/credit/spreaded_hazard_rate_curves.rs` |
| `gaussianlhplossmodel.hpp` | ported | `experimental/credit/gaussian_lhp_loss_model.rs` |
| `homogeneouspooldef.hpp` | ported | `experimental/credit/pool_loss_model.rs` |
| `inhomogeneouspooldef.hpp` | ported | `experimental/credit/pool_loss_model.rs` |
| `integralcdoengine.hpp` | ported | `experimental/credit/cdo_engines.rs` |
| `integralntdengine.hpp` | ported | `experimental/credit/integral_ntd_engine.rs` |
| `interpolatedaffinehazardratecurve.hpp` | ported | `experimental/credit/affine_hazard_rate_curve.rs`; `AffineHazardRate`: `InterpolatedAffineHazardRateCurve::bootstrapped` |
| `issuer.hpp` | ported | `experimental/credit/credit_event.rs` |
| `loss.hpp` | ported | a pair of a time and an amount |
| `lossdistribution.hpp` | ported | `experimental/credit/loss_distribution.rs`; `LossDist`, `ProbabilityOfNEvents`, `ProbabilityOfAtLeastNEvents`, `BinomialProbabilityOfAtLeastNEvents`, `LossDistBinomial`, `LossDistMonteCarlo`: constructors of `LossDistribution`; `probability_of_n_events` and `probability_of_at_least_n_events` |
| `midpointcdoengine.hpp` | ported | `experimental/credit/cdo_engines.rs` |
| `nthtodefault.hpp` | ported | `experimental/credit/nth_to_default.rs` |
| `onefactoraffinesurvival.hpp` | ported | `experimental/credit/affine_hazard_rate_curve.rs` |
| `onefactorcopula.hpp` | ported | `OneFactorCopulaPolicy` |
| `onefactorgaussiancopula.hpp` | ported | `OneFactorCopulaPolicy` |
| `onefactorstudentcopula.hpp` | ported | `OneFactorCopulaPolicy` |
| `pool.hpp` | ported | `Basket` holds its names; `Issuer::exposure` |
| `randomdefaultlatentmodel.hpp` | ported | `experimental/credit/simulated_default_model.rs`; `RandomLM`, `simEvent`: `SimulatedDefaultModel` |
| `randomdefaultmodel.hpp` | ported | `SimulatedDefaultModel::default_times` |
| `randomlosslatentmodel.hpp` | ported | `SimulatedDefaultModel::with_random_recoveries` |
| `recoveryratemodel.hpp` | ported | recovery rates are arguments; `ConditionalLossModel` for the random ones |
| `recoveryratequote.hpp` | ported | `Seniority::conventional_recovery` |
| `recursivelossmodel.hpp` | ported | `experimental/credit/recursive_loss_model.rs` |
| `riskyassetswap.hpp` | ported | `experimental/credit/risky_asset_swap.rs` |
| `riskyassetswapoption.hpp` | ported | `experimental/credit/risky_asset_swap_option.rs` |
| `saddlepointlossmodel.hpp` | ported | `experimental/credit/saddle_point_loss_model.rs` |
| `spotlosslatentmodel.hpp` | ported | `SpotRecoveryModel` |
| `spreadedhazardratecurve.hpp` | ported | `experimental/credit/spreaded_hazard_rate_curves.rs` |
| `syntheticcdo.hpp` | ported | `experimental/credit/synthetic_cdo.rs` |

## `ql/experimental/exoticoptions`

| Header | Ported | Where |
|---|---|---|
| `continuousarithmeticasianvecerengine.hpp` | ported | `experimental/asian/continuous_arithmetic_vecer.rs` |
| `everestoption.hpp` | ported | `experimental/exoticoptions/everest_option.rs` |
| `himalayaoption.hpp` | ported | `experimental/exoticoptions/himalaya_option.rs` |
| `kirkspreadoptionengine.hpp` | – | deprecated: empty, or includes another header |
| `mceverestengine.hpp` | ported | `experimental/exoticoptions/mc_everest_engine.rs`; `MakeMCEverestEngine`: `with_` methods of the engine |
| `mchimalayaengine.hpp` | ported | `experimental/exoticoptions/mc_himalaya_engine.rs`; `MakeMCHimalayaEngine`: `with_` methods of the engine |
| `mcpagodaengine.hpp` | ported | `experimental/exoticoptions/mc_pagoda_engine.rs`; `MakeMCPagodaEngine`: `with_` methods of the engine |
| `pagodaoption.hpp` | ported | `experimental/exoticoptions/pagoda_option.rs` |
| `spreadoption.hpp` | – | deprecated: empty, or includes another header |

## `ql/experimental/finitedifferences`

| Header | Ported | Where |
|---|---|---|
| `dynprogvppintrinsicvalueengine.hpp` | ported | `experimental/finitedifferences/dyn_prog_vpp_intrinsic_value_engine.rs` |
| `fdextoujumpvanillaengine.hpp` | ported | `experimental/finitedifferences/fd_ext_ou_jump_vanilla_engine.rs` |
| `fdklugeextouspreadengine.hpp` | ported | `experimental/finitedifferences/fd_kluge_ext_ou_spread_engine.rs` |
| `fdmdupire1dop.hpp` | ported | `methods/finitedifferences/dupire_op.rs` |
| `fdmexpextouinnervaluecalculator.hpp` | ported | inner values are closures |
| `fdmextendedornsteinuhlenbeckop.hpp` | ported | `experimental/finitedifferences/extended_ornstein_uhlenbeck_op.rs` |
| `fdmextoujumpmodelinnervalue.hpp` | ported | inner values are closures |
| `fdmextoujumpop.hpp` | ported | `experimental/finitedifferences/ext_ou_jump_op.rs` |
| `fdmextoujumpsolver.hpp` | ported | `FdmNdimSolver` |
| `fdmklugeextouop.hpp` | ported | `experimental/finitedifferences/kluge_ext_ou_op.rs` |
| `fdmklugeextousolver.hpp` | ported | `FdmNdimSolver` |
| `fdmsimple2dextousolver.hpp` | ported | `FdmNdimSolver` |
| `fdmsimple3dextoujumpsolver.hpp` | ported | `FdmNdimSolver` |
| `fdmspreadpayoffinnervalue.hpp` | ported | inner values are closures |
| `fdmvppstartlimitstepcondition.hpp` | ported | `experimental/finitedifferences/vpp_step_condition.rs` |
| `fdmvppstepcondition.hpp` | ported | `experimental/finitedifferences/vpp_step_condition.rs`; `FdmVPPStepConditionParams`, `FdmVPPStepConditionMesher`: arguments of `FdmVppStepCondition` |
| `fdmvppstepconditionfactory.hpp` | ported | `FdmVppStepCondition` |
| `fdmzabrop.hpp` | ported | `methods/finitedifferences/zabr_op.rs` |
| `fdornsteinuhlenbeckvanillaengine.hpp` | ported | `experimental/finitedifferences/fd_ornstein_uhlenbeck_vanilla_engine.rs` |
| `fdsimpleextoujumpswingengine.hpp` | ported | `experimental/finitedifferences/fd_simple_ext_ou_jump_swing_engine.rs` |
| `fdsimpleextoustorageengine.hpp` | ported | `experimental/finitedifferences/fd_simple_ext_ou_storage_engine.rs` |
| `fdsimpleklugeextouvppengine.hpp` | ported | `experimental/finitedifferences/fd_simple_kluge_ext_ou_vpp_engine.rs` |
| `glued1dmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `vanillavppoption.hpp` | ported | `experimental/finitedifferences/vanilla_vpp_option.rs` |

## `ql/experimental/forward`

| Header | Ported | Where |
|---|---|---|
| `analytichestonforwardeuropeanengine.hpp` | ported | `experimental/forward/analytic_heston_forward_european_engine.rs` |

## `ql/experimental/fx`

| Header | Ported | Where |
|---|---|---|
| `blackdeltacalculator.hpp` | – | deprecated: empty, or includes another header |
| `deltavolquote.hpp` | – | deprecated: empty, or includes another header |
| `discountingmtmcrosscurrencybasisswapengine.hpp` | ported | `experimental/fx/discounting_mtm_engine.rs` |
| `fxresetcashflows.hpp` | ported | `experimental/fx/fx_reset.rs` |
| `mtmcrosscurrencybasisswap.hpp` | ported | `experimental/fx/mtm_cross_currency_basis_swap.rs` |

## `ql/experimental/inflation`

| Header | Ported | Where |
|---|---|---|
| `cpicapfloorengines.hpp` | ported | `experimental/inflation/cpi_cap_floor_engine.rs` |
| `cpicapfloortermpricesurface.hpp` | ported | `experimental/inflation/cpi_cap_floor_term_price_surface.rs` |
| `genericindexes.hpp` | ported | `indexes/inflation/mod.rs`, `indexes/region.rs` |
| `interpolatedyoyoptionletstripper.hpp` | ported | `termstructures/volatility/inflation_stripper.rs` |
| `kinterpolatedyoyoptionletvolatilitysurface.hpp` | ported | `termstructures/volatility/inflation_stripper.rs` |
| `piecewiseyoyoptionletvolatility.hpp` | ported | `termstructures/volatility/inflation_stripper.rs` |
| `polynomial2Dspline.hpp` | ported | `math/interpolations/polynomial2d.rs`, `models/equity/heston_expansion.rs` |
| `yoycapfloortermpricesurface.hpp` | ported | `termstructures/volatility/inflation_stripper.rs` |
| `yoyinflationoptionletvolatilitystructure2.hpp` | ported | `termstructures/volatility/inflation_stripper.rs` |
| `yoyoptionlethelpers.hpp` | ported | `experimental/inflation/yoy_optionlet_helper.rs` |
| `yoyoptionletstripper.hpp` | ported | `termstructures/volatility/inflation_stripper.rs` |

## `ql/experimental/lattices`

| Header | Ported | Where |
|---|---|---|
| `extendedbinomialtree.hpp` | ported | `methods/lattices/binomial_tree.rs`; `ExtendedBinomialTree`, `ExtendedEqualProbabilitiesBinomialTree`, `ExtendedEqualJumpsBinomialTree`: base classes; each tree implements `Tree` |

## `ql/experimental/math`

| Header | Ported | Where |
|---|---|---|
| `claytoncopularng.hpp` | ported | `math/copulas/clayton.rs` |
| `convolvedstudentt.hpp` | ported | `experimental/math/convolved_student_t.rs` |
| `farliegumbelmorgensterncopularng.hpp` | ported | `math/copulas/farliegumbelmorgenstern.rs` |
| `fireflyalgorithm.hpp` | ported | `math/optimization/firefly.rs` |
| `frankcopularng.hpp` | ported | `math/copulas/frank.rs` |
| `gaussiancopulapolicy.hpp` | ported | `experimental/math/copula.rs` |
| `gaussiannoncentralchisquaredpolynomial.hpp` | ported | `math/integrals/gaussian_noncentral_chisquared.rs` |
| `hybridsimulatedannealing.hpp` | ported | `math/optimization/hybrid_simulated_annealing.rs` |
| `hybridsimulatedannealingfunctors.hpp` | ported | `math/optimization/hybrid_simulated_annealing.rs` |
| `isotropicrandomwalk.hpp` | ported | `math/randomnumbers/isotropic_random_walk.rs` |
| `laplaceinterpolation.hpp` | ported | `math/interpolations/laplace.rs` |
| `latentmodel.hpp` | ported | `experimental/math/latent_model.rs`; `LMIntegration`, `IntegrationBase`: inside `LatentModel` |
| `levyflightdistribution.hpp` | ported | `math/distributions/levy_flight.rs` |
| `moorepenroseinverse.hpp` | ported | `math/matrix_utilities/moore_penrose.rs` |
| `multidimintegrator.hpp` | ported | `math/integrals/multidimensional.rs` |
| `multidimquadrature.hpp` | ported | `math/integrals/multidimensional.rs` |
| `particleswarmoptimization.hpp` | ported | `math/optimization/particle_swarm.rs` |
| `piecewisefunction.hpp` | ported | a macro; a method of the types that use it |
| `piecewiseintegral.hpp` | ported | `math/integrals/piecewise.rs` |
| `polarstudenttrng.hpp` | ported | `math/randomnumbers/polar_student_t.rs` |
| `tcopulapolicy.hpp` | ported | `experimental/math/copula.rs` |
| `zigguratrng.hpp` | ported | `math/randomnumbers/ziggurat.rs`, `math/randomnumbers/mod.rs` |

## `ql/experimental/mcbasket`

| Header | Ported | Where |
|---|---|---|
| `adaptedpathpayoff.hpp` | ported | `experimental/mcbasket/path_payoff.rs` |
| `longstaffschwartzmultipathpricer.hpp` | ported | `experimental/mcbasket/longstaff_schwartz_multi_path_pricer.rs` |
| `mcamericanpathengine.hpp` | ported | `experimental/mcbasket/mc_american_path_engine.rs`; `MakeMCAmericanPathEngine`: `with_` methods of the engine |
| `mclongstaffschwartzpathengine.hpp` | ported | part of `McAmericanPathEngine`, its only user |
| `mcpathbasketengine.hpp` | ported | `experimental/mcbasket/mc_path_basket_engine.rs`; `EuropeanPathMultiPathPricer`, `MakeMCPathBasketEngine`: `with_` methods of the engine; the pricer is inside it |
| `pathmultiassetoption.hpp` | ported | `experimental/mcbasket/path_multi_asset_option.rs` |
| `pathpayoff.hpp` | ported | `experimental/mcbasket/path_payoff.rs` |

## `ql/experimental/models`

| Header | Ported | Where |
|---|---|---|
| `normalclvmodel.hpp` | ported | `experimental/models/normal_clv_model.rs` |
| `squarerootclvmodel.hpp` | ported | `experimental/models/square_root_clv_model.rs` |

## `ql/experimental/processes`

| Header | Ported | Where |
|---|---|---|
| `extendedblackscholesprocess.hpp` | ported | `experimental/processes/extended_black_scholes.rs` |
| `extendedornsteinuhlenbeckprocess.hpp` | ported | `experimental/processes/extended_ornstein_uhlenbeck.rs` |
| `extouwithjumpsprocess.hpp` | ported | `experimental/processes/ext_ou_with_jumps.rs` |
| `gemanroncoroniprocess.hpp` | ported | `experimental/processes/geman_roncoroni.rs` |
| `klugeextouprocess.hpp` | ported | `experimental/processes/kluge_ext_ou.rs` |
| `vegastressedblackscholesprocess.hpp` | ported | `VegaStress::apply_to` |

## `ql/experimental/risk`

| Header | Ported | Where |
|---|---|---|
| `creditriskplus.hpp` | – | deprecated: empty, or includes another header |
| `sensitivityanalysis.hpp` | – | deprecated: empty, or includes another header |

## `ql/experimental/shortrate`

| Header | Ported | Where |
|---|---|---|
| `generalizedhullwhite.hpp` | ported | `math/interpolations/linear_flat.rs`, `experimental/shortrate/generalized_hull_white.rs`; `InterpolationParameter`: inside `GeneralizedHullWhite` |
| `generalizedornsteinuhlenbeckprocess.hpp` | ported | `experimental/shortrate/generalized_ornstein_uhlenbeck.rs` |

## `ql/experimental/swaptions`

| Header | Ported | Where |
|---|---|---|
| `haganirregularswaptionengine.hpp` | ported | `experimental/swaptions/hagan_irregular_swaption_engine.rs` |
| `irregularswap.hpp` | ported | `experimental/swaptions/irregular_swap.rs` |
| `irregularswaption.hpp` | ported | `experimental/swaptions/irregular_swaption.rs`; `IrregularSettlement`: `SettlementType` |

## `ql/experimental/termstructures`

| Header | Ported | Where |
|---|---|---|
| `basisswapratehelpers.hpp` | ported | `experimental/termstructures/basis_swap.rs` |
| `crosscurrencyratehelpers.hpp` | ported | `experimental/termstructures/cross_currency.rs`; `CrossCurrencySwapRateHelperBase`, `CrossCurrencyBasisSwapRateHelperBase`: base classes; `CrossCurrencyHelper` |
| `overnightindexedfundingratehelper.hpp` | ported | `experimental/termstructures/overnight_funding.rs` |

## `ql/experimental/variancegamma`

| Header | Ported | Where |
|---|---|---|
| `analyticvariancegammaengine.hpp` | ported | `experimental/variancegamma/analytic_variance_gamma_engine.rs` |
| `fftengine.hpp` | ported | `experimental/variancegamma/mod.rs` |
| `fftvanillaengine.hpp` | ported | `experimental/variancegamma/fft_engine.rs` |
| `fftvariancegammaengine.hpp` | ported | `experimental/variancegamma/fft_engine.rs` |
| `variancegammamodel.hpp` | ported | only wraps the process: C++ has no calibration for it |
| `variancegammaprocess.hpp` | ported | `experimental/variancegamma/variance_gamma_process.rs` |

## `ql/experimental/varianceoption`

| Header | Ported | Where |
|---|---|---|
| `integralhestonvarianceoptionengine.hpp` | ported | `experimental/varianceoption/integral_heston_variance_option_engine.rs` |
| `varianceoption.hpp` | ported | `experimental/varianceoption/variance_option.rs` |

## `ql/experimental/volatility`

| Header | Ported | Where |
|---|---|---|
| `abcdatmvolcurve.hpp` | ported | `experimental/volatility/abcd_atm_vol_curve.rs` |
| `blackatmvolcurve.hpp` | ported | `experimental/volatility/vol_surfaces.rs` |
| `blackvolsurface.hpp` | ported | `experimental/volatility/vol_surfaces.rs` |
| `equityfxvolsurface.hpp` | ported | `experimental/volatility/vol_surfaces.rs` |
| `extendedblackvariancecurve.hpp` | ported | `BlackVarianceCurve` on the values of the quotes |
| `extendedblackvariancesurface.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs` |
| `interestratevolsurface.hpp` | ported | `experimental/volatility/vol_surfaces.rs` |
| `noarbsabr.hpp` | ported | `math/interpolations/noarb_sabr.rs` |
| `noarbsabrinterpolatedsmilesection.hpp` | ported | `experimental/volatility/noarb_sabr.rs` |
| `noarbsabrinterpolation.hpp` | ported | `math/interpolations/noarb_sabr.rs` |
| `noarbsabrsmilesection.hpp` | ported | `math/interpolations/noarb_sabr.rs` |
| `noarbsabrswaptionvolatilitycube.hpp` | ported | `experimental/volatility/noarb_sabr.rs`, `termstructures/volatility/swaption/xabr_cube.rs` |
| `sabrvolsurface.hpp` | ported | `experimental/volatility/sabr_vol_surface.rs` |
| `sabrvoltermstructure.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs` |
| `sviinterpolatedsmilesection.hpp` | ported | `termstructures/volatility/smiles_svi_zabr.rs` |
| `sviinterpolation.hpp` | ported | `termstructures/volatility/smiles_svi_zabr.rs`; `Svi`: `SviInterpolation` |
| `svismilesection.hpp` | ported | `termstructures/volatility/smiles_svi_zabr.rs` |
| `volcube.hpp` | ported | `experimental/volatility/vol_cube.rs` |
| `zabr.hpp` | – | deprecated: empty, or includes another header |
| `zabrinterpolatedsmilesection.hpp` | – | deprecated: empty, or includes another header |
| `zabrinterpolation.hpp` | – | deprecated: empty, or includes another header |
| `zabrsmilesection.hpp` | – | deprecated: empty, or includes another header |

## `ql/indexes`

| Header | Ported | Where |
|---|---|---|
| `bmaindex.hpp` | ported | `indexes/bma_index.rs` |
| `equityindex.hpp` | ported | `indexes/equity_index.rs` |
| `iborindex.hpp` | ported | `indexes/ibor_index.rs` |
| `indexmanager.hpp` | ported | `indexes/fixing_history.rs` |
| `inflationindex.hpp` | ported | `indexes/inflation_index.rs` |
| `interestrateindex.hpp` | ported | `indexes/interest_rate_index.rs` |
| `region.hpp` | ported | `indexes/region.rs` |
| `swapindex.hpp` | ported | `indexes/swap_index.rs` |

## `ql/indexes/ibor`

| Header | Ported | Where |
|---|---|---|
| `aonia.hpp` | ported | `indexes/ibor/mod.rs` |
| `audlibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `bbsw.hpp` | ported | `indexes/ibor/mod.rs` |
| `bibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `bkbm.hpp` | ported | `indexes/ibor/mod.rs` |
| `cadlibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `cdi.hpp` | ported | `indexes/ibor_index.rs` |
| `cdor.hpp` | ported | `indexes/ibor/mod.rs` |
| `chflibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `corra.hpp` | ported | `indexes/ibor/mod.rs` |
| `custom.hpp` | ported | `indexes/ibor_index.rs` |
| `destr.hpp` | ported | `indexes/ibor/mod.rs` |
| `dkklibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `eonia.hpp` | ported | `indexes/ibor/mod.rs` |
| `estr.hpp` | ported | `indexes/ibor/mod.rs` |
| `euribor.hpp` | ported | `indexes/ibor/mod.rs` |
| `eurlibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `fedfunds.hpp` | ported | `indexes/ibor/mod.rs` |
| `gbplibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `jibar.hpp` | ported | `indexes/ibor/mod.rs` |
| `jpylibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `kofr.hpp` | ported | `indexes/ibor/mod.rs` |
| `libor.hpp` | ported | `indexes/ibor_index.rs` |
| `mosprime.hpp` | ported | `indexes/ibor/mod.rs` |
| `nibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `nzdlibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `nzocr.hpp` | ported | `indexes/ibor/mod.rs` |
| `pribor.hpp` | ported | `indexes/ibor/mod.rs` |
| `robor.hpp` | ported | `indexes/ibor/mod.rs` |
| `saron.hpp` | ported | `indexes/ibor/mod.rs` |
| `seklibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `shibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `shir.hpp` | ported | `indexes/ibor/mod.rs` |
| `sofr.hpp` | ported | `engines/ratehelpers/future.rs` |
| `sonia.hpp` | ported | `indexes/ibor/mod.rs` |
| `swestr.hpp` | ported | `indexes/ibor/mod.rs` |
| `thbfix.hpp` | ported | `indexes/ibor/mod.rs` |
| `tibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `tonar.hpp` | ported | `indexes/ibor/mod.rs` |
| `trlibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `usdlibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `wibor.hpp` | ported | `indexes/ibor/mod.rs` |
| `zaronia.hpp` | ported | `indexes/ibor/mod.rs` |
| `zibor.hpp` | ported | `indexes/ibor/mod.rs` |

## `ql/indexes/inflation`

| Header | Ported | Where |
|---|---|---|
| `aucpi.hpp` | ported | `indexes/inflation/mod.rs` |
| `euhicp.hpp` | ported | `indexes/inflation/mod.rs` |
| `frhicp.hpp` | ported | `indexes/inflation/mod.rs` |
| `ukhicp.hpp` | ported | `indexes/inflation/mod.rs` |
| `ukrpi.hpp` | ported | `indexes/inflation/mod.rs` |
| `uscpi.hpp` | ported | `indexes/inflation/mod.rs` |
| `zacpi.hpp` | ported | `indexes/inflation/mod.rs` |

## `ql/indexes/swap`

| Header | Ported | Where |
|---|---|---|
| `chfliborswap.hpp` | ported | `indexes/swap/mod.rs` |
| `euriborswap.hpp` | ported | `indexes/swap/mod.rs` |
| `eurliborswap.hpp` | ported | `indexes/swap/mod.rs` |
| `gbpliborswap.hpp` | ported | `indexes/swap/mod.rs` |
| `jpyliborswap.hpp` | ported | `indexes/swap/mod.rs` |
| `usdliborswap.hpp` | ported | `indexes/swap/mod.rs` |

## `ql/instruments`

| Header | Ported | Where |
|---|---|---|
| `asianoption.hpp` | ported | `instruments/asian_option.rs` |
| `assetswap.hpp` | ported | `instruments/asset_swap.rs` |
| `averagetype.hpp` | ported | `instruments/basket_option.rs` |
| `barrieroption.hpp` | ported | `instruments/barrier_option.rs` |
| `barriertype.hpp` | ported | `instruments/barrier_option.rs` |
| `basketoption.hpp` | ported | `instruments/basket_option.rs` |
| `bmaswap.hpp` | ported | `instruments/bma_swap.rs` |
| `bond.hpp` | ported | `instruments/bonds/bond.rs` |
| `bondforward.hpp` | ported | `instruments/bond_forward.rs` |
| `callabilityschedule.hpp` | ported | `instruments/bonds/convertible_bond.rs` |
| `capfloor.hpp` | ported | `instruments/cap_floor.rs` |
| `claim.hpp` | ported | `instruments/credit_default_swap.rs` |
| `cliquetoption.hpp` | ported | `instruments/cliquet_option.rs` |
| `complexchooseroption.hpp` | ported | `instruments/chooser_option.rs` |
| `compositeinstrument.hpp` | ported | `instruments/composite_instrument.rs` |
| `compoundoption.hpp` | ported | `instruments/compound_option.rs` |
| `constnotionalcrosscurrencybasisswap.hpp` | ported | `instruments/cross_currency_swap.rs` |
| `constnotionalcrosscurrencyfixedvsfloatingswap.hpp` | ported | `instruments/cross_currency_swap.rs` |
| `constnotionalcrosscurrencyswap.hpp` | ported | `instruments/cross_currency_swap.rs` |
| `cpicapfloor.hpp` | ported | `instruments/cpi_cap_floor.rs` |
| `cpiswap.hpp` | ported | `instruments/cpi_swap.rs` |
| `creditdefaultswap.hpp` | ported | `instruments/credit_default_swap.rs`, `time/schedule.rs` |
| `crosscurrencyswap.hpp` | ported | `instruments/cross_currency_swap.rs` |
| `dividendschedule.hpp` | ported | `engines/barrier/implied_volatility.rs` |
| `doublebarrieroption.hpp` | ported | `instruments/double_barrier_option.rs` |
| `doublebarriertype.hpp` | ported | `instruments/double_barrier_option.rs` |
| `equitytotalreturnswap.hpp` | ported | `instruments/equity_total_return_swap.rs` |
| `europeanoption.hpp` | ported | `instruments/vanilla_option.rs` |
| `fixedvsfloatingswap.hpp` | ported | `instruments/swap.rs` |
| `floatfloatswap.hpp` | ported | `instruments/float_float_swap.rs` |
| `floatfloatswaption.hpp` | ported | `instruments/exotic_swaption.rs` |
| `forward.hpp` | ported | `engines/black_scholes_calculator.rs`, `core/payoff.rs` |
| `forwardrateagreement.hpp` | ported | `instruments/forward_rate_agreement.rs` |
| `forwardvanillaoption.hpp` | ported | `instruments/forward_vanilla_option.rs` |
| `futures.hpp` | ported | `FuturesType` in `instruments/futures.rs` |
| `fxforward.hpp` | ported | `instruments/fx_forward.rs` |
| `holderextensibleoption.hpp` | ported | `instruments/holder_extensible_option.rs` |
| `impliedvolatility.hpp` | ported | `instruments/implied_volatility.rs` |
| `inflationcapfloor.hpp` | ported | `instruments/yoy_inflation_cap_floor.rs` |
| `lookbackoption.hpp` | ported | `instruments/lookback_option.rs` |
| `makecapfloor.hpp` | ported | `engines/capfloor/make_cap_floor.rs` |
| `makecds.hpp` | ported | `instruments/credit_default_swap.rs` |
| `makecms.hpp` | ported | `engines/swap/make_cms.rs` |
| `makemultipleresetsswap.hpp` | ported | `engines/swap/make_multiple_resets_swap.rs` |
| `makeois.hpp` | ported | `engines/swap/make_ois.rs` |
| `makeswaption.hpp` | ported | `engines/swaption/make_swaption.rs` |
| `makevanillaswap.hpp` | ported | `engines/swap/make_vanilla_swap.rs` |
| `makeyoyinflationcapfloor.hpp` | ported | `engines/capfloor/make_cap_floor.rs` |
| `margrabeoption.hpp` | ported | `instruments/margrabe_option.rs` |
| `multiassetoption.hpp` | ported | `instruments/basket_option.rs` |
| `multipleresetsswap.hpp` | ported | `instruments/multiple_resets_swap.rs` |
| `nonstandardswap.hpp` | ported | `instruments/nonstandard_swap.rs` |
| `nonstandardswaption.hpp` | ported | `instruments/exotic_swaption.rs` |
| `oneassetoption.hpp` | ported | `instruments/instrument.rs` |
| `overnightindexedswap.hpp` | ported | `instruments/overnight_indexed_swap.rs` |
| `overnightindexfuture.hpp` | ported | `instruments/overnight_index_future.rs` |
| `partialtimebarrieroption.hpp` | ported | `instruments/partial_time_barrier_option.rs` |
| `payoffs.hpp` | ported | `core/payoff.rs`, `instruments/margrabe_option.rs`, `instruments/lookback_option.rs`; `TypePayoff`: `StrikedTypePayoff::option_type` |
| `perpetualfutures.hpp` | ported | `instruments/perpetual_futures.rs` |
| `quantobarrieroption.hpp` | ported | `instruments/barrier_option.rs` |
| `quantoforwardvanillaoption.hpp` | ported | `instruments/quanto_option_results.rs` |
| `quantovanillaoption.hpp` | ported | `instruments/quanto_option_results.rs` |
| `simplechooseroption.hpp` | ported | `instruments/chooser_option.rs` |
| `simplifynotificationgraph.hpp` | not needed | nothing is notified |
| `softbarrieroption.hpp` | ported | `instruments/soft_barrier_option.rs` |
| `stickyratchet.hpp` | ported | `StickyRatchetPayoff` with `StickyRatchetBounds` |
| `stock.hpp` | ported | `instruments/stock.rs` |
| `swap.hpp` | ported | `instruments/swap.rs` |
| `swaption.hpp` | ported | `instruments/swaption.rs`; `Settlement`: `SettlementType` and `SettlementMethod` |
| `twoassetbarrieroption.hpp` | ported | `instruments/two_asset_barrier_option.rs` |
| `twoassetcorrelationoption.hpp` | ported | `instruments/two_asset_correlation_option.rs` |
| `vanillaoption.hpp` | ported | `instruments/vanilla_option.rs` |
| `vanillastorageoption.hpp` | ported | `instruments/storage_option.rs` |
| `vanillaswap.hpp` | ported | `instruments/swap.rs` |
| `vanillaswingoption.hpp` | ported | `instruments/swing_option.rs`, `core/payoff.rs` |
| `varianceswap.hpp` | ported | `instruments/variance_swap.rs` |
| `writerextensibleoption.hpp` | ported | `instruments/writer_extensible_option.rs` |
| `yearonyearinflationswap.hpp` | ported | `instruments/year_on_year_inflation_swap.rs` |
| `zerocouponinflationswap.hpp` | ported | `instruments/zero_coupon_inflation_swap.rs` |
| `zerocouponswap.hpp` | ported | `instruments/zero_coupon_swap.rs` |

## `ql/instruments/bonds`

| Header | Ported | Where |
|---|---|---|
| `amortizingcmsratebond.hpp` | ported | `instruments/bonds/amortizing_cms_rate_bond.rs` |
| `amortizingfixedratebond.hpp` | ported | `instruments/bonds/amortizing_fixed_rate_bond.rs` |
| `amortizingfloatingratebond.hpp` | ported | `instruments/bonds/amortizing_floating_rate_bond.rs` |
| `btp.hpp` | ported | `instruments/bonds/btp.rs`, `engines/bond/rendistato.rs` |
| `cmsratebond.hpp` | ported | `instruments/bonds/cms_rate_bond.rs` |
| `convertiblebonds.hpp` | ported | `instruments/bonds/convertible_bond.rs` |
| `cpibond.hpp` | ported | `instruments/bonds/cpi_bond.rs` |
| `fixedratebond.hpp` | ported | `instruments/bonds/fixed_rate_bond.rs` |
| `floatingratebond.hpp` | ported | `instruments/bonds/floating_rate_bond.rs` |
| `zerocouponbond.hpp` | ported | `instruments/bonds/zero_coupon_bond.rs` |

## `ql/math`

| Header | Ported | Where |
|---|---|---|
| `abcdmathfunction.hpp` | ported | `math/functions/abcd.rs` |
| `array.hpp` | ported | `math/array.rs`, `math/interpolations/mod.rs`, `engines/bond/rendistato.rs` |
| `autocovariance.hpp` | ported | `math/autocovariance.rs` |
| `bernsteinpolynomial.hpp` | ported | `math/functions/bernstein.rs` |
| `beta.hpp` | ported | `math/functions/beta.rs` |
| `bspline.hpp` | ported | `math/functions/bspline.rs` |
| `comparison.hpp` | ported | `core/comparison.rs`; `earlier_than`: sorting takes a key |
| `errorfunction.hpp` | ported | `math/error_function.rs` |
| `expm1.hpp` | ported | `math/functions/expm1.rs` |
| `factorial.hpp` | ported | `math/functions/factorial.rs` |
| `fastfouriertransform.hpp` | ported | `math/fft.rs` |
| `functional.hpp` | ported | `engines/basket/operator_splitting.rs` |
| `generallinearleastsquares.hpp` | ported | `math/linear_least_squares.rs` |
| `incompletegamma.hpp` | ported | `math/functions/incomplete_gamma.rs` |
| `interpolation.hpp` | ported | `math/interpolations/interpolation.rs` |
| `kernelfunctions.hpp` | ported | `math/functions/kernel_functions.rs` |
| `linearleastsquaresregression.hpp` | ported | `math/linear_least_squares.rs` |
| `matrix.hpp` | ported | `math/matrix.rs`, `engines/bond/rendistato.rs` |
| `modifiedbessel.hpp` | ported | `math/functions/modified_bessel.rs` |
| `pascaltriangle.hpp` | ported | `math/functions/pascal_triangle.rs` |
| `polynomialmathfunction.hpp` | ported | `math/functions/polynomial.rs` |
| `primenumbers.hpp` | ported | `math/functions/prime_numbers.rs` |
| `quadratic.hpp` | ported | `math/functions/quadratic.rs` |
| `richardsonextrapolation.hpp` | ported | `math/functions/richardson_extrapolation.rs` |
| `rounding.hpp` | ported | `core/rounding.rs` |
| `solver1d.hpp` | ported | `math/solvers1d/mod.rs` |
| `transformedgrid.hpp` | – | deprecated: empty, or includes another header |

## `ql/math/copulas`

| Header | Ported | Where |
|---|---|---|
| `alimikhailhaqcopula.hpp` | ported | `math/copulas/alimikhailhaq.rs` |
| `claytoncopula.hpp` | ported | `math/copulas/clayton.rs` |
| `farliegumbelmorgensterncopula.hpp` | ported | `math/copulas/farliegumbelmorgenstern.rs` |
| `frankcopula.hpp` | ported | `math/copulas/frank.rs` |
| `galamboscopula.hpp` | ported | `math/copulas/galambos.rs` |
| `gaussiancopula.hpp` | ported | `math/copulas/gaussian.rs` |
| `gumbelcopula.hpp` | ported | `math/copulas/gumbel.rs` |
| `huslerreisscopula.hpp` | ported | `math/copulas/huslerreiss.rs` |
| `independentcopula.hpp` | ported | `math/copulas/independent.rs` |
| `marshallolkincopula.hpp` | ported | `math/copulas/marshallolkin.rs` |
| `maxcopula.hpp` | ported | `math/copulas/max.rs` |
| `mincopula.hpp` | ported | `math/copulas/min.rs` |
| `plackettcopula.hpp` | ported | `math/copulas/plackett.rs` |

## `ql/math/distributions`

| Header | Ported | Where |
|---|---|---|
| `binomialdistribution.hpp` | ported | `math/distributions/binomial.rs` |
| `bivariatenormaldistribution.hpp` | ported | `math/distributions/bivariate_normal.rs` |
| `bivariatestudenttdistribution.hpp` | ported | `math/distributions/bivariate_student_t.rs` |
| `chisquaredistribution.hpp` | ported | `math/distributions/chi_square.rs` |
| `gammadistribution.hpp` | ported | `math/functions/gamma.rs` |
| `normaldistribution.hpp` | ported | `math/distributions/normal.rs` |
| `poissondistribution.hpp` | ported | `math/distributions/poisson.rs`, `math/randomnumbers/rng_traits.rs` |
| `studenttdistribution.hpp` | ported | `math/distributions/student_t.rs` |

## `ql/math/integrals`

| Header | Ported | Where |
|---|---|---|
| `discreteintegrals.hpp` | ported | `math/integrals/discrete.rs` |
| `exponentialintegrals.hpp` | ported | `math/integrals/exponential.rs` |
| `expsinhintegral.hpp` | ported | `math/integrals/exp_sinh.rs` |
| `filonintegral.hpp` | ported | `math/integrals/filon.rs` |
| `fourierintegration.hpp` | ported | `models/equity/analytic_pricers.rs` |
| `gaussianorthogonalpolynomial.hpp` | ported | `math/integrals/gaussian_orthogonal_polynomial.rs` |
| `gaussianquadratures.hpp` | ported | `math/integrals/gaussian_quadratures.rs` |
| `gausslaguerrecosinepolynomial.hpp` | ported | `math/integrals/gauss_laguerre_cosine.rs`; `GaussLaguerreTrigonometricBase`: base class |
| `gausslobattointegral.hpp` | ported | `math/integrals/gauss_lobatto.rs` |
| `integral.hpp` | ported | `math/integrals/integrator.rs` |
| `kronrodintegral.hpp` | ported | `math/integrals/kronrod.rs` |
| `momentbasedgaussianpolynomial.hpp` | ported | `math/integrals/moment_based.rs` |
| `segmentintegral.hpp` | ported | `math/integrals/segment.rs` |
| `simpsonintegral.hpp` | ported | `math/integrals/simpson.rs` |
| `tanhsinhintegral.hpp` | ported | `math/integrals/tanh_sinh.rs` |
| `trapezoidintegral.hpp` | ported | `math/integrals/trapezoid.rs` |
| `twodimensionalintegral.hpp` | ported | `math/integrals/two_dimensional.rs` |

## `ql/math/interpolations`

| Header | Ported | Where |
|---|---|---|
| `abcdinterpolation.hpp` | ported | `math/interpolations/abcd.rs` |
| `backwardflatinterpolation.hpp` | ported | `math/interpolations/backward_flat.rs` |
| `backwardflatlinearinterpolation.hpp` | ported | `math/interpolations/backward_flat_linear.rs` |
| `bicubicsplineinterpolation.hpp` | ported | `math/interpolations/bicubic.rs` |
| `bilinearinterpolation.hpp` | ported | `math/interpolations/bilinear.rs` |
| `chebyshevinterpolation.hpp` | ported | `math/interpolations/chebyshev.rs` |
| `convexmonotoneinterpolation.hpp` | ported | `math/interpolations/convex_monotone.rs` |
| `cubicinterpolation.hpp` | ported | `math/interpolations/cubic.rs` |
| `extrapolation.hpp` | ported | `math/interpolations/extrapolation.rs` |
| `flatextrapolation.hpp` | ported | `math/interpolations/flat_extrapolation.rs` |
| `flatextrapolation2d.hpp` | ported | `math/interpolations/flat_extrapolation2d.rs` |
| `forwardflatinterpolation.hpp` | ported | `math/interpolations/forward_flat.rs` |
| `interpolation2d.hpp` | ported | `math/interpolations/interpolation2d.rs` |
| `kernelinterpolation.hpp` | ported | `math/interpolations/kernel.rs` |
| `kernelinterpolation2d.hpp` | ported | `math/interpolations/kernel2d.rs` |
| `lagrangeinterpolation.hpp` | ported | `math/interpolations/lagrange.rs` |
| `linearinterpolation.hpp` | ported | `math/interpolations/linear.rs` |
| `loginterpolation.hpp` | ported | `math/interpolations/log.rs`; `DefaultLogCubic`, `DefaultLogMixedLinearCubic`: `Default` of the interpolators |
| `mixedinterpolation.hpp` | ported | `math/interpolations/mixed.rs` |
| `multicubicspline.hpp` | ported | `math/interpolations/multi_cubic_spline.rs` |
| `sabrinterpolation.hpp` | ported | `math/interpolations/sabr.rs` |
| `xabrinterpolation.hpp` | ported | `math/interpolations/xabr.rs` |
| `zabrinterpolation.hpp` | ported | `math/interpolations/zabr.rs` |

## `ql/math/matrixutilities`

| Header | Ported | Where |
|---|---|---|
| `basisincompleteordered.hpp` | ported | `math/matrix_utilities/basis_incomplete_ordered.rs` |
| `bicgstab.hpp` | ported | `math/matrix_utilities/bicgstab.rs` |
| `choleskydecomposition.hpp` | ported | `math/matrix_utilities/cholesky.rs` |
| `expm.hpp` | ported | `math/matrix_utilities/expm.rs` |
| `factorreduction.hpp` | ported | `math/matrix_utilities/factor_reduction.rs` |
| `getcovariance.hpp` | ported | `math/matrix_utilities/get_covariance.rs` |
| `gmres.hpp` | ported | `math/matrix_utilities/gmres.rs` |
| `householder.hpp` | ported | `math/matrix_utilities/householder.rs` |
| `pseudosqrt.hpp` | ported | `math/matrix_utilities/pseudo_sqrt.rs` |
| `qrdecomposition.hpp` | ported | `math/matrix_utilities/qr.rs` |
| `sparseilupreconditioner.hpp` | ported | `math/matrix_utilities/sparse_matrix.rs` |
| `sparsematrix.hpp` | ported | `math/matrix_utilities/sparse_matrix.rs` |
| `svd.hpp` | ported | `math/matrix_utilities/svd.rs` |
| `symmetricschurdecomposition.hpp` | ported | `math/matrix_utilities/symmetric_schur.rs` |
| `tapcorrelations.hpp` | ported | `math/matrix_utilities/tap_correlations.rs` |
| `tqreigendecomposition.hpp` | ported | `math/matrix_utilities/tqr_eigen.rs` |

## `ql/math/ode`

| Header | Ported | Where |
|---|---|---|
| `adaptiverungekutta.hpp` | ported | `math/ode.rs` |
| `fractionaladams.hpp` | ported | `math/ode.rs` |
| `fractionalkernelapproximation.hpp` | ported | `math/ode.rs` |

## `ql/math/optimization`

| Header | Ported | Where |
|---|---|---|
| `armijo.hpp` | ported | `math/optimization/armijo.rs` |
| `bfgs.hpp` | ported | `math/optimization/bfgs.rs` |
| `cmaes.hpp` | ported | `math/optimization/cmaes.rs` |
| `conjugategradient.hpp` | ported | `math/optimization/conjugate_gradient.rs` |
| `constraint.hpp` | ported | `math/optimization/constraint.rs` |
| `costfunction.hpp` | ported | `math/optimization/cost_function.rs` |
| `differentialevolution.hpp` | ported | `math/optimization/differential_evolution.rs` |
| `endcriteria.hpp` | ported | `math/optimization/end_criteria.rs` |
| `goldstein.hpp` | ported | `math/optimization/goldstein.rs` |
| `lbfgsb.hpp` | ported | `math/optimization/lbfgsb.rs` |
| `leastsquare.hpp` | ported | `math/optimization/least_square.rs` |
| `levenbergmarquardt.hpp` | ported | `math/optimization/levenberg_marquardt.rs` |
| `linesearch.hpp` | ported | `math/optimization/line_search.rs` |
| `linesearchbasedmethod.hpp` | ported | `math/optimization/line_search_based_method.rs` |
| `lmdif.hpp` | ported | `math/optimization/lmdif.rs`, `math/matrix_utilities/qr.rs` |
| `method.hpp` | ported | `math/optimization/method.rs` |
| `problem.hpp` | ported | `math/optimization/problem.rs` |
| `projectedconstraint.hpp` | ported | `math/optimization/projected_constraint.rs` |
| `projectedcostfunction.hpp` | ported | `math/optimization/projected_cost_function.rs` |
| `projection.hpp` | ported | `math/optimization/projection.rs` |
| `simplex.hpp` | ported | `math/optimization/simplex.rs` |
| `simulatedannealing.hpp` | ported | `math/optimization/simulated_annealing.rs` |
| `spherecylinder.hpp` | ported | `math/optimization/sphere_cylinder.rs` |
| `steepestdescent.hpp` | ported | `math/optimization/steepest_descent.rs` |

## `ql/math/randomnumbers`

| Header | Ported | Where |
|---|---|---|
| `boxmullergaussianrng.hpp` | ported | `math/randomnumbers/box_muller.rs` |
| `burley2020sobolrsg.hpp` | ported | `math/randomnumbers/burley2020_sobol.rs` |
| `centrallimitgaussianrng.hpp` | ported | `math/randomnumbers/central_limit.rs` |
| `faurersg.hpp` | ported | `math/randomnumbers/faure.rs` |
| `haltonrsg.hpp` | ported | `math/randomnumbers/halton.rs` |
| `inversecumulativerng.hpp` | ported | `math/randomnumbers/inverse_cumulative.rs` |
| `inversecumulativersg.hpp` | ported | `math/randomnumbers/inverse_cumulative.rs` |
| `knuthuniformrng.hpp` | ported | `math/randomnumbers/knuth.rs` |
| `latticersg.hpp` | ported | `math/randomnumbers/lattice.rs` |
| `latticerules.hpp` | ported | `math/randomnumbers/lattice.rs` |
| `lecuyeruniformrng.hpp` | ported | `math/randomnumbers/lecuyer.rs` |
| `mt19937uniformrng.hpp` | ported | `math/randomnumbers/mt19937.rs` |
| `primitivepolynomials.hpp` | ported | the table in `math/src/randomnumbers` |
| `randomizedlds.hpp` | ported | `math/randomnumbers/randomized_lds.rs` |
| `randomsequencegenerator.hpp` | ported | `math/randomnumbers/random_sequence_generator.rs` |
| `ranluxuniformrng.hpp` | ported | `math/randomnumbers/ranlux.rs` |
| `rngtraits.hpp` | ported | `math/randomnumbers/rng_traits.rs` |
| `seedgenerator.hpp` | ported | `math/randomnumbers/seed_generator.rs` |
| `sobolbrownianbridgersg.hpp` | ported | `math/randomnumbers/sobol_brownian_bridge.rs` |
| `sobolrsg.hpp` | ported | `math/randomnumbers/sobol.rs` |
| `stochasticcollocationinvcdf.hpp` | ported | `math/randomnumbers/stochastic_collocation.rs` |
| `xoshiro256starstaruniformrng.hpp` | ported | `math/randomnumbers/xoshiro256starstar.rs` |
| `zigguratgaussianrng.hpp` | ported | `math/randomnumbers/ziggurat_gaussian.rs` |

## `ql/math/solvers1d`

| Header | Ported | Where |
|---|---|---|
| `bisection.hpp` | ported | `math/solvers1d/bisection.rs` |
| `brent.hpp` | ported | `math/solvers1d/brent.rs` |
| `falseposition.hpp` | ported | `math/solvers1d/false_position.rs` |
| `finitedifferencenewtonsafe.hpp` | ported | `math/solvers1d/finite_difference_newton_safe.rs` |
| `halley.hpp` | ported | `math/solvers1d/halley.rs` |
| `newton.hpp` | ported | `math/solvers1d/newton.rs` |
| `newtonsafe.hpp` | ported | `math/solvers1d/newton_safe.rs` |
| `ridder.hpp` | ported | `math/solvers1d/ridder.rs` |
| `secant.hpp` | ported | `math/solvers1d/secant.rs` |

## `ql/math/statistics`

| Header | Ported | Where |
|---|---|---|
| `convergencestatistics.hpp` | ported | `math/statistics/convergence.rs` |
| `discrepancystatistics.hpp` | ported | `math/statistics/discrepancy.rs` |
| `gaussianstatistics.hpp` | ported | `math/statistics/gaussian.rs` |
| `generalstatistics.hpp` | ported | `math/statistics/general.rs` |
| `histogram.hpp` | ported | `math/statistics/histogram.rs` |
| `incrementalstatistics.hpp` | ported | `math/statistics/incremental.rs` |
| `riskstatistics.hpp` | ported | `math/statistics/risk.rs` |
| `sequencestatistics.hpp` | ported | `math/statistics/sequence.rs`; `DEFINE_SEQUENCE_STAT_CONST_METHOD_VOID`: a macro |
| `statistics.hpp` | ported | `math/statistics/mod.rs` |

## `ql/methods/finitedifferences`

| Header | Ported | Where |
|---|---|---|
| `boundarycondition.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs`, `math/interpolations/cubic.rs` |
| `bsmoperator.hpp` | – | deprecated: empty, or includes another header |
| `cranknicolson.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `dminus.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs` |
| `dplus.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs` |
| `dplusdminus.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs` |
| `dzero.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs` |
| `expliciteuler.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `finitedifferencemodel.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs` |
| `impliciteuler.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `mixedscheme.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs` |
| `operatortraits.hpp` | not needed | type parameters |
| `pde.hpp` | – | deprecated: empty, or includes another header |
| `pdebsm.hpp` | – | deprecated: empty, or includes another header |
| `stepcondition.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs` |
| `trbdf2.hpp` | ported | `TridiagonalTrBdf2` |
| `tridiagonaloperator.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs`, `engines/bond/rendistato.rs` |
| `zerocondition.hpp` | ported | `methods/finitedifferences/tridiagonal_operator.rs` |

## `ql/methods/finitedifferences/meshers`

| Header | Ported | Where |
|---|---|---|
| `concentrating1dmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `exponentialjump1dmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `fdm1dmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `fdmblackscholesmesher.hpp` | ported | `models/finitedifferences/black_scholes.rs` |
| `fdmblackscholesmultistrikemesher.hpp` | ported | `models/finitedifferences/black_scholes.rs` |
| `fdmcev1dmesher.hpp` | ported | `models/finitedifferences/cev.rs` |
| `fdmhestonvariancemesher.hpp` | ported | `models/finitedifferences/heston_variance_mesher.rs` |
| `fdmmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `fdmmeshercomposite.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `fdmsimpleprocess1dmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `predefined1dmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `uniform1dmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `uniformgridmesher.hpp` | ported | `methods/finitedifferences/meshers.rs` |

## `ql/methods/finitedifferences/operators`

| Header | Ported | Where |
|---|---|---|
| `fdm2dblackscholesop.hpp` | ported | `models/finitedifferences/black_scholes_2d.rs` |
| `fdmbatesop.hpp` | ported | `models/finitedifferences/bates.rs` |
| `fdmblackscholesfwdop.hpp` | ported | `models/finitedifferences/black_scholes_fwd_op.rs` |
| `fdmblackscholesop.hpp` | ported | `models/finitedifferences/black_scholes.rs` |
| `fdmcevop.hpp` | ported | `models/finitedifferences/cev.rs` |
| `fdmcirop.hpp` | ported | `models/finitedifferences/cir.rs`; `FdmCIREquityPart`, `FdmCIRRatesPart`, `FdmCIRMixedPart`: inside `FdmCirOp` |
| `fdmg2op.hpp` | ported | `models/finitedifferences/g2_op.rs` |
| `fdmhestonfwdop.hpp` | ported | `models/equity/fdm_slv_ops.rs` |
| `fdmhestonhullwhiteop.hpp` | ported | `models/finitedifferences/heston_hull_white_op.rs` |
| `fdmhestonop.hpp` | ported | `models/finitedifferences/heston_op.rs` |
| `fdmhullwhiteop.hpp` | ported | `models/finitedifferences/hull_white_op.rs` |
| `fdmlinearop.hpp` | ported | `methods/finitedifferences/operators.rs` |
| `fdmlinearopcomposite.hpp` | ported | `methods/finitedifferences/operators.rs` |
| `fdmlinearopiterator.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `fdmlinearoplayout.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `fdmlocalvolfwdop.hpp` | ported | `models/rnd/local_vol.rs` |
| `fdmornsteinuhlenbeckop.hpp` | ported | `models/finitedifferences/ornstein_uhlenbeck.rs` |
| `fdmsabrop.hpp` | ported | `models/finitedifferences/sabr.rs` |
| `fdmsquarerootfwdop.hpp` | ported | `models/equity/fdm_slv_ops.rs` |
| `fdmwienerop.hpp` | ported | `models/finitedifferences/wiener_op.rs` |
| `firstderivativeop.hpp` | ported | `methods/finitedifferences/operators.rs` |
| `modtriplebandlinearop.hpp` | ported | `lower_mut`, `diag_mut` and `upper_mut` of `TripleBandLinearOp` |
| `ninepointlinearop.hpp` | ported | `methods/finitedifferences/operators.rs` |
| `nthorderderivativeop.hpp` | ported | `methods/finitedifferences/operators.rs` |
| `numericaldifferentiation.hpp` | ported | `math/numerical_differentiation.rs` |
| `secondderivativeop.hpp` | ported | `methods/finitedifferences/operators.rs` |
| `secondordermixedderivativeop.hpp` | ported | `methods/finitedifferences/operators.rs` |
| `triplebandlinearop.hpp` | ported | `methods/finitedifferences/operators.rs` |

## `ql/methods/finitedifferences/schemes`

| Header | Ported | Where |
|---|---|---|
| `boundaryconditionschemehelper.hpp` | not needed | a loop over the conditions |
| `craigsneydscheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `cranknicolsonscheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `douglasscheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `expliciteulerscheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `hundsdorferscheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `impliciteulerscheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `methodoflinesscheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `modifiedcraigsneydscheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `trbdf2scheme.hpp` | ported | `methods/finitedifferences/schemes.rs` |

## `ql/methods/finitedifferences/solvers`

| Header | Ported | Where |
|---|---|---|
| `fdm1dimsolver.hpp` | ported | `methods/finitedifferences/solvers.rs` |
| `fdm2dblackscholessolver.hpp` | ported | `engines/basket/fd.rs` |
| `fdm2dimsolver.hpp` | ported | `methods/finitedifferences/solvers.rs` |
| `fdm3dimsolver.hpp` | ported | `methods/finitedifferences/solvers.rs` |
| `fdmbackwardsolver.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `fdmbatessolver.hpp` | ported | `models/finitedifferences/bates.rs` |
| `fdmblackscholessolver.hpp` | ported | `models/finitedifferences/black_scholes_solver.rs` |
| `fdmcirsolver.hpp` | ported | `models/finitedifferences/cir.rs` |
| `fdmg2solver.hpp` | ported | inside `FdG2SwaptionEngine` |
| `fdmhestonhullwhitesolver.hpp` | ported | `engines/vanilla/fd_heston_hull_white_vanilla_engine.rs` |
| `fdmhestonsolver.hpp` | ported | `models/finitedifferences/heston_solver.rs` |
| `fdmhullwhitesolver.hpp` | ported | inside `FdHullWhiteSwaptionEngine` |
| `fdmndimsolver.hpp` | ported | `methods/finitedifferences/solvers.rs` |
| `fdmsimple2dbssolver.hpp` | ported | `engines/asian/fd_black_scholes.rs` |
| `fdmsolverdesc.hpp` | ported | `methods/finitedifferences/solvers.rs` |

## `ql/methods/finitedifferences/stepconditions`

| Header | Ported | Where |
|---|---|---|
| `fdmamericanstepcondition.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `fdmarithmeticaveragecondition.hpp` | ported | `methods/finitedifferences/arithmetic_average_condition.rs` |
| `fdmbermudanstepcondition.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `fdmsimplestoragecondition.hpp` | ported | `methods/finitedifferences/simple_storage_condition.rs` |
| `fdmsimpleswingcondition.hpp` | ported | `methods/finitedifferences/simple_swing_condition.rs` |
| `fdmsnapshotcondition.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `fdmstepconditioncomposite.hpp` | ported | `methods/finitedifferences/schemes.rs` |

## `ql/methods/finitedifferences/utilities`

| Header | Ported | Where |
|---|---|---|
| `bsmrndcalculator.hpp` | ported | `models/rnd/bsm.rs` |
| `cevrndcalculator.hpp` | ported | `models/rnd/cev.rs` |
| `escroweddividendadjustment.hpp` | ported | `models/finitedifferences/escrowed_dividend.rs` |
| `fdmaffinemodelswapinnervalue.hpp` | ported | `engines/swaption/fd_swaption_engines.rs` |
| `fdmaffinemodeltermstructure.hpp` | ported | `engines/swaption/fd_swaption_engines.rs` |
| `fdmboundaryconditionset.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `fdmdirichletboundary.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `fdmdiscountdirichletboundary.hpp` | ported | `models/finitedifferences/cev.rs` |
| `fdmdividendhandler.hpp` | ported | `models/finitedifferences/dividend_handler.rs` |
| `fdmescrowedloginnervaluecalculator.hpp` | ported | `models/finitedifferences/escrowed_dividend.rs` |
| `fdmhestongreensfct.hpp` | ported | `models/equity/fdm_slv_ops.rs` |
| `fdmindicesonboundary.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `fdminnervaluecalculator.hpp` | ported | `methods/finitedifferences/schemes.rs`, `engines/basket/fd.rs` |
| `fdmmesherintegral.hpp` | ported | `methods/finitedifferences/meshers.rs` |
| `fdmquantohelper.hpp` | ported | `models/finitedifferences/quanto_helper.rs` |
| `fdmshoutloginnervaluecalculator.hpp` | ported | `models/finitedifferences/escrowed_dividend.rs` |
| `fdmtimedepdirichletboundary.hpp` | ported | `methods/finitedifferences/schemes.rs` |
| `gbsmrndcalculator.hpp` | ported | `models/rnd/bsm.rs` |
| `hestonrndcalculator.hpp` | ported | `models/rnd/heston.rs` |
| `localvolrndcalculator.hpp` | ported | `models/rnd/local_vol.rs` |
| `riskneutraldensitycalculator.hpp` | ported | `models/rnd/mod.rs` |
| `smilesectionrndcalculator.hpp` | ported | `models/rnd/smile_section.rs` |
| `squarerootprocessrndcalculator.hpp` | ported | `models/rnd/square_root.rs` |

## `ql/methods/lattices`

| Header | Ported | Where |
|---|---|---|
| `binomialtree.hpp` | ported | `methods/lattices/binomial_tree.rs`, `methods/lattices/mod.rs`; `EqualProbabilitiesBinomialTree`, `EqualJumpsBinomialTree`: base classes; each tree implements `Tree` |
| `bsmlattice.hpp` | ported | `methods/lattices/lattice.rs` |
| `lattice.hpp` | ported | `methods/lattices/lattice.rs` |
| `lattice1d.hpp` | not needed | curiously recurring template |
| `lattice2d.hpp` | ported | `methods/lattices/lattice.rs` |
| `tflattice.hpp` | ported | `engines/bond/binomial_convertible_engine.rs` |
| `tree.hpp` | ported | `methods/lattices/binomial_tree.rs` |
| `trinomialtree.hpp` | ported | `methods/lattices/trinomial_tree.rs` |

## `ql/methods/montecarlo`

| Header | Ported | Where |
|---|---|---|
| `brownianbridge.hpp` | ported | `math/brownian_bridge.rs` |
| `earlyexercisepathpricer.hpp` | ported | `methods/montecarlo/path.rs`; `EarlyExerciseTraits`: the type parameters of `EarlyExercisePathPricer` |
| `exercisestrategy.hpp` | ported | `models/marketmodels/callability.rs` |
| `genericlsregression.hpp` | ported | `methods/montecarlo/early_exercise.rs` |
| `longstaffschwartzpathpricer.hpp` | ported | `methods/montecarlo/lsm.rs` |
| `lsmbasissystem.hpp` | ported | `methods/montecarlo/lsm.rs` |
| `mctraits.hpp` | ported | the type parameters of `MonteCarloModel` |
| `montecarlomodel.hpp` | ported | `methods/montecarlo/path_generator.rs` |
| `multipath.hpp` | ported | `methods/montecarlo/path.rs` |
| `multipathgenerator.hpp` | ported | `methods/montecarlo/path_generator.rs` |
| `nodedata.hpp` | ported | `methods/montecarlo/early_exercise.rs` |
| `parametricexercise.hpp` | ported | `methods/montecarlo/early_exercise.rs` |
| `path.hpp` | ported | `methods/montecarlo/path.rs` |
| `pathgenerator.hpp` | ported | `methods/montecarlo/path_generator.rs` |
| `pathpricer.hpp` | ported | `methods/montecarlo/path.rs` |
| `sample.hpp` | ported | `experimental/math/factor_sampler.rs` |

## `ql/models`

| Header | Ported | Where |
|---|---|---|
| `calibrationhelper.hpp` | ported | `models/calibration/model.rs` |
| `model.hpp` | ported | `models/calibration/model.rs` |
| `parameter.hpp` | ported | `models/calibration/parameter.rs` |

## `ql/models/equity`

| Header | Ported | Where |
|---|---|---|
| `batesmodel.hpp` | ported | `models/equity/bates_model.rs` |
| `gjrgarchmodel.hpp` | ported | `models/equity/gjr_garch_model.rs` |
| `hestonmodel.hpp` | ported | `models/equity/heston_model.rs` |
| `hestonmodelhelper.hpp` | ported | `models/equity/heston_model_helper.rs` |
| `hestonslvfdmmodel.hpp` | ported | `models/equity/heston_slv_model.rs` |
| `hestonslvmcmodel.hpp` | ported | `models/equity/heston_slv_model.rs` |
| `piecewisetimedependenthestonmodel.hpp` | ported | `models/equity/heston_model.rs` |
| `roughhestonmodel.hpp` | ported | `models/equity/rough_heston_model.rs` |

## `ql/models/marketmodels`

| Header | Ported | Where |
|---|---|---|
| `accountingengine.hpp` | ported | `models/marketmodels/accounting_engine.rs` |
| `browniangenerator.hpp` | ported | `models/marketmodels/brownian_generator.rs` |
| `constrainedevolver.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `curvestate.hpp` | ported | `models/marketmodels/curve_state.rs` |
| `discounter.hpp` | ported | `models/marketmodels/accounting_engine.rs` |
| `evolutiondescription.hpp` | ported | `models/marketmodels/evolution_description.rs` |
| `evolver.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `forwardforwardmappings.hpp` | ported | `models/marketmodels/forward_forward_mappings.rs` |
| `historicalforwardratesanalysis.hpp` | ported | `engines/historical_forward_rates.rs` |
| `historicalratesanalysis.hpp` | ported | `models/marketmodels/historical_rates.rs` |
| `marketmodel.hpp` | ported | `models/marketmodels/market_model.rs`; `MarketModelFactory`: models are rebuilt with their constructors |
| `marketmodeldifferences.hpp` | ported | `models/marketmodels/model_differences.rs` |
| `multiproduct.hpp` | ported | `models/marketmodels/products.rs` |
| `pathwiseaccountingengine.hpp` | ported | `models/marketmodels/pathwise_accounting_engine.rs` |
| `pathwisediscounter.hpp` | ported | `models/marketmodels/pathwise_accounting_engine.rs` |
| `pathwisemultiproduct.hpp` | ported | `models/marketmodels/pathwise_products.rs` |
| `piecewiseconstantcorrelation.hpp` | ported | `models/marketmodels/correlations.rs` |
| `proxygreekengine.hpp` | ported | `models/marketmodels/proxy_greek_engine.rs` |
| `swapforwardmappings.hpp` | ported | `models/marketmodels/mod.rs` |
| `utilities.hpp` | ported | `models/marketmodels/utilities.rs` |

## `ql/models/marketmodels/browniangenerators`

| Header | Ported | Where |
|---|---|---|
| `mtbrowniangenerator.hpp` | ported | `models/marketmodels/brownian_generator.rs` |
| `sobolbrowniangenerator.hpp` | ported | `models/marketmodels/brownian_generator.rs` |

## `ql/models/marketmodels/callability`

| Header | Ported | Where |
|---|---|---|
| `bermudanswaptionexercisevalue.hpp` | ported | `models/marketmodels/callability.rs` |
| `collectnodedata.hpp` | ported | `models/marketmodels/callability.rs` |
| `exercisevalue.hpp` | ported | `models/marketmodels/callability.rs` |
| `lsstrategy.hpp` | ported | `models/marketmodels/callability.rs` |
| `marketmodelbasissystem.hpp` | ported | `models/marketmodels/callability.rs` |
| `marketmodelparametricexercise.hpp` | ported | `models/marketmodels/callability.rs` |
| `nodedataprovider.hpp` | ported | `models/marketmodels/callability.rs` |
| `nothingexercisevalue.hpp` | ported | `models/marketmodels/callability.rs` |
| `parametricexerciseadapter.hpp` | ported | `models/marketmodels/callability.rs` |
| `swapbasissystem.hpp` | ported | `models/marketmodels/callability.rs` |
| `swapforwardbasissystem.hpp` | ported | `models/marketmodels/callability.rs` |
| `swapratetrigger.hpp` | ported | `models/marketmodels/callability.rs` |
| `triggeredswapexercise.hpp` | ported | `models/marketmodels/callability.rs` |
| `upperboundengine.hpp` | ported | `models/marketmodels/upper_bound_engine.rs` |

## `ql/models/marketmodels/correlations`

| Header | Ported | Where |
|---|---|---|
| `cotswapfromfwdcorrelation.hpp` | ported | `models/marketmodels/correlations.rs` |
| `expcorrelations.hpp` | ported | `models/marketmodels/correlations.rs` |
| `timehomogeneousforwardcorrelation.hpp` | ported | `models/marketmodels/correlations.rs` |

## `ql/models/marketmodels/curvestates`

| Header | Ported | Where |
|---|---|---|
| `cmswapcurvestate.hpp` | ported | `models/marketmodels/curve_state.rs` |
| `coterminalswapcurvestate.hpp` | ported | `models/marketmodels/curve_state.rs` |
| `lmmcurvestate.hpp` | ported | `models/marketmodels/curve_state.rs` |

## `ql/models/marketmodels/driftcomputation`

| Header | Ported | Where |
|---|---|---|
| `cmsmmdriftcalculator.hpp` | ported | `models/marketmodels/drift_computation.rs` |
| `lmmdriftcalculator.hpp` | ported | `models/marketmodels/drift_computation.rs` |
| `lmmnormaldriftcalculator.hpp` | ported | `models/marketmodels/drift_computation.rs` |
| `smmdriftcalculator.hpp` | ported | `models/marketmodels/drift_computation.rs` |

## `ql/models/marketmodels/evolvers`

| Header | Ported | Where |
|---|---|---|
| `lognormalcmswapratepc.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `lognormalcotswapratepc.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `lognormalfwdrateballand.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `lognormalfwdrateeuler.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `lognormalfwdrateeulerconstrained.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `lognormalfwdrateiballand.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `lognormalfwdrateipc.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `lognormalfwdratepc.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `marketmodelvolprocess.hpp` | ported | `models/marketmodels/vol_process.rs` |
| `normalfwdratepc.hpp` | ported | `models/marketmodels/evolvers.rs` |
| `svddfwdratepc.hpp` | ported | `models/marketmodels/evolvers.rs` |

## `ql/models/marketmodels/evolvers/volprocesses`

| Header | Ported | Where |
|---|---|---|
| `squarerootandersen.hpp` | ported | `models/marketmodels/vol_process.rs` |

## `ql/models/marketmodels/models`

| Header | Ported | Where |
|---|---|---|
| `abcdvol.hpp` | ported | `models/marketmodels/abcd_vol.rs` |
| `alphafinder.hpp` | ported | `models/marketmodels/alpha_finder.rs` |
| `alphaform.hpp` | ported | `models/marketmodels/alpha_finder.rs` |
| `alphaformconcrete.hpp` | ported | `models/marketmodels/alpha_finder.rs` |
| `capletcoterminalalphacalibration.hpp` | ported | `models/marketmodels/caplet_calibration.rs` |
| `capletcoterminalmaxhomogeneity.hpp` | ported | `models/marketmodels/caplet_max_homogeneity.rs` |
| `capletcoterminalperiodic.hpp` | ported | `models/marketmodels/caplet_periodic.rs` |
| `capletcoterminalswaptioncalibration.hpp` | ported | `models/marketmodels/caplet_calibration.rs` |
| `cotswaptofwdadapter.hpp` | ported | `models/marketmodels/pseudo_root_facade.rs`; `CotSwapToFwdAdapterFactory`: models are rebuilt with their constructors |
| `ctsmmcapletcalibration.hpp` | ported | `models/marketmodels/caplet_calibration.rs` |
| `flatvol.hpp` | ported | `models/marketmodels/flat_vol.rs`; `FlatVolFactory`: models are rebuilt with their constructors |
| `fwdperiodadapter.hpp` | ported | `models/marketmodels/pseudo_root_facade.rs` |
| `fwdtocotswapadapter.hpp` | ported | `models/marketmodels/pseudo_root_facade.rs`; `FwdToCotSwapAdapterFactory`: models are rebuilt with their constructors |
| `piecewiseconstantabcdvariance.hpp` | ported | `models/marketmodels/piecewise_variance.rs` |
| `piecewiseconstantvariance.hpp` | ported | `models/marketmodels/piecewise_variance.rs` |
| `pseudorootfacade.hpp` | ported | `models/marketmodels/pseudo_root_facade.rs` |
| `volatilityinterpolationspecifier.hpp` | ported | `models/marketmodels/caplet_periodic.rs` |
| `volatilityinterpolationspecifierabcd.hpp` | ported | `models/marketmodels/caplet_periodic.rs` |

## `ql/models/marketmodels/pathwisegreeks`

| Header | Ported | Where |
|---|---|---|
| `bumpinstrumentjacobian.hpp` | ported | `models/marketmodels/vega_bumps.rs` |
| `ratepseudorootjacobian.hpp` | ported | `models/marketmodels/pathwise_greeks.rs` |
| `swaptionpseudojacobian.hpp` | ported | `models/marketmodels/pathwise_greeks.rs` |
| `vegabumpcluster.hpp` | ported | `models/marketmodels/vega_bumps.rs` |

## `ql/models/marketmodels/products`

| Header | Ported | Where |
|---|---|---|
| `compositeproduct.hpp` | ported | `models/marketmodels/products.rs` |
| `multiproductcomposite.hpp` | ported | `models/marketmodels/products.rs` |
| `multiproductmultistep.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multiproductonestep.hpp` | ported | `models/marketmodels/products.rs` |
| `singleproductcomposite.hpp` | ported | `models/marketmodels/products.rs` |

## `ql/models/marketmodels/products/multistep`

| Header | Ported | Where |
|---|---|---|
| `callspecifiedmultiproduct.hpp` | ported | `models/marketmodels/callable_products.rs` |
| `cashrebate.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `exerciseadapter.hpp` | ported | `models/marketmodels/callable_products.rs` |
| `multistepcoinitialswaps.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepcoterminalswaps.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepcoterminalswaptions.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepforwards.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepinversefloater.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepnothing.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepoptionlets.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multisteppathwisewrapper.hpp` | ported | `models/marketmodels/pathwise_products.rs` |
| `multistepperiodcapletswaptions.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepratchet.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepswap.hpp` | ported | `models/marketmodels/multistep_products.rs` |
| `multistepswaption.hpp` | ported | `models/marketmodels/products.rs` |
| `multisteptarn.hpp` | ported | `models/marketmodels/multistep_products.rs` |

## `ql/models/marketmodels/products/onestep`

| Header | Ported | Where |
|---|---|---|
| `onestepcoinitialswaps.hpp` | ported | `models/marketmodels/products.rs` |
| `onestepcoterminalswaps.hpp` | ported | `models/marketmodels/products.rs` |
| `onestepforwards.hpp` | ported | `models/marketmodels/products.rs` |
| `onestepoptionlets.hpp` | ported | `models/marketmodels/products.rs` |

## `ql/models/marketmodels/products/pathwise`

| Header | Ported | Where |
|---|---|---|
| `pathwiseproductcallspecified.hpp` | ported | `models/marketmodels/callable_products.rs` |
| `pathwiseproductcaplet.hpp` | ported | `models/marketmodels/pathwise_products.rs` |
| `pathwiseproductcashrebate.hpp` | ported | `models/marketmodels/pathwise_products.rs` |
| `pathwiseproductinversefloater.hpp` | ported | `models/marketmodels/pathwise_products.rs` |
| `pathwiseproductswap.hpp` | ported | `models/marketmodels/pathwise_products.rs` |
| `pathwiseproductswaption.hpp` | ported | `models/marketmodels/pathwise_products.rs` |

## `ql/models/shortrate`

| Header | Ported | Where |
|---|---|---|
| `onefactormodel.hpp` | ported | `models/shortrate/one_factor.rs` |
| `twofactormodel.hpp` | ported | `models/shortrate/two_factor.rs` |

## `ql/models/shortrate/calibrationhelpers`

| Header | Ported | Where |
|---|---|---|
| `caphelper.hpp` | ported | `models/shortrate/calibration_helpers.rs` |
| `swaptionhelper.hpp` | ported | `models/shortrate/swaption_helper.rs` |

## `ql/models/shortrate/onefactormodels`

| Header | Ported | Where |
|---|---|---|
| `blackkarasinski.hpp` | ported | `models/shortrate/black_karasinski.rs` |
| `coxingersollross.hpp` | ported | `models/shortrate/cir.rs` |
| `extendedcoxingersollross.hpp` | ported | `models/shortrate/cir.rs` |
| `gaussian1dmodel.hpp` | ported | `models/shortrate/gaussian1d.rs` |
| `gsr.hpp` | ported | `models/shortrate/gsr.rs` |
| `hullwhite.hpp` | ported | `models/shortrate/hull_white.rs` |
| `markovfunctional.hpp` | ported | `models/shortrate/markov_functional.rs` |
| `vasicek.hpp` | ported | `models/shortrate/vasicek.rs` |

## `ql/models/shortrate/twofactormodels`

| Header | Ported | Where |
|---|---|---|
| `g2.hpp` | ported | `models/shortrate/g2.rs` |

## `ql/models/volatility`

| Header | Ported | Where |
|---|---|---|
| `constantestimator.hpp` | ported | `models/volatility/estimators.rs` |
| `garch.hpp` | ported | `models/volatility/garch.rs` |
| `garmanklass.hpp` | ported | `models/volatility/estimators.rs` |
| `simplelocalestimator.hpp` | ported | `models/volatility/estimators.rs` |

## `ql/patterns`

| Header | Ported | Where |
|---|---|---|
| `curiouslyrecurring.hpp` | not needed | curiously recurring template |
| `lazyobject.hpp` | not needed | values are computed when asked for, not cached |
| `observable.hpp` | not needed | instruments and curves don't change, so nothing is notified |
| `singleton.hpp` | not needed | no global state |
| `visitor.hpp` | not needed | traits and enums |

## `ql/pricingengines`

| Header | Ported | Where |
|---|---|---|
| `americanpayoffatexpiry.hpp` | ported | `engines/american_payoff.rs` |
| `americanpayoffathit.hpp` | ported | `engines/american_payoff.rs` |
| `bacheliercalculator.hpp` | ported | `engines/bachelier_calculator.rs` |
| `blackcalculator.hpp` | ported | `engines/black_calculator.rs` |
| `blackdeltacalculator.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs`; `BlackDeltaPremiumAdjustedSolverClass`, `BlackDeltaPremiumAdjustedMaxStrikeClass`: closures inside `BlackDeltaCalculator` |
| `blackformula.hpp` | ported | `termstructures/black_formula.rs` |
| `blackscholescalculator.hpp` | ported | `engines/black_scholes_calculator.rs` |
| `genericmodelengine.hpp` | not needed | engines hold their model |
| `greeks.hpp` | ported | `engines/vanilla/binomial_engine.rs`; `defaultThetaPerDay`: `OptionResults::theta_per_day` |
| `latticeshortratemodelengine.hpp` | ported | each tree engine holds its model and grid |
| `mclongstaffschwartzengine.hpp` | ported | `engines/lsm.rs` |
| `mcsimulation.hpp` | ported | `engines/lib.rs` |

## `ql/pricingengines/asian`

| Header | Ported | Where |
|---|---|---|
| `analytic_cont_geom_av_price.hpp` | ported | `engines/asian/analytic_continuous_geometric_average_price.rs` |
| `analytic_discr_geom_av_price.hpp` | ported | `engines/asian/analytic_discrete_geometric_average_price.rs` |
| `analytic_discr_geom_av_strike.hpp` | ported | `engines/asian/analytic_discrete_geometric_average_strike.rs` |
| `choiasianengine.hpp` | ported | `engines/asian/choi.rs` |
| `continuousarithmeticasianlevyengine.hpp` | ported | `engines/asian/continuous_arithmetic_levy.rs` |
| `fdblackscholesasianengine.hpp` | ported | `engines/asian/fd_black_scholes.rs` |
| `mc_discr_arith_av_price.hpp` | ported | `engines/asian/mc_discrete.rs` |
| `mc_discr_arith_av_price_heston.hpp` | ported | `engines/asian/mc_discrete_heston.rs` |
| `mc_discr_arith_av_strike.hpp` | ported | `engines/asian/mc_discrete.rs` |
| `mc_discr_geom_av_price.hpp` | ported | `engines/asian/mc_discrete.rs` |
| `mc_discr_geom_av_price_heston.hpp` | ported | `engines/asian/mc_discrete_heston.rs` |
| `mcdiscreteasianenginebase.hpp` | ported | `engines/asian/mc_discrete.rs` |
| `turnbullwakemanasianengine.hpp` | ported | `engines/asian/turnbull_wakeman.rs` |

## `ql/pricingengines/barrier`

| Header | Ported | Where |
|---|---|---|
| `analyticbarrierengine.hpp` | ported | `engines/barrier/analytic_barrier_engine.rs` |
| `analyticbinarybarrierengine.hpp` | ported | `engines/barrier/analytic_binary_barrier_engine.rs` |
| `analyticdoublebarrierbinaryengine.hpp` | ported | `engines/barrier/analytic_double_barrier_binary_engine.rs` |
| `analyticdoublebarrierengine.hpp` | ported | `engines/barrier/analytic_double_barrier_engine.rs` |
| `analyticpartialtimebarrieroptionengine.hpp` | ported | `engines/barrier/analytic_partial_time_barrier_option_engine.rs` |
| `analyticsoftbarrierengine.hpp` | ported | `engines/barrier/analytic_soft_barrier_engine.rs` |
| `analytictwoassetbarrierengine.hpp` | ported | `engines/barrier/analytic_two_asset_barrier_engine.rs` |
| `binomialbarrierengine.hpp` | ported | `engines/barrier/binomial_barrier_engine.rs` |
| `discretizedbarrieroption.hpp` | ported | `engines/barrier/binomial_barrier_engine.rs` |
| `fdblackscholesbarrierengine.hpp` | ported | `engines/barrier/fd_black_scholes_barrier_engine.rs` |
| `fdblackscholesrebateengine.hpp` | ported | `engines/barrier/fd_black_scholes_barrier_engine.rs` |
| `fdhestonbarrierengine.hpp` | ported | `engines/barrier/fd_heston_barrier_engine.rs` |
| `fdhestondoublebarrierengine.hpp` | ported | `engines/barrier/fd_heston_double_barrier_engine.rs` |
| `fdhestonrebateengine.hpp` | ported | `engines/barrier/fd_heston_barrier_engine.rs` |
| `mcbarrierengine.hpp` | ported | `engines/barrier/mc_barrier_engine.rs` |

## `ql/pricingengines/basket`

| Header | Ported | Where |
|---|---|---|
| `bjerksundstenslandspreadengine.hpp` | ported | `engines/basket/spread.rs` |
| `choibasketengine.hpp` | ported | `engines/basket/choi.rs` |
| `denglizhoubasketengine.hpp` | ported | `engines/basket/deng_li_zhou.rs` |
| `fd2dblackscholesvanillaengine.hpp` | ported | `engines/basket/fd.rs` |
| `fdndimblackscholesvanillaengine.hpp` | ported | `engines/basket/fd.rs` |
| `gaussiancopulaspreadengine.hpp` | ported | `engines/basket/gaussian_copula.rs` |
| `kirkengine.hpp` | ported | `engines/basket/spread.rs` |
| `mcamericanbasketengine.hpp` | ported | `engines/basket/mc.rs` |
| `mceuropeanbasketengine.hpp` | ported | `engines/basket/mc.rs` |
| `operatorsplittingspreadengine.hpp` | ported | `engines/basket/operator_splitting.rs` |
| `pearsonspreadengine.hpp` | ported | `engines/basket/spread.rs` |
| `singlefactorbsmbasketengine.hpp` | ported | `engines/basket/single_factor.rs` |
| `spreadblackscholesvanillaengine.hpp` | ported | `engines/basket/spread.rs` |
| `stulzengine.hpp` | ported | `engines/basket/stulz.rs` |
| `vectorbsmprocessextractor.hpp` | ported | `engines/basket/extractor.rs` |

## `ql/pricingengines/bond`

| Header | Ported | Where |
|---|---|---|
| `binomialconvertibleengine.hpp` | ported | `engines/bond/binomial_convertible_engine.rs` |
| `bondfunctions.hpp` | ported | `instruments/bonds/bond_functions.rs` |
| `discountingbondengine.hpp` | ported | `engines/bond/discounting_bond_engine.rs` |
| `discretizedconvertible.hpp` | ported | `engines/bond/binomial_convertible_engine.rs` |
| `riskybondengine.hpp` | ported | `engines/bond/risky_bond_engine.rs` |

## `ql/pricingengines/capfloor`

| Header | Ported | Where |
|---|---|---|
| `analyticcapfloorengine.hpp` | ported | `engines/capfloor/pricer_engine.rs` |
| `bacheliercapfloorengine.hpp` | ported | `engines/capfloor/black_cap_floor_engine.rs` |
| `blackcapfloorengine.hpp` | ported | `engines/capfloor/black_cap_floor_engine.rs` |
| `discretizedcapfloor.hpp` | ported | `engines/capfloor/tree_cap_floor_engine.rs` |
| `gaussian1dcapfloorengine.hpp` | ported | `engines/capfloor/pricer_engine.rs` |
| `mchullwhiteengine.hpp` | ported | `engines/capfloor/mc_hull_white_cap_floor_engine.rs` |
| `treecapfloorengine.hpp` | ported | `engines/capfloor/tree_cap_floor_engine.rs` |

## `ql/pricingengines/cliquet`

| Header | Ported | Where |
|---|---|---|
| `analyticcliquetengine.hpp` | ported | `engines/cliquet/analytic_cliquet_engine.rs` |
| `analyticperformanceengine.hpp` | ported | `engines/cliquet/analytic_performance_engine.rs` |
| `mcperformanceengine.hpp` | ported | `engines/cliquet/mc_performance_engine.rs` |

## `ql/pricingengines/credit`

| Header | Ported | Where |
|---|---|---|
| `integralcdsengine.hpp` | ported | `engines/credit/integral.rs` |
| `isdacdsengine.hpp` | ported | `engines/credit/isda.rs` |
| `midpointcdsengine.hpp` | ported | `engines/credit/midpoint.rs` |

## `ql/pricingengines/exotic`

| Header | Ported | Where |
|---|---|---|
| `analyticamericanmargrabeengine.hpp` | ported | `engines/exotic/analytic_american_margrabe_engine.rs` |
| `analyticcomplexchooserengine.hpp` | ported | `engines/exotic/analytic_complex_chooser_engine.rs` |
| `analyticcompoundoptionengine.hpp` | ported | `engines/exotic/analytic_compound_option_engine.rs` |
| `analyticeuropeanmargrabeengine.hpp` | ported | `engines/exotic/analytic_european_margrabe_engine.rs` |
| `analyticholderextensibleoptionengine.hpp` | ported | `engines/exotic/analytic_holder_extensible_option_engine.rs` |
| `analyticsimplechooserengine.hpp` | ported | `engines/exotic/analytic_simple_chooser_engine.rs` |
| `analytictwoassetcorrelationengine.hpp` | ported | `engines/exotic/analytic_two_asset_correlation_engine.rs` |
| `analyticwriterextensibleoptionengine.hpp` | ported | `engines/exotic/analytic_writer_extensible_option_engine.rs` |

## `ql/pricingengines/forward`

| Header | Ported | Where |
|---|---|---|
| `discountingfxforwardengine.hpp` | ported | `engines/forward/discounting_fx_forward_engine.rs` |
| `forwardengine.hpp` | ported | `engines/forward/forward_engine.rs` |
| `forwardperformanceengine.hpp` | ported | `engines/forward/forward_engine.rs` |
| `mcforwardeuropeanbsengine.hpp` | ported | `engines/forward/mc_forward_engine.rs`; `MakeMCForwardEuropeanBSEngine`: `with_` methods of the engine |
| `mcforwardeuropeanhestonengine.hpp` | ported | `engines/forward/mc_forward_engine.rs`; `MakeMCForwardEuropeanHestonEngine`: `with_` methods of the engine |
| `mcforwardvanillaengine.hpp` | ported | `engines/forward/mc_forward_engine.rs` |
| `mcvarianceswapengine.hpp` | ported | `engines/forward/mc_variance_swap_engine.rs` |
| `replicatingvarianceswapengine.hpp` | ported | `engines/forward/replicating_variance_swap_engine.rs` |

## `ql/pricingengines/futures`

| Header | Ported | Where |
|---|---|---|
| `discountingperpetualfuturesengine.hpp` | ported | `engines/futures/discounting_perpetual_futures_engine.rs` |

## `ql/pricingengines/inflation`

| Header | Ported | Where |
|---|---|---|
| `inflationcapfloorengines.hpp` | ported | `engines/inflation/cap_floor.rs` |

## `ql/pricingengines/lookback`

| Header | Ported | Where |
|---|---|---|
| `analyticcontinuousfixedlookback.hpp` | ported | `engines/lookback/analytic_fixed.rs` |
| `analyticcontinuousfloatinglookback.hpp` | ported | `engines/lookback/analytic_floating.rs` |
| `analyticcontinuouspartialfixedlookback.hpp` | ported | `engines/lookback/analytic_partial_fixed.rs` |
| `analyticcontinuouspartialfloatinglookback.hpp` | ported | `engines/lookback/analytic_partial_floating.rs` |
| `mclookbackengine.hpp` | ported | `engines/lookback/mc_lookback_engine.rs` |

## `ql/pricingengines/quanto`

| Header | Ported | Where |
|---|---|---|
| `quantoengine.hpp` | ported | `engines/quanto/quanto_engine.rs` |

## `ql/pricingengines/swap`

| Header | Ported | Where |
|---|---|---|
| `cvaswapengine.hpp` | ported | `engines/swap/counterparty_adj_swap_engine.rs` |
| `discountingconstnotionalcrosscurrencyswapengine.hpp` | ported | `engines/swap/discounting_cross_currency_swap_engine.rs` |
| `discountingswapengine.hpp` | ported | `engines/swap/discounting_swap_engine.rs` |
| `discretizedswap.hpp` | ported | `models/shortrate/calibration_helpers.rs` |
| `treeswapengine.hpp` | ported | `models/shortrate/calibration_helpers.rs` |

## `ql/pricingengines/swaption`

| Header | Ported | Where |
|---|---|---|
| `basketgeneratingengine.hpp` | ported | `engines/swaption/basket_generation.rs` |
| `blackswaptionengine.hpp` | ported | `engines/swaption/mod.rs`, `engines/swaption/black_swaption_engine.rs` |
| `discretizedswaption.hpp` | ported | `engines/swaption/tree_swaption_engine.rs` |
| `fdg2swaptionengine.hpp` | ported | `engines/swaption/fd_swaption_engines.rs` |
| `fdhullwhiteswaptionengine.hpp` | ported | `engines/swaption/fd_swaption_engines.rs` |
| `g2swaptionengine.hpp` | ported | `engines/swaption/pricer_engine.rs` |
| `gaussian1dfloatfloatswaptionengine.hpp` | ported | `engines/swaption/gaussian1d_float_float_swaption_engine.rs` |
| `gaussian1djamshidianswaptionengine.hpp` | ported | `engines/swaption/pricer_engine.rs` |
| `gaussian1dnonstandardswaptionengine.hpp` | ported | `engines/swaption/gaussian1d_nonstandard_swaption_engine.rs` |
| `gaussian1dswaptionengine.hpp` | ported | `engines/swaption/pricer_engine.rs` |
| `jamshidianswaptionengine.hpp` | ported | `engines/swaption/pricer_engine.rs` |
| `treeswaptionengine.hpp` | ported | `engines/swaption/tree_swaption_engine.rs` |

## `ql/pricingengines/vanilla`

| Header | Ported | Where |
|---|---|---|
| `analyticbsmhullwhiteengine.hpp` | ported | `engines/vanilla/analytic_bsm_hull_white_engine.rs` |
| `analyticcevengine.hpp` | ported | `engines/vanilla/analytic_cev_engine.rs` |
| `analyticdigitalamericanengine.hpp` | ported | `engines/vanilla/analytic_digital_american_engine.rs` |
| `analyticdividendeuropeanengine.hpp` | ported | `engines/vanilla/analytic_dividend_european_engine.rs` |
| `analyticeuropeanengine.hpp` | ported | `engines/vanilla/analytic_european_engine.rs` |
| `analyticeuropeanvasicekengine.hpp` | ported | `engines/vanilla/analytic_black_vasicek_engine.rs` |
| `analyticgjrgarchengine.hpp` | ported | `engines/vanilla/analytic_heston_engine.rs` |
| `analytich1hwengine.hpp` | ported | `engines/vanilla/analytic_heston_engine.rs` |
| `analytichestonengine.hpp` | ported | `engines/vanilla/analytic_heston_engine.rs` |
| `analytichestonhullwhiteengine.hpp` | ported | `engines/vanilla/analytic_heston_hull_white_engine.rs` |
| `analyticpdfhestonengine.hpp` | ported | `engines/vanilla/analytic_pdf_heston_engine.rs` |
| `analyticptdhestonengine.hpp` | ported | `engines/vanilla/analytic_heston_engine.rs` |
| `analyticroughhestonengine.hpp` | ported | `engines/vanilla/analytic_rough_heston_engine.rs` |
| `baroneadesiwhaleyengine.hpp` | ported | `engines/vanilla/barone_adesi_whaley_engine.rs` |
| `batesengine.hpp` | ported | `engines/vanilla/analytic_heston_engine.rs` |
| `binomialengine.hpp` | ported | `engines/vanilla/binomial_engine.rs` |
| `bjerksundstenslandengine.hpp` | ported | `engines/vanilla/bjerksund_stensland_engine.rs` |
| `cashdividendeuropeanengine.hpp` | ported | `engines/vanilla/cash_dividend_european_engine.rs` |
| `coshestonengine.hpp` | ported | `engines/vanilla/analytic_heston_engine.rs` |
| `discretizedvanillaoption.hpp` | ported | `engines/vanilla/binomial_engine.rs` |
| `exponentialfittinghestonengine.hpp` | ported | `engines/vanilla/analytic_heston_engine.rs` |
| `fdbatesvanillaengine.hpp` | ported | `engines/vanilla/fd_bates_vanilla_engine.rs` |
| `fdblackscholesshoutengine.hpp` | ported | `engines/vanilla/fd_black_scholes_shout_engine.rs` |
| `fdblackscholesvanillaengine.hpp` | ported | `engines/vanilla/fd_black_scholes_vanilla_engine.rs`; `MakeFdBlackScholesVanillaEngine`: `with_` methods of the engine |
| `fdcevvanillaengine.hpp` | ported | `engines/vanilla/fd_cev_vanilla_engine.rs` |
| `fdcirvanillaengine.hpp` | ported | `engines/vanilla/fd_cir_vanilla_engine.rs` |
| `fdhestonhullwhitevanillaengine.hpp` | ported | `engines/vanilla/fd_heston_hull_white_vanilla_engine.rs` |
| `fdhestonvanillaengine.hpp` | ported | `engines/vanilla/fd_heston_vanilla_engine.rs`; `MakeFdHestonVanillaEngine`: `with_` methods of the engine |
| `fdsabrvanillaengine.hpp` | ported | `engines/vanilla/fd_sabr_vanilla_engine.rs` |
| `fdsimplebsswingengine.hpp` | ported | `engines/vanilla/fd_simple_bs_swing_engine.rs` |
| `hestonexpansionengine.hpp` | ported | `models/equity/heston_expansion.rs`, `engines/vanilla/analytic_heston_engine.rs` |
| `integralengine.hpp` | ported | `engines/vanilla/integral_engine.rs` |
| `jumpdiffusionengine.hpp` | ported | `engines/vanilla/jump_diffusion_engine.rs` |
| `juquadraticengine.hpp` | ported | `engines/vanilla/ju_quadratic_engine.rs` |
| `mcamericanengine.hpp` | ported | `engines/vanilla/mc_american_engine.rs`; `AmericanPathPricer`, `MakeMCAmericanEngine`: `with_` methods of the engine; the pricer is inside it |
| `mcdigitalengine.hpp` | ported | `engines/vanilla/mc_digital_engine.rs` |
| `mceuropeanengine.hpp` | ported | `engines/vanilla/mc_european_engine.rs` |
| `mceuropeangjrgarchengine.hpp` | ported | `engines/vanilla/mc_european_heston_engine.rs`; `MakeMCEuropeanGJRGARCHEngine`, `EuropeanGJRGARCHPathPricer`: `with_` methods of the engine; the pricer is inside it |
| `mceuropeanhestonengine.hpp` | ported | `engines/vanilla/mc_european_heston_engine.rs`; `MakeMCEuropeanHestonEngine`, `EuropeanHestonPathPricer`: `with_` methods of the engine; the pricer is inside it |
| `mchestonhullwhiteengine.hpp` | ported | `engines/vanilla/mc_heston_hull_white_engine.rs` |
| `mcvanillaengine.hpp` | ported | `engines/mc_simulation.rs` |
| `qdfpamericanengine.hpp` | ported | `engines/vanilla/qd_fp_american_engine.rs` |
| `qdplusamericanengine.hpp` | ported | `engines/vanilla/qd_plus_american_engine.rs` |

## `ql/processes`

| Header | Ported | Where |
|---|---|---|
| `batesprocess.hpp` | ported | `models/processes/heston.rs` |
| `blackscholesprocess.hpp` | ported | `models/processes/black_scholes.rs` |
| `coxingersollrossprocess.hpp` | ported | `models/processes/short_rate.rs` |
| `endeulerdiscretization.hpp` | ported | `methods/stochastic_process.rs` |
| `eulerdiscretization.hpp` | ported | `methods/stochastic_process.rs` |
| `forwardmeasureprocess.hpp` | ported | `models/processes/short_rate.rs` |
| `g2process.hpp` | ported | `models/processes/short_rate.rs` |
| `geometricbrownianprocess.hpp` | ported | `models/processes/black_scholes.rs` |
| `gjrgarchprocess.hpp` | ported | `models/processes/heston.rs` |
| `gsrprocess.hpp` | ported | `models/processes/gsr_mf.rs` |
| `gsrprocesscore.hpp` | ported | `GsrProcessCore` |
| `hestonprocess.hpp` | ported | `models/processes/heston.rs` |
| `hestonslvprocess.hpp` | ported | `models/processes/heston.rs` |
| `hullwhiteprocess.hpp` | ported | `models/processes/short_rate.rs` |
| `hybridhestonhullwhiteprocess.hpp` | ported | `models/processes/heston.rs` |
| `jointstochasticprocess.hpp` | ported | `models/processes/composite.rs` |
| `merton76process.hpp` | ported | `models/processes/black_scholes.rs` |
| `mfstateprocess.hpp` | ported | `models/processes/gsr_mf.rs` |
| `ornsteinuhlenbeckprocess.hpp` | ported | `models/processes/short_rate.rs` |
| `squarerootprocess.hpp` | ported | `models/processes/short_rate.rs` |
| `stochasticprocessarray.hpp` | ported | `models/processes/composite.rs` |

## `ql/quotes`

| Header | Ported | Where |
|---|---|---|
| `compositequote.hpp` | ported | `core/quote.rs`; `makeCompositeQuote`: `CompositeQuote::new` |
| `deltavolquote.hpp` | ported | `experimental/barrieroption/vanna_volga.rs` |
| `derivedquote.hpp` | ported | `core/quote.rs`; `makeDerivedQuote`: `DerivedQuote::new` |
| `eurodollarfuturesquote.hpp` | ported | `termstructures/quotes.rs` |
| `forwardswapquote.hpp` | ported | `engines/quotes.rs` |
| `forwardvaluequote.hpp` | ported | `indexes/quotes.rs` |
| `futuresconvadjustmentquote.hpp` | ported | `engines/quotes.rs` |
| `impliedstddevquote.hpp` | ported | `termstructures/quotes.rs` |
| `lastfixingquote.hpp` | ported | `indexes/quotes.rs` |
| `multicompositequote.hpp` | ported | `core/quote.rs` |
| `simplequote.hpp` | ported | `core/quote.rs`; `makeQuoteHandle`: `SimpleQuote::new` |

## `ql/termstructures`

| Header | Ported | Where |
|---|---|---|
| `bootstraperror.hpp` | ported | a closure inside the bootstrap |
| `bootstraphelper.hpp` | ported | `termstructures/bootstrap/helper.rs`; `RelativeDateBootstrapHelper`: helpers take the evaluation date |
| `defaulttermstructure.hpp` | ported | `termstructures/credit/default_term_structure.rs` |
| `globalbootstrap.hpp` | ported | `termstructures/bootstrap/global_bootstrap.rs` |
| `globalbootstrapvars.hpp` | ported | `termstructures/bootstrap/global_bootstrap.rs` |
| `inflationtermstructure.hpp` | ported | `termstructures/inflation/inflation_term_structure.rs` |
| `interpolatedcurve.hpp` | ported | `termstructures/lib.rs` |
| `iterativebootstrap.hpp` | ported | `termstructures/bootstrap/iterative_bootstrap.rs` |
| `localbootstrap.hpp` | ported | `termstructures/bootstrap/local_bootstrap.rs`; `PenaltyFunction`: inside `LocalBootstrap` |
| `multicurve.hpp` | ported | `termstructures/yields/piecewise_yield_curve.rs`; `MultiCurveBootstrapProvider`: `MultiCurveBootstrappedSpec` |
| `voltermstructure.hpp` | ported | `termstructures/volatility/vol_term_structure.rs` |
| `yieldtermstructure.hpp` | ported | `termstructures/yields/yield_term_structure.rs` |

## `ql/termstructures/credit`

| Header | Ported | Where |
|---|---|---|
| `defaultdensitystructure.hpp` | ported | `termstructures/credit/default_term_structure.rs` |
| `defaultprobabilityhelpers.hpp` | ported | `engines/ratehelpers/cds.rs` |
| `flathazardrate.hpp` | ported | `termstructures/credit/flat_hazard_rate.rs` |
| `hazardratestructure.hpp` | ported | `termstructures/credit/default_term_structure.rs` |
| `interpolateddefaultdensitycurve.hpp` | ported | `termstructures/credit/interpolated_curves.rs` |
| `interpolatedhazardratecurve.hpp` | ported | `termstructures/credit/interpolated_curves.rs` |
| `interpolatedsurvivalprobabilitycurve.hpp` | ported | `termstructures/credit/interpolated_curves.rs` |
| `piecewisedefaultcurve.hpp` | ported | `termstructures/credit/piecewise_default_curve.rs` |
| `probabilitytraits.hpp` | ported | `termstructures/credit/default_term_structure.rs` |
| `survivalprobabilitystructure.hpp` | ported | `termstructures/credit/default_term_structure.rs` |

## `ql/termstructures/inflation`

| Header | Ported | Where |
|---|---|---|
| `inflationhelpers.hpp` | ported | `engines/ratehelpers/inflation.rs` |
| `inflationtraits.hpp` | ported | `termstructures/inflation/piecewise.rs` |
| `interpolatedyoyinflationcurve.hpp` | ported | `termstructures/inflation/yoy_inflation_curve.rs` |
| `interpolatedzeroinflationcurve.hpp` | ported | `termstructures/inflation/zero_inflation_curve.rs` |
| `piecewiseyoyinflationcurve.hpp` | ported | `termstructures/inflation/piecewise.rs` |
| `piecewisezeroinflationcurve.hpp` | ported | `termstructures/inflation/piecewise.rs` |
| `seasonality.hpp` | ported | `termstructures/inflation/seasonality.rs` |

## `ql/termstructures/volatility`

| Header | Ported | Where |
|---|---|---|
| `abcd.hpp` | ported | `math/interpolations/abcd.rs` |
| `abcdcalibration.hpp` | ported | `math/interpolations/abcd.rs` |
| `atmadjustedsmilesection.hpp` | ported | `termstructures/volatility/smiles.rs` |
| `atmsmilesection.hpp` | ported | `termstructures/volatility/smiles.rs` |
| `flatsmilesection.hpp` | ported | `termstructures/volatility/smile_section.rs` |
| `gaussian1dsmilesection.hpp` | ported | `engines/swaption/gaussian1d_volatility.rs` |
| `interpolatedsmilesection.hpp` | ported | `termstructures/volatility/smiles.rs` |
| `kahalesmilesection.hpp` | ported | `termstructures/volatility/smiles_kahale.rs` |
| `sabr.hpp` | ported | `math/interpolations/sabr.rs` |
| `sabrinterpolatedsmilesection.hpp` | ported | `termstructures/volatility/smiles.rs` |
| `sabrsmilesection.hpp` | ported | `termstructures/volatility/smiles.rs` |
| `smilesection.hpp` | ported | `termstructures/volatility/smile_section.rs` |
| `smilesectionutils.hpp` | ported | `termstructures/volatility/smiles_kahale.rs` |
| `spreadedsmilesection.hpp` | ported | `termstructures/volatility/smiles.rs` |
| `volatilitytype.hpp` | ported | `math/interpolations/xabr.rs` |
| `zabr.hpp` | ported | `math/interpolations/zabr.rs` |
| `zabrinterpolatedsmilesection.hpp` | ported | `termstructures/volatility/smiles_svi_zabr.rs` |
| `zabrsmilesection.hpp` | ported | `math/interpolations/zabr.rs`, `termstructures/volatility/smiles_zabr_fd.rs`, `termstructures/volatility/smiles_svi_zabr.rs` |

## `ql/termstructures/volatility/capfloor`

| Header | Ported | Where |
|---|---|---|
| `capfloortermvolatilitystructure.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `capfloortermvolcurve.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `capfloortermvolsurface.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `constantcapfloortermvol.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |

## `ql/termstructures/volatility/equityfx`

| Header | Ported | Where |
|---|---|---|
| `andreasenhugelocalvoladapter.hpp` | ported | `termstructures/volatility/andreasen_huge.rs` |
| `andreasenhugevolatilityadapter.hpp` | ported | `termstructures/volatility/andreasen_huge.rs` |
| `andreasenhugevolatilityinterpl.hpp` | ported | `termstructures/volatility/andreasen_huge.rs` |
| `blackconstantvol.hpp` | ported | `termstructures/volatility/black_constant_vol.rs` |
| `blackvariancecurve.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs` |
| `blackvariancesurface.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs` |
| `blackvolsurfacedelta.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs` |
| `blackvoltermstructure.hpp` | ported | `termstructures/volatility/black_vol_term_structure.rs` |
| `blackvoltimeextrapolation.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs` |
| `fixedlocalvolsurface.hpp` | ported | `termstructures/volatility/local_vol.rs` |
| `gridmodellocalvolsurface.hpp` | ported | `models/volatility/grid_model_local_vol_surface.rs` |
| `hestonblackvolsurface.hpp` | ported | `models/equity/heston_black_vol_surface.rs` |
| `impliedvoltermstructure.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs` |
| `localconstantvol.hpp` | ported | `termstructures/volatility/local_vol.rs` |
| `localvolcurve.hpp` | ported | `termstructures/volatility/local_vol.rs` |
| `localvolsurface.hpp` | ported | `termstructures/volatility/local_vol.rs` |
| `localvoltermstructure.hpp` | ported | `termstructures/volatility/local_vol.rs` |
| `noexceptlocalvolsurface.hpp` | ported | `termstructures/volatility/local_vol.rs` |
| `piecewiseblackvariancesurface.hpp` | ported | `termstructures/volatility/equityfx_surfaces.rs` |

## `ql/termstructures/volatility/inflation`

| Header | Ported | Where |
|---|---|---|
| `constantcpivolatility.hpp` | ported | `termstructures/volatility/inflation_vol.rs` |
| `cpivolatilitystructure.hpp` | ported | `termstructures/volatility/inflation_vol.rs` |
| `yoyinflationoptionletvolatilitystructure.hpp` | ported | `termstructures/volatility/inflation_vol.rs` |

## `ql/termstructures/volatility/optionlet`

| Header | Ported | Where |
|---|---|---|
| `capletvariancecurve.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `constantoptionletvol.hpp` | ported | `termstructures/volatility/constant_optionlet_vol.rs` |
| `optionletstripper.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `optionletstripper1.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `optionletstripper2.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `optionletvolatilitystructure.hpp` | ported | `termstructures/volatility/optionlet_vol_structure.rs` |
| `spreadedoptionletvol.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `strippedoptionlet.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `strippedoptionletadapter.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |
| `strippedoptionletbase.hpp` | ported | `termstructures/volatility/capfloor_optionlet.rs` |

## `ql/termstructures/volatility/swaption`

| Header | Ported | Where |
|---|---|---|
| `cmsmarket.hpp` | ported | `engines/cms/cms_market.rs` |
| `cmsmarketcalibration.hpp` | ported | `engines/cms/cms_market_calibration.rs` |
| `gaussian1dswaptionvolatility.hpp` | ported | `engines/swaption/gaussian1d_volatility.rs` |
| `interpolatedswaptionvolatilitycube.hpp` | ported | `termstructures/volatility/swaption/cube.rs` |
| `sabrswaptionvolatilitycube.hpp` | ported | `termstructures/volatility/swaption/xabr_cube.rs` |
| `spreadedswaptionvol.hpp` | ported | `termstructures/volatility/swaption/spreaded.rs` |
| `swaptionconstantvol.hpp` | ported | `termstructures/volatility/swaption/constant.rs` |
| `swaptionvolcube.hpp` | ported | `termstructures/volatility/swaption/cube.rs` |
| `swaptionvoldiscrete.hpp` | ported | `termstructures/volatility/swaption/structure.rs` |
| `swaptionvolmatrix.hpp` | ported | `termstructures/volatility/swaption/matrix.rs` |
| `swaptionvolstructure.hpp` | ported | `termstructures/volatility/swaption/structure.rs` |
| `zabrswaptionvolatilitycube.hpp` | ported | `termstructures/volatility/swaption/xabr_cube.rs` |

## `ql/termstructures/yield`

| Header | Ported | Where |
|---|---|---|
| `bondhelpers.hpp` | ported | `engines/ratehelpers/bond.rs`; `FixedRateBondHelper`, `CPIBondHelper`: `fixed_rate_bond_helper` and `cpi_bond_helper` in `engines/src/ratehelpers/bond.rs` |
| `bootstraptraits.hpp` | ported | `termstructures/yields/yield_term_structure.rs`, `termstructures/yields/piecewise_yield_curve.rs` |
| `compositezeroyieldstructure.hpp` | ported | `termstructures/yields/spreaded_curves.rs` |
| `derivedtermstructure.hpp` | not needed | a base class that forwards to another curve; a curve holds the one it is built on |
| `discountcurve.hpp` | ported | `termstructures/yields/discount_curve.rs` |
| `fittedbonddiscountcurve.hpp` | ported | `termstructures/yields/fitted_bond_discount_curve.rs` |
| `flatforward.hpp` | ported | `termstructures/yields/flat_forward.rs` |
| `forwardcurve.hpp` | ported | `termstructures/yields/forward_structure.rs` |
| `forwardspreadedtermstructure.hpp` | ported | `termstructures/yields/spreaded_curves.rs` |
| `forwardstructure.hpp` | ported | `termstructures/yields/forward_structure.rs` |
| `impliedtermstructure.hpp` | ported | `termstructures/yields/implied_term_structure.rs` |
| `interpolatedsimplezerocurve.hpp` | ported | `termstructures/yields/simple_zero_curve.rs` |
| `multipleresetsswaphelper.hpp` | ported | `engines/ratehelpers/multiple_resets.rs` |
| `nonlinearfittingmethods.hpp` | ported | `termstructures/yields/fitted_bond_discount_curve.rs` |
| `oisratehelper.hpp` | ported | `engines/ratehelpers/ois.rs` |
| `overnightindexfutureratehelper.hpp` | ported | `engines/ratehelpers/future.rs` |
| `piecewiseforwardspreadedtermstructure.hpp` | ported | `termstructures/yields/spreaded_curves.rs` |
| `piecewisespreadyieldcurve.hpp` | ported | `termstructures/yields/piecewise_yield_curve.rs` |
| `piecewiseyieldcurve.hpp` | ported | `termstructures/yields/piecewise_yield_curve.rs` |
| `piecewisezerospreadedtermstructure.hpp` | ported | `termstructures/yields/spreaded_curves.rs` |
| `quantotermstructure.hpp` | ported | `cashflows/equity_cashflow.rs` |
| `ratehelpers.hpp` | ported | `engines/ratehelpers/futures.rs`, `engines/ratehelpers/deposit.rs`, `engines/ratehelpers/fra.rs`, 3 more |
| `spreadbootstraptraits.hpp` | ported | the traits of the spreaded curves |
| `spreaddiscountcurve.hpp` | ported | `termstructures/yields/spreaded_curves.rs` |
| `ultimateforwardtermstructure.hpp` | ported | `termstructures/yields/ultimate_forward_term_structure.rs` |
| `zerocurve.hpp` | ported | `termstructures/yields/zero_curve.rs` |
| `zerospreadedtermstructure.hpp` | ported | `termstructures/yields/spreaded_curves.rs` |
| `zeroyieldstructure.hpp` | ported | `termstructures/yields/yield_term_structure.rs` |

## `ql/time`

| Header | Ported | Where |
|---|---|---|
| `asx.hpp` | ported | `time/asx.rs` |
| `businessdayconvention.hpp` | ported | `time/businessdayconvention.rs` |
| `calendar.hpp` | ported | `time/calendar.rs` |
| `date.hpp` | ported | `time/date.rs`, `currencies/exchangeratemanager.rs`; `formatted_date`, `hash_value`, `iso_date`, `iso_datetime`, `long_date`, `short_date`: `to_iso_string`, `to_long_string`, `to_short_string`; `Hash` |
| `dategenerationrule.hpp` | ported | `time/dategenerationrule.rs` |
| `daycounter.hpp` | ported | `time/daycounter.rs` |
| `ecb.hpp` | ported | `time/ecb.rs` |
| `frequency.hpp` | ported | `time/frequency.rs` |
| `imm.hpp` | ported | `time/imm.rs` |
| `period.hpp` | ported | `time/period.rs`; `long_period`, `short_period`: `Display` |
| `schedule.hpp` | ported | `time/schedule.rs` |
| `timeunit.hpp` | ported | `time/timeunit.rs` |
| `weekday.hpp` | ported | `Display` |

## `ql/time/calendars`

| Header | Ported | Where |
|---|---|---|
| `argentina.hpp` | ported | `time/calendars/argentina.rs` |
| `australia.hpp` | ported | `time/calendars/australia.rs` |
| `austria.hpp` | ported | `time/calendars/austria.rs` |
| `bespokecalendar.hpp` | ported | `time/calendars/bespoke.rs` |
| `botswana.hpp` | ported | `time/calendars/botswana.rs` |
| `brazil.hpp` | ported | `time/calendars/brazil.rs` |
| `canada.hpp` | ported | `time/calendars/canada.rs` |
| `chile.hpp` | ported | `time/calendars/chile.rs` |
| `china.hpp` | ported | `time/calendars/china.rs` |
| `croatia.hpp` | ported | `time/calendars/croatia.rs` |
| `czechrepublic.hpp` | ported | `time/calendars/czech_republic.rs` |
| `denmark.hpp` | ported | `time/calendars/denmark.rs` |
| `finland.hpp` | ported | `time/calendars/finland.rs` |
| `france.hpp` | ported | `time/calendars/france.rs` |
| `germany.hpp` | ported | `time/calendars/germany.rs` |
| `hongkong.hpp` | ported | `time/calendars/hong_kong.rs` |
| `hungary.hpp` | ported | `time/calendars/hungary.rs` |
| `iceland.hpp` | ported | `time/calendars/iceland.rs` |
| `india.hpp` | ported | `time/calendars/india.rs` |
| `indonesia.hpp` | ported | `time/calendars/indonesia.rs` |
| `islamicholidays.hpp` | ported | `time/calendars/islamic_holidays.rs` |
| `israel.hpp` | ported | `time/calendars/israel.rs` |
| `italy.hpp` | ported | `time/calendars/italy.rs` |
| `japan.hpp` | ported | `time/calendars/japan.rs` |
| `jointcalendar.hpp` | ported | `time/calendars/joint.rs` |
| `malaysia.hpp` | ported | `time/calendars/malaysia.rs` |
| `malta.hpp` | ported | `time/calendars/malta.rs` |
| `mexico.hpp` | ported | `time/calendars/mexico.rs` |
| `montenegro.hpp` | ported | `time/calendars/montenegro.rs` |
| `newzealand.hpp` | ported | `time/calendars/new_zealand.rs` |
| `northmacedonia.hpp` | ported | `time/calendars/north_macedonia.rs` |
| `norway.hpp` | ported | `time/calendars/norway.rs` |
| `nullcalendar.hpp` | ported | `time/calendars/null_calendar.rs` |
| `philippines.hpp` | ported | `time/calendars/philippines.rs` |
| `poland.hpp` | ported | `time/calendars/poland.rs` |
| `romania.hpp` | ported | `time/calendars/romania.rs` |
| `russia.hpp` | ported | `time/calendars/russia.rs` |
| `saudiarabia.hpp` | ported | `time/calendars/saudi_arabia.rs` |
| `serbia.hpp` | ported | `time/calendars/serbia.rs` |
| `singapore.hpp` | ported | `time/calendars/singapore.rs` |
| `slovakia.hpp` | ported | `time/calendars/slovakia.rs` |
| `slovenia.hpp` | ported | `time/calendars/slovenia.rs` |
| `southafrica.hpp` | ported | `time/calendars/south_africa.rs` |
| `southkorea.hpp` | ported | `time/calendars/south_korea.rs` |
| `sweden.hpp` | ported | `time/calendars/sweden.rs` |
| `switzerland.hpp` | ported | `time/calendars/switzerland.rs` |
| `taiwan.hpp` | ported | `time/calendars/taiwan.rs` |
| `target.hpp` | ported | `time/calendars/target.rs` |
| `thailand.hpp` | ported | `time/calendars/thailand.rs` |
| `turkey.hpp` | ported | `time/calendars/turkey.rs` |
| `ukraine.hpp` | ported | `time/calendars/ukraine.rs` |
| `unitedkingdom.hpp` | ported | `time/calendars/united_kingdom.rs` |
| `unitedstates.hpp` | ported | `time/calendars/united_states.rs` |
| `uzbekistan.hpp` | ported | `time/calendars/uzbekistan.rs` |
| `weekendsonly.hpp` | ported | `time/calendars/weekends_only.rs` |

## `ql/time/daycounters`

| Header | Ported | Where |
|---|---|---|
| `actual360.hpp` | ported | `time/daycounters/actual360.rs` |
| `actual364.hpp` | ported | `time/daycounters/actual364.rs` |
| `actual36525.hpp` | ported | `time/daycounters/actual36525.rs` |
| `actual365fixed.hpp` | ported | `time/daycounters/actual365fixed.rs` |
| `actual366.hpp` | ported | `time/daycounters/actual366.rs` |
| `actualactual.hpp` | ported | `time/daycounters/actual_actual.rs` |
| `business252.hpp` | ported | `time/daycounters/business252.rs` |
| `one.hpp` | ported | `time/daycounters/one.rs` |
| `simpledaycounter.hpp` | ported | `time/daycounters/simple.rs` |
| `thirty360.hpp` | ported | `time/daycounters/thirty360.rs` |
| `thirty365.hpp` | ported | `time/daycounters/thirty365.rs` |
| `yearfractiontodate.hpp` | ported | `time/daycounters/year_fraction_to_date.rs` |

## `ql/utilities`

| Header | Ported | Where |
|---|---|---|
| `clone.hpp` | not needed | `Clone` |
| `dataformatters.hpp` | ported | `engines/swap/discounting_swap_engine.rs`, `experimental/credit/pool_loss_model.rs`, `cashflows/average_bma_coupon.rs`, 2 more; `checknull`, `power_of_two`: `format!` and `Display` |
| `dataparsers.hpp` | ported | `time/period.rs`, `time/date.rs` |
| `null.hpp` | not needed | `Option` |
| `null_deleter.hpp` | not needed | shared pointers |
| `observablevalue.hpp` | not needed | nothing is notified |
| `steppingiterator.hpp` | not needed | `Iterator::step_by` |
| `tracing.hpp` | not needed | debugging macros |
| `variants.hpp` | not needed | `match` |
| `vectors.hpp` | ported | `math/matrix_utilities/sparse_matrix.rs` |
