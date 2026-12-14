# Defects found in QuantLib 1.44

What QuantLib C++ 1.44 (`ab4cb476d`) gets wrong, as found while porting it in
Phases 0 to 7 and the stages of `PORT_COMPLETION_PLAN.md` so far. A number is
never reused: later finds have higher ones, whatever the section.

**How to read the tables**

- **Where** is relative to the directory in the column's heading, or else to
  `ql/`, at 1.44's line numbers.
- **Evidence** is *run* when 1.44 itself was run and gave the result quoted,
  and *source* when the fault is read from the code and its effect was not
  measured.
- The port gives the right result for everything listed, or an error where the
  formula doesn't apply, except in [Kept in the port](#kept-in-the-port).

**What this is not**

- Not an audit of QuantLib. It lists what came up in the code that was ported,
  mostly where a test, an identity or an independent method disagreed.
  `ql/legacy/` and the files `TEST_PARITY.md` marks as not ported were not
  looked at.
- Not a list of every difference. Design choices (no observers, immutable
  instruments) and conventions are left out: for instance, that an option
  expiring today counts as expired, or that some closed forms give NaN that
  day.
- Nothing here has been reported upstream, and later versions were not
  checked.

## Wrong results in the core library

| # | What is wrong | Where | Effect | Evidence |
|---|---|---|---|---|
| 1 | `BachelierCalculator` tells calls from puts by `alpha_ >= 0`. A put whose `N(d)` rounds to 1 has `alpha_ = 0` and is taken for a call. | `pricingengines/bacheliercalculator.cpp:183`, `209`, `319`, `329` | A put struck at 90 on a forward of 100, with a standard deviation of 1 (or 0), is worth 10 instead of 0. Its forward delta is 1. | run |
| 2 | `BlackCalculator` does the same at zero volatility, in the Greeks only. | `pricingengines/blackcalculator.cpp:214`-`270`, `438`-`452` | The forward delta of an out-of-the-money put is +1 instead of 0. The value is right. | run |
| 3 | Partial-time barrier: puts are priced as calls by symmetry and scaled by `K/S`, but for knock-ins the vanilla in the in-out parity is scaled along. | `pricingengines/barrier/analyticpartialtimebarrieroptionengine.cpp:135` | Knock-in plus knock-out is 14.02 for a vanilla put worth 12.11 (spot 95, strike 110). Right only at the money. | run |
| 4 | Two-asset barrier: the vanilla in the knock-ins' parity leaves out the first asset's dividends. | `pricingengines/barrier/analytictwoassetbarrierengine.cpp:186`-`194` | Knock-in plus knock-out is 10.10 for a vanilla call worth 7.08 (dividend yield 6%). | run |
| 5 | Soft barrier: the formula is applied to options it doesn't hold for. | `pricingengines/barrier/analyticsoftbarrierengine.cpp` | An up-and-in call worth 8.44 is priced at 26.30. | run |
| 6 | Holder-extensible put: the search for the lower critical spot uses a wrong derivative (`dc - 1`; with `+ Sv` in the function it is `dc + 1`), and the correlation should change sign for puts. | `pricingengines/exotic/analyticholderextensibleoptionengine.cpp:179`, `191`, `87`-`88` | One ordinary contract is worth −0.15. | run |
| 7 | Holder-extensible call: the upper critical spot is taken as infinite on a condition that only holds without dividends. | same, `139`-`140` | Wrong with a dividend yield. | run |
| 8 | Holder-extensible: no case for an extension never worth its premium. The searches also stop within 1e-3 of their target, with no limit on iterations. | same, `115`, `152`, `183`, `213` | Wrong there; the search may not end. | run |
| 9 | `SwingExercise` moves on by one day at most, whatever the step. | `instruments/vanillaswingoption.cpp:47`-`49` | A weekly step over two weeks gives 15 dates instead of 3. | run |
| 10 | `FdSimpleBSSwingEngine` ignores the exercise's times of day. | `pricingengines/vanilla/fdsimplebsswingengine.cpp:72`-`76` | Intraday exercises all fall at the start of their day. | source |
| 11 | Replicating variance swap: the end strike added below the puts is floored at zero, where the log payoff is infinite. | `pricingengines/forward/replicatingvarianceswapengine.hpp:111`, `149` | NaN once the lowest put strike is within `dk` of zero. | run |
| 12 | `MCAmericanBasketEngine` scales the regression by `1 / strike`. | `pricingengines/basket/mcamericanbasketengine.cpp:49` | NaN for a zero strike. | source |
| 13 | `FdmHullWhiteOp::solve_splitting` returns zeros in directions other than its own, where it should return its argument. | `methods/finitedifferences/operators/fdmhullwhiteop.cpp:80` | Wrong in a multi-dimensional splitting scheme that calls it so. | source |
| 14 | `FdmDividendHandler` only visits the equity lines on which all other coordinates but one are zero. | `methods/finitedifferences/utilities/fdmdividendhandler.cpp:88`-`108` | In three dimensions or more, dividends are not applied to most of the grid. | source |
| 72 | `AnalyticPDFHestonEngine`: the range of integration is centred on the spot moved by the rates the wrong way. | `pricingengines/vanilla/analyticpdfhestonengine.cpp:54` | 0.00003 for an option worth 63.21 (10 years, a rate of 10%, a volatility of 5%). Harmless when the range is wide. | run |
| 73 | `AnalyticBlackVasicekEngine` leaves out the dividend yield, | `pricingengines/vanilla/analyticeuropeanvasicekengine.cpp:76` | 10.45 for an option worth 8.65 (yield 3%). | run |
| 74 | reads the volatility at time 0 instead of at maturity, | same, `78` | 18.02 for an option worth 10.45, if volatility falls from 40% to 20%. | run |
| 75 | and prices any striked payoff as a plain vanilla one. | same, `87`-`90` | 10.45 for a digital worth 4.76. | run |
| 76 | `MCAmericanEngine`: the control variate is a vanilla payoff on the paths, but the option's own payoff in the price it is compared with. | `pricingengines/vanilla/mcamericanengine.hpp:223`-`226` | 8.92 instead of 6.72 for a digital. | run |
| 77 | `FixedLocalVolSurface`: at the surface's own times, constant extrapolation is ignored. | `termstructures/volatility/equityfx/fixedlocalvolsurface.cpp:137` | 0.4 at one year and 0.3 a moment later, for a strike beyond the last. It also changes the leverage function that `HestonSLVMCModel` calibrates. | run |
| 78 | `FdCIRVanillaEngine`: the quanto helper moves the grid but doesn't adjust the drift. | `pricingengines/vanilla/fdcirvanillaengine.cpp:81`, `189` | 4.05, as without it, instead of 5.23. | run |
| 79 | `TRBDF2`: the boundary conditions stay at the time before the step. | `methods/finitedifferences/trbdf2.hpp:118` | Wrong for conditions that change with time. | source |
| 80 | `MCHullWhiteCapFloorEngine` prices a collar as its floor alone. | `pricingengines/capfloor/mchullwhiteengine.cpp:92`-`99` | 0.914 for a collar worth 0.268. | run |
| 81 | `TreeCapFloorEngine`: a period that has started is put on the time grid with its negative time. | `pricingengines/capfloor/discretizedcapfloor.cpp:46`-`51` | Fails ("negative times not allowed") for any running cap. | run |
| 82 | `Gaussian1dCapFloorEngine`: a caplet already fixed is not discounted, | `pricingengines/capfloor/gaussian1dcapfloorengine.cpp:64`-`66` | 0.5056 for a caplet worth 0.4995. | run |
| 83 | the strike leg is discounted on the model's curve even if another one is given, | same, `87`-`90` | The two legs are on different curves. | source |
| 84 | and the result `optionletsAtmForward` is never filled in. | same, `219` | Zeros. | source |
| 85 | `CounterpartyAdjSwapEngine`: the swaptions that give the exposure have no floating spread, though their strike, the fair rate, includes it. | `pricingengines/swap/cvaswapengine.cpp:167`-`184` | An adjustment of 0.048 instead of about 0.074 for a spread of 50 basis points. | run |
| 86 | `SwaptionHelper`: when a number of settlement days is given, the index's fixing days are used instead. | `models/shortrate/calibrationhelpers/swaptionhelper.cpp:164`-`166` | The number given is ignored. | source |
| 87 | `MakeYoYInflationCapFloor::withFirstCapletExcluded` is declared but not defined. | `instruments/makeyoyinflationcapfloor.hpp:49` | A program that calls it doesn't link. | source |
| 88 | `Bond::addRedemptionsToCashflows`: the first of several redemption prices is skipped. The header says that each applies to a redemption, and nothing of an unused first one. | `instruments/bond.cpp:311`-`313` | With prices of 100 and 101, a first repayment of 10 comes to 10.1. | run |
| 89 | `Gaussian1dSmileSection` can't be made for an Ibor rate: it builds a cap without a strike, which needs a Black engine. | `termstructures/volatility/gaussian1dsmilesection.cpp:60`-`62` | Fails. | run |
| 90 | Same class: the caplet starts on the fixing date, not on the value date. | same | A rate other than the index's. Hidden by 89. | source |
| 91 | `Gaussian1dFloatFloatSwaptionEngine`: a rebate paid after the exercise is discounted as if the model were in its central state, and not on the discount curve given. | `pricingengines/swaption/gaussian1dfloatfloatswaptionengine.cpp:613` | Off by 5e-6 for an option worth 0.011, with a rebate of 1% paid a year later. | run |

## Wrong results in the market models

| # | What is wrong | Where (`models/marketmodels/`) | Effect | Evidence |
|---|---|---|---|---|
| 15 | `FwdPeriodAdapter`: the running sum of displacements is not reset between periods, and the offset is ignored. | `models/fwdperiodadapter.cpp:57`-`64` | When displacements are not given, every period after the first gets too large an average. | source |
| 16 | `VegaBumpCollection::isFull` and `isNonOverlapping` return `numberFailures > 0`, the opposite of their meaning. | `pathwisegreeks/vegabumpcluster.cpp:179`, `218` | Both answers are inverted for bumps given explicitly, and `isSensible` with them. | source |
| 17 | `AlphaFinder::solve`: the downward search tests the value at the upper end. | `models/alphafinder.cpp:372` | It always takes every step, and so can pass over a feasible alpha. | source |
| 18 | `AlphaFinder::solveWithMaxHomogeneity`: the minimisation passes the objective's *value* to the feasibility check, which takes an alpha. | `models/alphafinder.cpp:117`, `145` | Feasibility is judged at a meaningless point. | source |
| 19 | `AlphaFinder`: the failure flag of the final step, for a negative variance, is ignored. | `models/alphafinder.cpp:232` and its callers | Volatilities of an earlier trial are returned as a solution. | source |
| 20 | Maximum-homogeneity calibration: the deformation size is summed over `j` but indexed by `i`. | `models/capletcoterminalmaxhomogeneity.cpp:370`-`371` | The size reported is wrong; the calibration is not affected. | source |
| 21 | Periodic calibration: the number of failures is set from a `bool` that is true on success. | `models/capletcoterminalperiodic.cpp`, "`failures =`" | One failure is reported on success, none on failure. | source |
| 22 | `VolatilityInterpolationSpecifierabcd`: the reset index of rates between two long ones leaves out the offset. | `models/volatilityinterpolationspecifierabcd.cpp:170` | Wrong when the offset is not zero. | source |
| 92 | `MultiProductComposite` and `SingleProductComposite`: a finished product is never marked as such, so it pays again at each later step. | `products/multiproductcomposite.cpp:49`, `singleproductcomposite.cpp:46` | A called swap with a cash rebate is worth 0.132 in a bundle instead of 0.026; a TARN, 0.149 instead of 0.035. QuantLib's test of callable swaps needs this: its `MultiStepNothing` finishes at once. | run |
| 93 | The same classes end when the products that evolve at a step are finished, even if others are not. | same, `68`, `66` | A swap is worth 0 next to a payment made before its first fixing. | run |
| 94 | `SingleProductComposite` makes room for one product's cash flows from each component, which may hold several. | `products/singleproductcomposite.cpp:32` | Room for 1 cash flow where 6 are written. | run |
| 95 | `CallSpecifiedMultiProduct` and the pathwise one: at a step that is only the strategy's, the cash flows of the step before are left, and paid again. | `products/multistep/callspecifiedmultiproduct.cpp:156`-`160`, `products/pathwise/pathwiseproductcallspecified.cpp:144`-`147` | A swap that is never called is worth 0.0027 instead of 0.0004 if the strategy looks at the rates between fixings. | run |
| 96 | `MultiStepTarn`: the floating leg's payment times are ignored; those of the other leg are copied twice. | `products/multistep/multisteptarn.cpp:50` | The same value whatever the floating leg's times. | run |
| 97 | `LogNormalFwdRateBalland` and `LogNormalFwdRateiBalland`: the drift of every step is taken at the mean of the rate at its end and *today's*, not the one at its start, and the displacement is left out of the mean. | `evolvers/lognormalfwdrateballand.cpp:127`, `lognormalfwdrateiballand.cpp:119`, `135` | Forwards worth 0 come out up to 5 standard errors away (volatility 40%, two-year periods), and smaller steps don't help. NaN for a negative forward. | run |
| 98 | `SwapForwardBasisSystem`: compares with the number of rate times less 3, which is unsigned. With only two rate times it reads past the end. | `callability/swapforwardbasissystem.cpp:86` | NaN. | run |
| 99 | The same class gives the number of functions as 10 at the exercise before the last, where it has 6. | same, `52`-`56` | Only the number reported is wrong. | run |
| 100 | `MarketModelPathwiseSwap` refuses a single strike, which it means to repeat for all periods: it checks the size of the argument, not of its copy. | `products/pathwise/pathwiseproductswap.cpp:59` | Fails. | run |
| 101 | `rateVolDifferences` divides the variance of the `i`-th rate by the `i`-th evolution time, and `rateInstVolDifferences` checks the index of a rate against the number of steps. | `marketmodeldifferences.cpp:50`, `68` | 0.21 instead of 0.15 with two steps a period; a valid rate refused when there are fewer steps than rates. | run |
| 102 | `coterminalSwapPseudoRoots` is declared with three arguments and defined with two. As defined, it would use the next step's volatilities and take the correlations as their own root. | `marketmodeldifferences.hpp:42`, `.cpp:88` | A program that calls it doesn't link. | run |

## Wrong results in `ql/experimental`

### Asian, forward-start and barrier options

| # | What is wrong | Where (`experimental/`) | Effect | Evidence |
|---|---|---|---|---|
| 23 | Discrete geometric Asian, Heston: the principal value of a complex logarithm whose argument winds around zero. | `asian/analytic_discr_geom_av_price_heston.cpp:195` | One fixing in 10 years: 36.17 for an option worth 31.84. In 20 years: 41.52 for 37.39, or NaN. | run |
| 24 | Same engine: a limit for a vanishing root is tested on `kappa² - 2 sigma²` instead of on the root itself. | same, `82` | 3.95 instead of 10.09 for a model that meets it. | run |
| 25 | Same engine: the Fourier integral stops at 100. | same, `49` | Some seasoned puts are negative (−0.0101). | run |
| 26 | Continuous geometric Asian, Heston: the same logarithm. | `asian/analytic_cont_geom_av_price_heston.cpp:205` | At 10 years: 18.25 for an option worth 17.43. At 20 years: 14.24 for 16.19. | run |
| 27 | Forward-start Heston: the variance on the reset date is integrated with 128 points from 0 to at least 2, however narrow its distribution. | `forward/analytichestonforwardeuropeanengine.cpp:79`, `149` | NaN for a reset 1 or 2 days away. With a 6-month reset the density adds up to 1.000187, for an error of up to 3.5e-3 on a spot of 100. | run |
| 28 | Same engine: divides by `kappa - rho sigma`. | same, `115`-`116` | Fails for `kappa = rho sigma`, a valid model. | run |
| 29 | Perturbative barrier, second order: five slips. In the trivariate normal, `sqrt(BA - R*BB)` for `(BA - R*BB)²`, and a half where the integrand should vanish. In the derivatives, two square roots too many, a function used in place of its derivative, and an exponent with the wrong time. | `barrieroption/perturbativebarrieroptionengine.cpp:1250`-`1270`, `616`, `697`-`755` | An error of second order in the rates, which should be of third. 1.2e-6 in QuantLib's own test case. | run |
| 30 | Same engine: its private bivariate normal (`ND2`) has `(1 - XS)²` for `sqrt(1 - XS)`. | same, `1398` | Off by up to 4e-3 for correlations just above 0.925, which moves first-order prices by up to 2e-6. | run |
| 31 | Suo-Wang double barrier: the strike may be outside the barriers. | `barrieroption/suowangdoublebarrierengine.cpp` | −0.339 for a call struck at 130 with a barrier at 120. | run |
| 32 | Same engine: the result `rebateIn` is not a price. | same, "`rebateIn +=`" | A rebate of 2 can come to −9.57. | run |
| 33 | Vanna-volga double barrier: the smile is built with the foreign discount factor for both currencies. | `barrieroption/vannavolgadoublebarrierengine.hpp:144`-`145` | Up to 1.1e-4 in the test's cases, whose expected values include it. | run |
| 34 | Vanna-volga single barrier: with a rebate, the knock-out is still capped by the vanilla, and the knock-in is the vanilla less the knock-out. | `barrieroption/vannavolgabarrierengine.cpp:328`-`345` | Wrong with a rebate. | source |

### Variance gamma and variance options

| # | What is wrong | Where (`experimental/`) | Effect | Evidence |
|---|---|---|---|---|
| 35 | `VarianceGammaEngine`: for a maturity below `nu` the density is infinite at zero, and a fixed rule misses part of it. | `variancegamma/analyticvariancegammaengine.cpp:113`-`125` | 1.806 instead of 2.360 in QuantLib's own `testSingularityAtZero`, which doesn't check the price. | run |
| 36 | Same engine: the range ends at `15 sqrt(nu t)`, short of the mean if `nu < t/225`. | same, `113` | Fails. | run |
| 37 | `FFTEngine`: the grid of strikes is centred on 1, with a width set by the largest strike. | `variancegamma/fftengine.cpp:114`-`119` | 0.88 instead of 0.052 for a spot of 1; 0.178 instead of 0.259 for a spot of 5. | run |
| 38 | `FFTEngine`: any striked payoff is priced as a plain vanilla one. | same, `39`-`41`, `165`-`171` | A digital gets the price of a vanilla option. | run |
| 39 | `IntegralHestonVarianceOptionEngine`: the frequencies stop at a fixed point, and the imaginary part left must be below 1e-12. | `varianceoption/integralhestonvarianceoptionengine.cpp:193` | Fails for valid models (`sigma` 0.4, `theta` 0.06, `kappa` 1.5). | run |

### Rates, inflation and bonds

| # | What is wrong | Where (`experimental/`) | Effect | Evidence |
|---|---|---|---|---|
| 40 | CMS spread pricer: for negative strikes the two rates are exchanged but not their shifts. | `coupons/lognormalcmsspreadpricer.cpp:272`-`273` | With unequal shifts, a coupon floored at −0.4% comes to 4.06% when the spread is about 0.02%. | run |
| 41 | Same pricer: the formula is chosen by the sign of the strike without its shifts. | same, `259` | NaN for geared spreads and unequal shifts. | run |
| 42 | Same pricer: without a discount curve given, the first coupon's is kept for all later ones. | same, `154`-`155` | Later coupons on another index are discounted on the wrong curve. | source |
| 43 | CPI cap/floor surface: growth is raised to the *number* in the maturity, whatever its unit. | `inflation/cpicapfloortermpricesurface.hpp:248`, `252` | With maturities in months, a cap worth 0.063 comes to 1.38. | run |
| 44 | Same surface: put-call parity is applied per unit of nominal to prices quoted for another nominal. | same, `261`, `267` | 53.67 instead of 632 for a nominal of 10,000. | run |
| 45 | Tree callable bond: the type of each call or put is read by its place in the full schedule, its price by its place among those to come. | `callablebonds/discretizedcallablefixedratebond.cpp:179` with `callablebonds/callablebond.cpp:447`-`451` | Once a put has expired, the next call is priced as a put: 1079.97 instead of 1066.50. | run |
| 46 | Black callable bond: the forward price is grown from the curve's date, though the value is at settlement. | `callablebonds/blackcallablebondengine.cpp:145` | 575.38 instead of 575.75. | run |
| 47 | Same engine: a coupon trading ex is subtracted from the forward price, though the value doesn't include it. | same, `50`-`72` | The bond costs the same with and without that coupon. | run |
| 48 | `TenorSwaptionVTS`: the strike is divided by the annuity ratio after the rates' difference is removed. | `basismodels/tenorswaptionvts.cpp:130`-`131` | With different fixed legs, an at-the-money strike is not mapped to the base swap's. | run |
| 49 | Same class: the swap length is cut to whole years (the cast binds before the product with 12). | same, `49` | A swap of 18 months is taken for one of 12. | run |
| 50 | `SwaptionCashFlows` takes a leg with a changing notional, though it only exchanges the first and the last. | `basismodels/swaptioncfs.cpp:49`, `83` | A wrong value, without an error. | source |

### Credit and catastrophe bonds

| # | What is wrong | Where (`experimental/`) | Effect | Evidence |
|---|---|---|---|---|
| 51 | Loss distributions: an attachment point inside a bucket is moved to the bucket's lower edge. | `credit/distribution.cpp:236`-`254` | A senior tranche's premium about 14% too high in one check. Rounding can move one that is on an edge by a whole bucket. | run |
| 52 | CDO engines: the result `fairPremium` has the wrong sign for both the protection leg and the upfront. | `credit/integralcdoengine.cpp:114`-`119`, `credit/midpointcdoengine.cpp:111`-`116` | Negative premiums. `SyntheticCDO::fairPremium` has the right formula. | source |
| 53 | `SyntheticCDO::fairUpfrontPremium` is not discounted, though the engines discount the upfront. | `credit/syntheticcdo.cpp:116`-`119` | Pricing at the fair upfront doesn't give zero when it is paid later. | source |
| 54 | CDO and nth-to-default engines: the expected loss (CDO) and the discounted upfront (both) are taken at the start of the first period, though it may be in the past. | `credit/integralcdoengine.cpp:48`-`53`, `credit/integralntdengine.cpp:157`-`163` | Fails until the first premium is paid. | run |
| 55 | `IntegralNtdEngine`: the upfront is on the basket's notional, not the swap's. | `credit/integralntdengine.cpp:159` | Wrong when the two differ. | source |
| 56 | Homogeneous pools and the nth-to-default engine use the first name's loss or recovery for all. | `credit/homogeneouspooldef.hpp`, `credit/integralntdengine.cpp:102` | Wrong, without an error, for unequal names. | source |
| 57 | Loss models point back at the last basket they were used with, and compare it by address. | `credit/basket.cpp`, `credit/defaultlossmodel.hpp:150` | A basket built where a freed one was gets the old one's losses. | run |
| 58 | `BetaRisk`: each event is drawn from the start of the period instead of from the event before. | `catbonds/catrisk.cpp:113` | 19 events a year where 3 are expected, in no order (87% of paths). | run |
| 59 | `EventSet`: 29 February is looked for in common years. | `catbonds/catrisk.cpp:40`-`44` | Fails to build the period. | source |
| 120 | `InterpolatedAffineHazardRateCurve` starts the model from the square of its initial value, whatever the model. | `credit/interpolatedaffinehazardratecurve.hpp:297` | Survival for a year 0.9849 instead of 0.9667 (CIR from 2%, plus 1%). Curves bootstrapped with it still reprice their CDS. | run |
| 121 | `OneFactorAffineSurvivalStructure` gives 0 as its hazard rate and its density. | `credit/onefactoraffinesurvival.hpp:142` | With a survival probability of 0.91 at three years. | run |
| 122 | `RiskyAssetSwapOption` prices the payer's option as the receiver's, and the reverse. At zero volatility it gives NaN. | `credit/riskyassetswapoption.cpp:42`-`45` | 4.51 for the right to pay fixed and receive 1% over the floating rate when the market gives 2%, worth 0.004. | run |
| 123 | `RiskyAssetSwap`: the annuity of the fixed leg is that of the fixed day counter on the dates of the *floating* leg. The fair spread, which the floating leg pays, is divided by it. | `credit/riskyassetswap.cpp:93`-`101`, `177` | Wrong when the two legs differ. | source |
| 124 | The same class loses a day of recovery in each period: the first day of each adds nothing and the last one is left out. | same, `111`-`138` | About 1e-4 of the nominal. | source |
| 125 | `SpreadedHazardRateCurve` and `FactorSpreadedHazardRateCurve` drop the jumps of the original curve. | `credit/spreadedhazardratecurve.hpp:92`, `credit/factorspreadedhazardratecurve.hpp:90` | With a spread of zero, 0.961 for a survival probability of 0.865. | run |
| 126 | `BinomialLossModel`: the variance that the adjustment should keep is scaled by the number of names, not by its square, and one of the terms lacks the mean. | `credit/binomiallossmodel.hpp:207`-`211` | 25.83 for an expected loss of 26.11; corrected, 26.15. | run |
| 127 | `SaddlePointLossModel::expectedTrancheLoss` is the tranche's part of the expected loss, not the expected loss of the tranche. | `credit/saddlepointlossmodel.hpp:504` | 29.79 instead of 26.11, and 93.9 instead of 76.0 for the equity. Right for the whole portfolio. | run |
| 128 | The same class's expected shortfall is wrong for any tranche. | same, `1230`, `1329` | 0.9 for a tranche that loses all of its 30. | run |
| 129 | `RecursiveLossModel`: the loss distribution takes the attainable losses for consecutive multiples of its unit. The percentile for 0 or 1 is a probability, not a loss. | `credit/recursivelossmodel.hpp:216`-`228`, `244`-`245` | Median loss of 5.24 instead of 96 in a portfolio of unequal names. The expected losses are right. | run |
| 130 | `Distribution::expectedShortfall` counts the bucket of the percentile in the sum but not in the probability it divides by, and reads before the array if it is the first. The pool models use it. | `credit/distribution.cpp:328` | 40.5 for the mean of a distribution, which is 24; 29.4 for a tranche that loses all of its 30. | run |
| 131 | `ManipulateDistribution::convolve` assigns the products that it should add up. | same, `308` | The probabilities add up to 0.25. | run |
| 132 | `Distribution::cumulativeDensity` reads before the array in the first bucket. | same, `220` | Undefined behaviour. | source |
| 133 | The polar Student-t sampler of `LatentModel` gives every factor a copy of the same generator, and doesn't scale the numbers to unit variance. | `math/latentmodel.hpp:785`, `790`, `792` | 28.25 for an expected loss of 25.94. | run |
| 134 | `RandomDefaultLM` and `RandomLossLM` look for the default time with a solver, on a function that moves a day at a time, so it may be a day off. Defaults on the last day are not counted. | `credit/randomdefaultlatentmodel.hpp:939`, `246`; `credit/randomlosslatentmodel.hpp:185` | 26.1135 instead of 26.1162. | run |
| 135 | Their statistics: of two names that default on the same day only one is counted (`probsBeingNthEvent`); the default correlation divides by n-1 and n; and the greatest loss is not a valid percentile. | `credit/randomdefaultlatentmodel.hpp:270`, `326`, `611` | Probabilities of being the second to default that add up to 0.59405 instead of 0.5944; a correlation of 1.00008 of a name with itself; an error, and NaN for the shortfall. | run |
| 136 | `RandomLossLM` keeps the recoveries in 8 bits. | `credit/randomlosslatentmodel.hpp:45` | They are multiples of 1/256, and a full recovery becomes 0. | source |
| 137 | The same class draws the recovery with the default probability of the day after rounding, not that of the default simulated. | same, `213` | 24.058 instead of 24.0595, together with 134 and 136. | run |
| 138 | `SpotRecoveryLatentModel::expCondRecovery` uses the factor weights of the default for the recovery. | `credit/spotlosslatentmodel.hpp:237`-`239` | An expected loss of 0.1402 for a name whose loss should be 0.1328. | run |
| 139 | The same class takes the sum of the squares of the products of the weights for the square of their sum. | same, `366`-`371` | Wrong with two factors or more. | source |
| 140 | The same class's `expectedLoss` and `conditionalExpLossRRInv` call a function that doesn't exist. | same, `315` | A program that calls them doesn't compile. | run |
| 141 | `BaseCorrelationTermStructure` is documented to take a row for each maturity, and takes one for each loss level. It extrapolates even when told not to, and never checks the levels or the correlations. | `credit/basecorrelationstructure.hpp:54`, `114` | 0.3 where the documentation says 0.2; a correlation of 3.7 outside of the surface. | run |
| 142 | `Basket::remainingProbabilities` gives those of the first names, not of those still alive. | `credit/basket.cpp:215`-`222` | After the default of the first of ten names, it has that name's and lacks the last one's. | run |
| 143 | `Basket::expectedTrancheLoss` adds the settled loss of the whole portfolio to that of the tranche. The attachment point left is raised to that loss, but the later losses are counted from zero. | same, `327`, `292`-`300` | 71.3 for a tranche from 95 to 380 after a loss of 60, which hasn't reached it; the right value is 79.5. | run |
| 144 | The one-factor copulas with a Student-t factor cut its distribution at 10. | `credit/onefactorstudentcopula.cpp:51`-`52`, `79`-`80`, and the other two classes | Conditional probabilities that average 0.1986 for one of 0.2. | run |
| 145 | `OneFactorCopula` takes negative correlations, whose square root it needs. | `credit/onefactorcopula.hpp:105` | NaN. | run |
| 146 | `RecoveryRateQuote::conventionalRecovery` reads past its table for `NoSeniority`. | `credit/recoveryratequote.hpp:37` | Undefined behaviour; 0 in one run. | run |
| 147 | An event that hits all the debt (`NoSeniority`) triggers only the contracts on any seniority. | `credit/defaultevent.cpp:127` | A bankruptcy so described is not a default for a senior contract. | run |
| 148 | `CDO` adds the losses of its names to a variable without an initial value, and `LossDistBinomial::volume` is never set. | `credit/cdo.cpp:77`, `credit/lossdistribution.hpp:104` | `CDO::lgd` and `volume` return anything. | source |

### Local-volatility models, energy and commodities

| # | What is wrong | Where (`experimental/`) | Effect | Evidence |
|---|---|---|---|---|
| 60 | `NormalCLVModel` interpolates on decreasing abscissas, which its Lagrange interpolation doesn't support. | `models/normalclvmodel.cpp:131` | NaN exactly at a collocation point. | run |
| 61 | Same model: `collocationPointsX` leaves out the effect of the maximum probability, which the mapping includes. | same, `80` against `129` | The two lists of points don't match. | source |
| 62 | `SquareRootCLVModel`: with probability bounds the linear map has the wrong intercept (`xMin - x.front()` for `xMin - a x.front()`). | `models/squarerootclvmodel.cpp:94` | The first point is 3.58 where the lower bound is 6.22. | run |
| 63 | Same model: the end of the map is dereferenced before it is tested. | same, `163`-`170` | Undefined behaviour after the last maturity. | source |
| 64 | `GaussNonCentralChiSquaredPolynomial` works from raw moments, which cancel in double precision. | `math/gaussiannoncentralchisquaredpolynomial.cpp` | Nodes off by up to 0.01 for 8 points at a non-centrality of 176. | run |
| 65 | Virtual power plant engine: the plant also generates at the steps of the time grid. | `finitedifferences/fdsimpleklugeextouvppengine.cpp:157`-`167`, `finitedifferences/fdmvppstepcondition.cpp:66` | Periods are counted more than once: 38163 instead of 23071 with 30 time steps. | run |
| 66 | Storage engine: what is left at the end is valued without the price's shape. | `finitedifferences/fdsimpleextoustorageengine.cpp:52`-`56` | The content is valued at a price other than the market's. | source |
| 67 | `KlugeExtOUProcess::diffusion` writes to row `size()` and column `factors()`. | `processes/klugeextouprocess.cpp:70`-`71` | Writes past the end of the matrix. | source |
| 68 | `ExtOUWithJumpsProcess::diffusion` has 2 columns for 3 factors. | `processes/extouwithjumpsprocess.cpp:77` | A matrix of the wrong size. | source |
| 69 | `FdOrnsteinUhlenbeckVanillaEngine` takes dividends off the exponential of the process's value, which is not the underlying. | `finitedifferences/fdornsteinuhlenbeckvanillaengine.cpp:116` | Wrong with discrete dividends. | source |
| 70 | Unit conversions: two known factors are the wrong way round. | `commodities/unitofmeasureconversionmanager.cpp`, `addKnownConversionFactors` | One gallon is 42000 thousand barrels, and one litre is 3.78541 gallons. | source |
| 71 | Same class: the search through other units doesn't pass on the list of units already visited. | same, `190` | Endless recursion if there is a cycle and no conversion. | source |
| 103 | `GaussianQuadMultidimIntegrator` for vector functions: the value at the first node isn't multiplied by its weight, since `for_each` ignores what the function returns. | `math/multidimquadrature.hpp:62` | 2.50 instead of 2.64 at order 3 in three dimensions; the error shrinks at higher orders if the function does at the edge. | run |
| 104 | `IsotropicRandomWalk` is not isotropic in three dimensions or more: all the angles are uniform, which favours the first component. | `math/isotropicrandomwalk.hpp:63` | Mean squares of the components of a unit step: 0.50, 0.25, 0.25 instead of 1/3 each. | run |
| 105 | `DistributionRandomWalk` gives the same seed to the two generators for the length and the direction, which are the same algorithm. In three dimensions the length is a function of the last angle. | `math/fireflyalgorithm.hpp:212` | All steps longer than 4 times the minimum have positive second and third components. | run |
| 106 | `GlobalTopology`: particles follow the *worst* of the swarm, and that one follows the point at zero. | `math/particleswarmoptimization.hpp:353`, `360` | With values 5, 3, 8, 1, 9, 7, 2, 6 all follow the one with 9. | run |
| 107 | `KNeighbors`: a particle that is the best of its neighbours follows the first of the swarm, not itself. Also, the neighbours are the K+1 before it and the K-1 after it. | `math/particleswarmoptimization.cpp:211`-`215` | With the same values and K = 1, the one with 1 follows the one with 5. | run |
| 108 | `ClubsTopology`: particles follow the one whose number is that of the best *club*. | same, `361` | With 3 clubs all follow the first particle. | run |
| 109 | The same class ignores the minimum and the maximum number of clubs, so the best particles end up in none; and it may not see the worst member of a club if it looks at it first. | same, `308`, `335` | With a single club, the best particle leaves it, and its value becomes the largest number. | run |
| 110 | The same class draws the first clubs from 1 to their number, but uses them as indexes from 0: none gets the first club, and the last one is out of range. | same, `251` | Undefined behaviour, unless all particles are in all clubs. | source |
| 111 | `DecreasingInertia` never decreases, as it doesn't count the iterations, and reads the number of particles without having set it. | `math/particleswarmoptimization.hpp:211`-`218` | 1 at each of four iterations. | run |
| 112 | `AdaptiveInertia`: the counter is unsigned and goes below zero when the swarm improves, so the inertia is halved when it should be doubled. | `math/particleswarmoptimization.cpp:187` | 1, 0.5, 0.25, 0.125 in a swarm that keeps improving. | run |
| 113 | `ParticleSwarmOptimization`: if the two coefficients add to less than 4, the constriction factor is NaN, which isn't checked. Exactly 4 is refused, although it is valid. | same, `36` | The best of the starting points is returned. | run |
| 114 | The same class and `FireflyAlgorithm`: beyond 32 Sobol' dimensions (16 parameters for the former) the starting points depend on the time, whatever the seed. | same, `69`; `math/fireflyalgorithm.cpp:53` | The example gives 2.0e-9 and 1.8e-9 in two runs. | run |
| 115 | `FireflyAlgorithm`: values are sorted, but then read and written as if they were still in the order of the fireflies, so they end up with each other's values. | `math/fireflyalgorithm.cpp:153`-`156`, `199` | After 3 iterations, the value of none of 20 fireflies is that of its position. | run |
| 116 | The same class: a firefly isn't attracted to the one just better than itself. | same, `237` | 171 attractions among 20 fireflies instead of 190; the second best doesn't move towards the best. | run |
| 117 | The same class, with differential evolution alone: choosing a random firefly as the base copies it over the previous one, through a reference. | same, `118`-`123` | 15 of 20 fireflies have the value of another position. | run |
| 118 | The same class: the fireflies for differential evolution are chosen by their number, not among the worst. With only one it never ends, and with two it can't if the best is one of them. | same, `36`, `127`-`130` | Never ends. | run |
| 119 | `DecreasingGaussianWalk` decreases the steps one firefly later at each iteration. | `math/fireflyalgorithm.hpp:265` | With 4 fireflies, after 4 steps, then every 5. | run |

### Baskets on paths, volatility surfaces, coupons and generalized Hull-White

| # | What is wrong | Where (`experimental/`) | Effect | Evidence |
|---|---|---|---|---|
| 149 | `LongstaffSchwartzMultiPathPricer` fits the exercise at a date with the lowest value at the next one as its bound, and prices with the bound of the date itself. | `mcbasket/longstaffschwartzmultipathpricer.cpp:135` | 69.90 instead of 70.13 for an option with a large payment on the way; a few thousandths in ordinary ones. | run |
| 150 | `IrregularSwaption::impliedVolatility` always fails, with "wrong argument type". | `swaptions/irregularswaption.cpp:130` | No implied volatility. | run |
| 151 | `IrregularSwap::fairRate` and `fairSpread` are 0; the formulas are commented out. | `swaptions/irregularswap.cpp:189`, `194` | 0 for every swap. | run |
| 152 | `AbcdAtmVolCurve` gives no volatility before the first fitted tenor or after the last, even when told to extrapolate, though its formula has one and `maxDate` may be later. | `volatility/abcdatmvolcurve.cpp` | Fails at 3 months when the first tenor is 6 months. | run |
| 153 | The same class's list of fitted tenors is never cleared. | same, `122` | 5 tenors, then 10 and 15 as the evaluation date moves. | run |
| 154 | `SabrVolSurface` cuts the time times 365 to a whole number of days. | `volatility/sabrvolsurface.cpp:120` | The smile of the day before for 125 of 2,100 dates, the first one three days ahead. | run |
| 155 | `InterestRateVolSurface::optionDateFromTenor` takes its dates from the index, but it hides the method of the base class instead of overriding it, so volatilities by tenor are at other dates. | `volatility/interestratevolsurface.hpp:69` | 17 instead of 13 November 2025 for 30 months. | run |
| 156 | The no-arbitrage SABR interpolation stores its best parameters and calculates with those of the last fit tried. ZABR and SVI have the same structure and were not run; SABR isn't affected. | `../math/interpolations/xabrinterpolation.hpp:230` | At the money 6.0% instead of 30.0%. | run |
| 157 | `StrippedCappedFlooredCoupon`: with a negative gearing the option has the wrong sign. | `coupons/strippedcapflooredcoupon.cpp:57`-`63` | The stripped floor is −0.00094 when it adds 0.00094 to the coupon. | run |
| 158 | `ProxyIbor` multiplies by the spread instead of adding it. | `coupons/proxyibor.hpp:57` | Forecasts 0 without a spread, and 0.00007 for a rate of 3% plus 0.2%. | run |
| 159 | `DigitalCmsSpreadLeg`, `DigitalIborLeg` and `DigitalCmsLeg` read `nakedOption_` without having set it unless `withNakedOption` was called. | `coupons/digitalcmsspreadcoupon.hpp:104`, `../cashflows/digitaliborcoupon.hpp:106`, `../cashflows/digitalcmscoupon.hpp:106` | Undefined behaviour: the coupon may be left out. | source |
| 160 | `BlackIborQuantoCouponPricer` reads the volatility of the exchange rate at a strike equal to the interest rate. | `coupons/quantocouponpricer.cpp:45` | Wrong with a smile. | source |
| 161 | `ExtendedBlackScholesMertonProcess`, Euler: the drift lacks half the variance. | `processes/extendedblackscholesprocess.cpp:62` | A mean of 91.70 for a forward of 90.68. | run |
| 162 | The same class, Milstein: the correction has the volatility where its slope should be. | same, `58` | 99.02 instead of 99.59 with a constant volatility, which has no correction. The mean is 90.71. | run |
| 163 | The same class: Euler and predictor-corrector fail if the volatility depends on the strike. The latter would also have the wrong mean, since the drift isn't corrected for the slope. | same, `62`-`66`, `80` | "not implemented". | run |
| 164 | `VegaStressedBlackScholesProcess` leaves the stress out of `evolve` and `stdDeviation` if the volatility doesn't depend on the strike. | `processes/vegastressedblackscholesprocess.cpp:101` | 0.15 for a standard deviation of 0.175. | run |
| 165 | `LinearFlat`: the primitive goes on with the slope of the nearest segment outside the nodes, where the function is flat. | `shortrate/generalizedhullwhite.hpp:366` | 10 instead of 11 two years after the last node. | run |
| 166 | `GeneralizedOrnsteinUhlenbeckProcess` takes negative speeds as zero in the variance, and refuses negative initial values and levels. | `shortrate/generalizedornsteinuhlenbeckprocess.cpp:30`, `61` | 0.00050 instead of 0.00086. | run |
| 167 | `GeneralizedHullWhite` with a function of the rate, such as its logarithm, gives the bond prices of the model without it. | `shortrate/generalizedhullwhite.cpp:181`, `199` | A swaption worth 0.2755 by Jamshidian's engine and 0.0145 on a tree. | run |
| 168 | The same class prices an option on a bond that starts after the option's maturity as if it started then. Jamshidian's engine asks for such bonds. | same, `181` | 0.02178 for a swaption on a swap that starts two days after the exercise; 0.02168 in `HullWhite` with the same parameters. | run |
| 169 | The same class's `HWdynamics` uses the speed and the volatility of time zero for all times. | `shortrate/generalizedhullwhite.hpp:303`, `shortrate/generalizedhullwhite.cpp:125` | Wrong unless both are constant. | source |
| 170 | The same class integrates the bond's sensitivity to the rate with the value at the end of each step, next to Simpson's rule for the rest. | `shortrate/generalizedhullwhite.cpp:145` | 0.31726 instead of 0.31725 for a bond of 28 years. | run |
| 171 | `FdmDupire1dOp::apply_mixed` returns its argument. There is no mixed derivative, so it should be zero. | `finitedifferences/fdmdupire1dop.cpp:47` | 0.0036705 instead of 0.0036521 with the Craig-Sneyd scheme. QuantLib itself only uses Douglas's. | run |

## Faults in QuantLib's own tests

These let some of the defects above through.

| # | What is wrong | Where (`test-suite/`) | What it hides |
|---|---|---|---|
| T1 | `testHestonAnalyticalVsMCPrices` advances its loop index a second time inside the loop. | `forwardoption.cpp:792` | A moneyness of 1 is never tested. The control variate is checked against another moneyness's tolerance. |
| T2 | The zero-coupon bonds' errors in an asset-swap test are computed from the CMS bonds' prices. | `assetswap.cpp:996` | The zero-coupon bonds are not tested there. |
| T3 | `testDirect` expects the two reversed factors. | `commodityunitofmeasure.cpp:118`, `134` | Defect 70. |
| T4 | `testSingularityAtZero` prices the option and checks nothing. | `variancegamma.cpp` | Defect 35. |
| T5 | The zero-volatility cases list an expected delta and never compare it. | `blackcalculator.cpp:373`, `bacheliercalculator.cpp:446` | Defect 2. The Bachelier column is also wrong itself. |
| T6 | The second-order perturbative tests expect 0.8943769, the engine's own value. The price is 0.8943757. | `barrieroption.cpp:1345`, `1352` | Defect 29. |
| T7 | The vanna-volga double-barrier values were made with the wrong smile. | `doublebarrieroption.cpp` | Defect 33. |
| T8 | The criterion `round(10 (error - tol)) / 10 > 0` accepts errors up to 0.05. | `cms_normal.cpp:320`, `380` | Nothing: the strict bound holds too. |
| T9 | One point compares with a NaN (0/0 at the cut-off), and `fabs(NaN) > tol` is false. | `ultimateforwardtermstructure.cpp` | That point is not tested. |
| T10 | The average *calibration* error is compared with the bound for the average local-volatility error. | `andreasenhugevolatilityinterpl.cpp:253` | With piecewise constant volatilities that error is 0.00049, above the 0.00035 asked for. |

## Kept in the port

Faults copied on purpose, so that values can be compared with QuantLib's.

| # | What is wrong | Where (`ql/`) | Effect |
|---|---|---|---|
| K1 | `MCLongstaffSchwartzEngine` means to calibrate from the pricing seed plus 1768237423, but compares a `Null<Size>()` default with `Null<Real>()`, which never match. | `pricingengines/mclongstaffschwartzengine.hpp:148` | It always calibrates from seed 2147483647. The prices are valid; only the seeding is not as documented. |
| K2 | `FdHestonVanillaEngine` gives the dividend curve as the risk-free one, and the reverse, to the helper that places the grid. | `pricingengines/vanilla/fdhestonvanillaengine.cpp:126`-`128`, `140`-`142` | A grid placed slightly off. No tested value changes. |
| K3 | Binary barrier options below machine-epsilon variance: the probabilities become indicators that ignore whether the option is a call or a put and the barrier's direction. | `pricingengines/barrier/analyticbinarybarrierengine.cpp:225`-`240` | A wrong value or NaN, for `sigma sqrt(T)` below 1.5e-8 only. |
| K4 | The pool loss models count each loss as if it were at the upper edge of its bucket, and leave out the last bucket, in the expected loss of a tranche. | `experimental/credit/distribution.cpp:204`-`217` | 126.3 for an expected loss of 116.3 with 100 buckets, and 116.5 with 5,000. The distribution of the losses is right in the port. |

## Where the evidence is

The tests that pin each corrected value are named in `TEST_PARITY.md` under the
matching test file, and the engine's own documentation says how it differs.
The values marked *run* come from small programs linked to a build of 1.44.
Those that remain are in [`tools/quantlib-defects`](tools/quantlib-defects),
whose `README.md` says which defect each one shows. None of them reproduces
7, 8, 30, 33, 51 or 54.
