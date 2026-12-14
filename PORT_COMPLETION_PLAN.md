# What is not ported yet, and a plan to finish

Baseline: QuantLib 1.44, without `ql/legacy/` (out of scope). As of 2026-12-13.

## Where things stand

The port is not complete. Each phase was gated on QuantLib's *test suite*, not
on the library itself, so code that no C++ test uses was never ported, and
nothing recorded it as missing except a few notes in `TEST_PARITY.md`.

1. **Library code with no Rust counterpart.** Every class in the 1326
   non-legacy headers was looked up in the Rust sources. After setting aside
   renames and C++ plumbing, 139 headers were missing entirely. With their `.cpp`
   files they came to 34,000 lines out of 430,000, counting comments and
   licences. Another 28 were ported in part. More than half of it is in
   `ql/experimental`. `LIBRARY_PARITY.md` has the count as it stands.
2. **Rate helpers that only the tests could use** (moved to the library in
   Stage 1). `SwapRateHelper`, `FuturesRateHelper`, `BMASwapRateHelper`,
   `FxSwapRateHelper`, `FixedRateBondHelper` and `FuturesConvAdjustmentQuote`
   were only in the tests of `rustingale-termstructures`, so a user couldn't
   build an ordinary swap curve with them.
3. **Pricers that are not engines** (the equity ones done in Stage 2, the rates ones in
   Stage 3). These existed in `rustingale-models` with
   their own arguments, and couldn't price the corresponding instrument: Bates
   (four variants), COS Heston, time-dependent Heston, GJR-GARCH, H1-Hull-White,
   Jamshidian, G2 and Gaussian 1-d swaptions, and the analytic and Gaussian 1-d
   caps and floors.
4. **Test files marked complete that were not.** `TEST_PARITY.md` said, until
   Stage 0:
   - `hestonmodel.cpp` was `[x]`, but 23 of its 39 cases have no Rust test (finite differences, expansions, exponential fitting, the
     probability-density engine, control variates, optimal alpha; done in Stage 2).
   - `hestonslvmodel.cpp` was `[x]`, though its own note said the barrier and
     forward-skew cases were deferred. They were not taken up later: 7 of its 19
     cases have no Rust test (done in Stage 2).
   - `quotes.cpp` was `[~]`, with two quotes promised for Phase 6A that were not
     done (done in Stage 1).
5. **The `rustingale` crate didn't export everything.** `models` and `methods`
   were missing (done in Stage 0).

How sure this is: classes, functions and methods were compared by name with a
script, and what it didn't find was sorted by hand. The arguments of methods and
constructors were not compared, so an option that C++ has may still be missing.
The test cases of the two Heston files were compared one by one; those of the
other files only by name.

## The plan

The order puts the parts most people need first, and unblocks the examples as it
goes. The lines are those of the headers to port; in brackets, how many headers
are to port and to complete.

| Stage | What | C++ lines | Examples it unblocks |
|---|---|---:|---|
| 0 (done) | Correct the record and the gate | – | AsianOption, CallableBonds, ConvertibleBonds, DiscreteHedging, FRA, Replication, Repo (done) |
| 1 (done) | Rate helpers, quotes, BMA swap | 1,200 (9 + 3) | Bonds, CDS, FittedBondCurve, MulticurveBootstrapping (done) |
| 2 (done) | Vanilla engines: American and Heston Monte Carlo, Heston expansions, Bates finite differences, Black-Vasicek | 4,200 (18 + 8) | EquityOption (done) |
| 3 (done) | Nonstandard and float-float swaptions, caps and floors on trees, BTP and amortizing bonds, counterparty-risk swap | 5,100 (17 + 8) | BermudanSwaption, Gaussian1dModels, CVAIRS (done) |
| 4 (done) | Market models: pathwise products, cash rebate, model differences, ratchet, TARN, historical analysis | 2,800 (15 + 0) | MarketModels (done) |
| 5 (done) | Particle swarm, firefly, multidimensional integrals | 2,200 (7 + 1) | GlobalOptimizer, MultidimIntegral (done) |
| 6 (done) | Credit: the older CDO, loss statistics of a basket, binomial, recursive, saddle-point, random-recovery and base-correlation loss models; one-factor copulas; risky asset swaps | 8,300 (26 + 6) | LatentModel, BasketLosses (done) |
| 7 (done) | Rest of `ql/experimental`: path-dependent baskets, irregular swaptions, volatility surfaces, coupons, generalized Hull-White | 7,100 (31 + 1) | – |
| 8 (to do later, after 9) | Commodities: curves, indexes, energy swaps and futures | 3,000 (16 + 1) | – |
| 9 | Mutation testing over everything new | – | – |

**Stage 0, what was done**
- The wrong `[x]` marks above were corrected, in `TEST_PARITY.md` and
  `ROADMAP.md`.
- `LIBRARY_PARITY.md` has one line per C++ header, saying where it is in Rust, or
  why it isn't. `tools/library-parity/parity.py` writes it, and the gate fails if
  a header is unaccounted for.
- Methods were compared class by class. This added to the stages: the statistics
  of a credit basket, the older `CDO`, `SwaptionHelper` from dates, CMS-spread
  legs of float-float swaps, the quanto helper of the CIR engine, smile sections
  of equity volatility surfaces, three market-model functions and parsing
  periods.
- `rustingale` exports `models` and `methods`.
- `examples/` is a package outside the workspace that depends only on
  `rustingale`. It has seven programs, and tests that compare what they print
  with the C++ ones.
- `tools/gate.sh` runs the whole gate.

**Stage 1, what was done**
- `rustingale-engines` has the swap, futures, BMA-swap, FX-swap and bond rate
  helpers. The tests that had their own copies now use these.
- The quotes: forward value, last fixing, implied standard deviation (of options
  and of Eurodollar futures), futures convexity adjustment, forward swap.
- `BMASwap`, `FuturesType`, and `Period` read from text such as `1Y6M`.
- The CDS helpers moved from `rustingale-termstructures` to `rustingale-engines`,
  where they use the real `CreditDefaultSwap` and engines. They had a second,
  smaller CDS of their own, without the ISDA model, which the CDS example needs.
- Every yield and default curve can be copied (`snapshot`), so helpers work on
  any of them, not only on the piecewise ones.
- The four examples print what the C++ ones do.

**Stage 2, what was done**
- Engines: American options by least-squares Monte Carlo; European options by
  Monte Carlo under Heston, Bates and GJR-GARCH; Heston expansions, exponential
  fitting and density; Bates by finite differences; Black-Vasicek.
- The equity pricers of point 3 are engines for `VanillaOption`.
- The Fourier pricers have C++'s control variates and optimal contour.
- `SuperFundPayoff`, `SuperSharePayoff`, the sticky and ratchet payoffs,
  `BlackScholesCalculator`, the TR-BDF2 scheme, the zero condition, the forward
  Black-Scholes operator and the two local-volatility surfaces.
- The quanto helper of the CIR engine.
- The 23 cases of `hestonmodel.cpp` and the 7 of `hestonslvmodel.cpp`. C++ has
  four of these 7 commented out; they pass, but take minutes, so the gate leaves
  them out.
- Two more test files marked `[~]` were finished: the Andreasen-Huge one and that
  of the piecewise Black variance surface.
- Eight faults in QuantLib, 72 to 79 in `QUANTLIB_DEFECTS.md`.
- `EquityOption` prints what the C++ one does.

**Stage 3, what was done**
- `NonstandardSwaption` and `FloatFloatSwaption`, with or without a rebate on
  exercise, and their Gaussian one-factor engines: spread over the discount
  curve, exercise probabilities, and the baskets of European swaptions to
  calibrate to (`BasketGeneratingEngine`).
- Float-float swaps take CMS-spread legs. `SwapSpreadIndex` moved to
  `rustingale-indexes`, and the CMS-spread coupons to `rustingale-cashflows`;
  `rustingale-experimental` still exports them.
- Caps and floors: on trees, by Monte Carlo in the Hull-White model, and the
  analytic and Gaussian one-factor pricers as engines. `MakeCapFloor` and its
  counterpart for year-on-year inflation.
- Swaptions: the Jamshidian, G2 and Gaussian one-factor pricers as engines.
  `SwaptionHelper` from an exercise date and an end date.
- `CounterpartyAdjSwapEngine`.
- Italian government bonds (`Btp`, `Ccteu`, the Rendistato basket and its
  equivalent swap), and amortizing floating-rate and CMS bonds.
- The smile section and swaption volatilities of a Gaussian one-factor model,
  and `AbcdSquared`.
- The two parts of `gsr.cpp` that price nonstandard swaptions, left out until
  now without a note.
- Twelve faults in QuantLib, 80 to 91 in `QUANTLIB_DEFECTS.md`.
- The three examples print what the C++ ones do. In `gaussian1d_models` the
  nominals and strikes of the calibration baskets have fewer digits than in
  C++: the others depend on rounding errors.

**Stage 4, what was done**
- Market-model products: ratchet, TARN, cash rebate, coinitial and coterminal
  swaps in one step (`OneStepSwapStrip`), pathwise swap, callable pathwise
  products, and bundles priced as one product.
- `SwapForwardBasisSystem` and `BermudanSwaptionExerciseValue` for least-squares
  Monte Carlo, and the iterative Balland scheme.
- The differences between two models, and pseudo-roots of coterminal swap rates.
- Statistics of historical rates, in `rustingale-models`, and of the forward
  rates bootstrapped from them, in `rustingale-engines`, where the rate helpers
  are.
- Eleven faults in QuantLib, 92 to 102 in `QUANTLIB_DEFECTS.md`. Three were in
  code ported before and now fixed there: the composites, the callable product
  and Balland's scheme.
- `market_models` prints what the C++ example does.

**Stage 5, what was done**
- All of it is in `rustingale-math`, next to the optimizers, integrals and random
  numbers of the core library.
- Particle swarm and firefly optimizers with every topology, inertia, intensity
  and walk of C++; the latter also with differential evolution.
- Random walks in any direction, Lévy flights, Student-t numbers, and the 32-bit
  ziggurat generator.
- Integrals over several dimensions, on a grid and by Gauss-Hermite quadrature.
- Seventeen faults in QuantLib, 103 to 119 in `QUANTLIB_DEFECTS.md`.
- `DifferentialEvolution`, ported before, now keeps its population in the same
  order as QuantLib built with GCC, and gives the same results.
- `global_optimizer` and `multidim_integral`. The first can't print all that the
  C++ one does: `examples/README.md` says where and why.

**Stage 6, what was done**
- All of it is in `rustingale-experimental`.
- Loss models: binomial, recursive, saddle-point, simulated with random
  recoveries, and base correlation. Each has the statistics that it can give:
  loss distribution, percentile, expected shortfall, probability of a loss, and
  the loss split by name. C++ has some of them throw.
- `SimulatedDefaultModel` also gives default times, confidence intervals and the
  order of defaults, with a choice of random numbers.
- Baskets and CDOs some of whose names have defaulted, with the credit events,
  contracts and settlements behind them.
- `OneFactorCopulaPolicy` replaces the four one-factor copulas. With
  `PoolLossModel` and `IntegralCdoEngine` it also replaces the older `CDO`, whose
  values it matches to about 1%, the error of the C++ class.
- Risky asset swaps, options on them, and default curves bootstrapped over them;
  spreaded and affine hazard-rate curves.
- 29 faults in QuantLib, 120 to 148 in `QUANTLIB_DEFECTS.md`, and K4, which the
  port keeps. Because of them much of C++'s output could not be the reference:
  the models are checked against the exact losses of small portfolios.
- `basket_losses` and `latent_model` print what the C++ examples do once
  QuantLib's faults are corrected: see `examples/README.md`.

**Stage 7, what was done**
- Options on paths of several assets, with or without early exercise
  (`PathMultiAssetOption`); irregular swaps and swaptions on them.
- Volatility surfaces for equities, currencies and rates; abcd and SABR ones; the
  no-arbitrage SABR swaption cube, as a model of the cube already there.
- Digital CMS spread legs, stripped caps and floors. The quanto adjustment and
  the proxy index became options of the pricer and the index there were.
- The extended and the stressed Black-Scholes processes, the generalized
  Ornstein-Uhlenbeck process and Hull-White model, whose dynamics now follow
  speeds and volatilities that vary.
- The Dupire operator, glued meshers, generic inflation indexes and helpers for
  year-on-year caps and floors, which bootstrap a volatility curve without a
  `YoYCapFloorPricingProvider`. The stripper still needs one.
- 23 faults in QuantLib, 149 to 171 in `QUANTLIB_DEFECTS.md`. The port corrects all
  of them.

**For each part**
- Most of this has no C++ test, so the reference is QuantLib 1.44 itself: small
  C++ programs give values over several cases, and limits or identities are
  checked where there are any (parity, a simpler model, Monte Carlo).
- The example programs of 1.44 have been run, and their output is the reference
  for the Rust ones.
- Same gate as before. Faults found in QuantLib go to `QUANTLIB_DEFECTS.md`.

## Every unported header

`LIBRARY_PARITY.md` lists every header of QuantLib, with what is missing and the
stage it belongs to. The gate checks that it is up to date.
