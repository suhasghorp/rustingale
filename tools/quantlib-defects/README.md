# Programs behind `QUANTLIB_DEFECTS.md`

Small C++ programs that run QuantLib 1.44 and print what it gives. They were
written while porting, to get reference values and to look into disagreements.
They are terse, print numbers without checking them, and also print many values
that are right. They are not part of the Rust build or its tests.

The numbers below are those of the defects in
[`QUANTLIB_DEFECTS.md`](../../QUANTLIB_DEFECTS.md), which gives the right
values. The first 23 were rebuilt and rerun on 2026-12-12, `vanilla`
and those after it on 2026-12-13.

## Building

They need a build of QuantLib 1.44. With the sources in `reference/QuantLib`
and the build in `reference/build` (neither is in the repository), from this
directory:

```sh
Q=../../reference
g++ -std=c++17 -O1 -w -I$Q/build -I$Q/QuantLib bugs.cpp \
    -L$Q/build/ql -lQuantLib -Wl,-rpath,$(realpath $Q/build/ql) -o /tmp/bugs
/tmp/bugs
```

Most finish within seconds; `hes` takes about a minute, `cdo` 45 seconds and
`ntd` 15.

`credit.patch` corrects 126, 133, 134, 136, 137, the correlation of 135 and the
rounding of 51 in a copy of QuantLib's sources (`patch -p1 < credit.patch` in
its folder). It is how the expected output of the examples `basket_losses` and
`latent_model` was made. All but one of its files are headers: put the copy
first in the include path, and compile its `distribution.cpp` with the program.

`mcbasket.patch` corrects 149 in the same way: compile its
`longstaffschwartzmultipathpricer.cpp` with `mcbasket`.

## What each one shows

| Program | Defects | Where to look in the output |
|---|---|---|
| `bugs` | 1, 2, 3, 4, 9, 11, 58 | Each line says what is wanted. |
| `a` | 5, 6 | `soft_uic` against `hardavg_uic`, the average of ordinary barriers; `holder_put`. |
| `hes` | 24, 25, 27, 28 | The middle line under `DISC kappa^2=2sigma^2`; −0.0101 in the `DISC` block; NaN for resets 1 and 2 days away; the errors for the third model. |
| `hes2` | 23, 26 | One fixing: the vanilla price, then the Asian one. `D` (a fixing every 5 days) against `C`. |
| `dbl` | 31, 32 | Under `suo wang`: the fifth line; the last column of the second and third. |
| `pert` | 29 | With second-order terms the last error should shrink eightfold when the rates' difference halves. |
| `vg` | 35, 36, 37, 38, 39 | `an` against `fft` for K=98, d=9; the `ERR` lines; the `BS` and `digital` blocks. |
| `cmsspread` | 40, 41 | The `matrix` and `geared` blocks. |
| `cpicf` | 43, 44 | The line starting with `months`. |
| `callable` | 45, 46, 47 | `expired put first` against `live`; `deep itm`; the last two `deep itm` lines have equal values. |
| `b2` | 48, 49, 58 | Lines starting with 0 have quarterly base legs; 84 and 90 months give the same. |
| `nan` | 60 | NaN at each node. |
| `rh` | 62 | The first point of `S1` (3.58) is below the lower quantile on line `q` (4.34). |
| `sq` | 64 | The first column against the accurate nodes in `nodes.inc`. |
| `sw` | 65 | `vpp t30` against the first `vpp` line. |
| `vanilla` | 72 to 78 | Each line has the value wanted, except `digital` (the plain one is right) and the last (0.3 both times). |
| `caps` | 80, 81, 82 | `mc col` against `an col` (and `mc floor`); the `ERR` line; `g1d first` against `an first`. |
| `swaptions` | 85 | `cva` less `free`, for the third swap (with a spread) against the first. |
| `btp` | 88, 89 | The repayment of 10.1 under `af.cashflows`; the line `ib fails`. |
| `exotic_swaptions` | 91 | The `r.NPV()` lines starting with 5 and 250 differ from the port's; the one starting with 0 doesn't. |
| `marketmodel_products` | 92 to 101 | `composite: called with rebate` and `composite: tarn` against the same products alone (92); the 0 in `composite: receiver, cash at 0.25` (93); `at most 1 flow` (94); `never called` against `receiver` (95); the two equal values under `tarn` (96); `forwards worth 0` against its standard errors (97); the NaNs under `values` (98); `functions` against `coefficients` (99); `pathwise swap with one strike` (100); the 0.21 and the failure under `rateInstVolDifferences` (101). |
| `optimizers` | 103 to 109, 111 to 113, 115 to 117, 119 | `as vector` at order 3 (103); `mean squared components` (104); `radius above 4` (105); the lines with `follows` (106 to 109); `decreasing over 4` (111); `adaptive, improving` (112); `phi 3` (113); `fireflies whose value` (115, 117); `attractions` (116); `decreasing walk` (119). |
| `hang` | 118 | It has to be stopped. |
| `credit_curves` | 120 to 122, 125 | `affine`: the `cir` column is the model's one, times the deterministic part, for an initial rate of 0.0004 instead of 0.02; `structure`; `option`; `jump original`. |
| `credit_losses` | 126 to 129 | For the tranche 0.03-0.06 `recursive` is exact with equal names (lines starting with 0). `binomial` and `saddle` against it (126 to 128); the percentiles of `recursive` against `random` for `1 ... 0-1` (129). With any argument it shows 57: with all models but `lhp`, all the tranches have the losses of the first. |
| `credit_older` | 130, 131, 144, 145 | `ES` at 0 is the mean, 24 (130); `convolve total` (131); `int` is wanted at 0.2 (144); `negative correlation` (145). |
| `credit_baskets` | 135, 138, 141 to 143, 146, 147 | `nth 2`, `own correlation` and `percentile 1` (135); `instead of` (138); `base correlation` (141); `probabilities` (142); `0.1-0.4` (143); the line `5` of the conventional recoveries (146); `event seniority none` has no settled loss (147). |
| `mcbasket` | 149 | The lines `big` against those of the same program with `mcbasket.patch`. |
| `irregular_swaption` | 150, 151 | `IVERR`; `fair 0 0`. |
| `volatility_surfaces` | 152 to 156 | `t 0.25` and `3M` (152); the line with the counts of tenors (153); `truncated` (154); `sabr 30M`, with `idx` against `cal` (155); `noarb`, where the volatility at 0.03 is 0.05999 (156). |
| `coupons` | 157, 158 | `stripped floor-` against the line after it (157); `proxy` (158). |
| `processes` | 161 to 168, 170 | `mean` against `want` (161, 162); `not implemented` (163); the first `stressed` line has the `base` line's last values (164); `lf 6` and `lf 0` (165); `neg` (166); `logn`, where `swpt` has the tree and then Jamshidian (167); `jamshidian from` (168); the bonds of `constant` against `hw` (170). |
| `dupire_and_inflation` | 171 | `CraigSneyd` against `Douglas`. |

These show no defect by themselves; they give reference values:

| Program | Values |
|---|---|
| `basis` | Tenor optionlet and swaption volatilities. |
| `cat` | A catastrophe bond; unit conversions. |
| `cdo`, `cdo2`, `cdo3` | Tranches with several loss models. The uneven pool (`UN`) depends on the number of loss buckets (200 in `cdo`, 199 in `cdo2`), which is related to defect 51. |
| `annealing` | Hybrid annealing as in the `GlobalOptimizer` example, with random numbers that don't depend on the compiler. |
| `historical_rates` | Statistics of historical rates and forwards. |
| `marketmodel_noise` | Noise of 1e-15 moves a regression on the swap-forward basis (lines starting with 1) by up to 1e-5. |
| `hes3` | Control variates and the Vecer engine. |
| `ntd` | Nth-to-default baskets. |
| `sq2` | The square-root CLV map on the accurate nodes. |

## What they don't show

These are marked *run* in `QUANTLIB_DEFECTS.md`, but no program here
reproduces them:

- **7, 8**: `a` prices holder-extensible calls, with nothing to compare with.
- **30**: found by compiling a changed copy of
  `perturbativebarrieroptionengine.cpp`. It isn't included because it is
  QuantLib's code. The change is in `ND2`: `sqrt(1 - XS)` for `(1 - XS)²`.
- **33**: `dbl` prints prices under `vv`, with nothing to compare with.
- **51**: the 14%.
- **54**.
- **114**: run QuantLib's `GlobalOptimizer` example twice.
- **102**: a program that calls the function doesn't link.

- **133, 134, 137**: run QuantLib's `BasketLosses` example with and without
  `credit.patch`.
- **140**: a program that calls the functions doesn't compile.

For 27 and 29, the density's sum of 1.000187 and the 1.2e-6 in QuantLib's test
case are not printed either.
