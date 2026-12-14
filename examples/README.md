# Rustingale examples

QuantLib 1.44's example programs (`QuantLib/Examples`), written against the
`rustingale` crate. This is a package of its own, outside the library's
workspace, so the programs use the library as any outside program would.

```sh
cd examples
cargo run --release --bin callable_bonds
```

| Program | QuantLib example | Arguments |
| --- | --- | --- |
| `asian_option` | `AsianOption` | |
| `basket_losses` | `BasketLosses` | |
| `bermudan_swaption` | `BermudanSwaption` | |
| `bonds` | `Bonds` | |
| `callable_bonds` | `CallableBonds` | |
| `cds` | `CDS` | the part to run, `1`, `2` or `3` (default: all) |
| `convertible_bonds` | `ConvertibleBonds` | the day to price on, such as `2026-12-14` (default: today) |
| `cvairs` | `CVAIRS` | |
| `discrete_hedging` | `DiscreteHedging` | a seed, such as `42` (default: different paths on each run) |
| `equity_option` | `EquityOption` | |
| `fitted_bond_curve` | `FittedBondCurve` | the day to price on, such as `2026-12-14` (default: today) |
| `fra` | `FRA` | |
| `gaussian1d_models` | `Gaussian1dModels` | |
| `global_optimizer` | `GlobalOptimizer` | |
| `latent_model` | `LatentModel` | |
| `market_models` | `MarketModels` | |
| `multicurve_bootstrapping` | `MulticurveBootstrapping` | |
| `multidim_integral` | `MultidimIntegral` | |
| `replication` | `Replication` | |
| `repo` | `Repo` | |

`cargo test` runs each program and compares what it prints with the output of
the C++ original, kept in `tests/expected/`. Three of the originals do not print
the same thing twice: `ConvertibleBonds` was run on 2026-12-12,
`FittedBondCurve` for 2026-12-14, and `DiscreteHedging` was changed to draw its paths from the seed 42.

The end points of `GlobalOptimizer` are those of the original for simulated
annealing and differential evolution. For the others:

- Hybrid annealing: the original draws from `std::normal_distribution`, which
  differs between compilers. The expected values are those of the same QuantLib
  code with the port's random numbers (`tools/quantlib-defects/annealing.cpp`).
- Firefly and particle swarm: the expected values are the port's own, because
  QuantLib's algorithms have faults (106 to 119 in `QUANTLIB_DEFECTS.md`) and the
  original prints something else on each run. Both find the same minima.

`BasketLosses` and `LatentModel` go through faults of QuantLib's credit models
(51, 126 and 133 to 137 in `QUANTLIB_DEFECTS.md`). The expected values are those
of the same programs on QuantLib with `tools/quantlib-defects/credit.patch`,
which corrects them. What changes:

| Line | Original | Corrected |
| --- | --- | --- |
| Gaussian binomial | 25.8297 | 26.1501 |
| T binomial | 25.6508 | 25.946 |
| G inhomogeneous | 26.111 | 25.5888 |
| Random G | 26.1135 | 26.1162 |
| Random T | 28.2459 | 25.9452 |
| Random loss G | 24.058 | 24.0595 |
| Random loss T | 23.6476 | 23.6443 |

The exact value for the Gaussian binomial and inhomogeneous lines is 26.111. The
original's inhomogeneous pool gives it by accident, because two errors cancel: it
moves the attachment point down by a bucket, and it has the error of K4, which
the port keeps. With 1,000 buckets the port gives 26.059. In `LatentModel` only the simulated numbers change, in
the third digit of the correlations.
