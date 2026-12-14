# Rustingale Remaining 10 Crates — Code Review & Optimization Roadmap

> **Scope:** All 10 remaining workspace crates (~197K LOC across 620 files), excluding `rustingale-core`, `rustingale-time`, and `rustingale-math` (already reviewed and hardened).  
> **Toolchain baseline:** Rust edition 2024, MSRV 1.85, `#![forbid(unsafe_code)]`, all tests passing.  
> **Mechanical clippy baseline (`--lib --all-features`):** 0 `unwrap_used`, 0 `panic_in_result_fn`, 9 `missing_debug_implementations`, 9 `allow_attributes_without_reason`, 3 `redundant_clone` (21 total warnings across ~197K LOC).

---

## Executive Summary & Recommended Optimization Order

The remaining 10 crates form a clean 4-layer DAG. **Optimize strictly bottom-up**: fixing bugs, hot-loop allocations, and API signatures in Layers 1–2 (`methods`, `termstructures`, `indexes`, `cashflows`) eliminates cascading churn and unlocks performance wins in Layers 3–4 (`models`, `engines`, `experimental`) automatically.

```mermaid
flowchart LR
    subgraph L1["Layer 1: Primitives & Numerical Core"]
        cur["rustingale-currencies (1.7K LOC)"]
        met["rustingale-methods (8.8K LOC)"]
    end
    subgraph L2["Layer 2: Market Data & Cash Flows"]
        ts["rustingale-termstructures (32.1K LOC)"]
        idx["rustingale-indexes (6.7K LOC)"]
        cf["rustingale-cashflows (18.5K LOC)"]
    end
    subgraph L3["Layer 3: Models & Instruments"]
        mdl["rustingale-models (50.5K LOC)"]
        ins["rustingale-instruments (15.4K LOC)"]
    end
    subgraph L4["Layer 4: Engines, Experimental & Facade"]
        eng["rustingale-engines (37.1K LOC)"]
        exp["rustingale-experimental (26.1K LOC)"]
        fac["rustingale facade (0.1K LOC)"]
    end

    cur --> ts
    cur --> idx
    cur --> ins
    met --> mdl
    met --> eng
    ts --> idx
    ts --> cf
    ts --> mdl
    idx --> cf
    cf --> ins
    mdl --> eng
    ins --> eng
    eng --> exp
    exp --> fac
```

| Order | Crate | LOC | Highest-Impact Focus |
| :--- | :--- | ---: | :--- |
| **1** | `rustingale-currencies` | 1,720 | CNY/CNH numeric-code collision in `smart_lookup`, input validation |
| **2** | `rustingale-methods` | 8,765 | `TripleBandLinearOp::mult_r` multi-D bug, FDM/tree/MC hot-loop allocations, `Arc<RwLock<Box<dyn ...>>>` |
| **3** | `rustingale-termstructures` | 32,147 | `zero_rate_with_lag` date bug, `IterativeBootstrap` sticky error, `check_range_time` + `FlatForward` hot paths |
| **4** | `rustingale-indexes` | 6,673 | `FixingHistory::add_fixings` lock-held callback & partial mutation, per-lookup `String`/`Calendar` allocations |
| **5** | `rustingale-cashflows` | 18,464 | `z_spread` ignoring `day_counter`, `GFunction` tenor bug, `&Leg` -> `&[Arc<dyn CashFlow>]` |
| **6** | `rustingale-models` | 50,511 | Reachable OOB panics, 50+ `PoisonError::into_inner`, hot-loop `Arc::clone`/`Mutex`/linear scans |
| **7** | `rustingale-instruments` | 15,427 | `Bond::new` unsorted maturity date, unvalidated barriers/fixings, oversized constructors |
| **8** | `rustingale-engines` | 37,135 | Div-by-zero / `NaN` guards, American swaption OOB, hot-loop lattice/MC/Choi allocations |
| **9** | `rustingale-experimental` | 26,080 | Reachable panics (`clamp`, `% 0`), unbounded Variance Gamma loop, redundant tree rebuilds |
| **10** | `rustingale` (facade) | 107 | Dead `parallel` feature flag, asymmetric root re-exports, missing crate docs/doctests |

---

## Cross-Cutting Themes & Workspace Lints

1. **Lock Poisoning (`PoisonError::into_inner`) — ~90+ sites across `termstructures`, `indexes`, `models`, `engines`, `experimental`:**  
   Silently recovering poisoned locks with `.unwrap_or_else(PoisonError::into_inner)` can expose torn state after a panic. Prefer `parking_lot::RwLock`/`Mutex` (non-poisoning, smaller, faster) or propagate a `QlError` error from fallible APIs.
2. **Hot-Loop Allocations & Synchronization:**  
   Per-step `Array`/`Vec` allocations in FDM schemes, lattices, MC path generators, and LMM evolvers dominate pricing latency. Pre-allocating scratch buffers (`&mut Array`) and avoiding `RwLock`/`Mutex` inside inner pricing loops will yield the largest wall-clock speedups.
3. **C++ Port Artifacts in Public APIs:**
   - `Arc<RwLock<Box<dyn Trait>>>` leaked in constructors (`methods`, `models`, `engines`) — wrap in a domain handle newtype or accept `Arc<dyn Trait>` / `&mut`.
   - `bool` parameter blindness (80+ sites across `methods`, `termstructures`, `indexes`, `cashflows`, `models`, `instruments`, `engines`, `experimental`) — replace with 2-variant enums (`C-CUSTOM-TYPE`).
   - `Deref` inheritance emulation (`indexes`, `cashflows`) — prefer explicit accessor methods or shared traits.
   - Missing `#[non_exhaustive]` on extensible public enums and public-field option structs.
4. **Zero Runnable Doctests & Sparse `# Errors` Sections:**  
   Across all 10 crates there are virtually no runnable doctests and hundreds of `Result`-returning `pub fn`s without `# Errors` doc sections (`C-FAILURE-DOC`).
5. **Workspace Lints Promotion (after clearing the 21 mechanical warnings):**  
   Add to root `Cargo.toml` under `[workspace.lints]`:
   ```toml
   [workspace.lints.rust]
   missing_debug_implementations = "warn"

   [workspace.lints.clippy]
   allow_attributes_without_reason = "warn"
   redundant_clone = "warn"
   panic_in_result_fn = "warn"
   unwrap_used = "warn"
   ```

---

## Layer 1: Primitives & Numerical Core

### 1. `rustingale-currencies`

#### Must fix
- **CNY/CNH numeric-code collision breaks `smart_lookup`** — [exchangeratemanager.rs](crates/rustingale-currencies/src/exchangeratemanager.rs#L308-L324), [asia.rs](crates/rustingale-currencies/src/asia.rs#L10-L60)  
  *Rule:* Correctness / invariant preservation.  
  *Issue:* `CNY` and `CNH` share ISO numeric code `156`, so `(USD, CNY)` and `(USD, CNH)` hash to the same bucket. `smart_lookup` only inspects `entries.front()` per bucket, silently dropping `CNH` or following the wrong graph edge during triangulation.  
  *Fix:* Key the lookup map by `(String, String)` currency codes (canonical ordered ISO code pair) rather than `i32` numeric code, and iterate all valid entries in each matching bucket.
- **Unvalidated exchange rates and inverted date ranges** — [exchangerate.rs](crates/rustingale-currencies/src/exchangerate.rs#L35-L43), [exchangeratemanager.rs](crates/rustingale-currencies/src/exchangeratemanager.rs#L93)  
  *Rule:* Parse, don't validate; fail fast on invalid domain inputs.  
  *Issue:* `ExchangeRate::new` accepts `0.0`, negative, `NaN`, or `Inf` rates, causing silent `Inf`/`NaN` in inverse `exchange()` / `chain()`. `add_for_range` accepts `start_date > end_date`.  
  *Fix:* Return `Result` and validate `rate.is_finite() && rate > 0.0` and `start_date <= end_date`.
- **Public-field structs lack `#[non_exhaustive]`** — [money.rs](crates/rustingale-currencies/src/money.rs#L30-L35), [exchangeratemanager.rs](crates/rustingale-currencies/src/exchangeratemanager.rs#L19-L26)  
  *Rule:* `C-NON-EXHAUSTIVE` / SemVer resilience.  
  *Fix:* Add `#[non_exhaustive]` to `MoneySettings` and `ExchangeRateEntry`.

#### Should fix
- **DFS allocations & missing cycle detection** — [exchangeratemanager.rs](crates/rustingale-currencies/src/exchangeratemanager.rs#L142-L170), [exchangeratemanager.rs](crates/rustingale-currencies/src/exchangeratemanager.rs#L294-L329): `smart_lookup` allocates `forbidden.to_vec()` at every DFS depth; pass `&mut Vec<Currency>` with push/pop backtracking and guard `lookup` against triangulation cycles.
- **Silent error swallowing in `add_known_rate`** — [exchangeratemanager.rs](crates/rustingale-currencies/src/exchangeratemanager.rs#L202-L214): Replace `let _ = ...` with explicit `.expect(...)` on static built-in rates.
- **Omitted context in error messages** — [money.rs](crates/rustingale-currencies/src/money.rs), [exchangerate.rs](crates/rustingale-currencies/src/exchangerate.rs): Include offending currency codes in conversion/mismatch errors.
- **Unnecessary `String` allocations in `CurrencyData`** — [currency.rs](crates/rustingale-currencies/src/currency.rs#L11-L21): Use `Cow<'static, str>` for `name`, `code`, `symbol`, `fraction_symbol` so built-in currencies allocate zero heap strings.
- **Make invalid states unrepresentable** — Encode `ExchangeRate` variants (`Empty` / `Direct` / `Derived`) cleanly internally so invalid combinations cannot arise.

#### Consider
- Implement `Display` for `ExchangeRate`; add `# Errors` sections and doctests; document or guard empty `Currency` builders ([currency.rs](crates/rustingale-currencies/src/currency.rs#L87-L104)).

#### What's already good
- Zero `unsafe`, zero clippy warnings, clean `Currency` immutability via `Arc<CurrencyData>`, comprehensive regional currency definitions and unit tests.

---

### 2. `rustingale-methods`

#### Must fix
- **`TripleBandLinearOp::mult_r` corrupts multi-dimensional stencils (`direction > 0`)** — [operators.rs](crates/rustingale-methods/src/finitedifferences/operators.rs#L239-L252)  
  *Rule:* Correctness bug.  
  *Issue:* `mult_r` indexes `u[i - 1]` and `u[i + 1]` instead of `u[self.i0[i]]` and `u[self.i2[i]]`, producing wrong results for every direction other than `0`.  
  *Fix:* Index `u[self.i0[i]]` for `lower[i]` and `u[self.i2[i]]` for `upper[i]`.
- **Reachable panics, underflows, and infinite loops on valid-typed inputs:**
  - `TripleBandLinearOp::solve_splitting` ([operators.rs](crates/rustingale-methods/src/finitedifferences/operators.rs#L285-L290)) underflows/panics when `size < 2`; `axpyb` ([operators.rs](crates/rustingale-methods/src/finitedifferences/operators.rs#L162-L196)) assumes length invariants without checks.
  - `NthOrderDerivativeOp::new` ([operators.rs](crates/rustingale-methods/src/finitedifferences/operators.rs#L689)), `FdmCellAveragingInnerValue::with_mapping` ([schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L406)), `TridiagonalOperator::set_mid_row` & BCs ([tridiagonal_operator.rs](crates/rustingale-methods/src/finitedifferences/tridiagonal_operator.rs#L89-L96), [L157-L164](crates/rustingale-methods/src/finitedifferences/tridiagonal_operator.rs#L157-L164), [L277](crates/rustingale-methods/src/finitedifferences/tridiagonal_operator.rs#L277)).
  - `fdm_mesher_integral` ([meshers.rs](crates/rustingale-methods/src/finitedifferences/meshers.rs#L900-L908)) uses the wrong stride for `direction > 0`.
  - `TrinomialTree::new` ([trinomial_tree.rs](crates/rustingale-methods/src/lattices/trinomial_tree.rs#L144-L166)) enters an infinite loop if `variance == 0.0`.
  - `MultiPathGenerator::new` ([path_generator.rs](crates/rustingale-methods/src/montecarlo/path_generator.rs#L160-L176)), `TreeLattice2D::new` ([lattice.rs](crates/rustingale-methods/src/lattices/lattice.rs#L505)), `FdmAmericanStepCondition::apply_to` ([schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L527-L539)), and [early_exercise.rs](crates/rustingale-methods/src/montecarlo/early_exercise.rs#L66-L179).
- **Silent error swallowing in FDM solvers** — [schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L812-L819), [schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L1368-L1382): `MethodOfLinesScheme::step` and `solve_iterative_step` discard errors instead of returning `Result`.
- **`TrBDF2Scheme::step` skips `map.set_time` for Stage 2 and lacks `0 < alpha < 2` validation** — [schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L1419-L1472).
- **`Arc<RwLock<Box<dyn ...>>>` leaked in public constructors** — 9 `FdmScheme` constructors ([schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L865-L1419)), `DiscretizedOption::new` ([lattice.rs](crates/rustingale-methods/src/lattices/lattice.rs#L135)), `Process1DAdapter` ([stochastic_process.rs](crates/rustingale-methods/src/stochastic_process.rs#L337)). Wrap behind a handle newtype (`FdmLinearOpHandle`, etc.) accepting `impl Into<Handle>`.

#### Should fix
- **MC path hot-loop cloning** — [path_generator.rs](crates/rustingale-methods/src/montecarlo/path_generator.rs#L209-L258), [L383-L399](crates/rustingale-methods/src/montecarlo/path_generator.rs#L383-L399): `PathSource::next_sample` clones the entire `Path`/`MultiPath` per sample; `MultiPathGenerator::generate` clones `TimeGrid` and allocates an `Array` per path.
- **Grid iterator allocates two `Vec<Size>` per grid point** — [meshers.rs](crates/rustingale-methods/src/finitedifferences/meshers.rs#L593-L613): `FdmLinearOpIterator::next` clones coordinate vectors on every iteration.
- **`LongstaffSchwartzPathPricer::price` takes exclusive `RwLock::write()` on every pricing path** — [lsm.rs](crates/rustingale-methods/src/montecarlo/lsm.rs#L297-L331): Use shared `RwLock::read()` + atomic statistics counters during post-calibration pricing.
- **Per-step `Array`/`Vec` allocations** in ADI schemes ([schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L892-L1129)), `TridiagonalOperator`, `TreeLattice::partial_rollback`/`present_value`, and `ValueEstimate::value`.
- **`O(N^2)` recomputation in 7 `Extended*` binomial trees** — [binomial_tree.rs](crates/rustingale-methods/src/lattices/binomial_tree.rs#L523-L934): Precompute drift, variance, and Peizer–Pratt inversions once per time column (`O(N)`).
- **`bool` params in public APIs** (`lattice.rs:448`, `trinomial_tree.rs:90`, `path_generator.rs`, `meshers.rs:247`) and **per-call spline rebuild in `Fdm*DimSolver::theta_at`** ([solvers.rs](crates/rustingale-methods/src/finitedifferences/solvers.rs#L171-L442)).

#### Consider
- Remove dead `BTreeSet`s ([operators.rs](crates/rustingale-methods/src/finitedifferences/operators.rs#L692-L695), [schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L664-L672)); accept slice abstractions instead of `&[Vec<Time>]` ([schemes.rs](crates/rustingale-methods/src/finitedifferences/schemes.rs#L661)); implement `Debug` on `FiniteDifferenceModel<S>` ([tridiagonal_operator.rs](crates/rustingale-methods/src/finitedifferences/tridiagonal_operator.rs#L828)); add `#[non_exhaustive]` to `FdmSolverDesc`/`FdmSchemeDesc`; validate `Predefined1dMesher`.

#### What's already good
- Clean separation of FDM, lattices, and Monte Carlo submodules; zero `unwrap_used` in library code; faithful multi-scheme ADI coverage.

---

## Layer 2: Market Data & Cash Flows

### 3. `rustingale-termstructures`

#### Must fix
- **`ZeroInflationTermStructure::zero_rate_with_lag` uses unlagged `d`** — [inflation_term_structure.rs](crates/rustingale-termstructures/src/inflation/inflation_term_structure.rs#L151-L152), [L214](crates/rustingale-termstructures/src/inflation/inflation_term_structure.rs#L214): Passes `d` instead of `d_lagged` into `Date::days_between(p_start, d)` and range checks.
- **`IterativeBootstrap` sticky error flag** — [iterative_bootstrap.rs](crates/rustingale-termstructures/src/bootstrap/iterative_bootstrap.rs#L397-L427): `last_err` is never cleared on `Ok(err_val)`, falsely failing converged roots if an earlier solver trial errored.
- **`RelinkableYieldTermStructure` TOCTOU, stale metadata, and 22 `PoisonError::into_inner` calls** — [spreaded_curves.rs](crates/rustingale-termstructures/src/yields/spreaded_curves.rs#L28-L33), [L79-L199](crates/rustingale-termstructures/src/yields/spreaded_curves.rs#L79-L199), [global_bootstrap.rs](crates/rustingale-termstructures/src/bootstrap/global_bootstrap.rs).
- **Unchecked negative variance `sqrt()` → silent `NaN`** — [black_vol_term_structure.rs](crates/rustingale-termstructures/src/volatility/black_vol_term_structure.rs#L94), [L169](crates/rustingale-termstructures/src/volatility/black_vol_term_structure.rs#L169).

#### Should fix
- `TermStructure::check_range_time` ([termstructure.rs](crates/rustingale-termstructures/src/termstructure.rs#L39-L41), [L63-L76](crates/rustingale-termstructures/src/termstructure.rs#L63-L76)) calls `max_time()` even when extrapolating; interpolated/piecewise curves don't override `max_time()`.
- Hot-path allocations: `FlatForward::discount_impl` ([flat_forward.rs](crates/rustingale-termstructures/src/yields/flat_forward.rs#L165-L174)), `SpreadInterpCache::ensure_fresh`, `InterpolatedSmileSection::eval_with_cache`, and `PiecewiseYieldCurve::update_interpolation` (`to_vec()` per bootstrap trial).
- Replace `bool` params and unnecessary `RefCell` ([iterative_bootstrap.rs](crates/rustingale-termstructures/src/bootstrap/iterative_bootstrap.rs#L437)).

#### Consider
- Implement `Debug` on 2 flagged types ([global_bootstrap.rs](crates/rustingale-termstructures/src/bootstrap/global_bootstrap.rs#L573), [piecewise_yield_curve.rs](crates/rustingale-termstructures/src/yields/piecewise_yield_curve.rs#L1287)); add `# Errors` docs and doctests.

#### What's already good
- Clean trait hierarchy, zero `unwrap_used`, solid global and iterative bootstrap coverage.

---

### 4. `rustingale-indexes`

#### Must fix
- **`FixingHistory::add_fixings` invokes user closure under `RwLock::write()` and leaves partial mutations on error** — [fixing_history.rs](crates/rustingale-indexes/src/fixing_history.rs#L162-L198).
- **8 `PoisonError::into_inner` calls** in [fixing_history.rs](crates/rustingale-indexes/src/fixing_history.rs).
- **Unchecked division by `spanning_time` and `disc2`** in `IborIndex::forecast_fixing_for_dates` ([ibor_index.rs](crates/rustingale-indexes/src/ibor_index.rs#L240-L242)).

#### Should fix
- Double `String` allocation and `Calendar` clone on every fixing lookup ([index.rs](crates/rustingale-indexes/src/index.rs#L14-L49), [fixing_history.rs](crates/rustingale-indexes/src/fixing_history.rs#L32-L35), [L81-L87](crates/rustingale-indexes/src/fixing_history.rs#L81-L87)).
- `EquityIndex::forecast_fixing` ([equity_index.rs](crates/rustingale-indexes/src/equity_index.rs#L123-L136)) queries `past_fixing` even when `spot` quote is present.
- Rename `FixingHistory::get_history` → `history` (`C-GETTER`); replace 10 `Deref` inheritance-emulation impls.
- `SwapIndex::maturity_date` ([swap_index.rs](crates/rustingale-indexes/src/swap_index.rs#L298-L309)) constructs two full `Schedule`s just to read end dates.

#### Consider
- Replace `bool` flags on `Index::fixing` and `FixingHistory::add_fixing*` with enums.

#### What's already good
- Zero mechanical clippy warnings; complete index family coverage.

---

### 5. `rustingale-cashflows`

#### Must fix
- **`CashFlows::z_spread` silently ignores `day_counter`** (`let _ = day_counter;`) — [cashflows.rs](crates/rustingale-cashflows/src/cashflows.rs#L1085-L1100).
- **`CashFlows::yield_rate`** ([cashflows.rs](crates/rustingale-cashflows/src/cashflows.rs#L873-L879)) fails bracketing when `guess == 0.0` (`step = guess / 10.0`).
- **`CashFlows::yield_value_basis_point`** ([cashflows.rs](crates/rustingale-cashflows/src/cashflows.rs#L1077)) divides by zero without guard.
- **`GFunction::new`** ([cms_coupon.rs](crates/rustingale-cashflows/src/cms_coupon.rs#L652-L657)) uses raw `swap_index.tenor().length()` as years and lacks a zero-denominator guard.
- **~35 public functions take `leg: &Leg` (`&Vec<Arc<dyn CashFlow>>`) instead of `&[Arc<dyn CashFlow>]`** ([cashflows.rs](crates/rustingale-cashflows/src/cashflows.rs#L132-L1211), [inflation_coupon.rs](crates/rustingale-cashflows/src/inflation_coupon.rs#L193), [equity_cashflow.rs](crates/rustingale-cashflows/src/equity_cashflow.rs#L515)).

#### Should fix
- Combine redundant multi-pass leg scans (`IrrFinder::derivative`, `basis_point_value`, `yield_value_basis_point`) and pre-extract `(date, amount)` pairs before Brent loops.
- Eliminate per-coupon `RwLock::read()` + `Arc::clone()` on every `rate()`/`amount()`, fix silent poison → `None` in `pricer_opt`, and cache `Coupon::accrual_period()`.
- Remove duplicate `pub struct ZeroSpreadedTermStructure<'a>` exported at crate root ([cashflows.rs](crates/rustingale-cashflows/src/cashflows.rs#L22-L120)), colliding with `rustingale-termstructures`.
- Replace `Deref` inheritance emulation on 4 coupon wrappers; implement `Debug` on 2 flagged types ([cpi_coupon.rs](crates/rustingale-cashflows/src/cpi_coupon.rs#L512), [yoy_inflation_coupon.rs](crates/rustingale-cashflows/src/yoy_inflation_coupon.rs#L944)).

#### Consider
- Replace zero-sized `pub struct CashFlows;` namespace with module free functions; replace `bool` flags.

#### What's already good
- Comprehensive coupon and pricer coverage; zero `unwrap_used`.

---

## Layer 3: Models & Instruments

### 6. `rustingale-models`

#### Must fix
- **Reachable panics / OOB in `Result`-returning APIs:**
  - `coterminal_from_discount_ratios` ([curve_state.rs](crates/rustingale-models/src/marketmodels/curve_state.rs#L108-L133), [L181](crates/rustingale-models/src/marketmodels/curve_state.rs#L181)) & `constant_maturity_from_discount_ratios` ([L140-L165](crates/rustingale-models/src/marketmodels/curve_state.rs#L140-L165), [L199](crates/rustingale-models/src/marketmodels/curve_state.rs#L199)).
  - `SvddFwdRatePc::new` ([evolvers.rs](crates/rustingale-models/src/marketmodels/evolvers.rs#L841)) & `LogNormalFwdRateEulerConstrained` ([L1077-L1145](crates/rustingale-models/src/marketmodels/evolvers.rs#L1077-L1145)).
  - `HestonSlvMcModel::new` ([heston_slv_model.rs](crates/rustingale-models/src/equity/heston_slv_model.rs#L786-L787), [L935-L936](crates/rustingale-models/src/equity/heston_slv_model.rs#L935-L936)): `calibration_paths < n_bins` → `inc == 0` div-by-zero panic.
- **50+ `PoisonError::into_inner` recoveries** across 13 files (`calibration/`, `processes/`, `shortrate/`, `equity/`).
- **Unbounded loops on `NaN`/non-positive `eps` & div-by-zero in `HestonProcess`** ([heston.rs](crates/rustingale-models/src/processes/heston.rs#L226), [L385-L507](crates/rustingale-models/src/processes/heston.rs#L385-L507)).
- **12 extensible public enums missing `#[non_exhaustive]`**.

#### Should fix
- Hot-loop `Arc::clone` per time step in 4 evolvers ([evolvers.rs](crates/rustingale-models/src/marketmodels/evolvers.rs#L301)) and per-path `to_vec()` in `PathwiseCore::forward_pass` ([pathwise_accounting_engine.rs](crates/rustingale-models/src/marketmodels/pathwise_accounting_engine.rs#L235)).
- Locks/clones/`O(N)` scans in hot loops: `JointStochasticProcess::evolve` ([composite.rs](crates/rustingale-models/src/processes/composite.rs#L242), [L527-L532](crates/rustingale-models/src/processes/composite.rs#L527-L532)) clones full `Matrix` under `Mutex`; `GsrProcess` `Mutex` caches ([gsr_mf.rs](crates/rustingale-models/src/processes/gsr_mf.rs)); `HestonSlvMcModel` per-particle `RwLock::read` ([heston_slv_model.rs](crates/rustingale-models/src/equity/heston_slv_model.rs#L918-L927)); `TermStructureFittingImpl::try_value` linear scan per node ([parameter.rs](crates/rustingale-models/src/calibration/parameter.rs#L434-L445)).
- Redundant allocations/transcendentals in `FdmHestonOp::EquityPart::set_time` ([heston_op.rs](crates/rustingale-models/src/finitedifferences/heston_op.rs#L68-L85), [L243-L245](crates/rustingale-models/src/finitedifferences/heston_op.rs#L243-L245)) and `HestonSlvFdmModel::perform_calculations` ([heston_slv_model.rs](crates/rustingale-models/src/equity/heston_slv_model.rs#L641-L681)).
- `bool` params ([caplet_calibration.rs](crates/rustingale-models/src/marketmodels/caplet_calibration.rs#L573), [vega_bumps.rs](crates/rustingale-models/src/marketmodels/vega_bumps.rs#L101), [gaussian1d_rollback.rs](crates/rustingale-models/src/shortrate/gaussian1d_rollback.rs#L324)); missing `# Errors` on 184/425 fallible `pub fn`s.

#### Consider
- Add `reason = "..."` to all 9 `#[allow(...)]` sites ([dividend_handler.rs](crates/rustingale-models/src/finitedifferences/dividend_handler.rs#L99), [caplet_periodic.rs](crates/rustingale-models/src/marketmodels/caplet_periodic.rs#L260), [gaussian1d.rs](crates/rustingale-models/src/shortrate/gaussian1d.rs#L53), [gaussian1d_pricers.rs](crates/rustingale-models/src/shortrate/gaussian1d_pricers.rs#L64), [markov_functional.rs](crates/rustingale-models/src/shortrate/markov_functional.rs#L583)).
- Remove 2 redundant clones ([heston_slv_model.rs](crates/rustingale-models/src/equity/heston_slv_model.rs#L511), [calibration_helpers.rs](crates/rustingale-models/src/shortrate/calibration_helpers.rs#L516)); rename `get_factors`/`get_bumps`; remove dead `GsrProcess::rev_zero`; encapsulate `Arc<RwLock<M>>` in `SharedModel<M>`.

#### What's already good
- 50K LOC with zero `missing_debug_implementations` and zero `unwrap_used`.

---

### 7. `rustingale-instruments`

#### Must fix
- **`Bond::new`** ([bond.rs](crates/rustingale-instruments/src/bonds/bond.rs#L138-L142)) reads `maturity_date` from `coupons.last()` *before* `sort_by_date`.
- **`DiscreteAveragingAsianOption::with_past_fixings`** ([asian_option.rs](crates/rustingale-instruments/src/asian_option.rs#L150-L167)) documents sorted `fixing_dates` without sorting or validating them.
- **Unvalidated barriers & zero-asset baskets:** `BarrierOption::new` ([barrier_option.rs](crates/rustingale-instruments/src/barrier_option.rs#L76-L90)) & `DoubleBarrierOption::new` ([double_barrier_option.rs](crates/rustingale-instruments/src/double_barrier_option.rs#L51-L67)) accept `NaN`/non-positive/inverted barriers; `BasketPayoff::equally_weighted` ([basket_option.rs](crates/rustingale-instruments/src/basket_option.rs#L52-L54)) accepts `assets == 0`.

#### Should fix
- 7 oversized positional constructors (7–11 args); 14 `bool` params in public constructors/builders.
- Throwaway `Vec<Date>` allocation via `partition()` in `DiscreteAveragingAsianOption::averaging` ([asian_option.rs](crates/rustingale-instruments/src/asian_option.rs#L187-L191)).
- Add `#[non_exhaustive]` to `SwaptionUnderlying`, `SettlementMethod`, `AssetSwapIndex`.

#### Consider
- Add doctests; normalize error capitalization/punctuation; avoid silent `i32::MAX` clamping of `settlement_days`; unify `SettlementType` + `SettlementMethod`.

#### What's already good
- Zero mechanical clippy warnings across 69 files; clean instrument/engine separation.

---

## Layer 4: Engines, Experimental & Facade

### 8. `rustingale-engines`

#### Must fix
- **12 `PoisonError::into_inner` recoveries** across 8 files.
- **Div-by-zero / `NaN` edge cases:** `McAccuracy::Tolerance` ([mc_simulation.rs](crates/rustingale-engines/src/mc_simulation.rs#L120-L135)), `IntegralEngine` `variance == 0` ([integral_engine.rs](crates/rustingale-engines/src/vanilla/integral_engine.rs#L58-L68)), `AnalyticPdfHestonEngine` `kappa == 0` / `spot <= 0` ([analytic_pdf_heston_engine.rs](crates/rustingale-engines/src/vanilla/analytic_pdf_heston_engine.rs#L74-L95)), `AnalyticEuropeanEngine` `tte == 0` ([analytic_european_engine.rs](crates/rustingale-engines/src/vanilla/analytic_european_engine.rs#L155)).
- **Unchecked `self.exercise_times[1]`** for American swaptions in `TreeSwaptionEngine` ([tree_swaption_engine.rs](crates/rustingale-engines/src/swaption/tree_swaption_engine.rs#L82-L87)).
- **Missing `Debug`** on `OisRateHelperTerms` ([ois.rs](crates/rustingale-engines/src/ratehelpers/ois.rs#L45)) and `HistoricalForwardRatesTerms` ([historical_forward_rates.rs](crates/rustingale-engines/src/historical_forward_rates.rs#L26)).

#### Should fix
- Hot-loop allocations: `TsiveriotisFernandesLattice::stepback` ([binomial_convertible_engine.rs](crates/rustingale-engines/src/bond/binomial_convertible_engine.rs#L91-L112)), `CrossingPathSource::with_uniforms` ([mc_simulation.rs](crates/rustingale-engines/src/mc_simulation.rs#L175-L181)), `AmericanBasketPathPricer::exercise_value` ([mc.rs](crates/rustingale-engines/src/basket/mc.rs#L244-L255)), `ChoiBasketEngine` ([choi.rs](crates/rustingale-engines/src/basket/choi.rs#L275-L318)), `AnalyticEuropeanEngine` ([analytic_european_engine.rs](crates/rustingale-engines/src/vanilla/analytic_european_engine.rs#L149-L160) allocates 7 `String`s + `BTreeMap`/call).
- `Arc<RwLock<Model>>` exposed in 10+ public engine constructors; 65 `bool` params; oversized positional constructors (7–13 args) in `ratehelpers/`.

#### Consider
- Opt-in `rayon` parallelism for MC & Choi quadrature; doctests; fix typo `"cannot roll the asset back to{to}"` ([binomial_convertible_engine.rs](crates/rustingale-engines/src/bond/binomial_convertible_engine.rs#L145)); `#[non_exhaustive]` on 16 public enums.

#### What's already good
- 166 engine files with zero `unwrap_used` and only 2 mechanical clippy warnings.

---

### 9. `rustingale-experimental`

#### Must fix
- **Reachable panics:** `LossDistribution::tranche_expected_value`/`tranche_expected_shortfall` ([loss_distribution.rs](crates/rustingale-experimental/src/credit/loss_distribution.rs#L182), [L235](crates/rustingale-experimental/src/credit/loss_distribution.rs#L235) `f64::clamp` on inverted/`NaN` bounds); `FdmVppStepCondition::new`/`apply_to` ([vpp_step_condition.rs](crates/rustingale-experimental/src/finitedifferences/vpp_step_condition.rs#L70-L133) `% 0`); `FdmExtOuJumpOp::new` ([ext_ou_jump_op.rs](crates/rustingale-experimental/src/finitedifferences/ext_ou_jump_op.rs#L56-L103) `clamp(1, 0)`).
- **Unbounded tail-extension loop** in `VarianceGammaEngine::calculate` ([analytic_variance_gamma_engine.rs](crates/rustingale-experimental/src/variancegamma/analytic_variance_gamma_engine.rs#L138-L141)).
- **`PoisonError::into_inner` + per-step `Mutex`** in `GemanRoncoroniProcess::evolve` ([geman_roncoroni.rs](crates/rustingale-experimental/src/processes/geman_roncoroni.rs#L64), [L156-L162](crates/rustingale-experimental/src/processes/geman_roncoroni.rs#L156-L162)).
- **Missing `Debug` on 5 public types:** `BasisSwapTerms` ([basis_swap.rs](crates/rustingale-experimental/src/termstructures/basis_swap.rs#L28)) and 4 structs in [cross_currency.rs](crates/rustingale-experimental/src/termstructures/cross_currency.rs#L255-L512).

#### Should fix
- Per-path / per-grid-point allocations in `FdmVppStepCondition::apply_to`, `SimulatedDefaultModel::split_loss`, `HimalayaPathPricer::price` (plus div-by-zero when `fixings == 0`), and `PayoffOnPaths::cash_flows`.
- Redundant rebuilds/clones: `TreeCallableBondEngine::oas` ([tree_callable_bond_engine.rs](crates/rustingale-experimental/src/callablebonds/tree_callable_bond_engine.rs#L197-L226)) rebuilds the lattice per Brent iteration; `InterpolatedParameter::value` ([generalized_hull_white.rs](crates/rustingale-experimental/src/shortrate/generalized_hull_white.rs#L83-L89)); `NoArbSabrInterpolatedSmileSection` triple-cloning ([noarb_sabr.rs](crates/rustingale-experimental/src/volatility/noarb_sabr.rs#L143-L179)); redundant clone in [hagan_irregular_swaption_engine.rs](crates/rustingale-experimental/src/swaptions/hagan_irregular_swaption_engine.rs#L418).
- Add `#[non_exhaustive]` to 13 enums & 5 public-field structs; replace `bool` params.

#### Consider
- Avoid `Arc<Mutex<dyn OptimizationMethod>>` in `NoArbSabrFit`; replace float loop counters with integer step loops in [generalized_hull_white.rs](crates/rustingale-experimental/src/shortrate/generalized_hull_white.rs#L119-L173).

#### What's already good
- Broad experimental module port with zero `unwrap_used`.

---

### 10. `rustingale` (Facade Crate)

#### Must fix
- **Dead / unforwarded `parallel = []` feature flag** ([Cargo.toml](crates/rustingale/Cargo.toml#L26)): No workspace crate defines `parallel` (`rustingale-math` enables `rayon` unconditionally). Either gate `rayon` behind `parallel` and forward it, or remove the no-op feature.

#### Should fix
- **Asymmetric, partial root-level re-exports** ([lib.rs](crates/rustingale/src/lib.rs#L21-L107)): Flatly re-exports 7 crates and 10 rate helpers while omitting core types (`Instrument`, `PricingEngine`, `VanillaOption`, `Bond`, `Swap`). Standardize on a clean `prelude` + namespaced sub-crate modules.
- **Missing crate-level docs, `# Examples` doctest, and feature flag docs** ([lib.rs](crates/rustingale/src/lib.rs#L1-L7)).

#### Consider
- Note `pub use rustingale_core as core;` shadows `::core` under glob imports; check `[workspace.package].repository` metadata.

#### What's already good
- Clean single-entry facade with zero clippy warnings.
