//! Binomial and extended (time-dependent) binomial trees.
//!
//! Mirrors `ql/methods/lattices/binomialtree.{hpp,cpp}` and
//! `ql/experimental/lattices/extendedbinomialtree.{hpp,cpp}`.

use crate::stochastic_process::StochasticProcess1D;
use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::distributions::peizer_pratt_method2_inversion;
use std::sync::Arc;

/// Common interface for recombining lattice trees (`QuantLib::Tree`).
pub trait Tree: Send + Sync {
    /// Total number of time columns in the tree (`steps + 1`).
    fn columns(&self) -> Size;

    /// Number of branches leaving each node (2 for binomial, 3 for trinomial).
    fn branches(&self) -> Size;

    /// Number of nodes at column `i`.
    fn size(&self, i: Size) -> Size;

    /// Underlying value at column `i`, node `index`.
    fn underlying(&self, i: Size, index: Size) -> Real;

    /// Descendant node index at column `i + 1` for branch `branch`.
    fn descendant(&self, i: Size, index: Size, branch: Size) -> Size;

    /// Branch transition probability leaving `(i, index)` via `branch`.
    fn probability(&self, i: Size, index: Size, branch: Size) -> Real;
}

/// Shared state for constant-parameter binomial trees (`QuantLib::BinomialTree`).
#[derive(Debug, Clone)]
struct BinomialBase {
    columns: Size,
    x0: Real,
    drift_per_step: Real,
}

impl BinomialBase {
    fn new(process: &dyn StochasticProcess1D, end: Time, steps: Size) -> Result<Self> {
        ql_require!(steps > 0, "binomial tree requires steps > 0");
        let x0 = process.x0();
        let dt = end / steps as Real;
        let drift_per_step = process.drift(0.0, x0) * dt;
        Ok(Self {
            columns: steps + 1,
            x0,
            drift_per_step,
        })
    }
}

/// Jarrow–Rudd equal-probabilities multiplicative binomial tree (`QuantLib::JarrowRudd`).
#[derive(Debug, Clone)]
pub struct JarrowRudd {
    base: BinomialBase,
    up: Real,
}

impl JarrowRudd {
    /// Builds a Jarrow–Rudd binomial tree over `[0, end]` with `steps` steps.
    pub fn new(
        process: &dyn StochasticProcess1D,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = BinomialBase::new(process, end, steps)?;
        let dt = end / steps as Real;
        let up = process.std_deviation(0.0, base.x0, dt);
        Ok(Self { base, up })
    }
}

impl Tree for JarrowRudd {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let j = 2.0 * index as Real - i as Real;
        self.base.x0 * (i as Real * self.base.drift_per_step + j * self.up).exp()
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, _branch: Size) -> Real {
        0.5
    }
}

/// Cox–Ross–Rubinstein equal-jumps multiplicative binomial tree (`QuantLib::CoxRossRubinstein`).
#[derive(Debug, Clone)]
pub struct CoxRossRubinstein {
    base: BinomialBase,
    dx: Real,
    pu: Real,
    pd: Real,
}

impl CoxRossRubinstein {
    /// Builds a Cox–Ross–Rubinstein binomial tree over `[0, end]` with `steps` steps.
    pub fn new(
        process: &dyn StochasticProcess1D,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = BinomialBase::new(process, end, steps)?;
        let dt = end / steps as Real;
        let dx = process.std_deviation(0.0, base.x0, dt);
        let pu = 0.5 + 0.5 * base.drift_per_step / dx;
        let pd = 1.0 - pu;
        ql_require!(
            (0.0..=1.0).contains(&pu),
            "negative probability in CoxRossRubinstein (pu={pu})"
        );
        Ok(Self { base, dx, pu, pd })
    }
}

impl Tree for CoxRossRubinstein {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let j = 2.0 * index as Real - i as Real;
        self.base.x0 * (j * self.dx).exp()
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, branch: Size) -> Real {
        if branch == 1 { self.pu } else { self.pd }
    }
}

/// Additive equal-probabilities binomial tree (`QuantLib::AdditiveEQPBinomialTree`).
#[derive(Debug, Clone)]
pub struct AdditiveEQPBinomialTree {
    base: BinomialBase,
    up: Real,
}

impl AdditiveEQPBinomialTree {
    /// Builds an additive equal-probabilities binomial tree.
    pub fn new(
        process: &dyn StochasticProcess1D,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = BinomialBase::new(process, end, steps)?;
        let dt = end / steps as Real;
        let radicand = 4.0 * process.variance(0.0, base.x0, dt)
            - 3.0 * base.drift_per_step * base.drift_per_step;
        ql_require!(
            radicand >= 0.0,
            "drift per step too large for additive EQP tree: more steps are needed"
        );
        let up = -0.5 * base.drift_per_step + 0.5 * radicand.sqrt();
        Ok(Self { base, up })
    }
}

impl Tree for AdditiveEQPBinomialTree {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let j = 2.0 * index as Real - i as Real;
        self.base.x0 * (i as Real * self.base.drift_per_step + j * self.up).exp()
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, _branch: Size) -> Real {
        0.5
    }
}

/// Trigeorgis additive equal-jumps binomial tree (`QuantLib::Trigeorgis`).
#[derive(Debug, Clone)]
pub struct Trigeorgis {
    base: BinomialBase,
    dx: Real,
    pu: Real,
    pd: Real,
}

impl Trigeorgis {
    /// Builds a Trigeorgis binomial tree.
    pub fn new(
        process: &dyn StochasticProcess1D,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = BinomialBase::new(process, end, steps)?;
        let dt = end / steps as Real;
        let dx =
            (process.variance(0.0, base.x0, dt) + base.drift_per_step * base.drift_per_step).sqrt();
        let pu = 0.5 + 0.5 * base.drift_per_step / dx;
        let pd = 1.0 - pu;
        ql_require!(
            (0.0..=1.0).contains(&pu),
            "negative probability in Trigeorgis (pu={pu})"
        );
        Ok(Self { base, dx, pu, pd })
    }
}

impl Tree for Trigeorgis {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let j = 2.0 * index as Real - i as Real;
        self.base.x0 * (j * self.dx).exp()
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, branch: Size) -> Real {
        if branch == 1 { self.pu } else { self.pd }
    }
}

/// Tian third-moment-matching binomial tree (`QuantLib::Tian`).
#[derive(Debug, Clone)]
pub struct Tian {
    base: BinomialBase,
    up: Real,
    down: Real,
    pu: Real,
    pd: Real,
}

impl Tian {
    /// Builds a Tian binomial tree.
    pub fn new(
        process: &dyn StochasticProcess1D,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = BinomialBase::new(process, end, steps)?;
        let dt = end / steps as Real;
        let q = process.variance(0.0, base.x0, dt).exp();
        let r = base.drift_per_step.exp() * q.sqrt();
        let disc = (q * q + 2.0 * q - 3.0).sqrt();
        let up = 0.5 * r * q * (q + 1.0 + disc);
        let down = 0.5 * r * q * (q + 1.0 - disc);
        let pu = (r - down) / (up - down);
        let pd = 1.0 - pu;
        ql_require!(
            (0.0..=1.0).contains(&pu),
            "negative probability in Tian (pu={pu})"
        );
        Ok(Self {
            base,
            up,
            down,
            pu,
            pd,
        })
    }
}

impl Tree for Tian {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        self.base.x0 * self.down.powi((i - index) as i32) * self.up.powi(index as i32)
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, branch: Size) -> Real {
        if branch == 1 { self.pu } else { self.pd }
    }
}

/// Leisen–Reimer binomial tree (`QuantLib::LeisenReimer`).
#[derive(Debug, Clone)]
pub struct LeisenReimer {
    base: BinomialBase,
    up: Real,
    down: Real,
    pu: Real,
    pd: Real,
}

impl LeisenReimer {
    /// Builds a Leisen–Reimer binomial tree (forces an odd step count).
    pub fn new(
        process: &dyn StochasticProcess1D,
        end: Time,
        steps: Size,
        strike: Real,
    ) -> Result<Self> {
        ql_require!(strike > 0.0, "strike ({strike}) must be positive");
        let odd_steps = if steps % 2 != 0 { steps } else { steps + 1 };
        let base = BinomialBase::new(process, end, odd_steps)?;
        let variance = process.variance(0.0, base.x0, end);
        let ermqdt = (base.drift_per_step + 0.5 * variance / odd_steps as Real).exp();
        let d2 =
            ((base.x0 / strike).ln() + base.drift_per_step * odd_steps as Real) / variance.sqrt();
        let pu = peizer_pratt_method2_inversion(d2, odd_steps as u64)?;
        ql_require!(pu > 0.0 && pu < 1.0, "invalid up probability ({pu})");
        let pd = 1.0 - pu;
        let pdash = peizer_pratt_method2_inversion(d2 + variance.sqrt(), odd_steps as u64)?;
        let up = ermqdt * pdash / pu;
        let down = (ermqdt - pu * up) / (1.0 - pu);
        Ok(Self {
            base,
            up,
            down,
            pu,
            pd,
        })
    }
}

impl Tree for LeisenReimer {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        self.base.x0 * self.down.powi((i - index) as i32) * self.up.powi(index as i32)
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, branch: Size) -> Real {
        if branch == 1 { self.pu } else { self.pd }
    }
}

fn joshi4_compute_up_prob(k: Real, dj: Real) -> Real {
    let alpha = dj / 8.0_f64.sqrt();
    let alpha2 = alpha * alpha;
    let alpha3 = alpha * alpha2;
    let alpha5 = alpha3 * alpha2;
    let alpha7 = alpha5 * alpha2;
    let beta = -0.375 * alpha - alpha3;
    let gamma = (5.0 / 6.0) * alpha5 + (13.0 / 12.0) * alpha3 + (25.0 / 128.0) * alpha;
    let delta = -0.1025 * alpha - 0.9285 * alpha3 - 1.43 * alpha5 - 0.5 * alpha7;
    let rootk = k.sqrt();
    0.5 + alpha / rootk + beta / (k * rootk) + gamma / (k * k * rootk) + delta / (k * k * k * rootk)
}

/// Joshi4 four-term asymptotic binomial tree (`QuantLib::Joshi4`).
#[derive(Debug, Clone)]
pub struct Joshi4 {
    base: BinomialBase,
    up: Real,
    down: Real,
    pu: Real,
    pd: Real,
}

impl Joshi4 {
    /// Builds a Joshi4 binomial tree (forces an odd step count).
    pub fn new(
        process: &dyn StochasticProcess1D,
        end: Time,
        steps: Size,
        strike: Real,
    ) -> Result<Self> {
        ql_require!(strike > 0.0, "strike ({strike}) must be positive");
        let odd_steps = if steps % 2 != 0 { steps } else { steps + 1 };
        let base = BinomialBase::new(process, end, odd_steps)?;
        let variance = process.variance(0.0, base.x0, end);
        let ermqdt = (base.drift_per_step + 0.5 * variance / odd_steps as Real).exp();
        let d2 =
            ((base.x0 / strike).ln() + base.drift_per_step * odd_steps as Real) / variance.sqrt();
        let k = (odd_steps as Real - 1.0) / 2.0;
        let pu = joshi4_compute_up_prob(k, d2);
        ql_require!(pu > 0.0 && pu < 1.0, "invalid up probability ({pu})");
        let pd = 1.0 - pu;
        let pdash = joshi4_compute_up_prob(k, d2 + variance.sqrt());
        let up = ermqdt * pdash / pu;
        let down = (ermqdt - pu * up) / (1.0 - pu);
        Ok(Self {
            base,
            up,
            down,
            pu,
            pd,
        })
    }
}

impl Tree for Joshi4 {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        self.base.x0 * self.down.powi((i - index) as i32) * self.up.powi(index as i32)
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, branch: Size) -> Real {
        if branch == 1 { self.pu } else { self.pd }
    }
}

// ---------------------------------------------------------------------------
// Extended time-dependent binomial trees
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ExtendedBase {
    columns: Size,
    x0: Real,
    dt: Time,
    process: Arc<dyn StochasticProcess1D>,
}

impl std::fmt::Debug for ExtendedBase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtendedBase")
            .field("columns", &self.columns)
            .field("x0", &self.x0)
            .field("dt", &self.dt)
            .finish_non_exhaustive()
    }
}

impl ExtendedBase {
    fn new(process: Arc<dyn StochasticProcess1D>, end: Time, steps: Size) -> Result<Self> {
        ql_require!(steps > 0, "extended binomial tree requires steps > 0");
        let x0 = process.x0();
        let dt = end / steps as Real;
        Ok(Self {
            columns: steps + 1,
            x0,
            dt,
            process,
        })
    }

    fn drift_step(&self, step_time: Time) -> Real {
        self.process.drift(step_time, self.x0) * self.dt
    }
}

/// Time-dependent Jarrow–Rudd binomial tree (`QuantLib::ExtendedJarrowRudd`).
#[derive(Debug, Clone)]
pub struct ExtendedJarrowRudd {
    base: ExtendedBase,
    cols: Vec<(Real, Real)>,
}

impl ExtendedJarrowRudd {
    /// Builds a time-dependent Jarrow–Rudd tree.
    pub fn new(
        process: Arc<dyn StochasticProcess1D>,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = ExtendedBase::new(process, end, steps)?;
        let cols = (0..base.columns)
            .map(|i| {
                let step_time = i as Real * base.dt;
                let drift_term = i as Real * base.drift_step(step_time);
                let up = base.process.std_deviation(step_time, base.x0, base.dt);
                (drift_term, up)
            })
            .collect();
        Ok(Self { base, cols })
    }
}

impl Tree for ExtendedJarrowRudd {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let j = 2.0 * index as Real - i as Real;
        let (drift_term, up) = self.cols[i];
        self.base.x0 * (drift_term + j * up).exp()
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, _branch: Size) -> Real {
        0.5
    }
}

/// Time-dependent Cox–Ross–Rubinstein binomial tree (`QuantLib::ExtendedCoxRossRubinstein`).
#[derive(Debug, Clone)]
pub struct ExtendedCoxRossRubinstein {
    base: ExtendedBase,
    cols: Vec<(Real, Real)>,
}

impl ExtendedCoxRossRubinstein {
    /// Builds a time-dependent Cox–Ross–Rubinstein tree.
    pub fn new(
        process: Arc<dyn StochasticProcess1D>,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = ExtendedBase::new(process, end, steps)?;
        let cols: Vec<(Real, Real)> = (0..base.columns)
            .map(|i| {
                let step_time = i as Real * base.dt;
                let dx = base.process.std_deviation(step_time, base.x0, base.dt);
                let pu = 0.5 + 0.5 * base.drift_step(step_time) / dx;
                (dx, pu)
            })
            .collect();
        let pu = cols[0].1;
        ql_require!(
            (0.0..=1.0).contains(&pu),
            "negative probability in ExtendedCoxRossRubinstein (pu={pu})"
        );
        Ok(Self { base, cols })
    }
}

impl Tree for ExtendedCoxRossRubinstein {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let j = 2.0 * index as Real - i as Real;
        let dx = self.cols[i].0;
        self.base.x0 * (j * dx).exp()
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, i: Size, _index: Size, branch: Size) -> Real {
        let pu = self.cols[i].1;
        if branch == 1 { pu } else { 1.0 - pu }
    }
}

/// Time-dependent additive EQP binomial tree (`QuantLib::ExtendedAdditiveEQPBinomialTree`).
#[derive(Debug, Clone)]
pub struct ExtendedAdditiveEQPBinomialTree {
    base: ExtendedBase,
    cols: Vec<(Real, Real)>,
}

impl ExtendedAdditiveEQPBinomialTree {
    /// Builds a time-dependent additive equal-probabilities tree.
    pub fn new(
        process: Arc<dyn StochasticProcess1D>,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = ExtendedBase::new(process, end, steps)?;
        let d0 = base.drift_step(0.0);
        let radicand = 4.0 * base.process.variance(0.0, base.x0, base.dt) - 3.0 * d0 * d0;
        ql_require!(
            radicand >= 0.0,
            "drift per step too large for ExtendedAdditiveEQPBinomialTree"
        );
        let cols = (0..base.columns)
            .map(|i| {
                let step_time = i as Real * base.dt;
                let d = base.drift_step(step_time);
                let rad = 4.0 * base.process.variance(step_time, base.x0, base.dt) - 3.0 * d * d;
                let up = -0.5 * d + 0.5 * rad.max(0.0).sqrt();
                (d, up)
            })
            .collect();
        Ok(Self { base, cols })
    }
}

impl Tree for ExtendedAdditiveEQPBinomialTree {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let j = 2.0 * index as Real - i as Real;
        let (d, up) = self.cols[i];
        self.base.x0 * (i as Real * d + j * up).exp()
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, _i: Size, _index: Size, _branch: Size) -> Real {
        0.5
    }
}

/// Time-dependent Trigeorgis binomial tree (`QuantLib::ExtendedTrigeorgis`).
#[derive(Debug, Clone)]
pub struct ExtendedTrigeorgis {
    base: ExtendedBase,
    cols: Vec<(Real, Real)>,
}

impl ExtendedTrigeorgis {
    /// Builds a time-dependent Trigeorgis tree.
    pub fn new(
        process: Arc<dyn StochasticProcess1D>,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = ExtendedBase::new(process, end, steps)?;
        let cols: Vec<(Real, Real)> = (0..base.columns)
            .map(|i| {
                let step_time = i as Real * base.dt;
                let d = base.drift_step(step_time);
                let dx = (base.process.variance(step_time, base.x0, base.dt) + d * d).sqrt();
                let pu = 0.5 + 0.5 * d / dx;
                (dx, pu)
            })
            .collect();
        let pu = cols[0].1;
        ql_require!(
            (0.0..=1.0).contains(&pu),
            "negative probability in ExtendedTrigeorgis (pu={pu})"
        );
        Ok(Self { base, cols })
    }
}

impl Tree for ExtendedTrigeorgis {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let j = 2.0 * index as Real - i as Real;
        let dx = self.cols[i].0;
        self.base.x0 * (j * dx).exp()
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, i: Size, _index: Size, branch: Size) -> Real {
        let pu = self.cols[i].1;
        if branch == 1 { pu } else { 1.0 - pu }
    }
}

/// Time-dependent Tian binomial tree (`QuantLib::ExtendedTian`).
#[derive(Debug, Clone)]
pub struct ExtendedTian {
    base: ExtendedBase,
    cols: Vec<(Real, Real, Real)>,
}

impl ExtendedTian {
    /// Builds a time-dependent Tian tree.
    pub fn new(
        process: Arc<dyn StochasticProcess1D>,
        end: Time,
        steps: Size,
        _strike: Real,
    ) -> Result<Self> {
        let base = ExtendedBase::new(process, end, steps)?;
        let cols: Vec<(Real, Real, Real)> = (0..base.columns)
            .map(|i| {
                let step_time = i as Real * base.dt;
                let q = base.process.variance(step_time, base.x0, base.dt).exp();
                let r = base.drift_step(step_time).exp() * q.sqrt();
                let disc = (q * q + 2.0 * q - 3.0).sqrt();
                let up = 0.5 * r * q * (q + 1.0 + disc);
                let down = 0.5 * r * q * (q + 1.0 - disc);
                let pu = (r - down) / (up - down);
                (up, down, pu)
            })
            .collect();
        let pu = cols[0].2;
        ql_require!(
            (0.0..=1.0).contains(&pu),
            "negative probability in ExtendedTian (pu={pu})"
        );
        Ok(Self { base, cols })
    }
}

impl Tree for ExtendedTian {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let (up, down, _) = self.cols[i];
        self.base.x0 * down.powi((i - index) as i32) * up.powi(index as i32)
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, i: Size, _index: Size, branch: Size) -> Real {
        let (_, _, pu) = self.cols[i];
        if branch == 1 { pu } else { 1.0 - pu }
    }
}

/// Time-dependent Leisen–Reimer binomial tree (`QuantLib::ExtendedLeisenReimer`).
#[derive(Debug, Clone)]
pub struct ExtendedLeisenReimer {
    base: ExtendedBase,
    cols: Vec<(Real, Real, Real)>,
}

impl ExtendedLeisenReimer {
    /// Builds a time-dependent Leisen–Reimer tree (forces an odd step count).
    pub fn new(
        process: Arc<dyn StochasticProcess1D>,
        end: Time,
        steps: Size,
        strike: Real,
    ) -> Result<Self> {
        ql_require!(strike > 0.0, "strike ({strike}) must be positive");
        let odd_steps = if steps % 2 != 0 { steps } else { steps + 1 };
        let base = ExtendedBase::new(process, end, odd_steps)?;
        let cols: Vec<(Real, Real, Real)> = (0..base.columns)
            .map(|i| {
                let step_time = i as Real * base.dt;
                let variance = base.process.variance(step_time, base.x0, end);
                let drift = base.drift_step(step_time);
                let ermqdt = (drift + 0.5 * variance / odd_steps as Real).exp();
                let sqrt_var = variance.sqrt();
                let d2 = ((base.x0 / strike).ln() + drift * odd_steps as Real) / sqrt_var;
                let pu = peizer_pratt_method2_inversion(d2, odd_steps as u64).unwrap_or(0.5);
                let pdash =
                    peizer_pratt_method2_inversion(d2 + sqrt_var, odd_steps as u64).unwrap_or(0.5);
                let up = ermqdt * pdash / pu;
                let down = (ermqdt - pu * up) / (1.0 - pu);
                (up, down, pu)
            })
            .collect();
        let pu = cols[0].2;
        ql_require!(pu > 0.0 && pu < 1.0, "invalid up probability ({pu})");
        Ok(Self { base, cols })
    }
}

impl Tree for ExtendedLeisenReimer {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let (up, down, _) = self.cols[i];
        self.base.x0 * down.powi((i - index) as i32) * up.powi(index as i32)
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, i: Size, _index: Size, branch: Size) -> Real {
        let (_, _, pu) = self.cols[i];
        if branch == 1 { pu } else { 1.0 - pu }
    }
}

/// Time-dependent Joshi4 binomial tree (`QuantLib::ExtendedJoshi4`).
#[derive(Debug, Clone)]
pub struct ExtendedJoshi4 {
    base: ExtendedBase,
    cols: Vec<(Real, Real, Real)>,
}

impl ExtendedJoshi4 {
    /// Builds a time-dependent Joshi4 tree (forces an odd step count).
    pub fn new(
        process: Arc<dyn StochasticProcess1D>,
        end: Time,
        steps: Size,
        strike: Real,
    ) -> Result<Self> {
        ql_require!(strike > 0.0, "strike ({strike}) must be positive");
        let odd_steps = if steps % 2 != 0 { steps } else { steps + 1 };
        let base = ExtendedBase::new(process, end, odd_steps)?;
        let k = (odd_steps as Real - 1.0) / 2.0;
        let cols: Vec<(Real, Real, Real)> = (0..base.columns)
            .map(|i| {
                let step_time = i as Real * base.dt;
                let variance = base.process.variance(step_time, base.x0, end);
                let drift = base.drift_step(step_time);
                let ermqdt = (drift + 0.5 * variance / odd_steps as Real).exp();
                let sqrt_var = variance.sqrt();
                let d2 = ((base.x0 / strike).ln() + drift * odd_steps as Real) / sqrt_var;
                let pu = joshi4_compute_up_prob(k, d2);
                let pdash = joshi4_compute_up_prob(k, d2 + sqrt_var);
                let up = ermqdt * pdash / pu;
                let down = (ermqdt - pu * up) / (1.0 - pu);
                (up, down, pu)
            })
            .collect();
        let pu = cols[0].2;
        ql_require!(pu > 0.0 && pu < 1.0, "invalid up probability ({pu})");
        Ok(Self { base, cols })
    }
}

impl Tree for ExtendedJoshi4 {
    fn columns(&self) -> Size {
        self.base.columns
    }
    fn branches(&self) -> Size {
        2
    }
    fn size(&self, i: Size) -> Size {
        i + 1
    }
    fn underlying(&self, i: Size, index: Size) -> Real {
        let (up, down, _) = self.cols[i];
        self.base.x0 * down.powi((i - index) as i32) * up.powi(index as i32)
    }
    fn descendant(&self, _i: Size, index: Size, branch: Size) -> Size {
        index + branch
    }
    fn probability(&self, i: Size, _index: Size, branch: Size) -> Real {
        let (_, _, pu) = self.cols[i];
        if branch == 1 { pu } else { 1.0 - pu }
    }
}
