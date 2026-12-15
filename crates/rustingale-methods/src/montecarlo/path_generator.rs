//! 1-D and multi-dimensional Monte Carlo path generators and simulation accumulator.
//!
//! Mirrors `ql/methods/montecarlo/pathgenerator.hpp`, `multipathgenerator.hpp`,
//! and `montecarlomodel.hpp`.

use crate::montecarlo::path::{MultiPath, Path, PathPricer};
use crate::stochastic_process::{StochasticProcess, StochasticProcess1D};
use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::brownian_bridge::BrownianBridge;
use rustingale_math::randomnumbers::SequenceGenerator;
use rustingale_math::statistics::{GeneralStatistics, Sample};
use rustingale_time::TimeGrid;
use std::sync::Arc;

/// Generates 1-D stochastic sample [`Path`]s using a Gaussian sequence generator
/// (`QuantLib::PathGenerator`).
pub struct PathGenerator<G: SequenceGenerator> {
    brownian_bridge: bool,
    generator: G,
    dimension: Size,
    time_grid: TimeGrid,
    process: Arc<dyn StochasticProcess1D>,
    next_sample: Sample<Path>,
    temp: Vec<Real>,
    bb: BrownianBridge,
}

impl<G: SequenceGenerator> std::fmt::Debug for PathGenerator<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PathGenerator")
            .field("brownian_bridge", &self.brownian_bridge)
            .field("dimension", &self.dimension)
            .field("x0", &self.process.x0())
            .finish_non_exhaustive()
    }
}

impl<G: SequenceGenerator> PathGenerator<G> {
    /// Constructs a generator over `[0, length]` partitioned into `time_steps` uniform steps.
    pub fn with_uniform_grid(
        process: Arc<dyn StochasticProcess1D>,
        length: Time,
        time_steps: Size,
        generator: G,
        brownian_bridge: bool,
    ) -> Result<Self> {
        let time_grid = TimeGrid::new(length, time_steps)?;
        Self::new(process, time_grid, generator, brownian_bridge)
    }

    /// Constructs a generator on an explicit `time_grid`.
    pub fn new(
        process: Arc<dyn StochasticProcess1D>,
        time_grid: TimeGrid,
        generator: G,
        brownian_bridge: bool,
    ) -> Result<Self> {
        let dimension = generator.dimension();
        let expected_steps = time_grid.len().saturating_sub(1);
        ql_require!(
            dimension == expected_steps,
            "sequence generator dimensionality ({dimension}) != timeSteps ({expected_steps})"
        );
        let next_path = Path::new(time_grid.clone(), None)?;
        let bb = BrownianBridge::from_grid_times(time_grid.times())?;
        Ok(Self {
            brownian_bridge,
            generator,
            dimension,
            time_grid,
            process,
            next_sample: Sample::new(next_path, 1.0),
            temp: vec![0.0; dimension],
            bb,
        })
    }

    /// Sequence generator dimension.
    pub const fn size(&self) -> Size {
        self.dimension
    }

    /// Simulation time grid.
    pub const fn time_grid(&self) -> &TimeGrid {
        &self.time_grid
    }

    /// Draws the next sample path.
    pub fn next_path(&mut self) -> Result<&Sample<Path>> {
        self.generate(false)
    }

    /// Evaluates the antithetic counterpart of the last generated sequence.
    pub fn antithetic(&mut self) -> Result<&Sample<Path>> {
        self.generate(true)
    }

    fn generate(&mut self, antithetic: bool) -> Result<&Sample<Path>> {
        let sequence = if antithetic {
            self.generator.last_sequence()
        } else {
            self.generator.next_sequence()
        };

        let weight = sequence.weight;
        if self.brownian_bridge {
            self.bb.transform(&sequence.value, &mut self.temp)?;
        }
        let increments: &[Real] = if self.brownian_bridge {
            &self.temp
        } else {
            &sequence.value
        };

        self.next_sample.weight = weight;
        let path = &mut self.next_sample.value;
        path[0] = self.process.x0();
        let len = path.length();
        for i in 1..len {
            let t = self.time_grid[i - 1];
            let dt = self.time_grid.dt(i - 1);
            let dw = if antithetic {
                -increments[i - 1]
            } else {
                increments[i - 1]
            };
            path[i] = self.process.evolve(t, path[i - 1], dt, dw);
        }
        Ok(&self.next_sample)
    }
}

/// Generates correlated multi-asset [`MultiPath`] samples (`QuantLib::MultiPathGenerator`).
pub struct MultiPathGenerator<G: SequenceGenerator> {
    brownian_bridge: bool,
    process: Arc<dyn StochasticProcess>,
    generator: G,
    time_grid: TimeGrid,
    temp: Array,
    asset: Vec<Real>,
    next_asset: Vec<Real>,
    next_sample: Sample<MultiPath>,
}

impl<G: SequenceGenerator> std::fmt::Debug for MultiPathGenerator<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiPathGenerator")
            .field("brownian_bridge", &self.brownian_bridge)
            .field("assets", &self.process.size())
            .field("factors", &self.process.factors())
            .finish_non_exhaustive()
    }
}

impl<G: SequenceGenerator> MultiPathGenerator<G> {
    /// Constructs a multi-path generator on `time_grid`.
    pub fn new(
        process: Arc<dyn StochasticProcess>,
        time_grid: &TimeGrid,
        generator: G,
        brownian_bridge: bool,
    ) -> Result<Self> {
        ql_require!(time_grid.len() > 1, "no times given in MultiPathGenerator");
        ql_require!(
            process.size() > 0 && process.factors() > 0,
            "MultiPathGenerator requires positive asset size ({}) and factor count ({})",
            process.size(),
            process.factors()
        );
        let n_steps = time_grid.len() - 1;
        let expected_dim = process.factors() * n_steps;
        ql_require!(
            generator.dimension() == expected_dim,
            "dimension ({}) != factors * timeSteps ({} * {n_steps})",
            generator.dimension(),
            process.factors()
        );
        let factors = process.factors();
        let size = process.size();
        let next_mp = MultiPath::new(size, time_grid)?;
        Ok(Self {
            brownian_bridge,
            process,
            generator,
            time_grid: time_grid.clone(),
            temp: Array::new(factors),
            asset: vec![0.0; size],
            next_asset: vec![0.0; size],
            next_sample: Sample::new(next_mp, 1.0),
        })
    }

    /// Draws the next multi-asset sample path.
    pub fn next_path(&mut self) -> Result<&Sample<MultiPath>> {
        self.generate(false)
    }

    /// Evaluates the antithetic counterpart of the last generated multi-asset sample.
    pub fn antithetic(&mut self) -> Result<&Sample<MultiPath>> {
        self.generate(true)
    }

    fn generate(&mut self, antithetic: bool) -> Result<&Sample<MultiPath>> {
        ql_require!(
            !self.brownian_bridge,
            "Brownian bridge not supported in MultiPathGenerator"
        );
        let sequence = if antithetic {
            self.generator.last_sequence()
        } else {
            self.generator.next_sequence()
        };

        let m = self.process.size();
        let n = self.process.factors();
        self.next_sample.weight = sequence.weight;

        let path = &mut self.next_sample.value;
        self.process.initial_values_into(&mut self.asset);
        for (j, &val) in self.asset.iter().enumerate() {
            path[j][0] = val;
        }

        let path_len = path.path_size();
        for i in 1..path_len {
            let offset = (i - 1) * n;
            let t = self.time_grid[i - 1];
            let dt = self.time_grid.dt(i - 1);
            for (k, temp_k) in self.temp.iter_mut().enumerate() {
                let v = sequence.value[offset + k];
                *temp_k = if antithetic { -v } else { v };
            }
            self.process.evolve_into(
                t,
                &self.asset,
                dt,
                self.temp.as_slice(),
                &mut self.next_asset,
            )?;
            std::mem::swap(&mut self.asset, &mut self.next_asset);
            for j in 0..m {
                path[j][i] = self.asset[j];
            }
        }
        Ok(&self.next_sample)
    }
}

/// Source trait unifying [`PathGenerator`] and [`MultiPathGenerator`] for [`MonteCarloModel`].
pub trait PathSource<P> {
    /// Draws the next sample path.
    fn next_sample(&mut self) -> Result<(P, Real)>;
    /// Draws the antithetic sample path paired with the last sample.
    fn antithetic_sample(&mut self) -> Result<(P, Real)>;

    /// Draws the next sample path and invokes `f` on a shared borrow without cloning.
    fn next_sample_with(&mut self, f: &mut dyn FnMut(&P, Real) -> Result<()>) -> Result<()> {
        let (path, weight) = self.next_sample()?;
        f(&path, weight)
    }

    /// Draws the antithetic sample path and invokes `f` on a shared borrow without cloning.
    fn antithetic_sample_with(&mut self, f: &mut dyn FnMut(&P, Real) -> Result<()>) -> Result<()> {
        let (path, weight) = self.antithetic_sample()?;
        f(&path, weight)
    }
}

impl<G: SequenceGenerator> PathSource<Path> for PathGenerator<G> {
    fn next_sample(&mut self) -> Result<(Path, Real)> {
        let s = self.next_path()?;
        Ok((s.value.clone(), s.weight))
    }
    fn antithetic_sample(&mut self) -> Result<(Path, Real)> {
        let s = self.antithetic()?;
        Ok((s.value.clone(), s.weight))
    }
    fn next_sample_with(&mut self, f: &mut dyn FnMut(&Path, Real) -> Result<()>) -> Result<()> {
        let s = self.next_path()?;
        f(&s.value, s.weight)
    }
    fn antithetic_sample_with(
        &mut self,
        f: &mut dyn FnMut(&Path, Real) -> Result<()>,
    ) -> Result<()> {
        let s = self.antithetic()?;
        f(&s.value, s.weight)
    }
}

impl<G: SequenceGenerator> PathSource<MultiPath> for MultiPathGenerator<G> {
    fn next_sample(&mut self) -> Result<(MultiPath, Real)> {
        let s = self.next_path()?;
        Ok((s.value.clone(), s.weight))
    }
    fn antithetic_sample(&mut self) -> Result<(MultiPath, Real)> {
        let s = self.antithetic()?;
        Ok((s.value.clone(), s.weight))
    }
    fn next_sample_with(
        &mut self,
        f: &mut dyn FnMut(&MultiPath, Real) -> Result<()>,
    ) -> Result<()> {
        let s = self.next_path()?;
        f(&s.value, s.weight)
    }
    fn antithetic_sample_with(
        &mut self,
        f: &mut dyn FnMut(&MultiPath, Real) -> Result<()>,
    ) -> Result<()> {
        let s = self.antithetic()?;
        f(&s.value, s.weight)
    }
}

/// Monte Carlo sample-and-price driver (`QuantLib::MonteCarloModel`).
pub struct MonteCarloModel<P, G, PR> {
    path_generator: G,
    path_pricer: PR,
    sample_accumulator: GeneralStatistics,
    is_antithetic_variate: bool,
    control_variate: Option<ControlVariate<P>>,
    _marker: std::marker::PhantomData<P>,
}

/// A control variate: a pricer, its known value and, optionally, its own
/// path generator (C++ `cvPathPricer`, `cvOptionValue` and `cvPathGenerator`).
struct ControlVariate<P> {
    path_pricer: Box<dyn PathPricer<P>>,
    value: Real,
    path_generator: Option<Box<dyn PathSource<P> + Send + Sync>>,
}

impl<P> ControlVariate<P> {
    /// `price` corrected by the control's error: on `path`, or on the
    /// control generator's next (or antithetic) path when it has one.
    fn adjust(&mut self, price: Real, path: &P, antithetic: bool) -> Result<Real> {
        let control_price = match &mut self.path_generator {
            None => self.path_pricer.price(path)?,
            Some(generator) => {
                let mut cp = 0.0;
                let cv_pricer = &self.path_pricer;
                let mut f = |control_path: &P, _w: Real| {
                    cp = cv_pricer.price(control_path)?;
                    Ok(())
                };
                if antithetic {
                    generator.antithetic_sample_with(&mut f)?;
                } else {
                    generator.next_sample_with(&mut f)?;
                }
                cp
            }
        };
        Ok(price + self.value - control_price)
    }
}

impl<P, G: std::fmt::Debug, PR: std::fmt::Debug> std::fmt::Debug for MonteCarloModel<P, G, PR> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonteCarloModel")
            .field("is_antithetic_variate", &self.is_antithetic_variate)
            .field("is_control_variate", &self.control_variate.is_some())
            .field("samples", &self.sample_accumulator.samples())
            .finish_non_exhaustive()
    }
}

impl<P, G, PR> MonteCarloModel<P, G, PR>
where
    G: PathSource<P>,
    PR: PathPricer<P>,
{
    /// Creates a new Monte Carlo simulation driver.
    pub fn new(path_generator: G, path_pricer: PR, is_antithetic_variate: bool) -> Self {
        Self {
            path_generator,
            path_pricer,
            sample_accumulator: GeneralStatistics::new(),
            is_antithetic_variate,
            control_variate: None,
            _marker: std::marker::PhantomData,
        }
    }

    /// Uses `path_pricer`, whose exact value is `value`, as a control variate:
    /// each sample becomes `price + value - control price` on the same path
    /// (C++ `MonteCarloModel` with `cvPathPricer`, `cvOptionValue` and no
    /// control path generator).
    #[must_use]
    pub fn with_control_variate(
        mut self,
        path_pricer: Box<dyn PathPricer<P>>,
        value: Real,
    ) -> Self {
        self.control_variate = Some(ControlVariate {
            path_pricer,
            value,
            path_generator: None,
        });
        self
    }

    /// Uses `path_pricer`, whose exact value is `value`, on the paths of its
    /// own `path_generator` as a control variate: each sample becomes
    /// `price + value - control price`, the control path drawn alongside the
    /// main one (and its antithetic alongside the main antithetic). C++
    /// `MonteCarloModel` with a `cvPathGenerator`; give the control generator
    /// the same random sequence so the two paths are coupled.
    #[must_use]
    pub fn with_control_variate_paths(
        mut self,
        path_pricer: Box<dyn PathPricer<P>>,
        value: Real,
        path_generator: Box<dyn PathSource<P> + Send + Sync>,
    ) -> Self {
        self.control_variate = Some(ControlVariate {
            path_pricer,
            value,
            path_generator: Some(path_generator),
        });
        self
    }

    /// Prices `path`, with the control-variate correction if there is one.
    fn price_with(
        path_pricer: &PR,
        control_variate: &mut Option<ControlVariate<P>>,
        path: &P,
        antithetic: bool,
    ) -> Result<Real> {
        let price = path_pricer.price(path)?;
        match control_variate {
            Some(cv) => cv.adjust(price, path, antithetic),
            None => Ok(price),
        }
    }

    /// Mutable access to the underlying path pricer (e.g. for LSM calibration).
    pub fn path_pricer_mut(&mut self) -> &mut PR {
        &mut self.path_pricer
    }

    /// Sample statistics accumulator.
    pub const fn sample_accumulator(&self) -> &GeneralStatistics {
        &self.sample_accumulator
    }

    /// Simulates `samples` new sample pairs (if antithetic) or single paths.
    pub fn add_samples(&mut self, samples: Size) -> Result<()> {
        let Self {
            path_generator,
            path_pricer,
            sample_accumulator,
            is_antithetic_variate,
            control_variate,
            ..
        } = self;
        for _ in 0..samples {
            let mut price = 0.0;
            let mut weight = 0.0;
            path_generator.next_sample_with(&mut |path, w| {
                price = Self::price_with(path_pricer, control_variate, path, false)?;
                weight = w;
                Ok(())
            })?;
            if *is_antithetic_variate {
                let mut anti_price = 0.0;
                let mut anti_weight = 0.0;
                path_generator.antithetic_sample_with(&mut |anti_path, w| {
                    anti_price = Self::price_with(path_pricer, control_variate, anti_path, true)?;
                    anti_weight = w;
                    Ok(())
                })?;
                sample_accumulator.add_weighted(
                    f64::midpoint(price, anti_price),
                    f64::midpoint(weight, anti_weight),
                )?;
            } else {
                sample_accumulator.add_weighted(price, weight)?;
            }
        }
        Ok(())
    }
}
