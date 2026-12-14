//! Calibration of a SABR cube's betas and the CMS pricers' mean reversion
//! to a [`CmsMarket`]
//! (`ql/termstructures/volatility/swaption/cmsmarketcalibration.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_math::{
    Array, CostFunction, EndCriteria, EndCriteriaType, Matrix, NoConstraint, OptimizationMethod,
    Problem,
};
use rustingale_termstructures::{
    SabrSwaptionVolatilityCube, SwaptionVolatilityStructure, TermStructure, VolatilityTermStructure,
};

use super::CmsMarket;

/// The parameters of the parametric beta term structure
/// `beta(t) = betaInf + (beta0 - betaInf) exp(-decay t)`.
const N_PARAMETRIC: Size = 3;
const BETA_INF: Size = 0;
const BETA_0: Size = 1;
const DECAY: Size = 2;

/// What [`CmsMarketCalibration`] fits
/// (`QuantLib::CmsMarketCalibration::CalibrationType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CmsCalibrationType {
    /// The CMS swap spreads.
    OnSpread,
    /// The spot CMS-leg values.
    OnPrice,
    /// The forward CMS-leg values.
    OnForwardCmsPrice,
}

/// How the betas of each swap tenor are parametrised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Betas {
    /// One beta per swap tenor.
    PerTenor,
    /// One beta per swap tenor and swap length.
    PerLength,
    /// `betaInf`, `beta0` and `decay` per swap tenor.
    Parametric,
}

/// The mean reversion of the pricers during the fit.
#[derive(Debug, Clone, Copy, PartialEq)]
enum MeanReversion {
    /// Fitted, as the last (transformed) parameter.
    Free,
    /// Fixed at this (untransformed) value, or left as the pricers have it.
    Fixed(Option<Real>),
}

/// The outcome of a [`CmsMarketCalibration`] fit.
#[derive(Debug, Clone)]
pub struct CmsCalibrationResult<T> {
    /// The fitted parameters, in the layout of the guess.
    pub parameters: T,
    /// The calibration error at the fitted parameters.
    pub error: Real,
    /// Why the optimizer stopped.
    pub end_criteria: EndCriteriaType,
    /// The market repriced at the fitted parameters.
    pub cms_market: CmsMarket,
    /// The cube's sparse SABR parameters after the fit.
    pub sparse_sabr_parameters: Matrix,
    /// The cube's dense SABR parameters after the fit.
    pub dense_sabr_parameters: Matrix,
    /// [`CmsMarket::browse`] of the repriced market.
    pub browse_cms_market: Matrix,
}

/// Fits the SABR betas of a volatility cube, and optionally the mean
/// reversion of the CMS pricers, to the quotes of a [`CmsMarket`]
/// (`QuantLib::CmsMarketCalibration`).
///
/// Each evaluation recalibrates the cube's sections for the trial betas, as
/// C++ does (the cube keeps its calibration behind a lock); the market is
/// repriced into a new value, returned with the result.
#[derive(Debug, Clone)]
pub struct CmsMarketCalibration {
    vol_cube: Arc<SabrSwaptionVolatilityCube>,
    cms_market: CmsMarket,
    weights: Matrix,
    calibration_type: CmsCalibrationType,
}

impl CmsMarketCalibration {
    /// The calibration of `vol_cube` to `cms_market`, weighting each error
    /// by `weights` (one row per swap length, one column per swap index).
    ///
    /// # Errors
    /// Returns an error if the weights do not match the market.
    pub fn new(
        vol_cube: Arc<SabrSwaptionVolatilityCube>,
        cms_market: CmsMarket,
        weights: Matrix,
        calibration_type: CmsCalibrationType,
    ) -> Result<Self> {
        let n_lengths = cms_market.swap_lengths().len();
        let n_tenors = cms_market.swap_tenors().len();
        ql_require!(
            weights.rows() == n_lengths,
            "weights number of rows ({}) must be equal to number of swap lengths ({n_lengths})",
            weights.rows()
        );
        ql_require!(
            weights.columns() == n_tenors,
            "weights number of columns ({}) must be equal to number of swap indexes ({n_tenors})",
            weights.columns()
        );
        Ok(Self {
            vol_cube,
            cms_market,
            weights,
            calibration_type,
        })
    }

    /// Maps a parameter to a beta in `[1e-6, 0.999999]`: `exp(-y²)`.
    pub fn beta_transform_direct(y: Real) -> Real {
        let beta = if y.abs() < 10.0 {
            (-(y * y)).exp()
        } else {
            0.0
        };
        beta.clamp(0.000_001, 0.999_999)
    }

    /// The parameter of a beta: `sqrt(-ln beta)`.
    pub fn beta_transform_inverse(beta: Real) -> Real {
        (-beta.ln()).sqrt()
    }

    /// Maps a parameter to a mean reversion: `y²`.
    pub fn reversion_transform_direct(y: Real) -> Real {
        y * y
    }

    /// The parameter of a mean reversion: `sqrt(r)`.
    pub fn reversion_transform_inverse(reversion: Real) -> Real {
        reversion.sqrt()
    }

    /// The market being fitted.
    pub const fn cms_market(&self) -> &CmsMarket {
        &self.cms_market
    }

    /// Fits one beta per swap tenor. `guess` holds the betas and, if one
    /// longer, a mean reversion: the fitted starting point when it is free,
    /// the value it is held at when `is_mean_reversion_fixed`.
    ///
    /// As in C++, with the mean reversion fixed the beta guesses are taken
    /// as optimizer parameters, without the inverse transform.
    ///
    /// # Errors
    /// Returns an error if the guess has the wrong size, or if a repricing
    /// fails.
    pub fn compute(
        &self,
        end_criteria: &EndCriteria,
        method: &mut dyn OptimizationMethod,
        guess: &Array,
        is_mean_reversion_fixed: bool,
    ) -> Result<CmsCalibrationResult<Array>> {
        let n_tenors = self.cms_market.swap_tenors().len();
        ql_require!(
            is_mean_reversion_fixed || guess.len() == n_tenors + 1,
            "if mean reversion is not fixed, a guess must be provided"
        );
        ql_require!(
            n_tenors == guess.len() || n_tenors + 1 == guess.len(),
            "guess size ({}) must be equal to swap tenors size ({n_tenors}) or greater by one if \
             mean reversion is given as last element",
            guess.len()
        );
        let given = n_tenors + 1 == guess.len();
        let n_beta = n_tenors;
        if is_mean_reversion_fixed {
            let fixed = given.then(|| guess[n_beta]);
            let start = Array::from(guess.as_slice()[..n_beta].to_vec());
            let (x, fit) = self.minimize(
                Betas::PerTenor,
                MeanReversion::Fixed(fixed),
                start,
                end_criteria,
                method,
            )?;
            let mut result = Array::new(n_beta + usize::from(given));
            for i in 0..n_beta {
                result[i] = Self::beta_transform_direct(x[i]);
            }
            if let Some(m) = fixed {
                result[n_beta] = m;
            }
            self.finish(result, fit)
        } else {
            let mut start = Array::new(n_beta + 1);
            for i in 0..n_beta {
                start[i] = Self::beta_transform_inverse(guess[i]);
            }
            start[n_beta] = Self::reversion_transform_inverse(guess[n_beta]);
            let (mut x, fit) = self.minimize(
                Betas::PerTenor,
                MeanReversion::Free,
                start,
                end_criteria,
                method,
            )?;
            for i in 0..n_beta {
                x[i] = Self::beta_transform_direct(x[i]);
            }
            x[n_beta] = Self::reversion_transform_direct(x[n_beta]);
            self.finish(x, fit)
        }
    }

    /// Fits one beta per swap tenor (columns of `guess`) and swap length
    /// (rows). The result has an extra column holding the mean reversion
    /// when it is fitted or given.
    ///
    /// # Errors
    /// Returns an error if the guess has the wrong shape, if the mean
    /// reversion is free without a guess, or if a repricing fails.
    pub fn compute_per_length(
        &self,
        end_criteria: &EndCriteria,
        method: &mut dyn OptimizationMethod,
        guess: &Matrix,
        is_mean_reversion_fixed: bool,
        mean_reversion_guess: Option<Real>,
    ) -> Result<CmsCalibrationResult<Matrix>> {
        let n_tenors = self.cms_market.swap_tenors().len();
        let n_lengths = self.cms_market.swap_lengths().len();
        ql_require!(
            is_mean_reversion_fixed || mean_reversion_guess.is_some(),
            "if mean reversion is not fixed, a guess must be provided"
        );
        ql_require!(
            n_tenors == guess.columns(),
            "number of swap tenors ({n_tenors}) must be equal to number of guess columns ({})",
            guess.columns()
        );
        ql_require!(
            n_lengths == guess.rows(),
            "number of swap lengths ({n_lengths}) must be equal to number of guess rows ({})",
            guess.rows()
        );
        let transform = |j: Size, i: Size| Self::beta_transform_inverse(guess[(j, i)]);
        let back = |_: Size, y: Real| Self::beta_transform_direct(y);
        self.compute_matrix(
            Betas::PerLength,
            n_lengths,
            transform,
            back,
            end_criteria,
            method,
            is_mean_reversion_fixed,
            mean_reversion_guess,
        )
    }

    /// Fits, per swap tenor (columns of `guess`), the beta term structure
    /// `betaInf + (beta0 - betaInf) exp(-decay t)` (rows `betaInf`,
    /// `beta0`, `decay`). The result has an extra column holding the mean
    /// reversion when it is fitted or given.
    ///
    /// # Errors
    /// Returns an error if the guess has the wrong shape, if the mean
    /// reversion is free without a guess, or if a repricing fails.
    pub fn compute_parametric(
        &self,
        end_criteria: &EndCriteria,
        method: &mut dyn OptimizationMethod,
        guess: &Matrix,
        is_mean_reversion_fixed: bool,
        mean_reversion_guess: Option<Real>,
    ) -> Result<CmsCalibrationResult<Matrix>> {
        let n_tenors = self.cms_market.swap_tenors().len();
        ql_require!(
            is_mean_reversion_fixed || mean_reversion_guess.is_some(),
            "if mean reversion is not fixed, a guess must be provided"
        );
        ql_require!(
            n_tenors == guess.columns(),
            "number of swap tenors ({n_tenors}) must be equal to number of guess columns ({})",
            guess.columns()
        );
        ql_require!(
            N_PARAMETRIC == guess.rows(),
            "number of parameters ({N_PARAMETRIC}) must be equal to number of guess rows ({})",
            guess.rows()
        );
        let transform = |j: Size, i: Size| {
            if j == DECAY {
                guess[(j, i)].sqrt()
            } else {
                Self::beta_transform_inverse(guess[(j, i)])
            }
        };
        let back = |j: Size, y: Real| {
            if j == DECAY {
                y * y
            } else {
                Self::beta_transform_direct(y)
            }
        };
        self.compute_matrix(
            Betas::Parametric,
            N_PARAMETRIC,
            transform,
            back,
            end_criteria,
            method,
            is_mean_reversion_fixed,
            mean_reversion_guess,
        )
    }

    /// The shared body of the matrix fits: `rows` parameters per swap
    /// tenor, laid out tenor by tenor.
    #[expect(clippy::too_many_arguments, reason = "internal helper")]
    fn compute_matrix(
        &self,
        betas: Betas,
        rows: Size,
        transform: impl Fn(Size, Size) -> Real,
        back: impl Fn(Size, Real) -> Real,
        end_criteria: &EndCriteria,
        method: &mut dyn OptimizationMethod,
        is_mean_reversion_fixed: bool,
        mean_reversion_guess: Option<Real>,
    ) -> Result<CmsCalibrationResult<Matrix>> {
        let n_tenors = self.cms_market.swap_tenors().len();
        let n_params = n_tenors * rows;
        let free = !is_mean_reversion_fixed;
        let mut start = Array::new(n_params + usize::from(free));
        for i in 0..n_tenors {
            for j in 0..rows {
                start[i * rows + j] = transform(j, i);
            }
        }
        let mean_reversion = if free {
            start[n_params] =
                Self::reversion_transform_inverse(mean_reversion_guess.unwrap_or_default());
            MeanReversion::Free
        } else {
            MeanReversion::Fixed(mean_reversion_guess)
        };
        let (x, fit) = self.minimize(betas, mean_reversion, start, end_criteria, method)?;
        let reversion = if free {
            Some(Self::reversion_transform_direct(x[n_params]))
        } else {
            mean_reversion_guess
        };
        let mut result = Matrix::zeros(rows, n_tenors + usize::from(reversion.is_some()));
        for i in 0..n_tenors {
            for j in 0..rows {
                result[(j, i)] = back(j, x[i * rows + j]);
            }
        }
        if let Some(m) = reversion {
            for j in 0..rows {
                result[(j, n_tenors)] = m;
            }
        }
        self.finish(result, fit)
    }

    fn minimize(
        &self,
        betas: Betas,
        mean_reversion: MeanReversion,
        start: Array,
        end_criteria: &EndCriteria,
        method: &mut dyn OptimizationMethod,
    ) -> Result<(Array, Fit)> {
        let objective = Objective {
            calibration: self,
            betas,
            mean_reversion,
        };
        let constraint = NoConstraint;
        let mut problem = Problem::new(&objective, &constraint, start);
        let end = method.minimize(&mut problem, end_criteria)?;
        let x = problem.current_value().clone();
        // C++ evaluates the cost once more at the optimum, leaving the cube
        // and market there.
        let market = objective.reprice(&x)?;
        let error = objective.error(&market);
        Ok((x, Fit { error, end, market }))
    }

    fn finish<T>(&self, parameters: T, fit: Fit) -> Result<CmsCalibrationResult<T>> {
        self.vol_cube.update_after_recalibration()?;
        Ok(CmsCalibrationResult {
            parameters,
            error: fit.error,
            end_criteria: fit.end,
            browse_cms_market: fit.market.browse(),
            cms_market: fit.market,
            sparse_sabr_parameters: self.vol_cube.sparse_sabr_parameters()?,
            dense_sabr_parameters: self.vol_cube.dense_sabr_parameters()?,
        })
    }
}

/// The optimizer's outcome before the cube is finalised.
struct Fit {
    error: Real,
    end: EndCriteriaType,
    market: CmsMarket,
}

/// C++'s `ObjectiveFunction` family: recalibrates the cube for trial
/// parameters and measures the repriced market's error.
struct Objective<'a> {
    calibration: &'a CmsMarketCalibration,
    betas: Betas,
    mean_reversion: MeanReversion,
}

impl Objective<'_> {
    fn reprice(&self, x: &Array) -> Result<CmsMarket> {
        let calibration = self.calibration;
        let market = &calibration.cms_market;
        let cube = &calibration.vol_cube;
        let tenors = market.swap_tenors();
        let lengths = market.swap_lengths();
        let (n_tenors, n_lengths) = (tenors.len(), lengths.len());
        let n_params = match self.betas {
            Betas::PerTenor => n_tenors,
            Betas::PerLength => n_tenors * n_lengths,
            Betas::Parametric => n_tenors * N_PARAMETRIC,
        };
        let expected = n_params + usize::from(self.mean_reversion == MeanReversion::Free);
        ql_require!(
            expected == x.len(),
            "bad calibration guess: {expected} parameters expected, {} given",
            x.len()
        );
        for (i, &tenor) in tenors.iter().enumerate() {
            match self.betas {
                Betas::PerTenor => {
                    cube.recalibration(CmsMarketCalibration::beta_transform_direct(x[i]), tenor)?;
                }
                Betas::PerLength => {
                    let beta: Vec<Real> = (0..n_lengths)
                        .map(|j| CmsMarketCalibration::beta_transform_direct(x[i * n_lengths + j]))
                        .collect();
                    cube.recalibration_with_lengths(lengths, &beta, tenor)?;
                }
                Betas::Parametric => {
                    let p = |k: Size| x[k + N_PARAMETRIC * i];
                    let beta_inf = CmsMarketCalibration::beta_transform_direct(p(BETA_INF));
                    let beta_0 = CmsMarketCalibration::beta_transform_direct(p(BETA_0));
                    let decay = p(DECAY) * p(DECAY);
                    let beta = lengths
                        .iter()
                        .map(|&length| {
                            let t = cube.time_from_reference(cube.option_date_from_tenor(length)?);
                            Ok((beta_0 - beta_inf).mul_add((-decay * t).exp(), beta_inf))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    cube.recalibration_with_lengths(lengths, &beta, tenor)?;
                }
            }
        }
        let reversion = match self.mean_reversion {
            MeanReversion::Free => Some(CmsMarketCalibration::reversion_transform_direct(
                x[n_params],
            )),
            MeanReversion::Fixed(m) => m,
        };
        let vol: Arc<dyn SwaptionVolatilityStructure> = Arc::clone(cube) as _;
        market.reprice(&vol, reversion)
    }

    fn error(&self, market: &CmsMarket) -> Real {
        let weights = &self.calibration.weights;
        match self.calibration.calibration_type {
            CmsCalibrationType::OnSpread => market.weighted_spread_error(weights),
            CmsCalibrationType::OnPrice => market.weighted_spot_npv_error(weights),
            CmsCalibrationType::OnForwardCmsPrice => market.weighted_fwd_npv_error(weights),
        }
    }
}

impl CostFunction for Objective<'_> {
    fn values(&self, x: &Array) -> Result<Array> {
        let market = self.reprice(x)?;
        let weights = &self.calibration.weights;
        Ok(match self.calibration.calibration_type {
            CmsCalibrationType::OnSpread => market.weighted_spread_errors(weights),
            CmsCalibrationType::OnPrice => market.weighted_spot_npv_errors(weights),
            CmsCalibrationType::OnForwardCmsPrice => market.weighted_fwd_npv_errors(weights),
        })
    }

    fn value(&self, x: &Array) -> Result<Real> {
        Ok(self.error(&self.reprice(x)?))
    }
}
