//! Periodic caplet calibration of coterminal swap market models
//! (`ql/models/marketmodels/models/volatilityinterpolationspecifier.hpp`,
//! `volatilityinterpolationspecifierabcd.{hpp,cpp}` and
//! `capletcoterminalperiodic.{hpp,cpp}`).
//!
//! Swaptions are quoted on long ("big") rates, each spanning `period` short
//! ("small") rates, while caplets are on the short rates. Short-rate swap variances
//! are interpolated from the long-rate ones, a max-homogeneity calibration fits the
//! caplets, and the long-rate variances are rescaled until the long swaptions match.

use std::fmt;
use std::sync::Arc;

use rustingale_core::{Natural, Real, Result, Size, Spread, Time, Volatility, ql_require};

use super::caplet_calibration::{
    CapletCalibrationSettings, CtsmmCalibrationInputs, CtsmmCapletCalibration,
};
use super::caplet_max_homogeneity::CapletMaxHomogeneityCalibration;
use super::correlations::PiecewiseConstantCorrelation;
use super::curve_state::CurveState;
use super::evolution_description::EvolutionDescription;
use super::market_model::MarketModel;
use super::piecewise_variance::{PiecewiseConstantAbcdVariance, PiecewiseConstantVariance};
use super::pseudo_root_facade::{
    CotSwapToFwdAdapter, FwdPeriodAdapter, FwdToCotSwapAdapter, PseudoRootFacade,
};
use rustingale_math::Matrix;

/// How the swap variances of short rates follow from those of long rates
/// (`QuantLib::VolatilityInterpolationSpecifier`).
///
/// The C++ class is mutated with `setScalingFactors` and `setLastCapletVol`; here
/// both are arguments of [`Self::interpolated_variances`], so a specifier is
/// immutable.
pub trait VolatilityInterpolationSpecifier: Send + Sync + fmt::Debug {
    /// The long rates' swap variances.
    fn original_variances(&self) -> &[Arc<dyn PiecewiseConstantVariance>];

    /// Short-rate swap variances interpolated from the long-rate ones scaled by
    /// `scaling_factors` (one per long rate), the last one scaled to have total
    /// volatility `last_caplet_vol`.
    ///
    /// # Errors
    /// Returns an error if the number of factors is wrong or a variance is invalid.
    fn interpolated_variances(
        &self,
        scaling_factors: &[Real],
        last_caplet_vol: Volatility,
    ) -> Result<Vec<Arc<dyn PiecewiseConstantVariance>>>;

    /// Number of short rates in each long rate.
    fn period(&self) -> Size;
    /// Number of short rates before the first long rate.
    fn offset(&self) -> Size;
    /// Number of long rates.
    fn number_of_big_rates(&self) -> Size;
    /// Number of short rates.
    fn number_of_small_rates(&self) -> Size;
}

/// Interpolation of Abcd swap variances by averaging the (scaled) Abcd
/// parameters of neighbouring long rates (`QuantLib::VolatilityInterpolationSpecifierabcd`).
#[derive(Debug, Clone)]
pub struct VolatilityInterpolationSpecifierAbcd {
    period: Size,
    offset: Size,
    original_abcd: Vec<PiecewiseConstantAbcdVariance>,
    original_variances: Vec<Arc<dyn PiecewiseConstantVariance>>,
    times_for_small_rates: Vec<Time>,
}

impl VolatilityInterpolationSpecifierAbcd {
    /// Specifier for long-rate variances `original_variances` on the short-rate
    /// times `times_for_small_rates`.
    ///
    /// # Errors
    /// Returns an error unless there are `(small rates - offset) / period` long
    /// rates whose rate times are every `period`-th short time from `offset`.
    pub fn new(
        period: Size,
        offset: Size,
        original_variances: Vec<PiecewiseConstantAbcdVariance>,
        times_for_small_rates: Vec<Time>,
    ) -> Result<Self> {
        ql_require!(period > 0, "period must be positive");
        ql_require!(
            !original_variances.is_empty(),
            "no variances given to VolatilityInterpolationSpecifierabcd"
        );
        ql_require!(
            times_for_small_rates.len() > offset + 1,
            "too few small rate times in VolatilityInterpolationSpecifierabcd"
        );
        let small = times_for_small_rates.len() - 1;
        ql_require!(
            (small - offset) / period == original_variances.len(),
            "size mismatch in VolatilityInterpolationSpecifierabcd"
        );
        for v in &original_variances {
            for (j, &t) in v.rate_times().iter().enumerate() {
                ql_require!(
                    times_for_small_rates.get(offset + j * period) == Some(&t),
                    "rate times in variances passed in don't match small times in VolatilityInterpolationSpecifierabcd"
                );
            }
        }
        let arcs = original_variances
            .iter()
            .map(|v| Arc::new(v.clone()) as Arc<dyn PiecewiseConstantVariance>)
            .collect();
        Ok(Self {
            period,
            offset,
            original_abcd: original_variances,
            original_variances: arcs,
            times_for_small_rates,
        })
    }

    fn small(
        &self,
        [a, b, c, d]: [Real; 4],
        reset: Size,
    ) -> Result<Arc<dyn PiecewiseConstantVariance>> {
        Ok(Arc::new(PiecewiseConstantAbcdVariance::new(
            a,
            b,
            c,
            d,
            reset,
            self.times_for_small_rates.clone(),
        )?))
    }
}

impl VolatilityInterpolationSpecifier for VolatilityInterpolationSpecifierAbcd {
    fn original_variances(&self) -> &[Arc<dyn PiecewiseConstantVariance>] {
        &self.original_variances
    }

    /// `recompute`. `a`, `b` and `d` scale with the factors (`c` sets the shape);
    /// short rates before the offset take the first long rate's parameters, those
    /// in between average their two neighbours', and those after the last long
    /// rate take its parameters.
    ///
    /// Deviation from C++: an in-between short rate resets at its own index (C++
    /// leaves out the offset, which only matters when the offset is non-zero).
    fn interpolated_variances(
        &self,
        scaling_factors: &[Real],
        last_caplet_vol: Volatility,
    ) -> Result<Vec<Arc<dyn PiecewiseConstantVariance>>> {
        let big = self.number_of_big_rates();
        let small = self.number_of_small_rates();
        ql_require!(
            scaling_factors.len() == big,
            "inappropriate number of scales passed in to VolatilityInterpolationSpecifierabcd::setScalingFactors"
        );
        let scaled: Vec<[Real; 4]> = self
            .original_abcd
            .iter()
            .zip(scaling_factors)
            .map(|(v, &k)| {
                let [a, b, c, d] = v.abcd();
                [a * k, b * k, c, d * k]
            })
            .collect();

        let mut result = Vec::with_capacity(small);
        for i in 0..self.offset {
            result.push(self.small(scaled[0], i)?);
        }
        for j in 0..big - 1 {
            let mid: [Real; 4] =
                std::array::from_fn(|q| Real::midpoint(scaled[j][q], scaled[j + 1][q]));
            for i in 0..self.period {
                result.push(self.small(mid, self.offset + j * self.period + i)?);
            }
        }
        for i in self.offset + (big - 1) * self.period..small - 1 {
            result.push(self.small(scaled[big - 1], i)?);
        }
        // the very last rate must match the caplet vol
        let last = self.small(scaled[big - 1], small - 1)?;
        let scale = last_caplet_vol / last.total_volatility(small - 1)?;
        let [a, b, c, d] = scaled[big - 1];
        result.push(self.small([a * scale, b * scale, c, d * scale], small - 1)?);
        Ok(result)
    }

    fn period(&self) -> Size {
        self.period
    }
    fn offset(&self) -> Size {
        self.offset
    }
    fn number_of_big_rates(&self) -> Size {
        self.original_abcd.len()
    }
    fn number_of_small_rates(&self) -> Size {
        self.times_for_small_rates.len() - 1
    }
}

/// Iteration controls of [`caplet_swaption_periodic_calibration`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodicCalibrationSettings {
    /// Number of factors of the calibrated model.
    pub number_of_factors: Size,
    /// Iteration budget of each sphere–cylinder search.
    pub max_1d_iterations: Size,
    /// Tolerance of each sphere–cylinder search.
    pub tolerance_1d: Real,
    /// Most outer iterations of each (unperiodic) caplet calibration.
    pub max_unperiodic_iterations: Size,
    /// RMS caplet error at which each caplet calibration stops.
    pub tolerance_unperiodic: Real,
    /// Most rescalings of the long-rate variances.
    pub max_period_iterations: Size,
    /// RMS long-swaption error at which rescaling stops.
    pub period_tolerance: Real,
}

/// Result of [`caplet_swaption_periodic_calibration`].
#[derive(Debug, Clone)]
pub struct PeriodicCalibrationResult {
    /// One swap pseudo-root per short step.
    pub swap_pseudo_roots: Vec<Matrix>,
    /// Caplets the last caplet calibration could not fit.
    pub failures: Natural,
    /// Sum of squared long-swaption volatility errors.
    pub total_swaption_error: Real,
    /// Scaling of each long rate's variance used last (`finalScales`).
    pub final_scales: Vec<Real>,
    /// Number of rescalings done, counted as in C++.
    pub iterations_done: Size,
    /// Drop in RMS long-swaption error at the last rescaling.
    pub error_improvement: Real,
    /// Model long-swaption vols at each rescaling, one row per rescaling done
    /// (C++ returns a `maxPeriodIterations`-row matrix padded with zeros).
    pub model_swaption_vols: Vec<Vec<Volatility>>,
}

/// Periodic caplet calibration of a coterminal swap market model
/// (`QuantLib::capletSwaptionPeriodicCalibration`).
///
/// Repeats a [`CapletMaxHomogeneityCalibration`] on the short-rate variances
/// interpolated by `specifier`, rescaling each long rate's variance by market /
/// model long-swaption volatility, while the RMS error improves by more than a
/// tenth of `period_tolerance`, stays above it, and rescalings remain.
///
/// Deviation from C++: the reported failures are the caplet calibration's count
/// (C++ stores its success flag, `1` on success, as the count).
///
/// # Errors
/// Returns an error if the evolution does not stop at every short reset, the
/// specifier's long rates do not match `period`, or any calibration or model
/// adaptation fails.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the QuantLib C++ capletSwaptionPeriodicCalibration signature"
)]
pub fn caplet_swaption_periodic_calibration(
    evolution: &EvolutionDescription,
    corr: &Arc<dyn PiecewiseConstantCorrelation>,
    specifier: &dyn VolatilityInterpolationSpecifier,
    caplet_vols: &[Volatility],
    cs: &dyn CurveState,
    displacement: Spread,
    caplet0_swaption1_priority: Real,
    settings: &PeriodicCalibrationSettings,
) -> Result<PeriodicCalibrationResult> {
    let small_rates = evolution.number_of_rates();
    ql_require!(
        evolution.number_of_steps() == small_rates,
        "periodic calibration class requires evolution to the reset of each rate"
    );
    let period = specifier.period();
    let big_rates = small_rates / period;
    let offset = small_rates % period;
    ql_require!(
        specifier.number_of_big_rates() == big_rates,
        "mismatch between number of swap variances given and number of rates and period"
    );
    let last_caplet_vol = *caplet_vols
        .last()
        .ok_or_else(|| rustingale_core::QlError::InvalidArgument("no caplet vols given".into()))?;
    let step = CapletMaxHomogeneityCalibration::new(caplet0_swaption1_priority)?;
    let inner = CapletCalibrationSettings {
        number_of_factors: settings.number_of_factors,
        max_iterations: settings.max_unperiodic_iterations as Natural,
        caplet_vol_tolerance: settings.tolerance_unperiodic,
        inner_max_iterations: settings.max_1d_iterations as Natural,
        inner_tolerance: settings.tolerance_1d,
    };
    let market_swaption_vols = specifier
        .original_variances()
        .iter()
        .enumerate()
        .map(|(i, v)| v.total_volatility(i))
        .collect::<Result<Vec<_>>>()?;

    let mut scaling_factors = vec![1.0; big_rates];
    let mut iterations_done = 0;
    let mut previous_error = 1.0e10;
    let mut model_swaption_vols = Vec::new();
    loop {
        let variances = specifier.interpolated_variances(&scaling_factors, last_caplet_vol)?;
        let inputs = CtsmmCalibrationInputs::new(
            evolution.clone(),
            Arc::clone(corr),
            variances,
            caplet_vols.to_vec(),
            cs,
            displacement,
        )?;
        let calibrated = CtsmmCapletCalibration::new(inputs, step).calibrate(&inner)?;

        let smm = PseudoRootFacade::new(
            calibrated.swap_pseudo_roots.clone(),
            evolution.rate_times().to_vec(),
            cs.coterminal_swap_rates().to_vec(),
            vec![displacement; small_rates],
        )?;
        let flmm = CotSwapToFwdAdapter::new(&smm)?;
        let period_flmm =
            FwdPeriodAdapter::new(&flmm, period, offset, vec![displacement; big_rates])?;
        let period_smm = FwdToCotSwapAdapter::new(&period_flmm)?;
        let swaption_cov = period_smm.total_covariance(period_smm.number_of_steps() - 1);
        let big_rate_times = period_smm.evolution().rate_times();

        let mut total_swaption_error = 0.0;
        let mut these_vols = Vec::with_capacity(big_rates);
        for i in 0..big_rates {
            let model = (swaption_cov[(i, i)] / big_rate_times[i]).sqrt();
            scaling_factors[i] *= market_swaption_vols[i] / model;
            total_swaption_error += (market_swaption_vols[i] - model).powi(2);
            these_vols.push(model);
        }
        model_swaption_vols.push(these_vols);
        let rms_error = (total_swaption_error / big_rates as Real).sqrt();
        let error_improvement = previous_error - rms_error;
        previous_error = rms_error;

        let keep_going = error_improvement > settings.period_tolerance / 10.0
            && rms_error > settings.period_tolerance
            && {
                iterations_done += 1;
                iterations_done < settings.max_period_iterations
            };
        if !keep_going {
            return Ok(PeriodicCalibrationResult {
                swap_pseudo_roots: calibrated.swap_pseudo_roots,
                failures: calibrated.failures,
                total_swaption_error,
                final_scales: scaling_factors,
                iterations_done,
                error_improvement,
                model_swaption_vols,
            });
        }
    }
}
