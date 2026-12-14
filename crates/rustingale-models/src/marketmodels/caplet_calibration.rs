//! Caplet calibration of coterminal swap market models
//! (`ql/models/marketmodels/models/ctsmmcapletcalibration.{hpp,cpp}`,
//! `capletcoterminalalphacalibration.{hpp,cpp}` and
//! `capletcoterminalswaptioncalibration.{hpp,cpp}`).
//!
//! A coterminal swap market model fitted to its swaptions is deformed until the
//! caplets it implies match the market. The outer loop (`CTSMMCapletCalibration`)
//! is shared; each C++ subclass is a [`CapletCalibrationStep`] that rebuilds the
//! swap pseudo-roots for a given set of caplet volatilities.

use std::sync::Arc;

use rustingale_core::{Natural, Real, Result, Size, Spread, Volatility, close, ql_require};
use rustingale_math::Matrix;
use rustingale_math::matrix_utilities::{SalvagingAlgorithm, rank_reduced_sqrt};

use super::alpha_finder::{
    AlphaFinder, AlphaForm, AlphaFormLinearHyperbolic, AlphaProblem, AlphaSearch,
};
use super::correlations::PiecewiseConstantCorrelation;
use super::curve_state::CurveState;
use super::evolution_description::EvolutionDescription;
use super::market_model::MarketModel;
use super::piecewise_variance::PiecewiseConstantVariance;
use super::pseudo_root_facade::{CotSwapToFwdAdapter, PseudoRootFacade};
use super::swap_forward_mappings::coterminal_swap_zed_matrix;

/// Market data and model structure a coterminal swap market model is calibrated to
/// (the inputs of `QuantLib::CTSMMCapletCalibration`).
#[derive(Debug)]
pub struct CtsmmCalibrationInputs {
    evolution: EvolutionDescription,
    corr: Arc<dyn PiecewiseConstantCorrelation>,
    displaced_swap_variances: Vec<Arc<dyn PiecewiseConstantVariance>>,
    mkt_caplet_vols: Vec<Volatility>,
    cs: Box<dyn CurveState>,
    displacement: Spread,
}

impl CtsmmCalibrationInputs {
    /// Checks and bundles the calibration inputs (`performChecks`).
    ///
    /// # Errors
    /// Returns an error if the evolution does not step through every rate time but
    /// the last, the correlation times differ from the evolution times, the sizes of
    /// the variances, correlation, caplet vols or curve state differ from the number
    /// of rates, or the last caplet vol differs from the last swaption vol (they
    /// are the same instrument).
    pub fn new(
        evolution: EvolutionDescription,
        corr: Arc<dyn PiecewiseConstantCorrelation>,
        displaced_swap_variances: Vec<Arc<dyn PiecewiseConstantVariance>>,
        mkt_caplet_vols: Vec<Volatility>,
        cs: &dyn CurveState,
        displacement: Spread,
    ) -> Result<Self> {
        let evolution_times = evolution.evolution_times();
        ql_require!(
            evolution_times == corr.times(),
            "evolutionTimes {evolution_times:?} not equal to correlation times {:?}",
            corr.times()
        );
        let rate_times = evolution.rate_times();
        ql_require!(
            rate_times == cs.rate_times(),
            "mismatch between EvolutionDescription and CurveState rate times"
        );
        let n = evolution.number_of_rates();
        for (what, size) in [
            (
                "displacedSwapVariances size",
                displaced_swap_variances.len(),
            ),
            ("corr number of rates", corr.number_of_rates()),
            ("mktCapletVols size", mkt_caplet_vols.len()),
            ("CurveState number of rates", cs.number_of_rates()),
        ] {
            ql_require!(
                n == size,
                "mismatch between EvolutionDescription number of rates ({n}) and {what} ({size})"
            );
        }
        ql_require!(
            &rate_times[..n] == evolution_times,
            "mismatch between evolutionTimes and rateTimes"
        );
        let last_swaption_vol = displaced_swap_variances[n - 1].total_volatility(n - 1)?;
        ql_require!(
            close(last_swaption_vol, mkt_caplet_vols[n - 1]),
            "last caplet vol ({:.16}) must be equal to last swaption vol ({last_swaption_vol:.16}); discrepancy is {}",
            mkt_caplet_vols[n - 1],
            last_swaption_vol - mkt_caplet_vols[n - 1]
        );
        Ok(Self {
            evolution,
            corr,
            displaced_swap_variances,
            mkt_caplet_vols,
            cs: cs.boxed_clone(),
            displacement,
        })
    }

    /// Number of rates.
    pub fn number_of_rates(&self) -> Size {
        self.evolution.number_of_rates()
    }

    /// The evolution.
    pub fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }

    /// Swap-rate correlation.
    pub fn correlation(&self) -> &dyn PiecewiseConstantCorrelation {
        self.corr.as_ref()
    }

    /// Displaced swap-rate variances, one per swap rate.
    pub fn displaced_swap_variances(&self) -> &[Arc<dyn PiecewiseConstantVariance>] {
        &self.displaced_swap_variances
    }

    /// Market caplet volatilities.
    pub fn mkt_caplet_vols(&self) -> &[Volatility] {
        &self.mkt_caplet_vols
    }

    /// Today's curve state.
    pub fn curve_state(&self) -> &dyn CurveState {
        self.cs.as_ref()
    }

    /// Common displacement of the swap rates.
    pub fn displacement(&self) -> Spread {
        self.displacement
    }

    /// The displacement of each rate (`displacements`).
    pub fn displacements(&self) -> Vec<Spread> {
        vec![self.displacement; self.number_of_rates()]
    }

    /// Market swaption volatilities implied by the swap variances.
    ///
    /// # Errors
    /// Propagates errors from the variances.
    pub fn mkt_swaption_vols(&self) -> Result<Vec<Volatility>> {
        self.displaced_swap_variances
            .iter()
            .enumerate()
            .map(|(i, v)| v.total_volatility(i))
            .collect()
    }

    fn facade(&self, swap_pseudo_roots: Vec<Matrix>) -> Result<PseudoRootFacade> {
        PseudoRootFacade::new(
            swap_pseudo_roots,
            self.evolution.rate_times().to_vec(),
            self.cs.coterminal_swap_rates().to_vec(),
            self.displacements(),
        )
    }
}

/// Swap pseudo-roots produced by one inner calibration, plus the step's own results.
#[derive(Debug, Clone)]
pub struct CalibrationStepResult<O> {
    /// One `rates × factors` pseudo-root per step.
    pub swap_pseudo_roots: Vec<Matrix>,
    /// Number of caplets the step could not fit.
    pub failures: Natural,
    /// Results specific to the step (e.g. the alphas found).
    pub output: O,
}

/// One inner calibration of a [`CtsmmCapletCalibration`]: the `calibrationImpl_`
/// of a `CTSMMCapletCalibration` subclass.
pub trait CapletCalibrationStep {
    /// Results specific to this kind of calibration.
    type Output;

    /// Builds swap pseudo-roots with `number_of_factors` factors that fit
    /// `caplet_vols`, which the outer loop rescales between iterations.
    ///
    /// # Errors
    /// Returns an error if the calibration cannot proceed.
    fn calibrate_step(
        &self,
        inputs: &CtsmmCalibrationInputs,
        caplet_vols: &[Volatility],
        number_of_factors: Size,
        inner_max_iterations: Natural,
        inner_tolerance: Real,
    ) -> Result<CalibrationStepResult<Self::Output>>;
}

/// Iteration controls of [`CtsmmCapletCalibration::calibrate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapletCalibrationSettings {
    /// Number of factors of the calibrated model.
    pub number_of_factors: Size,
    /// Most outer iterations.
    pub max_iterations: Natural,
    /// RMS caplet volatility error at which the outer loop stops.
    pub caplet_vol_tolerance: Real,
    /// Iteration budget of each inner calibration (C++ default 100).
    pub inner_max_iterations: Natural,
    /// Tolerance of each inner calibration (C++ default `1e-8`).
    pub inner_tolerance: Real,
}

/// The calibrated model and its fit (the inspectors of `CTSMMCapletCalibration`,
/// available only after calibrating).
#[derive(Debug, Clone)]
pub struct CapletCalibrationResult<O> {
    /// One swap pseudo-root per step.
    pub swap_pseudo_roots: Vec<Matrix>,
    /// Caplets the last inner calibration could not fit.
    pub failures: Natural,
    /// RMS error of the model caplet volatilities.
    pub caplet_rms_error: Real,
    /// Largest error of the model caplet volatilities.
    pub caplet_max_error: Real,
    /// RMS error of the model swaption volatilities.
    pub swaption_rms_error: Real,
    /// Largest error of the model swaption volatilities.
    pub swaption_max_error: Real,
    /// Market swaption volatilities.
    pub mkt_swaption_vols: Vec<Volatility>,
    /// Model swaption volatilities.
    pub mdl_swaption_vols: Vec<Volatility>,
    /// Model caplet volatilities.
    pub mdl_caplet_vols: Vec<Volatility>,
    /// Per-step volatilities of each calibrated swap rate.
    pub time_dependent_calibrated_swaption_vols: Vec<Vec<Volatility>>,
    /// Results of the last inner calibration.
    pub output: O,
}

impl<O> CapletCalibrationResult<O> {
    /// Whether every caplet was fitted (the C++ `calibrate` return value).
    pub fn is_success(&self) -> bool {
        self.failures == 0
    }
}

/// Caplet calibration of a coterminal swap market model
/// (`QuantLib::CTSMMCapletCalibration`), with the inner calibration given by `S`.
#[derive(Debug)]
pub struct CtsmmCapletCalibration<S> {
    inputs: CtsmmCalibrationInputs,
    step: S,
}

impl<S: CapletCalibrationStep> CtsmmCapletCalibration<S> {
    /// Calibration of `inputs` with inner calibration `step`.
    pub fn new(inputs: CtsmmCalibrationInputs, step: S) -> Self {
        Self { inputs, step }
    }

    /// The calibration inputs.
    pub fn inputs(&self) -> &CtsmmCalibrationInputs {
        &self.inputs
    }

    /// Runs the inner calibration, rescaling the caplet volatilities it targets by
    /// market / model until the RMS caplet error is within tolerance or the
    /// iterations run out (`calibrate`).
    ///
    /// # Errors
    /// Returns an error if an inner calibration fails or the calibrated model is
    /// invalid.
    pub fn calibrate(
        &self,
        settings: &CapletCalibrationSettings,
    ) -> Result<CapletCalibrationResult<S::Output>> {
        let inputs = &self.inputs;
        let n = inputs.number_of_rates();
        let rate_times = inputs.evolution.rate_times();
        let mkt_caplet_vols = &inputs.mkt_caplet_vols;
        let mkt_swaption_vols = inputs.mkt_swaption_vols()?;
        let mut used_caplet_vols = mkt_caplet_vols.clone();
        let mut mdl_swaption_vols = vec![0.0; n];
        let mut mdl_caplet_vols = vec![0.0; n];

        let mut iterations = 0;
        loop {
            let step = self.step.calibrate_step(
                inputs,
                &used_caplet_vols,
                settings.number_of_factors,
                settings.inner_max_iterations,
                settings.inner_tolerance,
            )?;
            let ctsmm = inputs.facade(step.swap_pseudo_roots.clone())?;
            let swaption_cov = ctsmm.total_covariance(n - 1);
            let flmm = CotSwapToFwdAdapter::new(&ctsmm)?;
            let caplet_cov = flmm.total_covariance(n - 1);

            let mut caplet_sq = 0.0;
            let mut swaption_sq = 0.0;
            let mut caplet_max_error: Real = -1.0;
            let mut swaption_max_error: Real = -1.0;
            for i in 0..n {
                mdl_swaption_vols[i] = (swaption_cov[(i, i)] / rate_times[i]).sqrt();
                let swaption_error = (mkt_swaption_vols[i] - mdl_swaption_vols[i]).abs();
                swaption_sq += swaption_error * swaption_error;
                swaption_max_error = swaption_max_error.max(swaption_error);

                mdl_caplet_vols[i] = (caplet_cov[(i, i)] / rate_times[i]).sqrt();
                let caplet_error = (mkt_caplet_vols[i] - mdl_caplet_vols[i]).abs();
                caplet_sq += caplet_error * caplet_error;
                caplet_max_error = caplet_max_error.max(caplet_error);

                if i < n - 1 {
                    used_caplet_vols[i] *= mkt_caplet_vols[i] / mdl_caplet_vols[i];
                }
            }
            let caplet_rms_error = (caplet_sq / n as Real).sqrt();
            let swaption_rms_error = (swaption_sq / n as Real).sqrt();
            iterations += 1;

            if iterations >= settings.max_iterations
                || caplet_rms_error <= settings.caplet_vol_tolerance
            {
                let time_dependent_calibrated_swaption_vols = (0..n)
                    .map(|i| ctsmm.time_dependent_volatility(i))
                    .collect::<Result<Vec<_>>>()?;
                return Ok(CapletCalibrationResult {
                    swap_pseudo_roots: step.swap_pseudo_roots,
                    failures: step.failures,
                    caplet_rms_error,
                    caplet_max_error,
                    swaption_rms_error,
                    swaption_max_error,
                    mkt_swaption_vols,
                    mdl_swaption_vols,
                    mdl_caplet_vols,
                    time_dependent_calibrated_swaption_vols,
                    output: step.output,
                });
            }
        }
    }
}

/// Alphas and multipliers found by an alpha-form calibration.
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaFormOutput {
    /// Alpha of each swap rate (the first is the initial guess: it has no effect).
    pub alpha: Vec<Real>,
    /// Multiplier $a$ of each swap rate's deformed steps.
    pub a: Vec<Real>,
    /// Multiplier $b$ of each swap rate's last step.
    pub b: Vec<Real>,
}

/// Alpha-form inner calibration (`QuantLib::CTSMMCapletAlphaFormCalibration`):
/// caplet `i` is fitted by deforming swap rate `i + 1`'s volatilities with an
/// [`AlphaForm`].
#[derive(Debug)]
pub struct CapletAlphaFormCalibration {
    alpha_initial: Vec<Real>,
    alpha_max: Vec<Real>,
    alpha_min: Vec<Real>,
    maximize_homogeneity: bool,
    form: Arc<dyn AlphaForm>,
}

impl CapletAlphaFormCalibration {
    /// Alpha-form calibration with per-rate initial guesses and bounds, deforming
    /// with `form` (C++ default: [`AlphaFormLinearHyperbolic`] on the rate times,
    /// see [`Self::with_default_form`]).
    pub fn new(
        alpha_initial: Vec<Real>,
        alpha_max: Vec<Real>,
        alpha_min: Vec<Real>,
        maximize_homogeneity: bool,
        form: Arc<dyn AlphaForm>,
    ) -> Self {
        Self {
            alpha_initial,
            alpha_max,
            alpha_min,
            maximize_homogeneity,
            form,
        }
    }

    /// Like [`Self::new`] with the C++ default form, [`AlphaFormLinearHyperbolic`] on
    /// the evolution's rate times.
    pub fn with_default_form(
        evolution: &EvolutionDescription,
        alpha_initial: Vec<Real>,
        alpha_max: Vec<Real>,
        alpha_min: Vec<Real>,
        maximize_homogeneity: bool,
    ) -> Self {
        let form = Arc::new(AlphaFormLinearHyperbolic::new(
            evolution.rate_times().to_vec(),
        ));
        Self::new(
            alpha_initial,
            alpha_max,
            alpha_min,
            maximize_homogeneity,
            form,
        )
    }
}

/// Scales row `j` of each step's correlation root by rate `j`'s volatility in
/// that step.
pub(super) fn scale_pseudo_roots(
    corr_pseudo: Vec<Matrix>,
    new_vols: &[Vec<Volatility>],
    factors: Size,
) -> Vec<Matrix> {
    corr_pseudo
        .into_iter()
        .enumerate()
        .map(|(k, mut root)| {
            for (j, vols) in new_vols.iter().enumerate() {
                for q in 0..factors {
                    root[(j, q)] *= vols[k];
                }
            }
            root
        })
        .collect()
}

impl CapletCalibrationStep for CapletAlphaFormCalibration {
    type Output = AlphaFormOutput;

    /// `CTSMMCapletAlphaFormCalibration::capletAlphaFormCalibration`.
    ///
    /// # Errors
    /// Returns an error on inconsistent sizes or factors, a singular zed matrix, a
    /// correlation without a rank-reduced root, or a caplet no alpha in range can
    /// fit ("alpha form failure", as in C++).
    fn calibrate_step(
        &self,
        inputs: &CtsmmCalibrationInputs,
        caplet_vols: &[Volatility],
        number_of_factors: Size,
        inner_max_iterations: Natural,
        inner_tolerance: Real,
    ) -> Result<CalibrationStepResult<AlphaFormOutput>> {
        let evolution = inputs.evolution();
        let n = evolution.number_of_rates();
        let rate_times = evolution.rate_times();
        check_step_sizes(
            n,
            &[
                ("alphaInitial", self.alpha_initial.len()),
                ("alphaMax", self.alpha_max.len()),
                ("alphaMin", self.alpha_min.len()),
                ("caplet vols", caplet_vols.len()),
            ],
        )?;
        check_factors(n, number_of_factors)?;

        let corr_pseudo = reduced_correlation_roots(inputs.correlation(), number_of_factors)?;
        let inverted_zed =
            coterminal_swap_zed_matrix(inputs.curve_state(), inputs.displacement()).inverse()?;
        let variances = inputs.displaced_swap_variances();

        let mut alpha = vec![0.0; n];
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        alpha[0] = self.alpha_initial[0]; // has no effect on anything
        a[0] = 1.0; // no modification to the first swap rate's vol
        b[0] = 1.0;

        let mut first_rate_vols = vec![0.0; n];
        first_rate_vols[0] = variances[0].variances()[0].sqrt();
        let mut new_vols = vec![first_rate_vols.clone()];
        let mut second_rate_vols = vec![0.0; n];
        let mut correlations = vec![0.0; n];
        let finder = AlphaFinder::new(self.form.as_ref());

        // the last caplet and swaption are the same, so it is skipped
        for i in 0..n - 1 {
            // caplet on forward i is fitted by modifying the vol of swap rate i+1
            let var = variances[i + 1].variances();
            for (vol, v) in second_rate_vols.iter_mut().zip(var).take(i + 2) {
                *vol = v.sqrt();
            }
            for (k, c) in correlations.iter_mut().enumerate().take(i + 1) {
                *c = (0..number_of_factors)
                    .map(|l| corr_pseudo[k][(i, l)] * corr_pseudo[k][(i + 1, l)])
                    .sum();
            }
            let w0 = inverted_zed[(i, i)]
                + (i + 2..inverted_zed.columns())
                    .map(|k| inverted_zed[(i, k)])
                    .sum::<Real>();
            let w1 = inverted_zed[(i, i + 1)];

            let problem = AlphaProblem {
                step_index: i,
                rate_one_vols: &first_rate_vols,
                rate_two_homogeneous_vols: &second_rate_vols,
                correlations: &correlations,
                w0,
                w1,
                target_variance: caplet_vols[i] * caplet_vols[i] * rate_times[i],
            };
            let search = AlphaSearch {
                alpha0: self.alpha_initial[i + 1],
                alpha_max: self.alpha_max[i + 1],
                alpha_min: self.alpha_min[i + 1],
                steps: inner_max_iterations as Size,
                tolerance: inner_tolerance,
            };
            let solution = if self.maximize_homogeneity {
                finder.solve_with_max_homogeneity(&problem, &search)
            } else {
                finder.solve(&problem, &search)
            };
            let Some(solution) = solution else {
                return Err(rustingale_core::QlError::InvalidOperation(
                    "alpha form failure".into(),
                ));
            };

            alpha[i + 1] = solution.alpha;
            a[i + 1] = solution.a;
            b[i + 1] = solution.b;
            let mut these_new_vols = vec![0.0; n];
            these_new_vols[..solution.rate_two_vols.len()].copy_from_slice(&solution.rate_two_vols);
            new_vols.push(these_new_vols.clone());
            first_rate_vols = these_new_vols;
        }

        let swap_pseudo_roots = scale_pseudo_roots(corr_pseudo, &new_vols, number_of_factors);

        Ok(CalibrationStepResult {
            swap_pseudo_roots,
            failures: 0,
            output: AlphaFormOutput { alpha, a, b },
        })
    }
}

/// Alpha-form caplet calibration (`QuantLib::CTSMMCapletAlphaFormCalibration`).
pub type CtsmmCapletAlphaFormCalibration = CtsmmCapletCalibration<CapletAlphaFormCalibration>;

/// Original (Gatarek–Hull–style) inner calibration
/// (`QuantLib::CTSMMCapletOriginalCalibration`).
///
/// Swap rate `j`'s variances are first tilted by $1/(1+\alpha_j s)^2$ and rescaled
/// to keep their total. Then, step by step, caplet `i - 1` is matched by scaling
/// swap rate `i`'s variance up to its previous reset by $a_i^2$, from an
/// approximate caplet formula quadratic in $a_i$, and giving its last step what
/// remains of its total variance ($b_i^2$).
///
/// Ignores the inner iteration settings: the calibration is not iterative.
#[derive(Debug, Clone, PartialEq)]
pub struct CapletOriginalCalibration {
    alpha: Vec<Real>,
    lowest_root: bool,
    use_full_approx: bool,
}

impl CapletOriginalCalibration {
    /// Calibration with time-inhomogeneity `alpha` per swap rate. `lowest_root`
    /// always takes the smaller root of the caplet quadratic (otherwise the larger
    /// one is preferred when the minimum is below 1); `use_full_approx` adds the
    /// contribution of later swap rates to the caplet formula.
    pub fn new(alpha: Vec<Real>, lowest_root: bool, use_full_approx: bool) -> Self {
        Self {
            alpha,
            lowest_root,
            use_full_approx,
        }
    }

    /// Variances of swap rate `j` in step `i`, tilted by alpha and rescaled to keep
    /// each rate's total variance.
    fn time_inhomogeneous_variances(&self, inputs: &CtsmmCalibrationInputs) -> Matrix {
        let evolution = inputs.evolution();
        let steps = evolution.number_of_steps();
        let n = evolution.number_of_rates();
        let evolution_times = evolution.evolution_times();
        let variances = inputs.displaced_swap_variances();
        let mut tiv = Matrix::zeros(steps, n);
        let mut original = vec![0.0; n];
        let mut modified = vec![0.0; n];
        for i in 0..steps {
            let s = if i == 0 { 0.0 } else { evolution_times[i - 1] };
            for j in i..n {
                let var = variances[j].variances()[i];
                original[j] += var;
                let tilt = 1.0 + self.alpha[j] * s;
                tiv[(i, j)] = var / (tilt * tilt);
                modified[j] += tiv[(i, j)];
            }
        }
        for i in 0..steps {
            for j in i..n {
                tiv[(i, j)] *= original[j] / modified[j];
            }
        }
        tiv
    }

    /// Picks the root of the caplet quadratic and the last-step multiplier
    /// `(a, b, failed)` for swap rate `i`.
    fn solve_rate(
        &self,
        quadratic: [Real; 3],
        almost_tot_variance: Real,
        tot_variance: Real,
        last_step_variance: Real,
    ) -> Result<(Real, Real, Natural)> {
        let [quadratic_part, linear_part, constant_part] = quadratic;
        let mut failures = 0;
        let disc = linear_part * linear_part - 4.0 * constant_part * quadratic_part;
        let minimum = -linear_part / (2.0 * quadratic_part);
        let lower = || (-linear_part - disc.sqrt()) / (2.0 * quadratic_part);
        let upper = || (-linear_part + disc.sqrt()) / (2.0 * quadratic_part);
        let mut right_used = false;
        let mut root = if disc < 0.0 {
            failures += 1;
            minimum // the minimum caplet vol
        } else if self.lowest_root || minimum > 1.0 {
            lower()
        } else {
            right_used = true;
            upper()
        };
        let mult_for =
            |root: Real| (tot_variance - root * root * almost_tot_variance) / last_step_variance;
        let mut mult = mult_for(root);
        if mult <= 0.0 && right_used {
            root = lower();
            mult = mult_for(root);
        }
        let b = if mult < 0.0 {
            failures += 1; // no solution
            0.0
        } else {
            mult.sqrt()
        };
        ql_require!(root >= 0.0, "negative root -- it should have not happened");
        Ok((root, b, failures))
    }
}

/// Covariances of the alpha-tilted swap rates, without the `a` and `b` multipliers.
struct TiltedCovariances {
    /// Covariance of each step alone.
    marginal: Vec<Matrix>,
    /// Covariance accumulated up to and including each step.
    total: Vec<Matrix>,
}

impl TiltedCovariances {
    fn new(corr_pseudo: &[Matrix], tiv: &Matrix) -> Self {
        let mut marginal = Vec::with_capacity(corr_pseudo.len());
        let mut total: Vec<Matrix> = Vec::with_capacity(corr_pseudo.len());
        for (i, root) in corr_pseudo.iter().enumerate() {
            let pseudo = Matrix::from_fn(root.rows(), root.columns(), |j, k| {
                root[(j, k)] * tiv[(i, j)].sqrt()
            });
            let cov = &pseudo * &pseudo.transpose();
            let tot = match total.last() {
                Some(previous) => &cov + previous,
                None => cov.clone(),
            };
            marginal.push(cov);
            total.push(tot);
        }
        Self { marginal, total }
    }
}

/// Partial variances and covariances of the tilted swap rates, the parts of the
/// caplet formula that take the `a` and `b` multipliers.
struct PartialMoments {
    /// Total variance of each swap rate.
    tot_variance: Vec<Real>,
    /// Tilted variance of rate `i` before its previous reset.
    almost_tot_variance: Vec<Real>,
    /// Tilted covariance of rates `i - 1` and `i` before rate `i - 1`'s previous reset.
    almost_tot_covariance: Vec<Real>,
    /// Tilted covariance of rates `i - 1` and `i` in rate `i - 1`'s last step.
    left_covariance: Vec<Real>,
}

impl PartialMoments {
    fn new(
        variances: &[Arc<dyn PiecewiseConstantVariance>],
        tiv: &Matrix,
        corr_pseudo: &[Matrix],
    ) -> Self {
        let n = variances.len();
        let mut moments = Self {
            tot_variance: vec![0.0; n],
            almost_tot_variance: vec![0.0; n],
            almost_tot_covariance: vec![0.0; n],
            left_covariance: vec![0.0; n],
        };
        for i in 0..n {
            moments.tot_variance[i] = variances[i].variances()[..=i].iter().sum();
            moments.almost_tot_variance[i] = (0..i).map(|j| tiv[(j, i)]).sum();
            if i > 0 {
                let tilted = |j: Size| (tiv[(j, i)] * tiv[(j, i - 1)]).sqrt();
                moments.almost_tot_covariance[i] = (0..i - 1)
                    .map(|j| adjacent_correlation(&corr_pseudo[j], i) * tilted(j))
                    .sum();
                moments.left_covariance[i] =
                    adjacent_correlation(&corr_pseudo[i - 1], i) * tilted(i - 1);
            }
        }
        moments
    }
}

/// Correlation of rates `i - 1` and `i` under factor root `root`.
fn adjacent_correlation(root: &Matrix, i: Size) -> Real {
    (0..root.columns())
        .map(|k| root[(i - 1, k)] * root[(i, k)])
        .sum()
}

impl CapletCalibrationStep for CapletOriginalCalibration {
    type Output = ();

    /// `CTSMMCapletOriginalCalibration::calibrationFunction`; `failures` counts the
    /// caplets with no exact solution.
    ///
    /// # Errors
    /// Returns an error on inconsistent sizes or factors, a singular zed matrix, a
    /// correlation without a rank-reduced root, or a negative root.
    fn calibrate_step(
        &self,
        inputs: &CtsmmCalibrationInputs,
        caplet_vols: &[Volatility],
        number_of_factors: Size,
        _inner_max_iterations: Natural,
        _inner_tolerance: Real,
    ) -> Result<CalibrationStepResult<()>> {
        let evolution = inputs.evolution();
        let n = evolution.number_of_rates();
        let steps = evolution.number_of_steps();
        let rate_times = evolution.rate_times();
        check_step_sizes(
            n,
            &[
                ("alpha", self.alpha.len()),
                ("caplet vols", caplet_vols.len()),
            ],
        )?;
        check_factors(n, number_of_factors)?;
        let extra_multiplier = if self.use_full_approx { 1.0 } else { 0.0 };

        let corr_pseudo = reduced_correlation_roots(inputs.correlation(), number_of_factors)?;
        let z =
            coterminal_swap_zed_matrix(inputs.curve_state(), inputs.displacement()).inverse()?;
        let mut tiv = self.time_inhomogeneous_variances(inputs);
        let covs = TiltedCovariances::new(&corr_pseudo, &tiv);

        let variances = inputs.displaced_swap_variances();
        let PartialMoments {
            tot_variance,
            almost_tot_variance,
            almost_tot_covariance,
            left_covariance,
        } = PartialMoments::new(variances, &tiv, &corr_pseudo);

        // a: multiplier up to the previous reset (a[0] unused); b: afterwards
        let mut a = vec![1.0; steps];
        let mut b = vec![0.0; steps];
        b[0] = variances[0].variances()[0] / tiv[(0, 0)];
        let mut failures = 0;
        for i in 1..steps {
            apply_multipliers(&mut tiv, i - 1, a[i - 1], b[i - 1]);
            let w0 = z[(i - 1, i - 1)];
            let w1 = -z[(i - 1, i)];
            let v1t1 = caplet_vols[i - 1] * caplet_vols[i - 1] * rate_times[i - 1];

            // caplet-formula contribution of later rates
            let mut extra_constant = 0.0;
            for k in i + 1..steps {
                for l in i + 1..steps {
                    extra_constant += z[(i - 1, k)] * covs.total[i - 1][(k, l)] * z[(i - 1, l)];
                }
            }
            // top row beyond the first two columns, and its transpose
            for k in i + 1..steps {
                if i > 1 {
                    extra_constant += z[(i - 1, i - 1)]
                        * covs.total[i - 2][(i - 1, k)]
                        * z[(i - 1, k)]
                        * a[i - 1];
                    extra_constant += z[(i - 1, k)]
                        * covs.total[i - 2][(k, i - 1)]
                        * z[(i - 1, i - 1)]
                        * a[i - 1];
                }
                extra_constant +=
                    z[(i - 1, i - 1)] * covs.marginal[i - 1][(i - 1, k)] * z[(i - 1, k)] * b[i - 1];
                extra_constant +=
                    z[(i - 1, k)] * covs.total[i - 1][(k, i - 1)] * z[(i - 1, i - 1)] * b[i - 1];
            }
            // linear contribution of row i beyond column i + 1, and its transpose
            let mut extra_linear = 0.0;
            for k in i + 1..steps {
                extra_linear += z[(i - 1, k)] * covs.total[i - 1][(k, i)] * z[(i - 1, i)];
                extra_linear += z[(i - 1, i)] * covs.total[i - 1][(i, k)] * z[(i - 1, k)];
            }

            let constant_part =
                w0 * w0 * tot_variance[i - 1] + extra_constant * extra_multiplier - v1t1;
            let linear_part = -2.0
                * w0
                * w1
                * (a[i - 1] * almost_tot_covariance[i] + b[i - 1] * left_covariance[i])
                + extra_linear * extra_multiplier;
            let quadratic_part = w1 * w1 * almost_tot_variance[i];
            let (root, mult, failed) = self.solve_rate(
                [quadratic_part, linear_part, constant_part],
                almost_tot_variance[i],
                tot_variance[i],
                tiv[(i, i)],
            )?;
            a[i] = root;
            b[i] = mult;
            failures += failed;
        }
        apply_multipliers(&mut tiv, steps - 1, a[steps - 1], b[steps - 1]);

        let swap_pseudo_roots = corr_pseudo
            .into_iter()
            .enumerate()
            .map(|(k, root)| {
                Matrix::from_fn(root.rows(), root.columns(), |j, q| {
                    root[(j, q)] * tiv[(k, j)].sqrt()
                })
            })
            .collect();
        Ok(CalibrationStepResult {
            swap_pseudo_roots,
            failures,
            output: (),
        })
    }
}

/// Scales swap rate `rate`'s tilted variances before its reset by `a²` and in its
/// last step by `b²`.
fn apply_multipliers(tiv: &mut Matrix, rate: Size, a: Real, b: Real) {
    for j in 0..rate {
        tiv[(j, rate)] *= a * a;
    }
    tiv[(rate, rate)] *= b * b;
}

/// Requires each named size to equal the number of rates `n`.
pub(super) fn check_step_sizes(n: Size, sizes: &[(&str, Size)]) -> Result<()> {
    for &(what, len) in sizes {
        ql_require!(
            n == len,
            "mismatch between number of rates ({n}) and {what} ({len})"
        );
    }
    Ok(())
}

/// Requires `0 < number_of_factors <= n`.
pub(super) fn check_factors(n: Size, number_of_factors: Size) -> Result<()> {
    ql_require!(
        number_of_factors <= n,
        "number of factors ({number_of_factors}) cannot be greater than numberOfRates ({n})"
    );
    ql_require!(
        number_of_factors > 0,
        "number of factors ({number_of_factors}) must be greater than zero"
    );
    Ok(())
}

/// Rank-reduced square root of each period's correlation (factor reduction).
pub(super) fn reduced_correlation_roots(
    corr: &dyn PiecewiseConstantCorrelation,
    number_of_factors: Size,
) -> Result<Vec<Matrix>> {
    (0..corr.times().len())
        .map(|i| {
            rank_reduced_sqrt(
                corr.correlation(i),
                number_of_factors,
                1.0,
                SalvagingAlgorithm::None,
            )
        })
        .collect()
}

/// Original caplet calibration (`QuantLib::CTSMMCapletOriginalCalibration`).
pub type CtsmmCapletOriginalCalibration = CtsmmCapletCalibration<CapletOriginalCalibration>;
