//! Maximum-homogeneity caplet calibration of coterminal swap market models
//! (`ql/models/marketmodels/models/capletcoterminalmaxhomogeneity.{hpp,cpp}`).

use rustingale_core::{Natural, Real, Result, Size, Volatility, ql_require};
use rustingale_math::functions::Quadratic;
use rustingale_math::matrix_utilities::BasisIncompleteOrdered;
use rustingale_math::optimization::SphereCylinderOptimizer;
use rustingale_math::{Array, Matrix};

use super::caplet_calibration::{
    CalibrationStepResult, CapletCalibrationStep, CtsmmCalibrationInputs, CtsmmCapletCalibration,
    check_factors, check_step_sizes, reduced_correlation_roots, scale_pseudo_roots,
};
use super::swap_forward_mappings::coterminal_swap_zed_matrix;

/// Maximum-homogeneity inner calibration
/// (`QuantLib::CTSMMCapletMaxHomogeneityCalibration`).
///
/// Caplet `i` is fitted by moving swap rate `i + 1`'s per-step volatilities to the
/// point closest to its homogeneous ones that keeps its swaption variance (a
/// sphere) and reproduces the caplet variance (a cylinder). When the two do not
/// meet, `caplet0_swaption1_priority` weighs which one to give up: `0` keeps the
/// caplet, `1` the swaption.
///
/// The inner iteration settings drive the sphere–cylinder search; with
/// `inner_max_iterations == 0` the closest point is approximated by projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapletMaxHomogeneityCalibration {
    caplet0_swaption1_priority: Real,
}

impl CapletMaxHomogeneityCalibration {
    /// Calibration with the given caplet/swaption priority (C++ default `1.0`).
    ///
    /// # Errors
    /// Returns an error unless `caplet0_swaption1_priority` is in `[0, 1]`.
    pub fn new(caplet0_swaption1_priority: Real) -> Result<Self> {
        ql_require!(
            (0.0..=1.0).contains(&caplet0_swaption1_priority),
            "caplet0Swaption1Priority ({caplet0_swaption1_priority}) must be in [0.0, 1.0]"
        );
        Ok(Self {
            caplet0_swaption1_priority,
        })
    }

    /// The caplet/swaption priority.
    pub fn caplet0_swaption1_priority(&self) -> Real {
        self.caplet0_swaption1_priority
    }
}

impl Default for CapletMaxHomogeneityCalibration {
    /// Priority `1.0`: swaptions are kept when caplets cannot be.
    fn default() -> Self {
        Self {
            caplet0_swaption1_priority: 1.0,
        }
    }
}

/// How far a maximum-homogeneity calibration moved away from homogeneity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaxHomogeneityOutput {
    /// Sum of squared changes to the swap rates' homogeneous volatilities
    /// (`deformationSize`).
    pub deformation_size: Real,
    /// Sum of squared swaption volatility errors given up to fit caplets
    /// (`totalSwaptionError`).
    pub total_swaption_error: Real,
}

impl CapletCalibrationStep for CapletMaxHomogeneityCalibration {
    type Output = MaxHomogeneityOutput;

    /// `CTSMMCapletMaxHomogeneityCalibration::capletMaxHomogeneityCalibration`;
    /// `failures` counts the caplets that could not be fitted exactly.
    ///
    /// Deviation from C++: the deformation size sums the change of every step
    /// of each swap rate (C++ adds the change of step `i` `i + 2` times).
    ///
    /// # Errors
    /// Returns an error on inconsistent sizes or factors, a singular zed matrix, a
    /// correlation without a rank-reduced root, or a degenerate sphere–cylinder
    /// problem.
    fn calibrate_step(
        &self,
        inputs: &CtsmmCalibrationInputs,
        caplet_vols: &[Volatility],
        number_of_factors: Size,
        inner_max_iterations: Natural,
        inner_tolerance: Real,
    ) -> Result<CalibrationStepResult<MaxHomogeneityOutput>> {
        let evolution = inputs.evolution();
        let n = evolution.number_of_rates();
        let rate_times = evolution.rate_times();
        check_step_sizes(n, &[("caplet vols", caplet_vols.len())])?;
        check_factors(n, number_of_factors)?;

        let corr_pseudo = reduced_correlation_roots(inputs.correlation(), number_of_factors)?;
        let z =
            coterminal_swap_zed_matrix(inputs.curve_state(), inputs.displacement()).inverse()?;
        let variances = inputs.displaced_swap_variances();

        let mut failures = 0;
        let mut total_swaption_error = 0.0;
        let mut deformation_size = 0.0;
        let mut first_rate_vols = vec![0.0; n];
        first_rate_vols[0] = variances[0].variances()[0].sqrt();
        let mut new_vols = vec![first_rate_vols.clone()];
        let mut second_rate_vols = vec![0.0; n];
        let mut correlations = vec![0.0; n];

        // the last caplet and swaption are the same, so it is skipped
        for i in 0..n - 1 {
            // the final weight has no effect for i < 2
            let final_weight = if i > 1 { (i as Real - 1.0) / 2.0 } else { 1.0 };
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
            let w0 = z[(i, i)] + (i + 2..z.columns()).map(|k| z[(i, k)]).sum::<Real>();
            let w1 = z[(i, i + 1)];

            let problem = ClosestPointProblem {
                caplet_number: i,
                homogeneous_solution: &second_rate_vols,
                previous_rate_solution: &first_rate_vols,
                caplet_variance: caplet_vols[i] * caplet_vols[i] * rate_times[i],
                correlations: &correlations,
                w0,
                w1,
                caplet_swaption_priority: self.caplet0_swaption1_priority,
                final_weight,
            };
            let point = problem.solve(inner_max_iterations as Size, inner_tolerance)?;
            total_swaption_error += point.swaption_error * point.swaption_error;
            if !point.success {
                failures += 1;
            }
            deformation_size += point.solution[..i + 2]
                .iter()
                .zip(&second_rate_vols)
                .map(|(v, h)| (v - h) * (v - h))
                .sum::<Real>();
            new_vols.push(point.solution.clone());
            first_rate_vols = point.solution;
        }

        Ok(CalibrationStepResult {
            swap_pseudo_roots: scale_pseudo_roots(corr_pseudo, &new_vols, number_of_factors),
            failures,
            output: MaxHomogeneityOutput {
                deformation_size,
                total_swaption_error,
            },
        })
    }
}

/// Fitting caplet `caplet_number` by moving swap rate `caplet_number + 1`'s
/// volatilities (C++ `singleRateClosestPointFinder`).
struct ClosestPointProblem<'a> {
    caplet_number: Size,
    /// Rate two's homogeneous per-step volatilities.
    homogeneous_solution: &'a [Volatility],
    /// Rate one's per-step volatilities, already fitted.
    previous_rate_solution: &'a [Volatility],
    caplet_variance: Real,
    correlations: &'a [Real],
    w0: Real,
    w1: Real,
    caplet_swaption_priority: Real,
    final_weight: Real,
}

/// Rate two's new volatilities and what was given up to find them (C++ also
/// reports a caplet error, which no caller uses).
struct ClosestPoint {
    /// New per-step volatilities (zero beyond `caplet_number + 1`).
    solution: Vec<Volatility>,
    /// Whether both the caplet and the swaption were reproduced.
    success: bool,
    swaption_error: Real,
}

impl ClosestPointProblem<'_> {
    fn solve(&self, max_iterations: Size, tolerance: Real) -> Result<ClosestPoint> {
        if self.caplet_number == 0 {
            // only one free point: going through the geometry would be silly
            return Ok(self.solve_first());
        }
        let cn = self.caplet_number;
        let dim = cn + 1;
        let previous_swap_variance: Real = self.previous_rate_solution[..dim]
            .iter()
            .map(|v| v * v)
            .sum();
        let this_swap_variance: Real = self.homogeneous_solution[..=dim]
            .iter()
            .map(|v| v * v)
            .sum();
        let theta = self.w1 * self.w1;
        let b: Vec<Real> = (0..dim)
            .map(|i| {
                2.0 * self.w0 * self.w1 * self.correlations[i] * self.previous_rate_solution[i]
                    / theta
            })
            .collect();
        let cylinder_centre = Array::from_vec(b.iter().map(|bi| -0.5 * bi).collect());
        let target_restricted = Array::from_slice(&self.homogeneous_solution[..dim]);
        let target = Array::from_slice(&self.homogeneous_solution[..=dim]);
        let bsq: Real = b.iter().map(|bi| bi * bi).sum();

        let a = previous_swap_variance * self.w0 * self.w0 / theta;
        let s2 = self.caplet_variance / theta - (a - 0.25 * bsq);
        // with S² < 0 there are no solutions, so take the best available
        let s = if s2 > 0.0 { s2.sqrt() } else { 0.0 };
        let r = this_swap_variance.sqrt();

        let mut basis = BasisIncompleteOrdered::new(dim);
        basis.add_vector(&cylinder_centre)?;
        basis.add_vector(&target_restricted)?;
        for i in 0..dim {
            let mut ei = Array::new(dim);
            ei[i] = 1.0;
            basis.add_vector(&ei)?;
        }
        let rotation_restricted = basis.get_basis_as_rows_in_matrix();
        let rotation = Matrix::from_fn(dim + 1, dim + 1, |k, l| match (k < dim, l < dim) {
            (true, true) => rotation_restricted[(k, l)],
            (false, false) => 1.0,
            _ => 0.0,
        });
        let alpha = (&rotation_restricted * &cylinder_centre)[0];
        let moved_target = &rotation * &target;

        let optimizer = SphereCylinderOptimizer::new(
            r,
            s,
            alpha,
            moved_target[0],
            moved_target[1],
            moved_target[dim],
            self.final_weight,
        )?;
        let p = self.caplet_swaption_priority;
        let (success, (z1, z2, z3), swaption_error) = if optimizer.is_intersection_non_empty() {
            let point = if max_iterations > 0 {
                optimizer.find_closest(max_iterations, tolerance)
            } else {
                optimizer.find_by_projection()
            };
            (true, point, 0.0)
        } else {
            let z1 = r * p + (1.0 - p) * (alpha - s);
            (false, (z1, 0.0, 0.0), z1 - r)
        };

        let mut rotated = Array::new(dim + 1);
        rotated[0] = z1;
        rotated[1] = z2;
        rotated[dim] = z3;
        let solution_array = &rotation.transpose() * &rotated;
        let mut solution = vec![0.0; self.homogeneous_solution.len()];
        solution[..=dim].copy_from_slice(solution_array.as_slice());
        Ok(ClosestPoint {
            solution,
            success,
            swaption_error,
        })
    }

    /// The first caplet: rate two has a single deformable step.
    fn solve_first(&self) -> ClosestPoint {
        let previous_swap_variance = self.previous_rate_solution[0].powi(2);
        let this_swap_variance =
            self.homogeneous_solution[0].powi(2) + self.homogeneous_solution[1].powi(2);
        let cross = 2.0 * self.w0 * self.w1 * self.correlations[0] * self.previous_rate_solution[0];
        let constant = self.w0 * self.w0 * previous_swap_variance - self.caplet_variance;
        let q = Quadratic::new(self.w1 * self.w1, cross, constant);
        let (cap_success, vol_minus, _) = q.roots();
        let residual = this_swap_variance - vol_minus * vol_minus;
        let swap_success = residual >= 0.0;
        let success = cap_success && swap_success;
        let point = |v0: Real, v1: Real, swaption_error: Real| {
            let mut solution = vec![0.0; self.homogeneous_solution.len()];
            solution[0] = v0;
            solution[1] = v1;
            ClosestPoint {
                solution,
                success,
                swaption_error,
            }
        };

        // `vol_minus` is the caplet's root, or the turning point (the closest caplet)
        // when there is none. If the swaption variance can absorb the remainder it is
        // kept; otherwise the priority chooses between caplet and swaption.
        if swap_success {
            point(vol_minus, residual.sqrt(), 0.0)
        } else if self.caplet_swaption_priority < 0.5 {
            point(vol_minus, 0.0, this_swap_variance.sqrt() - vol_minus)
        } else {
            point(this_swap_variance.sqrt(), 0.0, 0.0)
        }
    }
}

/// Maximum-homogeneity caplet calibration
/// (`QuantLib::CTSMMCapletMaxHomogeneityCalibration`).
pub type CtsmmCapletMaxHomogeneityCalibration =
    CtsmmCapletCalibration<CapletMaxHomogeneityCalibration>;
