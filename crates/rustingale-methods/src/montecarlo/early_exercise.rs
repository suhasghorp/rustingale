//! Early-exercise building blocks shared by Monte Carlo engines
//! (`ql/methods/montecarlo/nodedata.hpp`, `genericlsregression.*` and
//! `parametricexercise.*`).

use std::ops::{Deref, DerefMut};

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_math::matrix_utilities::Svd;
use rustingale_math::optimization::{
    CostFunction, EndCriteria, NoConstraint, OptimizationMethod, Problem,
};
use rustingale_math::statistics::SequenceStatisticsInc;
use rustingale_math::{Array, Matrix};

const INLINE_NODE_VALUES: usize = 10;

/// Inline-optimized storage for [`NodeData::values`]: stores up to 10 `Real`s inline
/// without heap allocation, spilling to `Vec<Real>` for larger basis sizes.
#[derive(Debug, Clone)]
pub enum NodeValues {
    /// Inline storage for up to 10 values (zero heap allocation).
    Inline {
        /// Fixed-size inline buffer.
        buf: [Real; INLINE_NODE_VALUES],
        /// Number of active elements (`0..=10`).
        len: u8,
    },
    /// Heap-allocated fallback for more than 10 values.
    Heap(Vec<Real>),
}

impl NodeValues {
    /// Replaces the contents with `src`, keeping inline storage whenever
    /// `src.len() <= 10`.
    pub fn copy_from_slice_or_assign(&mut self, src: &[Real]) {
        if src.len() <= INLINE_NODE_VALUES {
            let mut buf = [0.0; INLINE_NODE_VALUES];
            buf[..src.len()].copy_from_slice(src);
            *self = Self::Inline {
                buf,
                len: src.len() as u8,
            };
        } else if let Self::Heap(vec) = self {
            vec.clear();
            vec.extend_from_slice(src);
        } else {
            *self = Self::Heap(src.to_vec());
        }
    }
}

impl Default for NodeValues {
    fn default() -> Self {
        Self::Inline {
            buf: [0.0; INLINE_NODE_VALUES],
            len: 0,
        }
    }
}

impl PartialEq for NodeValues {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl Deref for NodeValues {
    type Target = [Real];

    #[inline]
    fn deref(&self) -> &[Real] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl DerefMut for NodeValues {
    #[inline]
    fn deref_mut(&mut self) -> &mut [Real] {
        match self {
            Self::Inline { buf, len } => &mut buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

impl AsRef<[Real]> for NodeValues {
    #[inline]
    fn as_ref(&self) -> &[Real] {
        self
    }
}

impl From<Vec<Real>> for NodeValues {
    fn from(vec: Vec<Real>) -> Self {
        if vec.len() <= INLINE_NODE_VALUES {
            Self::from(vec.as_slice())
        } else {
            Self::Heap(vec)
        }
    }
}

impl From<&[Real]> for NodeValues {
    fn from(slice: &[Real]) -> Self {
        let mut out = Self::default();
        out.copy_from_slice_or_assign(slice);
        out
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for NodeValues {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.as_ref().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for NodeValues {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let vec = Vec::<Real>::deserialize(deserializer)?;
        Ok(Self::from(vec))
    }
}

/// What a simulated path looked like at one exercise opportunity (`QuantLib::NodeData`).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeData {
    /// Value received on exercising here.
    pub exercise_value: Real,
    /// Cash flows received from here up to the next exercise opportunity.
    pub cumulated_cash_flows: Real,
    /// Explanatory variables (basis-function values or exercise variables).
    pub values: NodeValues,
    /// Value of the control variate.
    pub control_value: Real,
    /// Whether the path was still alive here.
    pub is_valid: bool,
}

/// Exercise rule parametrised per exercise opportunity (`QuantLib::ParametricExercise`).
pub trait ParametricExercise {
    /// Number of explanatory variables at each exercise.
    fn number_of_variables(&self) -> Vec<Size>;
    /// Number of parameters at each exercise.
    fn number_of_parameters(&self) -> Vec<Size>;
    /// Whether to exercise at `exercise_number` given the parameters and variables.
    fn exercise(&self, exercise_number: Size, parameters: &[Real], variables: &[Real]) -> bool;
    /// Initial guess of the parameters for `exercise_number`.
    fn guess(&self, exercise_number: Size) -> Vec<Real>;
}

/// Longstaff–Schwartz backward regression of the continuation value onto the node
/// variables (`QuantLib::genericLongstaffSchwartzRegression`).
///
/// `simulation_data[0]` holds the cash flows before the first exercise and
/// `simulation_data[i + 1]` the `i`-th exercise; on return the coefficients of exercise
/// `i` are in the `i`-th entry and the cash flows of the optimal strategy have been
/// rolled back into `simulation_data[0]`. Returns their mean.
///
/// # Errors
/// Returns an error if `simulation_data` is empty or an exercise has fewer than two
/// valid paths.
pub fn generic_longstaff_schwartz_regression(
    simulation_data: &mut [Vec<NodeData>],
) -> Result<(Real, Vec<Vec<Real>>)> {
    ql_require!(!simulation_data.is_empty(), "no simulation data");
    let steps = simulation_data.len();
    let mut basis_coefficients = vec![Vec::new(); steps - 1];
    for i in (1..steps).rev() {
        let (before, rest) = simulation_data.split_at_mut(i);
        let exercise_data = &rest[0];
        let previous = &mut before[i - 1];
        ql_require!(
            exercise_data.iter().any(|d| d.is_valid),
            "no valid paths at exercise step {i}"
        );
        ql_require!(
            previous.len() == exercise_data.len(),
            "inconsistent path count between step {} and step {i}",
            i - 1
        );
        let n = exercise_data
            .iter()
            .find(|d| d.is_valid)
            .map_or(0, |d| d.values.len());
        ql_require!(n > 0, "no explanatory variables at exercise step {i}");
        let mut stats = SequenceStatisticsInc::new(n + 1);
        let mut temp = vec![0.0; n + 1];
        for d in exercise_data.iter().filter(|d| d.is_valid) {
            ql_require!(
                d.values.len() == n,
                "inconsistent variable count at exercise step {i}: {} != {n}",
                d.values.len()
            );
            temp[..n].copy_from_slice(&d.values);
            temp[n] = d.cumulated_cash_flows - d.control_value;
            stats.add(&temp)?;
        }
        let means = stats.mean()?;
        let covariance = stats.covariance()?;
        let mut c = Matrix::zeros(n, n);
        let mut target = Array::from_elem(n, 0.0);
        for k in 0..n {
            target[k] = covariance[(k, n)] + means[k] * means[n];
            for l in 0..=k {
                let v = covariance[(k, l)] + means[k] * means[l];
                c[(k, l)] = v;
                c[(l, k)] = v;
            }
        }
        let alphas = Svd::new(&c).solve_for(&target);
        for (d, p) in exercise_data.iter().zip(previous.iter_mut()) {
            if d.is_valid {
                let estimated_continuation = d
                    .values
                    .iter()
                    .zip(alphas.iter())
                    .fold(d.control_value, |acc, (v, a)| acc + v * a);
                p.cumulated_cash_flows += if estimated_continuation <= d.exercise_value {
                    d.exercise_value
                } else {
                    d.cumulated_cash_flows
                };
            }
        }
        basis_coefficients[i - 1] = alphas.iter().copied().collect();
    }
    let initial = &simulation_data[0];
    ql_require!(!initial.is_empty(), "empty initial path data");
    let mean = initial.iter().map(|d| d.cumulated_cash_flows).sum::<Real>() / initial.len() as Real;
    Ok((mean, basis_coefficients))
}

/// Minus the average value over valid paths of following `exercise` at one opportunity
/// (`ValueEstimate` in `parametricexercise.cpp`).
struct ValueEstimate<'a, E: ?Sized> {
    data: &'a [NodeData],
    exercise: &'a E,
    index: Size,
}

impl<E: ParametricExercise + Sync + ?Sized> CostFunction for ValueEstimate<'_, E> {
    fn values(&self, _x: &Array) -> Result<Array> {
        Err(rustingale_core::QlError::InvalidOperation(
            "values method not implemented".into(),
        ))
    }
    fn value(&self, parameters: &Array) -> Result<Real> {
        let params = parameters.as_slice();
        let (sum, n) =
            self.data
                .iter()
                .filter(|d| d.is_valid)
                .fold((0.0, 0_usize), |(sum, n), d| {
                    let v = if self.exercise.exercise(self.index, params, &d.values) {
                        d.exercise_value
                    } else {
                        d.cumulated_cash_flows
                    };
                    (sum + v, n + 1)
                });
        ql_require!(n > 0, "no valid paths in ValueEstimate");
        Ok(-sum / n as Real)
    }
}

/// Optimises the parameters of `exercise` backwards from the last opportunity
/// (`QuantLib::genericEarlyExerciseOptimization`). The data layout is as in
/// [`generic_longstaff_schwartz_regression`]; returns the mean value of the optimised
/// strategy and the parameters of each exercise.
///
/// # Errors
/// Returns an error if `simulation_data` is empty, an exercise has no valid path, or the
/// optimiser fails.
pub fn generic_early_exercise_optimization<E: ParametricExercise + Sync + ?Sized>(
    simulation_data: &mut [Vec<NodeData>],
    exercise: &E,
    end_criteria: &EndCriteria,
    method: &mut dyn OptimizationMethod,
) -> Result<(Real, Vec<Vec<Real>>)> {
    ql_require!(!simulation_data.is_empty(), "no simulation data");
    let steps = simulation_data.len();
    let mut parameters = vec![Vec::new(); steps - 1];
    for i in (1..steps).rev() {
        let (before, rest) = simulation_data.split_at_mut(i);
        let exercise_data = &rest[0];
        ql_require!(exercise_data.iter().any(|d| d.is_valid), "no valid paths");
        ql_require!(
            before[i - 1].len() == exercise_data.len(),
            "inconsistent path count between step {} and step {i}",
            i - 1
        );
        let f = ValueEstimate {
            data: exercise_data,
            exercise,
            index: i - 1,
        };
        let constraint = NoConstraint;
        let guess = Array::from(exercise.guess(i - 1));
        let mut problem = Problem::new(&f, &constraint, guess);
        method.minimize(&mut problem, end_criteria)?;
        let result: Vec<Real> = problem.current_value().iter().copied().collect();
        for (d, p) in exercise_data.iter().zip(before[i - 1].iter_mut()) {
            if d.is_valid {
                p.cumulated_cash_flows += if exercise.exercise(i - 1, &result, &d.values) {
                    d.exercise_value
                } else {
                    d.cumulated_cash_flows
                };
            }
        }
        parameters[i - 1] = result;
    }
    let initial = &simulation_data[0];
    ql_require!(!initial.is_empty(), "empty initial path data");
    let mean = initial.iter().map(|d| d.cumulated_cash_flows).sum::<Real>() / initial.len() as Real;
    Ok((mean, parameters))
}
