//! Mappings between forward rates and longer-period forward rates
//! (`ql/models/marketmodels/forwardforwardmappings.{hpp,cpp}`).

use rustingale_core::{DiscountFactor, Real, Result, Size, Spread, Time, ql_require};
use rustingale_math::Matrix;

use super::curve_state::{CurveState, LmmCurveState};

/// Number of long rates spanning `multiplier` short rates each, starting at `offset`.
fn long_rate_count(n: Size, multiplier: Size, offset: Size) -> Result<Size> {
    ql_require!(
        offset < multiplier,
        "offset  must be less than period in  forward forward mappings"
    );
    Ok((n - offset) / multiplier)
}

/// Jacobian `∂F_long / ∂f_short` of the long forwards (each spanning `multiplier` short
/// rates, starting at `offset`) with respect to the short forwards
/// (`ForwardForwardMappings::ForwardForwardJacobian`).
///
/// # Errors
/// Returns an error unless `offset < multiplier`.
pub fn forward_forward_jacobian(
    cs: &dyn CurveState,
    multiplier: Size,
    offset: Size,
) -> Result<Matrix> {
    let n = cs.number_of_rates();
    let k = long_rate_count(n, multiplier, offset)?;
    let tau = cs.rate_taus();
    let times = cs.rate_times();
    let mut jacobian = Matrix::zeros(k, n);
    let mut m = offset;
    for l in 0..k {
        let df = cs.discount_ratio(m, m + multiplier);
        let big_tau = times[m + multiplier] - times[m];
        for _ in 0..multiplier {
            let value = (df * tau[m] * cs.discount_ratio(m + 1, m) - 1.0) / big_tau;
            jacobian[(l, m)] = -value;
            m += 1;
        }
    }
    Ok(jacobian)
}

/// Jacobian of the displaced long forwards' logs with respect to the displaced short
/// forwards' logs (`ForwardForwardMappings::YMatrix`).
///
/// # Errors
/// Returns an error unless `offset < multiplier` and the displacement vectors have one
/// entry per short and long rate respectively.
pub fn y_matrix(
    cs: &dyn CurveState,
    short_displacements: &[Spread],
    long_displacements: &[Spread],
    multiplier: Size,
    offset: Size,
) -> Result<Matrix> {
    let n = cs.number_of_rates();
    let k = long_rate_count(n, multiplier, offset)?;
    ql_require!(
        short_displacements.len() == n,
        "shortDisplacements must be of size equal to number of rates"
    );
    ql_require!(
        long_displacements.len() == k,
        "longDisplacements must be of size equal to (number of rates minus offset) divided by multiplier"
    );
    let mut jacobian = forward_forward_jacobian(cs, multiplier, offset)?;
    let times = cs.rate_times();
    for i in 0..k {
        let (start, end) = (i * multiplier + offset, (i + 1) * multiplier + offset);
        let tau: Time = times[end] - times[start];
        let long_forward = (cs.discount_ratio(end, start) - 1.0) / tau;
        let long_displaced: Real = long_forward + long_displacements[i];
        for j in 0..n {
            let short_displaced = cs.forward_rate(j) + short_displacements[j];
            jacobian[(i, j)] *= short_displaced / long_displaced;
        }
    }
    Ok(jacobian)
}

/// Curve state on every `multiplier`-th rate time starting at `offset`
/// (`ForwardForwardMappings::RestrictCurveState`).
///
/// # Errors
/// Returns an error unless `offset < multiplier` and at least one long rate fits.
pub fn restrict_curve_state(
    cs: &dyn CurveState,
    multiplier: Size,
    offset: Size,
) -> Result<LmmCurveState> {
    let k = long_rate_count(cs.number_of_rates(), multiplier, offset)?;
    let indices = (0..=k).map(|i| i * multiplier + offset);
    let times: Vec<Time> = indices.clone().map(|i| cs.rate_times()[i]).collect();
    let disc_ratios: Vec<DiscountFactor> = indices.map(|i| cs.discount_ratio(i, 0)).collect();
    let mut restricted = LmmCurveState::new(times)?;
    restricted.set_on_discount_ratios(&disc_ratios, 0)?;
    Ok(restricted)
}
